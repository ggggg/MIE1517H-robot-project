// Team 12 - MIE1517 Fall 2026
// UR3e pick-and-place agent for Unity ML-Agents (PPO).
//
// The policy outputs joint-angle targets for the six UR3e joints directly (no inverse kinematics)
// plus one grip command. Training uses a 3-stage curriculum driven by the "stage" environment parameter:
//   stage 0 = Reach : bring the grasp point to the object
//   stage 1 = Pick  : grasp the object and lift it 10 cm
//   stage 2 = Place : carry the object to the goal disc and release it there
// Evaluation mode replays the fixed validation / test configurations from
// StreamingAssets/team12_eval_configs.json and writes a CSV (one row per configuration).
// A test passes if the stage's goal is reached within the 10 s episode limit.
//
// Simplification (documented in the report): grasping is "attach on close" - when the grip command is
// positive and the grasp point is within graspTolerance of the object's surface, the object is attached
// to the hand. The arm/hand colliders ignore the spawned object so a kinematic attached object cannot
// destabilise the articulation.

using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Text;
using UnityEngine;
using Unity.MLAgents;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Sensors;

public enum Team12Mode { Train = 0, Evaluate = 1, RandomBaseline = 2 }

[System.Serializable]
public class Team12ObjConfig
{
    public int shape;          // 0 cube, 1 sphere, 2 cylinder, 3 capsule
    public float size;         // characteristic width in metres
    public float objR;         // object distance from robot base (m)
    public float objThetaDeg;  // object angle around robot base (deg)
    public float objYawDeg;    // object rotation about vertical axis (deg)
    public float goalR;
    public float goalThetaDeg;
}

[System.Serializable]
public class Team12EvalFile
{
    public int seed;
    public List<Team12ObjConfig> val;
    public List<Team12ObjConfig> test;
}

public class PickPlaceAgent : Agent
{
    public const int ObservationSize = 27;
    public const int ActionSize = 7;   // 6 joints + grip
    const int NumArmJoints = 6;

    [Header("Scene references (filled in by menu Team12 > 1. Set Up Scene)")]
    public RobotController robot;
    public Transform robotBase;
    public Transform graspPoint;
    public Collider table;
    public Transform goalMarker;

    [Header("Mode (use the Team12 menu to switch)")]
    public Team12Mode mode = Team12Mode.Train;
    public string evalSplit = "val";
    [Tooltip("Stage evaluated in Evaluate / RandomBaseline mode (0 reach, 1 pick, 2 place)")]
    public int evalStage = 0;
    public float evalTimeScale = 2f;
    public bool recordFrames = true;
    public int recordEpisodes = 3;
    public int recordEveryNSteps = 8;

    [Header("Task")]
    public float episodeSeconds = 10f;
    [Tooltip("Max change of each joint target per DECISION (spread over the physics steps between decisions)")]
    public float maxJointDeltaDeg = 6f;
    public bool absoluteJointTargets = false;
    [Tooltip("Base joint target range (+/- deg). The real UR3e base turns +/-360. The old +/-180 clamp put a wall\n" +
             "exactly in the arm's workspace (objects at about -45..+30 deg), so the arm could not turn to them.")]
    public float baseLimitDeg = 360f;
    [Tooltip("Other five arm joints (+/- deg)")]
    public float jointLimitDeg = 180f;
    public float graspTolerance = 0.03f;
    public float goalRadius = 0.06f;
    public float liftHeight = 0.10f;
    public Vector2 objRadiusRange = new Vector2(0.20f, 0.42f);
    public Vector2 sizeRange = new Vector2(0.03f, 0.06f);
    public float minObjGoalDistance = 0.15f;
    public int[] trainShapes = { 0, 1, 2 };   // capsule (3) is held out for the test set
    public float[] homeJointsDeg = { 0f, 0f, 0f, 0f, 0f, 0f };

    [Header("Place stage")]
    [Tooltip("Object centre must end within this horizontal distance of the goal")]
    public float placeRadius = 0.08f;
    [Tooltip("The object must be carried at least this high above the table for progress to count")]
    public float carryLiftMin = 0.05f;
    [Tooltip("Per-step penalty for dragging the held object along the table away from the goal")]
    public float dragPenalty = 0.002f;
    [Tooltip("Extra potential while the object is held (or once it is over the goal), so dropping it elsewhere costs reward")]
    public float holdBonus = 0.3f;
    [Tooltip("Grip command must go below this to open the gripper (a firm release, not noise around 0)")]
    public float releaseThreshold = -0.5f;
    [Tooltip("The gripper stays closed for at least this long after a grasp")]
    public float minHoldSeconds = 0.5f;
    [Tooltip("The gripper only opens when the object's bottom is at most this high above the table.\n" +
             "Without it the policy learned to drop the object from ~30 cm onto the goal (reward hacking).")]
    public float maxReleaseHeight = 0.03f;
    [Tooltip("Over the goal, potential for lowering the object to ~1 cm above the table, ramping over lowerRange.\n" +
             "The old 9 cm ramp gave no signal at the ~30 cm carry height, so the policy just hovered.")]
    public float lowerBonus = 2.0f;
    public float lowerRange = 0.30f;
    [Tooltip("Per-step penalty for holding the lifted object above the release height (scaled by height),\n" +
             "so hovering (over the goal or near it) is never a resting place")]
    public float hoverPenalty = 0.003f;
    [Header("Visuals (evaluation only, no effect on training)")]
    public bool animateFingers = true;

    // runtime state
    ArticulationBody[] joints;
    ArticulationBody handJoint;
    float[] targets = new float[NumArmJoints];

    [Header("Smooth motion (Dec 6)")]
    [Tooltip("Low-pass filter on the joint commands, per physics step: weight kept from the previous command (0 = off).\n" +
             "0.75 smooths a new decision in over ~4 physics steps (~50 ms). Models trained before Dec 6 were trained with 0.")]
    [Range(0f, 0.95f)] public float actionSmoothing = 0.75f;
    [Tooltip("Penalty on the change of the filtered joint commands (sum of squares per physics step), the 'action rate'\n" +
             "penalty used in common robot-learning code (e.g. legged_gym). Discourages jittery, back-and-forth motion.")]
    public float actionRatePenalty = 0.002f;
    readonly float[] uSmooth = new float[NumArmJoints];

    [Header("Natural posture (Dec 6)")]
    [Tooltip("Penalty per physics step for each of the elbow / wrist joints that comes too close to the table.\n" +
             "Stops the policy from laying the arm on (or through) the table and folding it to reach objects.")]
    public float lowLinkPenalty = 0.002f;
    [Tooltip("Elbow and wrist 1 must stay this far above the table surface (m)")]
    public float elbowClearance = 0.06f;
    [Tooltip("Wrist 2 and wrist 3 must stay this far above the table surface (m); the hand itself may go lower")]
    public float wristClearance = 0.02f;
    [Tooltip("The arm's links do not collide with each other in this model, so the policy could fold the arm\n" +
             "through itself. Each link is treated as a thick segment (base column, upper arm, forearm, wrist+hand);\n" +
             "this penalty applies per physics step for each pair of non-adjacent links closer than linkRadiusSum,\n" +
             "and when the elbow folds the forearm back onto the upper arm (more than maxElbowFoldDeg).")]
    public float selfCollisionPenalty = 0.003f;
    public float linkRadiusSum = 0.09f;
    public float maxElbowFoldDeg = 150f;
    int stepsPerDecision = 1;
    Collider[] robotColliders;
    Transform areaRoot;
    GameObject obj;
    Rigidbody objRb;
    Collider objCol;
    float objHalfHeight;
    float objStartY;
    Team12ObjConfig current;
    int stage;
    bool holding;
    bool releasedSinceGrasp;
    float releaseHeight;     // object height above the table at release (eval CSV)
    bool graspedOnce;        // object has been picked up at least once this episode
    bool carriedLifted;      // object has been held at least carryLiftMin above the table this episode
    int lastStepCount;       // StepCount is already reset when a timed-out episode is logged
    int holdSteps;           // physics steps since the current grasp
    int selfColSteps;        // physics steps this episode with the arm folded into itself (evaluation statistic)
    float prevPotential;
    bool episodeActive;
    bool episodeSucceeded;

    // evaluation bookkeeping
    List<Team12ObjConfig> evalList;
    int evalIndex = -1;
    readonly StringBuilder csv = new StringBuilder();
    bool evalFinished;
    int evalDone, evalSucceeded;   // running totals for the on-screen demo overlay

    static readonly string[] ShapeNames = { "cube", "sphere", "cylinder", "capsule" };

    float SurfaceY => table.bounds.max.y;
    Vector3 BasePos => robotBase.position;

    // ------------------------------------------------------------------ setup

    public override void Initialize()
    {
        areaRoot = transform.parent != null ? transform.parent : transform;
        joints = new ArticulationBody[NumArmJoints];
        for (int i = 0; i < NumArmJoints; i++)
            joints[i] = robot.joints[i].robotPart.GetComponent<ArticulationBody>();
        if (robot.joints.Length > NumArmJoints)
            handJoint = robot.joints[NumArmJoints].robotPart.GetComponent<ArticulationBody>();
        robotColliders = robotBase.GetComponentsInChildren<Collider>();
        MaxStep = Mathf.RoundToInt(episodeSeconds / Time.fixedDeltaTime);
        // OnActionReceived runs on every physics step (the last action is repeated between decisions),
        // so the per-decision joint change is divided over the decision period.
        var dr = GetComponent<DecisionRequester>();
        stepsPerDecision = dr != null ? Mathf.Max(1, dr.DecisionPeriod) : 1;

        if (mode != Team12Mode.Train)
        {
            SetupFingers();
            Time.timeScale = evalTimeScale;
            string path = Path.Combine(Application.streamingAssetsPath, "team12_eval_configs.json");
            var file = JsonUtility.FromJson<Team12EvalFile>(File.ReadAllText(path));
            evalList = evalSplit == "test" ? file.test : file.val;
            csv.AppendLine("config,shape,size,objR,objThetaDeg,goalR,goalThetaDeg,stage,success,time_s,final_dist_to_object,final_dist_obj_to_goal,self_collision_frac,release_height");
            Debug.Log($"[Team12] Evaluating {mode} on {evalSplit} ({evalList.Count} configs), stage {evalStage}");
        }
    }

    // ------------------------------------------------------------------ episode

    public override void OnEpisodeBegin()
    {
        if (episodeActive) FinishEpisode(episodeSucceeded);   // handles max-step timeouts
        if (evalFinished) return;

        if (mode == Team12Mode.Train)
        {
            stage = Mathf.RoundToInt(Academy.Instance.EnvironmentParameters.GetWithDefault("stage", 0f));
            current = SampleTrainingConfig();
        }
        else
        {
            evalIndex++;
            if (evalIndex >= evalList.Count) { WriteEvalCsvAndStop(); return; }
            stage = evalStage;
            current = evalList[evalIndex];
        }

        ResetArm();
        SpawnObject(current);
        goalMarker.position = PolarPoint(current.goalR, current.goalThetaDeg, SurfaceY + 0.001f);
        goalMarker.gameObject.SetActive(stage == 2);

        holding = false;
        releasedSinceGrasp = false;
        releaseHeight = -1f;
        graspedOnce = false;
        carriedLifted = false;
        lastStepCount = 0;
        holdSteps = 0;
        selfColSteps = 0;
        fingerTravel = 0f;
        ApplyFingerPose();
        episodeSucceeded = false;
        episodeActive = true;
        prevPotential = Potential();
    }

    Team12ObjConfig SampleTrainingConfig()
    {
        var c = new Team12ObjConfig
        {
            shape = trainShapes[Random.Range(0, trainShapes.Length)],
            size = Random.Range(sizeRange.x, sizeRange.y),
            objR = Random.Range(objRadiusRange.x, objRadiusRange.y),
            objThetaDeg = Random.Range(0f, 360f),
            objYawDeg = Random.Range(0f, 360f),
        };
        for (int tries = 0; tries < 50; tries++)
        {
            c.goalR = Random.Range(objRadiusRange.x, objRadiusRange.y);
            c.goalThetaDeg = Random.Range(0f, 360f);
            Vector3 a = PolarPoint(c.objR, c.objThetaDeg, 0f), b = PolarPoint(c.goalR, c.goalThetaDeg, 0f);
            if (Vector3.Distance(a, b) >= minObjGoalDistance) break;
        }
        return c;
    }

    void ResetArm()
    {
        for (int i = 0; i < NumArmJoints; i++)
        {
            targets[i] = homeJointsDeg[i];
            uSmooth[i] = 0f;
            ForceJoint(joints[i], homeJointsDeg[i]);
        }
        if (handJoint != null) ForceJoint(handJoint, 0f);
    }

    static void ForceJoint(ArticulationBody ab, float deg)
    {
        var d = ab.xDrive; d.target = deg; ab.xDrive = d;
        ab.jointPosition = new ArticulationReducedSpace(deg * Mathf.Deg2Rad);
        ab.jointVelocity = new ArticulationReducedSpace(0f);
    }

    void SpawnObject(Team12ObjConfig c)
    {
        if (obj != null) Destroy(obj);
        PrimitiveType pt = c.shape == 0 ? PrimitiveType.Cube : c.shape == 1 ? PrimitiveType.Sphere
                         : c.shape == 2 ? PrimitiveType.Cylinder : PrimitiveType.Capsule;
        obj = GameObject.CreatePrimitive(pt);
        obj.name = "Team12Object";
        obj.transform.SetParent(areaRoot, true);

        float s = c.size;
        bool tall = c.shape >= 2;                      // cylinder / capsule: height = 1.5 x width
        obj.transform.localScale = tall ? new Vector3(s, 0.75f * s, s) : new Vector3(s, s, s);
        objHalfHeight = tall ? 0.75f * s : 0.5f * s;
        obj.transform.position = PolarPoint(c.objR, c.objThetaDeg, SurfaceY + objHalfHeight + 0.001f);
        obj.transform.rotation = Quaternion.Euler(0f, c.objYawDeg, 0f);
        obj.GetComponent<Renderer>().material.color = new Color(0.95f, 0.55f, 0.1f);

        objCol = obj.GetComponent<Collider>();
        foreach (var rc in robotColliders) if (rc != null) Physics.IgnoreCollision(objCol, rc);
        objRb = obj.AddComponent<Rigidbody>();
        objRb.mass = 0.1f;
        objStartY = obj.transform.position.y;
    }

    Vector3 PolarPoint(float r, float thetaDeg, float y)
    {
        float t = thetaDeg * Mathf.Deg2Rad;
        return new Vector3(BasePos.x + r * Mathf.Cos(t), y, BasePos.z + r * Mathf.Sin(t));
    }

    // ------------------------------------------------------------------ observations

    public override void CollectObservations(VectorSensor sensor)
    {
        if (obj == null || joints == null) { for (int i = 0; i < ObservationSize; i++) sensor.AddObservation(0f); return; }
        const float L = 0.5f;   // length scale (UR3e reach is ~0.5 m)
        for (int i = 0; i < NumArmJoints; i++) sensor.AddObservation(JointDeg(joints[i]) / 180f);  // 6
        Vector3 g = (graspPoint.position - BasePos) / L;
        Vector3 o = (obj.transform.position - BasePos) / L;
        Vector3 goal = (goalMarker.position - BasePos) / L;
        sensor.AddObservation(g);                                    // 3
        sensor.AddObservation(o);                                    // 3
        sensor.AddObservation(o - g);                                // 3
        sensor.AddObservation(goal);                                 // 3
        sensor.AddObservation(goal - o);                             // 3
        sensor.AddObservation(objCol.bounds.size / 0.1f);            // 3  object bounding box
        sensor.AddObservation(holding ? 1f : 0f);                    // 1
        sensor.AddObservation(stage / 2f);                           // 1
        sensor.AddObservation(MaxStep > 0 ? (float)StepCount / MaxStep : 0f);  // 1
    }

    static float JointDeg(ArticulationBody ab) => ab.jointPosition[0] * Mathf.Rad2Deg;
    float Lim(int joint) => joint == 0 ? baseLimitDeg : jointLimitDeg;

    // ------------------------------------------------------------------ actions & reward

    public override void OnActionReceived(ActionBuffers actions)
    {
        if (obj == null || evalFinished) return;
        lastStepCount = StepCount;
        var a = actions.ContinuousActions;

        float effort = 0f, rate = 0f;
        for (int i = 0; i < NumArmJoints; i++)
        {
            float raw = Mathf.Clamp(a[i], -1f, 1f);
            float u = actionSmoothing * uSmooth[i] + (1f - actionSmoothing) * raw;   // smoothed joint command
            float du = u - uSmooth[i];
            rate += du * du;
            uSmooth[i] = u;
            effort += u * u;
            targets[i] = absoluteJointTargets ? u * 180f
                       : Mathf.Clamp(targets[i] + u * maxJointDeltaDeg / stepsPerDecision, -Lim(i), Lim(i));
            var d = joints[i].xDrive; d.target = targets[i]; joints[i].xDrive = d;
        }

        float grip = a[NumArmJoints];
        float dObj = DistToObject();
        if (stage >= 1)
        {
            if (!holding && grip > 0f && dObj < graspTolerance) Attach();
            else if (holding && stage == 2 && grip < releaseThreshold
                     && holdSteps * Time.fixedDeltaTime >= minHoldSeconds
                     && HorizontalDistToGoal() < placeRadius
                     && obj.transform.position.y - objStartY <= maxReleaseHeight) Release();   // firm release, over the goal, set down (not dropped)
        }
        if (holding) holdSteps++;

        if (holding && obj.transform.position.y - objStartY >= carryLiftMin) carriedLifted = true;
        if (stage == 2 && holding && carriedLifted)   // anywhere, so hovering just outside the goal is no refuge either
            AddReward(-hoverPenalty * Mathf.Clamp01((obj.transform.position.y - objStartY - maxReleaseHeight) / lowerRange));
        // dragging along the table is not carrying (1 s grace after a grasp to lift it)
        if (stage == 2 && holding && holdSteps * Time.fixedDeltaTime > 1f
            && obj.transform.position.y - objStartY < 0.02f && HorizontalDistToGoal() > placeRadius)
            AddReward(-dragPenalty);

        // potential-based shaping + small time and effort penalties.
        // OnActionReceived runs every physics step (actions repeat between decisions),
        // so per-step penalties are kept tiny: ~0.075 time and <=0.06 effort per 10 s episode.
        float phi = Potential();
        AddReward(phi - prevPotential - 0.0001f - 0.00001f * effort - actionRatePenalty * rate);
        prevPotential = phi;

        if (graspPoint.position.y < SurfaceY - 0.005f) AddReward(-0.002f);   // pushing into the table
        for (int j = 2; j < NumArmJoints; j++)   // elbow, wrist 1-3: keep the arm itself above the table
            if (joints[j].transform.position.y < SurfaceY + (j <= 3 ? elbowClearance : wristClearance))
                AddReward(-lowLinkPenalty);
        int selfCol = SelfCollisionCount();
        if (selfCol > 0) selfColSteps++;
        AddReward(-selfCollisionPenalty * selfCol);

        if (obj.transform.position.y < SurfaceY - 0.2f) { AddReward(-1f); Succeed(false); return; }  // fell off table
        if (IsSuccess()) { AddReward(1f); Succeed(true); }
    }

    // ------------------------------------------------------------------ self-collision (approximate)
    // Links as segments between joint origins: base column (base->shoulder), upper arm (shoulder->elbow),
    // forearm (elbow->wrist 1) and wrist+hand (wrist 1->grasp point). Counts non-adjacent pairs that are
    // closer than linkRadiusSum, plus an elbow folded back past maxElbowFoldDeg.
    public int SelfCollisionCount()
    {
        Vector3 b = robotBase.position, sh = joints[1].transform.position,   // b: foot of the base column
                el = joints[2].transform.position, w1 = joints[3].transform.position, g = graspPoint.position;
        int n = 0;
        if (SegmentDistance(b, sh, el, w1) < linkRadiusSum) n++;   // forearm into base column
        if (SegmentDistance(b, sh, w1, g) < linkRadiusSum) n++;    // hand / wrists into base column
        if (SegmentDistance(sh, el, w1, g) < linkRadiusSum) n++;   // hand / wrists into upper arm
        Vector3 up = el - sh, fore = w1 - el;
        if (up.sqrMagnitude > 1e-6f && fore.sqrMagnitude > 1e-6f && Vector3.Angle(up, fore) > maxElbowFoldDeg) n++;   // folded elbow
        return n;
    }

    // closest distance between segments p1-q1 and p2-q2 (Ericson, Real-Time Collision Detection, 5.1.9)
    static float SegmentDistance(Vector3 p1, Vector3 q1, Vector3 p2, Vector3 q2)
    {
        Vector3 d1 = q1 - p1, d2 = q2 - p2, r = p1 - p2;
        float a = Vector3.Dot(d1, d1), e = Vector3.Dot(d2, d2), f = Vector3.Dot(d2, r);
        float s, t;
        if (a <= 1e-8f && e <= 1e-8f) return r.magnitude;
        if (a <= 1e-8f) { s = 0f; t = Mathf.Clamp01(f / e); }
        else
        {
            float c = Vector3.Dot(d1, r);
            if (e <= 1e-8f) { t = 0f; s = Mathf.Clamp01(-c / a); }
            else
            {
                float bb = Vector3.Dot(d1, d2), denom = a * e - bb * bb;
                s = denom != 0f ? Mathf.Clamp01((bb * f - c * e) / denom) : 0f;
                t = (bb * s + f) / e;
                if (t < 0f) { t = 0f; s = Mathf.Clamp01(-c / a); }
                else if (t > 1f) { t = 1f; s = Mathf.Clamp01((bb - c) / a); }
            }
        }
        return ((p1 + d1 * s) - (p2 + d2 * t)).magnitude;
    }

    float Potential()
    {
        if (stage == 2 && graspedOnce)
        {
            // Place: scored from the OBJECT's state (held or not), so releasing it on the goal is not punished.
            float h = obj.transform.position.y - objStartY;   // height above its resting height
            float dg = HorizontalDistToGoal();
            if (carriedLifted && dg < placeRadius)   // over the goal: hold bonus kept even after release, lowering to ~1 cm above the table rewarded
                return 2.15f + holdBonus - dg + lowerBonus * (1f - Mathf.Clamp01(Mathf.Abs(h - 0.01f) / lowerRange));
            float liftOk = Mathf.Clamp01(h / carryLiftMin);
            return 1.0f + (holding ? holdBonus : 0f) + liftOk * (1.15f - dg);   // progress toward the goal only counts while lifted
        }
        if (!holding) return -DistToObject();
        float lift = Mathf.Clamp(obj.transform.position.y - objStartY, 0f, liftHeight);
        return 0.5f + 2f * lift;   // Pick
    }

    bool IsSuccess()
    {
        switch (stage)
        {
            case 0: return DistToObject() < graspTolerance;
            case 1: return holding && obj.transform.position.y - objStartY >= liftHeight;
            default:   // Place: was lifted and carried, released, now resting on the table inside the goal
                return releasedSinceGrasp && !holding && carriedLifted
                       && obj.transform.position.y - objStartY < 0.015f
                       && objRb.linearVelocity.magnitude < 0.15f
                       && HorizontalDistToGoal() < placeRadius;
        }
    }

    float DistToObject()
    {
        Vector3 p = graspPoint.position;
        return Vector3.Distance(p, objCol.ClosestPoint(p));
    }

    float HorizontalDistToGoal()
    {
        Vector3 d = obj.transform.position - goalMarker.position; d.y = 0f;
        return d.magnitude;
    }

    void Attach()
    {
        holding = true;
        graspedOnce = true;
        holdSteps = 0;
        objRb.isKinematic = true;
        obj.transform.SetParent(graspPoint, true);
    }

    void Release()
    {
        holding = false;
        releasedSinceGrasp = true;
        releaseHeight = obj.transform.position.y - objStartY;
        obj.transform.SetParent(areaRoot, true);
        // the held object is kinematic and can pass into the table; set it on the surface instead of
        // letting the physics engine eject it
        if (obj.transform.position.y < objStartY)
        {
            var pos = obj.transform.position; pos.y = objStartY; obj.transform.position = pos;
        }
        objRb.isKinematic = false;
        objRb.linearVelocity = Vector3.zero;
        objRb.angularVelocity = Vector3.zero;
    }

    void Succeed(bool success)
    {
        episodeSucceeded = success;
        FinishEpisode(success);
        EndEpisode();
    }

    void FinishEpisode(bool success)
    {
        episodeActive = false;
        Academy.Instance.StatsRecorder.Add("Team12/Success Rate", success ? 1f : 0f);
        Academy.Instance.StatsRecorder.Add("Team12/Stage", stage);
        if (mode == Team12Mode.Train || evalList == null || evalIndex < 0 || evalIndex >= evalList.Count) return;

        evalDone++;
        if (success) evalSucceeded++;
        var c = current;
        var ci = CultureInfo.InvariantCulture;
        csv.AppendLine(string.Join(",",
            evalIndex.ToString(ci), ShapeNames[c.shape], c.size.ToString("0.000", ci),
            c.objR.ToString("0.000", ci), c.objThetaDeg.ToString("0.0", ci),
            c.goalR.ToString("0.000", ci), c.goalThetaDeg.ToString("0.0", ci),
            stage.ToString(ci), success ? "1" : "0",
            (lastStepCount * Time.fixedDeltaTime).ToString("0.00", ci),
            DistToObject().ToString("0.0000", ci), HorizontalDistToGoal().ToString("0.0000", ci),
            (lastStepCount > 0 ? (float)selfColSteps / lastStepCount : 0f).ToString("0.000", ci),
            releaseHeight.ToString("0.000", ci)));
    }

    void FixedUpdate()
    {
        // frame capture for the report GIFs (Game view must be visible)
        if (mode == Team12Mode.Train || !recordFrames || evalFinished || evalIndex < 0 || evalIndex >= recordEpisodes) return;
        if (StepCount % recordEveryNSteps != 0) return;
        string dir = Path.Combine(OutputDir(), $"frames_{evalSplit}_stage{evalStage}_{ModeTag()}");
        Directory.CreateDirectory(dir);
        ScreenCapture.CaptureScreenshot(Path.Combine(dir, $"ep{evalIndex:00}_f{StepCount:0000}.png"));
    }

    string ModeTag() => mode == Team12Mode.RandomBaseline ? "random" : "trained";
    static string OutputDir() => Path.GetFullPath(Path.Combine(Application.dataPath, "..", "Team12Results"));

    void WriteEvalCsvAndStop()
    {
        evalFinished = true;
        Directory.CreateDirectory(OutputDir());
        string path = Path.Combine(OutputDir(), $"{evalSplit}_stage{evalStage}_{ModeTag()}.csv");
        File.WriteAllText(path, csv.ToString());
        Debug.Log($"[Team12] Evaluation finished -> {path}");
        Time.timeScale = 1f;
#if UNITY_EDITOR
        UnityEditor.EditorApplication.isPlaying = false;
#else
        Application.Quit();
#endif
    }

    // ------------------------------------------------------------------ finger visuals
    // The Hand-E fingers in this model have no joints, so grasping is "attach on close".
    // In evaluation the fingers are slid shut around the held object so the demo shows the grasp.
    Transform hand, fingerA, fingerB;
    Vector3 openA, openB, padA, padB;   // in hand-local coordinates
    float innerGap, fingerTravel;

    void SetupFingers()
    {
        if (!animateFingers || graspPoint == null || graspPoint.parent == null) return;
        hand = graspPoint.parent;
        fingerA = hand.Find("FingerA");
        fingerB = hand.Find("FingerB");
        if (fingerA == null || fingerB == null) { Debug.LogWarning("[Team12] FingerA/FingerB not found; finger animation off"); return; }
        var ma = fingerA.GetComponentInChildren<MeshFilter>();
        var mb = fingerB.GetComponentInChildren<MeshFilter>();
        if (ma == null || mb == null || ma.sharedMesh == null || mb.sharedMesh == null) { fingerA = fingerB = null; return; }
        Vector3 ca = ma.transform.TransformPoint(ma.sharedMesh.bounds.center);   // finger pad centres (world)
        Vector3 cb = mb.transform.TransformPoint(mb.sharedMesh.bounds.center);
        openA = hand.InverseTransformPoint(fingerA.position);
        openB = hand.InverseTransformPoint(fingerB.position);
        padA = hand.InverseTransformPoint(ca);
        padB = hand.InverseTransformPoint(cb);
        Vector3 d = cb - ca;
        float dist = d.magnitude;
        if (dist < 1e-4f) { fingerA = fingerB = null; return; }
        d /= dist;
        innerGap = Mathf.Max(0f, dist - 0.5f * (Thickness(ma, d) + Thickness(mb, d)));
    }

    // world-space thickness of a finger mesh along a world direction
    static float Thickness(MeshFilter mf, Vector3 worldDir)
    {
        Vector3 local = mf.transform.InverseTransformDirection(worldDir);
        Vector3 size = Vector3.Scale(mf.sharedMesh.bounds.size, mf.transform.lossyScale);
        return Mathf.Abs(local.x) * size.x + Mathf.Abs(local.y) * size.y + Mathf.Abs(local.z) * size.z;
    }

    void ApplyFingerPose()
    {
        if (fingerA == null) return;
        Vector3 dir = (hand.TransformPoint(padB) - hand.TransformPoint(padA)).normalized;
        fingerA.position = hand.TransformPoint(openA) + dir * fingerTravel;
        fingerB.position = hand.TransformPoint(openB) - dir * fingerTravel;
    }

    void Update()
    {
        if (fingerA == null || mode == Team12Mode.Train) return;
        float target = (holding && current != null) ? Mathf.Clamp(0.5f * (innerGap - current.size) - 0.001f, 0f, 0.025f) : 0f;
        fingerTravel = Mathf.MoveTowards(fingerTravel, target, 0.1f * Time.deltaTime);   // ~10 cm/s finger speed
        ApplyFingerPose();
    }

    // ------------------------------------------------------------------ demo overlay
    // Evaluation only: shows which held-out layout is running and the running success count,
    // so a screen recording of consecutive layouts doubles as the presentation demo.
    public bool showOverlay = true;
    GUIStyle hudStyle;
    static readonly string[] StageNames = { "Reach", "Pick", "Pick-and-place" };

    void OnGUI()
    {
        // keyboard check (menu Team12 > 6, no trainer connected): base joint commanded vs actual angle,
        // to confirm the base turns smoothly past 180 deg
        if (mode == Team12Mode.Train && joints != null && !Academy.Instance.IsCommunicatorOn)
        {
            GUI.Label(new Rect(10, 10, 600, 30), $"Base target {targets[0]:0} deg   actual {JointDeg(joints[0]):0} deg");
            return;
        }
        if (!showOverlay || mode == Team12Mode.Train || evalList == null || current == null) return;
        if (hudStyle == null)
        {
            hudStyle = new GUIStyle(GUI.skin.box) { alignment = TextAnchor.UpperLeft, richText = true, wordWrap = false };
            hudStyle.normal.textColor = Color.white;
        }
        hudStyle.fontSize = Mathf.Max(14, Screen.height / 30);
        int shown = Mathf.Clamp(evalIndex + 1, 1, evalList.Count);
        string who = mode == Team12Mode.RandomBaseline ? "Random actions (baseline)" : "Trained policy";
        string rate = evalDone > 0 ? $"{evalSucceeded}/{evalDone} ({100f * evalSucceeded / evalDone:0}%)" : "-";
        string text = $"<b>{who} - {StageNames[Mathf.Clamp(evalStage, 0, 2)]}</b>\n" +
                      $"{evalSplit.ToUpper()} layout {shown}/{evalList.Count} (never seen in training)\n" +
                      $"Object: {ShapeNames[current.shape]}, {current.size * 100f:0.0} cm\n" +
                      $"Successes so far: {rate}";
        Vector2 size = hudStyle.CalcSize(new GUIContent(text));
        GUI.Box(new Rect(10, 10, size.x + 16, size.y + 8), text, hudStyle);
    }

    // ------------------------------------------------------------------ heuristic

    public override void Heuristic(in ActionBuffers actionsOut)
    {
        var a = actionsOut.ContinuousActions;
        if (mode == Team12Mode.RandomBaseline)
        {
            for (int i = 0; i < ActionSize; i++) a[i] = Random.Range(-1f, 1f);
            return;
        }
        // keyboard: same axes as the original demo (A/D base, S/W shoulder, Q/E elbow, ...); Space = grip
        for (int i = 0; i < NumArmJoints; i++) a[i] = Input.GetAxis(robot.joints[i].inputAxis);
        a[NumArmJoints] = Input.GetKey(KeyCode.Space) ? 1f : -1f;
    }
}
