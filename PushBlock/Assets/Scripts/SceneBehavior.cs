using UnityEngine;
using Unity.MLAgents;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Sensors;

/// <summary>
/// ML-Agents push-the-block task. RobotController.joints must contain the
/// controllable, single-DOF revolute or X-axis prismatic ArticulationBodies,
/// not the fixed articulation root.
/// </summary>
public class SceneBehavior : Agent
{
    [Header("Robot")]
    public RobotController robotController;
    public Transform pushPoint; // Put this at the surface of the hand that pushes the block.
    public PincherController pincherController; // Optional for this task.
    public bool fixRobotBase = true;
    public bool controlGripper = false;

    [Header("Block and Goal")]
    public Transform blockTransform;
    public Transform goalTargetTransform;
    public Transform blockSpawnAnchor;
    public Vector3 blockSpawnBoxSize = new Vector3(0.1f, 0f, 0.1f);
    public Transform goalSpawnAnchor;
    public Vector3 goalSpawnBoxSize = new Vector3(0.1f, 0f, 0.1f);
    public float minimumStartDistance = 0.12f;
    public float successDistance = 0.04f;
    public float fallDistance = 0.25f;

    [Header("Control - start slowly")]
    public float revoluteSpeedDegreesPerSecond = 35f;
    public float prismaticSpeedMetersPerSecond = 0.10f;
    [Range(0.01f, 1f)] public float actionSmoothing = 0.25f;
    public float maxRevoluteTargetErrorDegrees = 12f;
    public float maxPrismaticTargetErrorMeters = 0.025f;
    public int maxEpisodeSteps = 1000;

    [Header("Pushing Reward")]
    public float behindBlockClearance = 0.025f;
    public float pushHeightOffset = 0f; // Relative to the block CENTER, not the table.
    // Approaching the block's actual surface is easier to learn than
    // approaching only the goal-dependent position behind the block.
    public float approachRewardScale = 1.25f;
    public float behindRewardScale = 0.5f;
    public float behindRewardActivationDistance = 0.20f;
    public float blockProgressRewardScale = 12f;
    public float firstBlockMovementBonus = 0.15f;
    public float movedBlockThreshold = 0.015f;
    public float successReward = 5f;
    public float timePenalty = -0.0005f;

    private ArticulationBody[] joints;
    private ArticulationBody robotRoot;
    private ArticulationBody[] allRobotBodies;
    private ArticulationReducedSpace[] initialBodyPositions;
    private float[] initialJointPositions;
    private float[] filteredActions;
    private Rigidbody blockBody;
    private Collider blockCollider;

    private Vector3 initialRootPosition;
    private Quaternion initialRootRotation;
    private Vector3 originalBlockPosition;
    private Quaternion originalBlockRotation;
    private Vector3 originalGoalPosition;
    private Vector3 episodeBlockStartPosition;
    private float previousReachDistance;
    private float previousBehindDistance;
    private float bestReachDistance;
    private float bestBehindDistance;
    private float previousBlockGoalDistance;
    private float closestBlockGoalDistance;
    private float initialBlockGoalDistance;
    private float startReachDistance;
    private float startBehindDistance;
    // Let articulation transforms catch up with jointPosition resets before measuring progress.
    private int resetWarmupStepsRemaining;
    private float maximumGoalProgress;
    private float currentBlockStartY;
    private int stepCounter;
    private bool hasMovedBlock;
    private bool warnedAboutSpawns;

    public override void Initialize()
    {
        if (robotController == null || robotController.joints == null ||
            robotController.joints.Length == 0 || blockTransform == null ||
            goalTargetTransform == null)
        {
            Debug.LogError("SceneBehavior: Assign robotController with joints, block and goal.", this);
            enabled = false;
            return;
        }

        if (controlGripper && pincherController == null)
        {
            Debug.LogError("SceneBehavior: controlGripper requires a PincherController.", this);
            enabled = false;
            return;
        }

        blockBody = blockTransform.GetComponent<Rigidbody>();
        blockCollider = blockTransform.GetComponent<Collider>();
        if (blockBody == null || blockBody.isKinematic)
        {
            Debug.LogError("SceneBehavior: Block must have a non-kinematic Rigidbody.", this);
            enabled = false;
            return;
        }

        int count = robotController.joints.Length;
        joints = new ArticulationBody[count];
        initialJointPositions = new float[count];
        filteredActions = new float[count];

        for (int i = 0; i < count; i++)
        {
            GameObject part = robotController.joints[i].robotPart;
            joints[i] = part != null ? part.GetComponent<ArticulationBody>() : null;
            if (joints[i] == null || joints[i].jointPosition.dofCount != 1 ||
                (joints[i].jointType != ArticulationJointType.RevoluteJoint &&
                 joints[i].jointType != ArticulationJointType.PrismaticJoint))
            {
                Debug.LogError("SceneBehavior: Joint " + i + " must be a 1-DOF revolute or prismatic ArticulationBody.", this);
                enabled = false;
                return;
            }
            if (joints[i].jointType == ArticulationJointType.PrismaticJoint &&
                joints[i].linearLockX == ArticulationDofLock.LockedMotion)
            {
                Debug.LogError("SceneBehavior: Prismatic joint " + i + " must move along X for xDrive control.", this);
                enabled = false;
                return;
            }

            initialJointPositions[i] = joints[i].jointPosition[0];
            ArticulationJointController manualJoint = joints[i].GetComponent<ArticulationJointController>();
            if (manualJoint != null) manualJoint.rotationState = RotationDirection.None;
        }

        foreach (ArticulationBody candidate in joints[0].GetComponentsInParent<ArticulationBody>(true))
        {
            if (candidate.isRoot)
            {
                robotRoot = candidate;
                break;
            }
        }
        if (robotRoot == null)
        {
            Debug.LogError("SceneBehavior: Could not find articulation root.", this);
            enabled = false;
            return;
        }

        if (fixRobotBase) robotRoot.immovable = true;
        initialRootPosition = robotRoot.transform.position;
        initialRootRotation = robotRoot.transform.rotation;
        allRobotBodies = robotRoot.GetComponentsInChildren<ArticulationBody>(true);
        initialBodyPositions = new ArticulationReducedSpace[allRobotBodies.Length];
        for (int i = 0; i < allRobotBodies.Length; i++)
            initialBodyPositions[i] = allRobotBodies[i].jointPosition;

        originalBlockPosition = blockTransform.position;
        originalBlockRotation = blockTransform.rotation;
        originalGoalPosition = goalTargetTransform.position;

        if (pushPoint == null)
        {
            pushPoint = pincherController != null ? pincherController.transform : joints[count - 1].transform;
            Debug.LogWarning("SceneBehavior: Assign an explicit pushPoint at the physical contact surface; fallback may train badly.", this);
        }
    }

    public override void OnEpisodeBegin()
    {
        stepCounter = 0;
        hasMovedBlock = false;
        maximumGoalProgress = 0f;
        for (int i = 0; i < filteredActions.Length; i++) filteredActions[i] = 0f;

        robotRoot.TeleportRoot(initialRootPosition, initialRootRotation);
        for (int i = 0; i < allRobotBodies.Length; i++)
        {
            ArticulationBody body = allRobotBodies[i];
            int dof = initialBodyPositions[i].dofCount;
            if (dof > 0)
            {
                body.jointPosition = initialBodyPositions[i];
                body.jointVelocity = ZeroJointVelocity(dof);
            }
            body.linearVelocity = Vector3.zero;
            body.angularVelocity = Vector3.zero;
        }
        for (int i = 0; i < joints.Length; i++)
        {
            ArticulationDrive drive = joints[i].xDrive;
            drive.target = joints[i].jointType == ArticulationJointType.RevoluteJoint
                ? initialJointPositions[i] * Mathf.Rad2Deg : initialJointPositions[i];
            drive.targetVelocity = 0f;
            joints[i].xDrive = drive;
            ArticulationJointController manual = joints[i].GetComponent<ArticulationJointController>();
            if (manual != null) manual.rotationState = RotationDirection.None;
        }

        if (pincherController != null)
        {
            pincherController.grip = 0f;
            pincherController.gripState = GripState.Fixed;
        }

        Vector3 blockPosition = RandomSpawn(blockSpawnAnchor, originalBlockPosition, blockSpawnBoxSize);
        blockBody.position = blockPosition;
        blockBody.rotation = originalBlockRotation;
        blockBody.linearVelocity = Vector3.zero;
        blockBody.angularVelocity = Vector3.zero;
        blockBody.WakeUp();

        Vector3 goalPosition = originalGoalPosition;
        bool foundGoal = false;
        for (int attempt = 0; attempt < 50; attempt++)
        {
            goalPosition = RandomSpawn(goalSpawnAnchor, originalGoalPosition, goalSpawnBoxSize);
            if (HorizontalDistance(blockPosition, goalPosition) >= minimumStartDistance)
            {
                foundGoal = true;
                break;
            }
        }
        if (!foundGoal && !warnedAboutSpawns)
        {
            Debug.LogWarning("SceneBehavior: Spawn regions may not satisfy minimumStartDistance; adjust anchors or boxes.", this);
            warnedAboutSpawns = true;
        }
        goalTargetTransform.position = goalPosition;
        Physics.SyncTransforms();

        episodeBlockStartPosition = blockPosition;
        currentBlockStartY = blockPosition.y;
        previousReachDistance = DistanceToBlockSurface(pushPoint.position);
        previousBehindDistance = Vector3.Distance(pushPoint.position,
            PushingPosition(blockPosition, goalPosition));
        bestReachDistance = previousReachDistance;
        bestBehindDistance = previousBehindDistance;
        previousBlockGoalDistance = HorizontalDistance(blockPosition, goalPosition);
        initialBlockGoalDistance = previousBlockGoalDistance;
        closestBlockGoalDistance = previousBlockGoalDistance;
        // The restored articulation joint positions can be one or more physics ticks
        // behind their Transform positions. Do not learn from a mismatched baseline.
        resetWarmupStepsRemaining = 5;
    }

    public override void CollectObservations(VectorSensor sensor)
    {
        // Three values per joint: actual joint position, velocity and normalized drive error.
        // Unlike the previous version, the agent can see the state of its incremental controller.
        for (int i = 0; i < joints.Length; i++)
        {
            ArticulationBody joint = joints[i];
            float position = joint.jointPosition[0];
            float velocity = joint.jointVelocity[0];
            float target = joint.jointType == ArticulationJointType.RevoluteJoint
                ? joint.xDrive.target * Mathf.Deg2Rad : joint.xDrive.target;
            float maxError = joint.jointType == ArticulationJointType.RevoluteJoint
                ? Mathf.Max(0.01f, maxRevoluteTargetErrorDegrees * Mathf.Deg2Rad)
                : Mathf.Max(0.001f, maxPrismaticTargetErrorMeters);
            sensor.AddObservation(position);
            sensor.AddObservation(velocity);
            sensor.AddObservation(Mathf.Clamp((target - position) / maxError, -1f, 1f));
        }

        Vector3 origin = robotRoot.transform.position;
        Vector3 tip = pushPoint.position;
        Vector3 block = blockTransform.position;
        Vector3 goal = goalTargetTransform.position;
        Vector3 behind = PushingPosition(block, goal);
        sensor.AddObservation(tip - origin);              // 3
        sensor.AddObservation(block - origin);            // 3
        sensor.AddObservation(goal - origin);             // 3
        sensor.AddObservation(block - tip);               // 3
        sensor.AddObservation(goal - block);              // 3
        sensor.AddObservation(behind - tip);              // 3
        sensor.AddObservation(blockBody.linearVelocity);  // 3
        sensor.AddObservation(pincherController != null ? pincherController.grip : 0f); // 1
        // Vector Observation Space Size = 3 * number of controlled joints + 22.
    }

    public override void OnActionReceived(ActionBuffers actions)
    {
        // Hold the reset joint targets while physics updates the articulated
        // hierarchy. Initial observations during this brief period are ignored.
        if (resetWarmupStepsRemaining > 0)
        {
            resetWarmupStepsRemaining--;
            if (resetWarmupStepsRemaining == 0)
            {
                previousReachDistance = DistanceToBlockSurface(pushPoint.position);
                bestReachDistance = previousReachDistance;
                startReachDistance = previousReachDistance;
                previousBehindDistance = Vector3.Distance(pushPoint.position,
                    PushingPosition(blockTransform.position, goalTargetTransform.position));
                bestBehindDistance = previousBehindDistance;
                startBehindDistance = previousBehindDistance;
                previousBlockGoalDistance = HorizontalDistance(blockTransform.position,
                    goalTargetTransform.position);
                closestBlockGoalDistance = previousBlockGoalDistance;
                initialBlockGoalDistance = previousBlockGoalDistance;
            }
            return;
        }

        var continuous = actions.ContinuousActions;
        int required = joints.Length + (controlGripper ? 1 : 0);
        if (continuous.Length < required)
        {
            Debug.LogError("SceneBehavior: Expected " + required + " continuous actions; check Behavior Parameters.", this);
            enabled = false;
            return;
        }

        stepCounter++;
        for (int i = 0; i < joints.Length; i++)
        {
            ArticulationBody joint = joints[i];
            ArticulationDrive drive = joint.xDrive;
            bool revolute = joint.jointType == ArticulationJointType.RevoluteJoint;
            float speed = revolute ? revoluteSpeedDegreesPerSecond : prismaticSpeedMetersPerSecond;
            float maxError = revolute ? maxRevoluteTargetErrorDegrees : maxPrismaticTargetErrorMeters;
            float current = revolute ? joint.jointPosition[0] * Mathf.Rad2Deg : joint.jointPosition[0];

            float raw = Mathf.Clamp(continuous[i], -1f, 1f);
            filteredActions[i] = Mathf.Lerp(filteredActions[i], raw, actionSmoothing);
            float candidate = drive.target + filteredActions[i] * speed * Time.fixedDeltaTime;

            // Never accumulate a target many degrees away from the actual joint.
            float lower = current - Mathf.Max(0.0001f, maxError);
            float upper = current + Mathf.Max(0.0001f, maxError);
            if (drive.upperLimit > drive.lowerLimit)
            {
                lower = Mathf.Max(lower, drive.lowerLimit);
                upper = Mathf.Min(upper, drive.upperLimit);
            }
            drive.target = lower <= upper ? Mathf.Clamp(candidate, lower, upper) : current;
            drive.targetVelocity = 0f;
            joint.xDrive = drive;
        }

        if (controlGripper && pincherController != null)
        {
            float gripAction = continuous[joints.Length];
            pincherController.gripState = gripAction > 0.1f ? GripState.Closing
                : gripAction < -0.1f ? GripState.Opening : GripState.Fixed;
        }

        Vector3 block = blockTransform.position;
        Vector3 goal = goalTargetTransform.position;

        Debug.DrawLine(
            pushPoint.position, block,
            Color.cyan, Time.fixedDeltaTime);

        Debug.DrawLine(
            PushingPosition(block, goal), block,
            Color.magenta, Time.fixedDeltaTime);

        Debug.DrawLine(
            block, goal,
            Color.green, Time.fixedDeltaTime);

        float blockGoalDistance = HorizontalDistance(block, goal);
        float behindDistance = Vector3.Distance(pushPoint.position, PushingPosition(block, goal));
        float blockMovedDistance = HorizontalDistance(block, episodeBlockStartPosition);

        AddReward(timePenalty);

        // Smooth alignment shaping instead of a one-time reward for beating a record.
        // Match the 0.997 discount in trainer_config.yaml. With this shaping,
        // repeatedly moving toward and away from the target does not generate
        // free reward, and recovery after a poor move is rewarded immediately.
        float behindProgress = Mathf.Clamp(
            previousBehindDistance - behindDistance,
            -0.03f, 0.03f
        );

        AddReward(approachRewardScale * behindProgress);

        // Reward signed goal progress EVERY step. A block pushed away from the
        // goal gives negative reward; correcting a wrong push gives positive reward.
        // Keep the per-step clamp to limit unusually large collision impulses.
        float signedGoalProgress = Mathf.Clamp(
            previousBlockGoalDistance - blockGoalDistance, -0.05f, 0.05f);
        AddReward(blockProgressRewardScale * signedGoalProgress);

        previousReachDistance = DistanceToBlockSurface(pushPoint.position);
        previousBehindDistance = behindDistance;
        previousBlockGoalDistance = blockGoalDistance;
        bestReachDistance = Mathf.Min(bestReachDistance, previousReachDistance);
        bestBehindDistance = Mathf.Min(bestBehindDistance, behindDistance);
        closestBlockGoalDistance = Mathf.Min(closestBlockGoalDistance, blockGoalDistance);
        maximumGoalProgress = Mathf.Max(maximumGoalProgress, initialBlockGoalDistance - blockGoalDistance);

        // Do not reward pushing the block in an arbitrary/wrong direction.
        if (!hasMovedBlock && blockMovedDistance >= movedBlockThreshold &&
            blockGoalDistance < initialBlockGoalDistance - 0.005f)
        {
            hasMovedBlock = true;
            AddReward(firstBlockMovementBonus);
        }

        // Check failure before goal to avoid successes when block falls beneath goal.
        if (block.y < currentBlockStartY - fallDistance)
        {
            AddReward(-1f);
            FinishEpisode(false, false);
            return;
        }

        if (blockGoalDistance <= successDistance && Mathf.Abs(block.y - currentBlockStartY) < 0.12f)
        {
            AddReward(successReward);
            FinishEpisode(true, false);
            return;
        }

        if (stepCounter >= maxEpisodeSteps)
        {
            FinishEpisode(false, true);
        }
    }

    private void FinishEpisode(bool success, bool timedOut)
    {
        var stats = Academy.Instance.StatsRecorder;
        stats.Add("Push/SuccessRate", success ? 1f : 0f);
        stats.Add("Push/TimedOut", timedOut ? 1f : 0f);
        stats.Add("Push/FinalGoalDistance", HorizontalDistance(blockTransform.position, goalTargetTransform.position));
        stats.Add("Push/BlockTravel", HorizontalDistance(blockTransform.position, episodeBlockStartPosition));
        stats.Add("Push/BestGoalProgress", maximumGoalProgress);
        stats.Add("Push/StartReachDistance", startReachDistance);
        stats.Add("Push/StartBehindDistance", startBehindDistance);
        stats.Add("Push/InitialGoalDistance", initialBlockGoalDistance);
        stats.Add("Push/BestReachDistance", bestReachDistance);
        stats.Add("Push/BestBehindDistance", bestBehindDistance);
        stats.Add("Push/UsefulPushFound", hasMovedBlock ? 1f : 0f);
        // Identify whether the runtime Scene/Prefab Instance has a 500-step override.
        stats.Add("Push/ScriptStepCounter", stepCounter);
        stats.Add("Push/MLAgentsStepCount", StepCount);
        if (timedOut) EpisodeInterrupted();
        else EndEpisode();
    }

    private float DistanceToBlockSurface(Vector3 point)
    {
        // Nearest physical point on the collider is a better reach target
        // than the block center, especially for a long or rotated block.
        if (blockCollider != null && blockCollider.enabled)
            return Vector3.Distance(point, blockCollider.ClosestPoint(point));
        return Vector3.Distance(point, blockTransform.position);
    }

    private Vector3 PushingPosition(Vector3 block, Vector3 goal)
    {
        Vector3 direction = goal - block;
        direction.y = 0f;
        if (direction.sqrMagnitude < 1e-6f) direction = robotRoot.transform.forward;
        direction.y = 0f;
        direction = direction.normalized;
        if (direction.sqrMagnitude < 1e-6f) direction = Vector3.forward;

        // Approximate the block's extent in the push direction (world AABB).
        float halfWidth = blockCollider != null
            ? Mathf.Abs(direction.x) * blockCollider.bounds.extents.x +
              Mathf.Abs(direction.z) * blockCollider.bounds.extents.z
            : 0.05f;
        Vector3 behind = block - direction * (halfWidth + behindBlockClearance);
        behind.y = block.y + pushHeightOffset;
        return behind;
    }

    public override void Heuristic(in ActionBuffers actionsOut)
    {
        var actions = actionsOut.ContinuousActions;
        for (int i = 0; i < actions.Length; i++) actions[i] = 0f;
        // Seven keys for all seven joints (including the Hand joint).
        KeyCode[] positive = { KeyCode.D, KeyCode.W, KeyCode.E, KeyCode.R, KeyCode.T, KeyCode.Y, KeyCode.U };
        KeyCode[] negative = { KeyCode.A, KeyCode.S, KeyCode.Q, KeyCode.F, KeyCode.G, KeyCode.H, KeyCode.J };
        for (int i = 0; i < joints.Length && i < positive.Length && i < actions.Length; i++)
        {
            if (Input.GetKey(positive[i])) actions[i] = 1f;
            else if (Input.GetKey(negative[i])) actions[i] = -1f;
        }
        if (controlGripper && actions.Length > joints.Length)
        {
            if (Input.GetKey(KeyCode.X)) actions[joints.Length] = 1f;
            if (Input.GetKey(KeyCode.Z)) actions[joints.Length] = -1f;
        }
    }

    private static float HorizontalDistance(Vector3 a, Vector3 b)
    {
        a.y = 0f;
        b.y = 0f;
        return Vector3.Distance(a, b);
    }

    private static Vector3 RandomSpawn(Transform anchor, Vector3 fallback, Vector3 size)
    {
        Vector3 offset = new Vector3(
            Random.Range(-size.x * 0.5f, size.x * 0.5f),
            0f,
            Random.Range(-size.z * 0.5f, size.z * 0.5f));
        return anchor != null ? anchor.TransformPoint(offset) : fallback + offset;
    }

    private static ArticulationReducedSpace ZeroJointVelocity(int dof)
    {
        if (dof == 1) return new ArticulationReducedSpace(0f);
        if (dof == 2) return new ArticulationReducedSpace(0f, 0f);
        return new ArticulationReducedSpace(0f, 0f, 0f);
    }
}
