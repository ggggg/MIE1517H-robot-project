// Team 12 - one-click scene setup and mode switching (menu bar: Team12).
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using Unity.MLAgents;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Policies;

public static class Team12SceneSetup
{
    [MenuItem("Team12/1. Set Up Scene")]
    static void SetUp()
    {
        // Safe to run more than once: reuses anything already created.
        var ur3 = GameObject.Find("UR3");
        var manual = GameObject.Find("ManualInput");
        if (ur3 == null || manual == null)
        {
            EditorUtility.DisplayDialog("Team12", "Open Assets/Scenes/ArticulationRobot first (UR3 or ManualInput not found).", "OK");
            return;
        }
        // the demo keeps RobotController on the UR3 object; search everywhere to be safe
        var rc = ur3.GetComponent<RobotController>();
        if (rc == null) rc = manual.GetComponent<RobotController>();
        if (rc == null) rc = Object.FindAnyObjectByType<RobotController>();
        if (rc == null || rc.joints == null || rc.joints.Length < 6)
        {
            Debug.LogError("[Team12] No RobotController with 6 joints found in the scene.");
            return;
        }
        for (int i = 0; i < 6; i++)
            if (rc.joints[i].robotPart == null) { Debug.LogError($"[Team12] RobotController joint {i} is empty."); return; }

        var mi = manual.GetComponent<RobotManualInput>();
        if (mi != null) mi.enabled = false;
        var demoCube = GameObject.Find("Cube");
        if (demoCube != null) demoCube.SetActive(false);

        var area = GameObject.Find("Team12Area");
        if (area == null) area = new GameObject("Team12Area");
        ur3.transform.SetParent(area.transform, true);
        manual.transform.SetParent(area.transform, true);

        // table: top flush with the robot base
        var table = GameObject.Find("Team12Table");
        if (table == null)
        {
            float top = ur3.transform.position.y - 0.001f;
            table = GameObject.CreatePrimitive(PrimitiveType.Cube);
            table.name = "Team12Table";
            table.transform.SetParent(area.transform, true);
            table.transform.position = new Vector3(ur3.transform.position.x, top / 2f, ur3.transform.position.z);
            table.transform.localScale = new Vector3(1.1f, top, 1.1f);
        }
        Tint(table, "Team12Table", new Color(0.55f, 0.55f, 0.6f));

        // goal disc (visual only)
        var goal = GameObject.Find("Team12Goal");
        if (goal == null)
        {
            goal = GameObject.CreatePrimitive(PrimitiveType.Cylinder);
            goal.name = "Team12Goal";
            Object.DestroyImmediate(goal.GetComponent<Collider>());
            goal.transform.SetParent(area.transform, true);
            goal.transform.localScale = new Vector3(0.12f, 0.001f, 0.12f);
        }
        Tint(goal, "Team12Goal", new Color(0.1f, 0.8f, 0.3f));

        // grasp point near the gripper tip (falls back to the last wrist link)
        Transform wrist3 = rc.joints[5].robotPart.transform;
        Transform hand = (rc.joints.Length > 6 && rc.joints[6].robotPart != null) ? rc.joints[6].robotPart.transform : wrist3;
        var gpObj = GameObject.Find("Team12GraspPoint");
        if (gpObj == null)
        {
            gpObj = new GameObject("Team12GraspPoint");
            gpObj.transform.position = EstimateGripperTip(hand, wrist3);
            gpObj.transform.SetParent(hand, true);
        }

        // agent
        var agent = Object.FindAnyObjectByType<PickPlaceAgent>();
        if (agent == null)
        {
            var agentGo = new GameObject("Team12Agent");
            agentGo.transform.SetParent(area.transform, false);
            agent = agentGo.AddComponent<PickPlaceAgent>();
        }
        var bp = agent.GetComponent<BehaviorParameters>();
        if (bp == null) bp = agent.gameObject.AddComponent<BehaviorParameters>();
        bp.BehaviorName = "UR3PickPlace";
        bp.BrainParameters.VectorObservationSize = PickPlaceAgent.ObservationSize;
        bp.BrainParameters.ActionSpec = ActionSpec.MakeContinuous(PickPlaceAgent.ActionSize);
        var dr = agent.GetComponent<DecisionRequester>();
        if (dr == null) dr = agent.gameObject.AddComponent<DecisionRequester>();
        dr.DecisionPeriod = 5;
        dr.TakeActionsBetweenDecisions = true;

        agent.robot = rc;
        agent.robotBase = ur3.transform;
        agent.graspPoint = gpObj.transform;
        agent.table = table.GetComponent<Collider>();
        agent.goalMarker = goal.transform;
        if (area.GetComponent<AreaReplicator>() == null) area.AddComponent<AreaReplicator>();

        EditorUtility.SetDirty(agent);
        EditorUtility.SetDirty(bp);
        EditorSceneManager.MarkSceneDirty(area.scene);
        EditorSceneManager.SaveScene(area.scene);
        Selection.activeGameObject = gpObj;
        Debug.Log("[Team12] Scene set up and saved. Check that Team12GraspPoint sits between the gripper fingers.");
    }

    static void Tint(GameObject go, string name, Color c)
    {
        try
        {
            var r = go.GetComponent<Renderer>();
            if (r == null) return;
            var m = MakeMaterial(name, c, r.sharedMaterial);
            if (m != null) r.sharedMaterial = m;
        }
        catch (System.Exception e) { Debug.LogWarning($"[Team12] Could not colour {go.name}: {e.Message}"); }
    }

    static Vector3 EstimateGripperTip(Transform hand, Transform wrist3)
    {
        var rends = hand.GetComponentsInChildren<Renderer>();
        if (rends.Length == 0) return hand.position;
        Bounds b = rends[0].bounds;
        foreach (var r in rends) b.Encapsulate(r.bounds);
        Vector3 dir = (b.center - wrist3.position).normalized;
        float reach = Mathf.Abs(dir.x) * b.extents.x + Mathf.Abs(dir.y) * b.extents.y + Mathf.Abs(dir.z) * b.extents.z;
        return b.center + dir * reach * 0.6f;
    }

    static Material MakeMaterial(string name, Color c, Material fallback)
    {
        string path = $"Assets/Scripts/Team12/{name}.mat";
        var m = AssetDatabase.LoadAssetAtPath<Material>(path);
        if (m != null) return m;
        Shader sh = Shader.Find("Standard");
        if (sh == null) sh = Shader.Find("Universal Render Pipeline/Lit");
        if (sh != null) m = new Material(sh);
        else if (fallback != null) m = new Material(fallback);
        else return null;
        m.color = c;
        AssetDatabase.CreateAsset(m, path);
        return m;
    }

    // ------------------------------------------------------------ modes

    static PickPlaceAgent Agent()
    {
        var a = Object.FindAnyObjectByType<PickPlaceAgent>();
        if (a == null) EditorUtility.DisplayDialog("Team12", "Run Team12 > 1. Set Up Scene first.", "OK");
        return a;
    }

    static void SetMode(Team12Mode mode, string split, BehaviorType type)
    {
        var a = Agent(); if (a == null) return;
        a.mode = mode; a.evalSplit = split;
        a.GetComponent<BehaviorParameters>().BehaviorType = type;
        EditorUtility.SetDirty(a);
        EditorUtility.SetDirty(a.GetComponent<BehaviorParameters>());
        EditorSceneManager.MarkSceneDirty(a.gameObject.scene);
        EditorSceneManager.SaveScene(a.gameObject.scene);
        Selection.activeGameObject = a.gameObject;
        Debug.Log($"[Team12] Mode = {mode} {split} ({type}), evaluated stage = {a.evalStage}");
    }

    [MenuItem("Team12/2. Mode: Train")]
    static void ModeTrain() => SetMode(Team12Mode.Train, "val", BehaviorType.Default);

    [MenuItem("Team12/3. Mode: Evaluate trained model on VALIDATION set")]
    static void ModeEvalVal() => SetMode(Team12Mode.Evaluate, "val", BehaviorType.InferenceOnly);

    [MenuItem("Team12/4. Mode: Evaluate trained model on TEST set")]
    static void ModeEvalTest() => SetMode(Team12Mode.Evaluate, "test", BehaviorType.InferenceOnly);

    [MenuItem("Team12/5. Mode: Random-policy baseline on VALIDATION set")]
    static void ModeRandom() => SetMode(Team12Mode.RandomBaseline, "val", BehaviorType.HeuristicOnly);

    [MenuItem("Team12/7. Mode: Random-policy baseline on TEST set")]
    static void ModeRandomTest() => SetMode(Team12Mode.RandomBaseline, "test", BehaviorType.HeuristicOnly);

    [MenuItem("Team12/6. Mode: Drive the arm with the keyboard")]
    static void ModeKeyboard() => SetMode(Team12Mode.Train, "val", BehaviorType.HeuristicOnly);
}
