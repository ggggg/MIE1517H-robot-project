using Unity.MLAgents;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Policies;
using Unity.MLAgents.Sensors;
using UnityEngine;
using ModelAsset = Unity.InferenceEngine.ModelAsset;


public class UR3eAgent : Agent
{
    private const int TransportLesson = 5;
    private const int FixedApproachLesson = 6;
    private const int SmallRadiusApproachLesson = 7;
    private const int FixedCubeGraspLesson = 8;
    private const int NearPoseLesson = 9;
    private const int NearGraspLesson = 10;
    private const int NearLift5mmLesson = 11;
    private const int NearLift30mmLesson = 12;
    private const int MidrangeLiftLesson = 13;
    private const int HomeFixedLiftLesson = 14;
    private const float CenteredPoseHoldSeconds = 0.10f;
    private const float FixedCubeGraspCompletionReward = 2f;
    private const float FixedCubeCenteringReward = 0.5f;
    private const float OpenGripApproachLimit = 0.20f;
    private const float FinalApproachDistance = 0.10f;
    private const float UngraspedPushDistance = 0.015f;
    private const float UngraspedPushPenalty = 0.5f;
    private const float AlignedClosurePauseSeconds = 0.5f;
    private const float AlignedClosurePauseDistance = 0.015f;

    [SerializeField] private Transform graspPoint;
    [SerializeField] private Transform cube;
    [SerializeField] private int jointIndex = 0;
    [SerializeField] private bool controlAllJoints;
    [SerializeField] private PincherController gripper;
    [SerializeField] private BoxCollider tableCollider;
    [SerializeField] private FingerContactProbe fingerA;
    [SerializeField] private FingerContactProbe fingerB;
    [SerializeField] private float liftHeight = 0.03f;
    [SerializeField] private float liftHoldSeconds = 0.5f;
    [SerializeField] private bool manualArmTest;
    [SerializeField, Min(0.001f)] private float alignmentDistance = 0.20f;

    [Header("Reward weights")]
    [SerializeField, Min(0f)] private float approachWeight = 1f;
    [SerializeField, Min(0f)] private float alignmentWeight = 0.10f;
    [SerializeField, Range(0f, 1f)] private float verticalAlignmentWeight = 1f;
    [SerializeField, Min(0f)] private float contactReward = 0.1f;
    [SerializeField, Min(0f)] private float sustainedLiftReward = 1f;
    [SerializeField, Min(0f)] private float tableCollisionPenalty = 0.25f;
    [SerializeField, Min(0f)] private float cubeFallPenalty = 1f;

    [Header("Grasp pose")]
    [SerializeField, Min(0f)] private float closureReward = 0.1f;
    [SerializeField, Range(0f, 1f)] private float minAlignedClosureForGrasp;
    [SerializeField, Range(0.01f, 1f)] private float closureTravelForFullReward = 1f;
    [SerializeField, Min(0f)] private float stableGraspReward = 0.2f;
    [SerializeField, Min(0f)] private float liftProgressReward = 0.3f;
    [SerializeField, Min(0.001f)] private float graspPoseDistance = 0.03f;
    [SerializeField, Range(0f, 90f)] private float graspPoseLateralTolerance = 15f;
    [SerializeField, Range(0f, 90f)] private float graspPoseVerticalTolerance = 15f;
    [SerializeField, Min(0f)] private float stableGraspSeconds = 0.15f;

    [Header("Cube spawn")]
    [SerializeField, Min(0f)] private float cubeSpawnRadius;

    [Header("Training curriculum")]
    [SerializeField] private bool useGraspCurriculum;
    [SerializeField] private bool assistPickup;
    [SerializeField] private PickupSeed pickupSeed;
    [SerializeField] private bool lockArmForSeededClosure;
    [SerializeField] private bool holdCloseCommand;
    [SerializeField] private ModelAsset handoffLiftModel;
    [SerializeField] private bool trainApproachWithFixedLift;
    [SerializeField] private bool trainLiftAtHandoff;
    [SerializeField] private bool usePhysicalCurriculum;
    [SerializeField, Min(0f)] private float seededCloseHoldSeconds = 0.35f;

    [Header("Cube transport")]
    [SerializeField] private Transform transportArea;
    [SerializeField, Min(0f)] private float transportProgressReward = 0.5f;
    [SerializeField, Min(0f)] private float transportSuccessReward = 1f;
    [SerializeField, Min(0.001f)] private float transportMinimumTravel = 0.05f;
    [SerializeField, Min(0.01f)] private float transportHoldSeconds = 0.25f;

    [System.Serializable]
    private class PickupSeed
    {
        public float[] jointRadians;
        public Vector3 localCubePosition;
        public Quaternion localCubeRotation;
    }

    [Header("Grasp diagnostics")]
    [SerializeField] private bool recordGraspEpisodeStats;

    private RobotController robotController;
    private Rigidbody cubeBody;
    private TableContactProbe tableContactProbe;
    private Vector3 initialCubePosition;
    private Vector3 episodeCubeSpawn;
    private Quaternion initialCubeRotation;
    private ArticulationBody[] controlledJoints;
    private ArticulationReducedSpace[] initialJointPositions;
    private float? previousDistanceToCube;
    private float? previousAlignmentScore;
    private float precontactProgressReward;
    private bool contactBonusGiven;
    private bool stableGraspBonusGiven;
    private float contactTime;
    private float gripAtPoseEntry;
    private float bestClosureProgress;
    private float bestGraspCentering;
    private float closestAlignedCloseDistance;
    private bool commandedAlignedClosure;
    private float bestLiftFraction;
    private bool previousValidPose;
    private BoxCollider fingerACollider;
    private BoxCollider fingerBCollider;

    private BoxCollider cubeCollider;
    private Vector3 initialCubeBoundsExtents;
    private float initialCubeBottomY;
    private float liftHoldTime;
    private bool rewardsActive;
    private bool hasGraspEpisode;
    private bool stableGraspLesson;
    private bool reachedValidPose;
    private bool closedInValidPose;
    private float longestBilateralContact;
    private bool sustainedLiftSucceeded;
    private bool reachedFiveMillimeters;
    private int gripDecisions;
    private int closeDecisions;
    private float peakPhysicalGrip;
    private double seededCloseUntil;
    private double alignedClosurePauseUntil;
    private bool pausedInGraspPose;
    private bool usedAlignedClosurePause;
    private bool endedForUngraspedPush;
    private int physicalLesson;
    private int reportedLesson;
    private bool gradualTask;
    private bool reviewAttempt;
    private float gradualHomeBlend;
    // Stage IDs 40..50 interpolate joint angles from pickup pose to home.
    private static readonly float[] HomeFractions = { .025f, .05f, .075f, .10f, .15f, .20f, .30f, .45f, .60f, .80f, 1f };
    private bool IsGradualApproach => gradualTask && reportedLesson >= 40 && reportedLesson < 40 + HomeFractions.Length;
    private bool IsGradualCarry => gradualTask && reportedLesson >= 60 && reportedLesson <= 63;
    private int completedEpisodesAtReset;
    private bool seededCurriculumEpisode;
    private float? transportStartDistance;
    private float bestTransportFraction;
    private float transportHoldTime;
    private bool transportSucceeded;
    private bool fixedCubeTask;
    private bool requirePlacement;
    private bool placingCube;
    private float placementHoldTime;
    private float bestPlacementProgress;
    private float centeredPoseHoldTime;
    private float? previousPoseScore;
    private bool centeredPoseSucceeded;
    private bool alreadyCenteredAtStart;

    private bool IsTransportLesson => usePhysicalCurriculum && physicalLesson == TransportLesson;
    private bool IsNearPoseLesson => usePhysicalCurriculum && physicalLesson == NearPoseLesson;
    private bool UsesVariedPickupStart => usePhysicalCurriculum && physicalLesson is >= NearPoseLesson and <= MidrangeLiftLesson;
    private bool IsFixedCubeGraspLesson => usePhysicalCurriculum && physicalLesson == FixedCubeGraspLesson;
    private bool UseOpenGripApproach => usePhysicalCurriculum && physicalLesson >= 4 && !seededCurriculumEpisode;
    private bool IsMixedApproachLesson => physicalLesson == 3 || physicalLesson == FixedApproachLesson;
    private bool ArmPausedForAlignedClosure => Time.fixedTimeAsDouble < alignedClosurePauseUntil;
    private bool ArmLockedForClosure =>
        !stableGraspBonusGiven &&
        (lockArmForSeededClosure || handoffComplete || seededCurriculumEpisode || ArmPausedForAlignedClosure);
    private bool UseCloseHold => lockArmForSeededClosure || holdCloseCommand || handoffComplete
        || (usePhysicalCurriculum && (seededCurriculumEpisode || reachedValidPose));
    private BehaviorParameters handoffBehavior;
    private ModelAsset approachModel;
    private bool handoffComplete;
    private UR3eHandoffLiftAgent handoffLiftAgent;
    private enum PickupPhase { Approach, Descend, Close, Lift }
    private PickupPhase pickupPhase;
    private Quaternion pickupOrientation;
    private Vector3 pickupTarget;
    private float pickupPhaseTime;
    private float pickupContactTime;
    private PickupSeed assistedSeed;
    private bool assistedSeedLogged;

    public override void Initialize()
    {
        robotController = GetComponent<RobotController>();
        if (handoffLiftModel != null)
        {
            handoffBehavior = GetComponent<BehaviorParameters>();
            approachModel = handoffBehavior.Model;
            if (trainApproachWithFixedLift || trainLiftAtHandoff)
            {
                var holder = new GameObject("Handoff lift policy");
                holder.SetActive(false);
                holder.transform.SetParent(transform, false);
                var behavior = holder.AddComponent<BehaviorParameters>();
                behavior.BehaviorType = trainLiftAtHandoff ? BehaviorType.Default : BehaviorType.InferenceOnly;
                behavior.BehaviorName = trainLiftAtHandoff ? "UR3eHandoffLift" : "UR3eFixedLift";
                behavior.Model = handoffLiftModel;
                behavior.InferenceDevice = handoffBehavior.InferenceDevice;
                behavior.BrainParameters.VectorObservationSize = handoffBehavior.BrainParameters.VectorObservationSize;
                behavior.BrainParameters.NumStackedVectorObservations = handoffBehavior.BrainParameters.NumStackedVectorObservations;
                behavior.BrainParameters.ActionSpec = handoffBehavior.BrainParameters.ActionSpec;
                handoffLiftAgent = holder.AddComponent<UR3eHandoffLiftAgent>();
                handoffLiftAgent.Arm = this;
                holder.SetActive(true);
            }
        }
        tableContactProbe = tableCollider.GetComponent<TableContactProbe>();
        int jointCount = controlAllJoints ? robotController.joints.Length : 1;
        controlledJoints = new ArticulationBody[jointCount];
        initialJointPositions = new ArticulationReducedSpace[jointCount];
        for (int i = 0; i < jointCount; i++)
        {
            int robotJointIndex = controlAllJoints ? i : jointIndex;
            controlledJoints[i] = robotController.joints[robotJointIndex].robotPart
                .GetComponent<ArticulationBody>();
            initialJointPositions[i] = controlledJoints[i].jointPosition;
        }
        fingerACollider = fingerA.GetComponent<BoxCollider>();
        fingerBCollider = fingerB.GetComponent<BoxCollider>();
        cubeBody = cube.GetComponent<Rigidbody>();
        initialCubePosition = cubeBody.position;
        initialCubeRotation = cubeBody.rotation;
        if (pickupSeed?.jointRadians?.Length > 0)
        {
            if (pickupSeed.jointRadians.Length != jointCount)
                throw new System.InvalidOperationException("Pickup seed does not match this arm's joint count.");

            if (!usePhysicalCurriculum)
            {
                for (int i = 0; i < jointCount; i++)
                    initialJointPositions[i] = new ArticulationReducedSpace(pickupSeed.jointRadians[i]);
                initialCubePosition = transform.TransformPoint(pickupSeed.localCubePosition);
                initialCubeRotation = transform.rotation * pickupSeed.localCubeRotation;
            }
        }
        else if (usePhysicalCurriculum)
            throw new System.InvalidOperationException("The physical curriculum requires a verified pickup seed.");

        cubeCollider = cube.GetComponent<BoxCollider>();
        initialCubeBoundsExtents = cubeCollider.bounds.extents;
        initialCubeBottomY = pickupSeed?.jointRadians?.Length > 0
            ? tableCollider.bounds.max.y
            : cubeCollider.bounds.min.y;
    }

    public override void CollectObservations(VectorSensor sensor)
    {
        Vector3 offsetToCube = cube.position - graspPoint.position;
        sensor.AddObservation(offsetToCube);

        if (controlAllJoints)
        {
            foreach (ArticulationBody joint in controlledJoints)
            {
                float angle = joint.jointPosition[0];
                sensor.AddObservation(Mathf.Sin(angle));
                sensor.AddObservation(Mathf.Cos(angle));
                sensor.AddObservation(joint.jointVelocity[0]);
            }
        }

        if (gripper != null)
            sensor.AddObservation(gripper.CurrentGrip());
    }

    public override void OnActionReceived(ActionBuffers actions)
    {
        if (handoffLiftAgent == null || !handoffComplete)
            ApplyPickupActions(actions);
    }

    internal void ApplyHandoffLiftActions(ActionBuffers actions)
    {
        if (handoffComplete && rewardsActive)
            ApplyPickupActions(actions);
    }

    private void AddPickupReward(float reward)
    {
        if (trainLiftAtHandoff && handoffComplete)
            handoffLiftAgent.AddReward(reward);
        else
            AddReward(reward);
    }

    private void AddPickupProgress(float reward)
    {
        // Pay progress at the first verified contact. A failed approach never
        // receives positive intermediate rewards that PPO can keep after discounting.
        if (UseOpenGripApproach && !contactBonusGiven)
            precontactProgressReward += reward;
        else
            AddPickupReward(reward);
    }

    private void ApplyPickupActions(ActionBuffers actions)
    {
        if (tableContactProbe != null && tableContactProbe.ConsumeRobotContact())
        {
            AddPickupReward(-tableCollisionPenalty);
        }

        if (UseOpenGripApproach && !stableGraspBonusGiven && CubeWasPushedBeforeGrasp())
        {
            endedForUngraspedPush = true;
            AddPickupReward(-Mathf.Max(0f, GetCumulativeReward()) - UngraspedPushPenalty);
            rewardsActive = false;
            EndEpisode();
            return;
        }

        if (CubeHasFallenOffTable())
        {
            AddPickupReward(-cubeFallPenalty);
            Debug.Log($"The cube fell off the table. Reward: {-cubeFallPenalty:0.###}");
            EndEpisode();
            return;
        }
        Vector3 approachTarget = UseOpenGripApproach ? episodeCubeSpawn : cubeBody.position;
        float distanceToCube = Vector3.Distance(graspPoint.position, approachTarget);
        bool canRewardApproach = !UseOpenGripApproach || (!contactBonusGiven && gripper != null
            && gripper.CurrentGrip() <= OpenGripApproachLimit);
        float axialAlignment = fingerA.LateralAlignment(graspPoint.forward, cube);
        float verticalAlignment = Vector3.Dot(graspPoint.up, -cube.up);
        bool guideApproach = fixedCubeTask && (physicalLesson == MidrangeLiftLesson || (gradualTask && IsTransportLesson));
        if (guideApproach && !contactBonusGiven)
        {
            // Signed progress gives immediate feedback in either direction before grasp.
            float proximity = FinalApproachDistance / (FinalApproachDistance + distanceToCube);
            float alignment = Mathf.Clamp01(axialAlignment) * Mathf.Clamp01(verticalAlignment);
            float potential = proximity * (0.75f + 0.25f * alignment);
            if (previousPoseScore.HasValue)
                AddPickupReward(potential - previousPoseScore.Value);
            previousPoseScore = potential;
        }
        if (UseOpenGripApproach && !HasGraspOrientation(axialAlignment, verticalAlignment))
            distanceToCube = Mathf.Max(distanceToCube, FinalApproachDistance);
        if (!guideApproach && !IsNearPoseLesson && canRewardApproach && previousDistanceToCube.HasValue)
        {
            float approach = previousDistanceToCube.Value - distanceToCube;
            if (!UseOpenGripApproach || approach > 0f)
                AddPickupProgress(approachWeight * approach);
        }

        if (!UseOpenGripApproach || !previousDistanceToCube.HasValue || distanceToCube < previousDistanceToCube.Value)
            previousDistanceToCube = distanceToCube;

        if (!guideApproach && !IsNearPoseLesson && controlAllJoints && alignmentWeight > 0f)
        {
            AddAlignmentReward(distanceToCube, axialAlignment, verticalAlignment, canRewardApproach);
        }


        if (manualArmTest || (assistPickup && pickupPhase != PickupPhase.Approach))
            return;

        int gripAction = gripper != null && !IsNearPoseLesson ? actions.DiscreteActions[controlledJoints.Length] : 0;
        if (gripAction == 2 && usePhysicalCurriculum && physicalLesson >= 4 && !seededCurriculumEpisode
            && !stableGraspBonusGiven && previousValidPose)
        {
            float closeDistance = Vector3.Distance(cubeCollider.bounds.center, graspPoint.position);
            if (IsFixedCubeGraspLesson)
                closestAlignedCloseDistance = Mathf.Min(closestAlignedCloseDistance, closeDistance);
            if (!pausedInGraspPose && closeDistance <= AlignedClosurePauseDistance)
            {
                HoldCurrentArmPose();
                alignedClosurePauseUntil = Time.fixedTimeAsDouble + AlignedClosurePauseSeconds;
                pausedInGraspPose = true;
                usedAlignedClosurePause = true;
            }
        }

        for (int i = 0; !ArmLockedForClosure && i < controlledJoints.Length; i++)
        {
            RotationDirection direction = actions.DiscreteActions[i] switch
            {
                1 => RotationDirection.Positive,
                2 => RotationDirection.Negative,
                _ => RotationDirection.None
            };

            if (controlAllJoints)
                robotController.SetJointRotation(i, direction);
            else
                robotController.RotateJoint(jointIndex, direction);
        }

        if (gripper != null)
        {
            gripDecisions++;
            if (gripAction == 2)
            {
                closeDecisions++;
                if (UseCloseHold)
                    seededCloseUntil = Time.fixedTimeAsDouble + seededCloseHoldSeconds;
            }
            if (!placingCube && UseCloseHold && Time.fixedTimeAsDouble < seededCloseUntil)
                gripAction = 2;
            gripper.gripState = gripAction switch
            {
                1 => GripState.Opening,
                2 => GripState.Closing,
                _ => GripState.Fixed
            };
        }
    }

    private void HoldCurrentArmPose()
    {
        robotController.ResetJointRotationCommands();
        foreach (ArticulationBody joint in controlledJoints)
        {
            if (joint.dofCount != 1)
                continue;
            var drive = joint.xDrive;
            drive.target = joint.jointPosition[0] * Mathf.Rad2Deg;
            joint.xDrive = drive;
        }
    }

    public override void WriteDiscreteActionMask(IDiscreteActionMask actionMask)
    {
        if (IsNearPoseLesson && gripper != null)
        {
            actionMask.SetActionEnabled(controlledJoints.Length, 1, false);
            actionMask.SetActionEnabled(controlledJoints.Length, 2, false);
        }
        if (!ArmLockedForClosure)
            return;

        for (int i = 0; i < controlledJoints.Length; i++)
        {
            actionMask.SetActionEnabled(i, 1, false);
            actionMask.SetActionEnabled(i, 2, false);
        }
    }

    private void AddAlignmentReward(float distanceToCube, float axialAlignment, float verticalAlignment, bool canRewardApproach)
    {
        axialAlignment = Mathf.Clamp01(axialAlignment);
        verticalAlignment = Mathf.Clamp01(verticalAlignment);
        float proximity = 1f - Mathf.Clamp01(distanceToCube / alignmentDistance);
        float verticalFactor = Mathf.Lerp(1f, verticalAlignment * verticalAlignment, verticalAlignmentWeight);
        float alignmentScore = axialAlignment * verticalFactor * proximity;

        if (canRewardApproach && previousAlignmentScore.HasValue)
        {
            float improvement = alignmentScore - previousAlignmentScore.Value;
            if (!UseOpenGripApproach || improvement > 0f)
                AddPickupProgress(alignmentWeight * improvement);
        }

        if (!UseOpenGripApproach || !previousAlignmentScore.HasValue || alignmentScore > previousAlignmentScore.Value)
            previousAlignmentScore = alignmentScore;
    }

    private bool HasGraspOrientation(float lateralAlignment, float verticalAlignment)
    {
        return lateralAlignment >= Mathf.Cos(graspPoseLateralTolerance * Mathf.Deg2Rad)
            && verticalAlignment >= Mathf.Cos(graspPoseVerticalTolerance * Mathf.Deg2Rad);
    }

    // Sample physical outcomes every simulation tick, independently of decision frequency.
    private void FixedUpdate()
    {
        if (!rewardsActive)
            return;

        if (handoffLiftAgent != null)
        {
            if (handoffComplete)
                handoffLiftAgent.RequestDecision();
            else
                RequestDecision();
        }

        Vector3 center = cubeCollider.bounds.center;
        Vector3 a = fingerACollider.bounds.center;
        Vector3 span = fingerBCollider.bounds.center - a;
        float projection = Vector3.Dot(center - a, span);
        float centerDistance = Vector3.Distance(center, graspPoint.position);
        float lateralAlignment = fingerA.LateralAlignment(graspPoint.forward, cube);
        float verticalAlignment = Vector3.Dot(graspPoint.up, -cube.up);
        bool validPose = projection > 0f && projection < span.sqrMagnitude
            && centerDistance <= graspPoseDistance
            && HasGraspOrientation(lateralAlignment, verticalAlignment);

        float grip = gripper != null ? Mathf.Clamp01(gripper.CurrentGrip()) : 0f;
        peakPhysicalGrip = Mathf.Max(peakPhysicalGrip, grip);
        reachedValidPose |= validPose;
        if (IsNearPoseLesson)
        {
            UpdateCenteredPose(centerDistance, lateralAlignment, verticalAlignment, validPose, grip);
            return;
        }
        if (!validPose && !ArmPausedForAlignedClosure)
            pausedInGraspPose = false;
        if (handoffBehavior != null && !handoffComplete && validPose && grip <= 0.15f
            && (graspPoint.position - center).sqrMagnitude <= 0.015f * 0.015f)
        {
            HoldCurrentArmPose();
            gripper.gripState = GripState.Fixed;
            handoffComplete = true;
            if (handoffLiftAgent == null)
            {
                SetModel(handoffBehavior.BehaviorName, handoffLiftModel, handoffBehavior.InferenceDevice);
                RequestDecision();
            }
            else
            {
                AddReward(0.25f);
                handoffLiftAgent.RequestDecision();
            }
            Debug.Log("PPO handoff: approach model switched to lift model.", this);
        }
        if (handoffBehavior != null && !handoffComplete)
            return;
        if (assistPickup && !UpdateAssistedPickup(center, validPose))
            return;
        if (transportStartDistance.HasValue)
        {
            UpdateTransport(center);
            return;
        }
        if (IsFixedCubeGraspLesson && validPose && graspPoseDistance > AlignedClosurePauseDistance)
        {
            float centering = Mathf.InverseLerp(graspPoseDistance, AlignedClosurePauseDistance, centerDistance);
            if (centering > bestGraspCentering)
            {
                AddPickupProgress(FixedCubeCenteringReward * (centering - bestGraspCentering));
                bestGraspCentering = centering;
            }
        }
        if (validPose && !previousValidPose)
        {
            gripAtPoseEntry = grip;
            commandedAlignedClosure = false;
        }
        if (validPose && gripper != null && gripper.gripState == GripState.Closing)
            commandedAlignedClosure = true;

        float alignedClosure = validPose && commandedAlignedClosure
            ? Mathf.Max(0f, grip - gripAtPoseEntry) : 0f;
        float closureProgress = Mathf.Clamp01(alignedClosure / closureTravelForFullReward);
        if (closureProgress > bestClosureProgress)
        {
            AddPickupProgress(closureReward * (closureProgress - bestClosureProgress));
            bestClosureProgress = closureProgress;
            closedInValidPose = true;
        }
        previousValidPose = validPose;

        // An aligned closure starts the timer. Continuing opposing contacts can
        // complete that same grasp even if the wrist moves slightly.
        bool validatedContactContinues = usePhysicalCurriculum && physicalLesson >= 4 && contactTime > 0f;
        bool closedAroundCube = assistPickup || minAlignedClosureForGrasp <= 0f ||
            alignedClosure >= minAlignedClosureForGrasp || validatedContactContinues;
        if (!closedAroundCube || !fingerA.HasOpposingContactWith(fingerB))
        {
            contactTime = 0f;
            liftHoldTime = 0f;
            return;
        }

        if (!contactBonusGiven)
        {
            AddPickupReward(contactReward + precontactProgressReward);
            contactBonusGiven = true;
        }
        contactTime += Time.fixedDeltaTime;
        longestBilateralContact = Mathf.Max(longestBilateralContact, contactTime);
        if (!stableGraspBonusGiven && contactTime >= stableGraspSeconds)
        {
            stableGraspBonusGiven = true;
            if (stableGraspLesson)
            {
                AddPickupReward(physicalLesson == FixedCubeGraspLesson ? FixedCubeGraspCompletionReward : 1f);
                rewardsActive = false;
                EndEpisode();
                return;
            }

            AddPickupReward(stableGraspReward);
        }

        if (stableGraspLesson)
            return;

        float height = cubeCollider.bounds.min.y - initialCubeBottomY;
        reachedFiveMillimeters |= height >= 0.005f;
        float fraction = Mathf.Clamp01(height / Mathf.Max(0.0001f, liftHeight));
        if (fraction > bestLiftFraction)
        {
            AddPickupReward(liftProgressReward * (fraction - bestLiftFraction));
            bestLiftFraction = fraction;
        }
        liftHoldTime = height >= liftHeight ? liftHoldTime + Time.fixedDeltaTime : 0f;
        if (height >= liftHeight && liftHoldTime >= liftHoldSeconds)
        {
            if (!sustainedLiftSucceeded)
                AddPickupReward(sustainedLiftReward);
            if (trainLiftAtHandoff)
                AddReward(0.5f);
            sustainedLiftSucceeded = true;
            if (IsTransportLesson)
            {
                transportStartDistance = HorizontalDistanceToArea(center);
                return;
            }
            if (assistPickup)
            {
                Debug.Log("Assisted pickup: sustained lift verified.", this);
                if (!assistedSeedLogged && assistedSeed != null)
                {
                    Debug.Log($"Verified pickup seed: {JsonUtility.ToJson(assistedSeed)}", this);
                    assistedSeedLogged = true;
                }
            }
            rewardsActive = false;
            EndEpisode();
        }
    }

    private void UpdateCenteredPose(float distance, float lateral, float vertical, bool validPose, float grip)
    {
        float proximity = 1f - Mathf.Clamp01(distance / FinalApproachDistance);
        float score = proximity * (0.5f + 0.5f * Mathf.Clamp01(lateral) * Mathf.Clamp01(vertical));
        bool centered = validPose && distance <= AlignedClosurePauseDistance && grip <= OpenGripApproachLimit;
        if (previousPoseScore.HasValue)
            AddPickupReward(0.5f * (score - previousPoseScore.Value));
        else
            alreadyCenteredAtStart = centered;
        previousPoseScore = score;

        centeredPoseHoldTime = centered ? centeredPoseHoldTime + Time.fixedDeltaTime : 0f;
        if (centeredPoseHoldTime < CenteredPoseHoldSeconds)
            return;

        AddPickupReward(2f);
        centeredPoseSucceeded = true;
        rewardsActive = false;
        EndEpisode();
    }

    private void UpdateTransport(Vector3 cubeCenter)
    {
        // Keep this carry continuous. A dropped cube must be lifted again before transport resumes.
        if (requirePlacement && placingCube)
        {
            UpdatePlacement(cubeCenter);
            return;
        }
        if (!fingerA.HasOpposingContactWith(fingerB) || cubeCollider.bounds.min.y - initialCubeBottomY < liftHeight)
        {
            transportStartDistance = null;
            transportHoldTime = 0f;
            contactTime = 0f;
            liftHoldTime = 0f;
            return;
        }

        float travel = transportStartDistance.Value - HorizontalDistanceToArea(cubeCenter);
        float fraction = Mathf.Clamp01(travel / Mathf.Max(transportMinimumTravel, transportStartDistance.Value));
        if (fraction > bestTransportFraction)
        {
            AddPickupReward(transportProgressReward * (fraction - bestTransportFraction));
            bestTransportFraction = fraction;
        }

        bool cubeOverArea = travel >= transportMinimumTravel && CubeFootprintInsideArea(cubeCenter);
        if (IsGradualCarry && reportedLesson < 63)
        {
            float targetFraction = reportedLesson switch { 60 => 0.10f, 61 => 0.35f, _ => 0.65f };
            cubeOverArea = fraction >= targetFraction;
        }
        transportHoldTime = cubeOverArea ? transportHoldTime + Time.fixedDeltaTime : 0f;
        if (transportHoldTime < transportHoldSeconds)
            return;

        if (requirePlacement && !IsGradualCarry)
        {
            placingCube = true;
            AddPickupReward(0.25f);
            return;
        }
        AddPickupReward(transportSuccessReward);
        transportSucceeded = true;
        rewardsActive = false;
        if (!Academy.Instance.IsCommunicatorOn)
            Debug.Log("Transport verified: the gripped cube reached the target area.", this);
        EndEpisode();
    }

    private void UpdatePlacement(Vector3 cubeCenter)
    {
        bool inside = CubeFootprintInsideArea(cubeCenter);
        float height = cubeCollider.bounds.min.y - tableCollider.bounds.max.y;
        // Reward lowering only while the cube remains held inside the target.
        if (inside && fingerA.HasOpposingContactWith(fingerB))
        {
            float progress = 1f - Mathf.Clamp01(height / liftHeight);
            if (progress > bestPlacementProgress)
            {
                AddPickupReward(0.3f * (progress - bestPlacementProgress));
                bestPlacementProgress = progress;
            }
        }
        bool released = gripper != null && gripper.CurrentGrip() <= OpenGripApproachLimit
            && !fingerA.HasOpposingContactWith(fingerB);
        bool settled = inside && height >= -0.003f && height <= 0.005f && released
            && cubeBody.linearVelocity.sqrMagnitude <= 0.02f * 0.02f
            && cubeBody.angularVelocity.sqrMagnitude <= 0.2f * 0.2f;
        placementHoldTime = settled ? placementHoldTime + Time.fixedDeltaTime : 0f;
        if (placementHoldTime < 0.5f)
            return;
        AddPickupReward(transportSuccessReward);
        transportSucceeded = true;
        rewardsActive = false;
        EndEpisode();
    }

    private float HorizontalDistanceToArea(Vector3 cubeCenter)
    {
        Vector3 offset = cubeCenter - transportArea.position;
        return new Vector2(offset.x, offset.z).magnitude;
    }

    private bool CubeFootprintInsideArea(Vector3 cubeCenter)
    {
        // The visible marker is a unit mesh. Its transform defines the footprint.
        Vector3 centerInArea = transportArea.InverseTransformPoint(cubeCenter);
        Transform cubeTransform = cubeCollider.transform;
        Vector3 halfSize = cubeCollider.size * 0.5f;
        Vector3 x = transportArea.InverseTransformVector(cubeTransform.TransformVector(Vector3.right * halfSize.x));
        Vector3 y = transportArea.InverseTransformVector(cubeTransform.TransformVector(Vector3.up * halfSize.y));
        Vector3 z = transportArea.InverseTransformVector(cubeTransform.TransformVector(Vector3.forward * halfSize.z));
        float extentX = Mathf.Abs(x.x) + Mathf.Abs(y.x) + Mathf.Abs(z.x);
        float extentZ = Mathf.Abs(x.z) + Mathf.Abs(y.z) + Mathf.Abs(z.z);
        return Mathf.Abs(centerInArea.x) + extentX <= 0.5f && Mathf.Abs(centerInArea.z) + extentZ <= 0.5f;
    }

    private bool UpdateAssistedPickup(Vector3 center, bool validPose)
    {
        pickupPhaseTime += Time.fixedDeltaTime;
        bool bilateral = fingerA.HasOpposingContactWith(fingerB);
        switch (pickupPhase)
        {
            case PickupPhase.Approach:
                Vector3 offset = graspPoint.position - center;
                float height = Vector3.Dot(offset, Vector3.up);
                if (height >= -0.005f && height <= 0.05f
                    && (offset - Vector3.up * height).sqrMagnitude <= 0.015f * 0.015f
                    && fingerA.LateralAlignment(graspPoint.forward, cube) >= 0.966f
                    && Vector3.Dot(graspPoint.up, -cube.up) >= 0.966f)
                {
                    robotController.ResetJointRotationCommands();
                    pickupOrientation = graspPoint.rotation;
                    pickupPhase = PickupPhase.Descend;
                    pickupPhaseTime = 0f;
                }
                return false;
            case PickupPhase.Descend:
                gripper.gripState = GripState.Opening;
                MoveGraspPoint(center);
                if (validPose && (graspPoint.position - center).sqrMagnitude <= 0.008f * 0.008f
                    && gripper.CurrentGrip() <= 0.05f)
                {
                    pickupTarget = graspPoint.position;
                    assistedSeed = new PickupSeed
                    {
                        jointRadians = new float[controlledJoints.Length],
                        localCubePosition = transform.InverseTransformPoint(cubeBody.position),
                        localCubeRotation = Quaternion.Inverse(transform.rotation) * cubeBody.rotation,
                    };
                    for (int i = 0; i < controlledJoints.Length; i++)
                        assistedSeed.jointRadians[i] = controlledJoints[i].jointPosition[0];
                    pickupPhase = PickupPhase.Close;
                    pickupPhaseTime = 0f;
                }
                break;
            case PickupPhase.Close:
                MoveGraspPoint(pickupTarget);
                gripper.gripState = GripState.Closing;
                bool gripping = validPose && bilateral
                    && gripper.CurrentGrip() >= minAlignedClosureForGrasp;
                pickupContactTime = gripping ? pickupContactTime + Time.fixedDeltaTime : 0f;
                if (pickupContactTime >= stableGraspSeconds)
                {
                    pickupTarget += Vector3.up * (liftHeight + 0.015f);
                    pickupPhase = PickupPhase.Lift;
                    pickupPhaseTime = 0f;
                }
                break;
            case PickupPhase.Lift:
                gripper.gripState = GripState.Closing;
                MoveGraspPoint(pickupTarget);
                break;
        }

        if (pickupPhaseTime > 5f)
        {
            float cubeLiftMm = (cubeCollider.bounds.min.y - initialCubeBottomY) * 1000f;
            float targetErrorMm = Vector3.Distance(graspPoint.position,
                pickupPhase == PickupPhase.Descend ? center : pickupTarget) * 1000f;
            Debug.Log($"Assisted pickup timed out during {pickupPhase}. " +
                $"Cube lift: {cubeLiftMm:F1} mm. Hand error: {targetErrorMm:F1} mm.", this);
            EndEpisode();
            return false;
        }

        return pickupPhase == PickupPhase.Lift;
    }

    private void MoveGraspPoint(Vector3 target)
    {
        Vector3 positionError = target - graspPoint.position;
        Quaternion rotationError = pickupOrientation * Quaternion.Inverse(graspPoint.rotation);
        rotationError.ToAngleAxis(out float angle, out Vector3 rotationAxis);
        Vector3 rotationVector = rotationAxis * (Mathf.DeltaAngle(0f, angle) * Mathf.Deg2Rad);
        foreach (ArticulationBody joint in controlledJoints)
        {
            if (joint.dofCount != 1 || joint.jointType != ArticulationJointType.RevoluteJoint)
                continue;

            Vector3 axis = joint.transform.TransformDirection(joint.anchorRotation * Vector3.right);
            Vector3 pivot = joint.transform.TransformPoint(joint.anchorPosition);
            Vector3 linear = Vector3.Cross(axis, graspPoint.position - pivot);
            float velocity = 36f * Vector3.Dot(linear, positionError)
                + 3.6f * Vector3.Dot(axis, rotationVector);
            var drive = joint.xDrive;
            drive.target = joint.jointPosition[0] * Mathf.Rad2Deg
                + Mathf.Clamp(velocity * Mathf.Rad2Deg, -18f, 18f) * 0.06f;
            if (joint.twistLock == ArticulationDofLock.LimitedMotion)
                drive.target = Mathf.Clamp(drive.target, drive.lowerLimit, drive.upperLimit);
            joint.xDrive = drive;
        }
    }

    private bool CubeWasPushedBeforeGrasp()
    {
        Vector3 displacement = cubeBody.position - episodeCubeSpawn;
        float horizontalTravelSquared = displacement.x * displacement.x + displacement.z * displacement.z;
        return horizontalTravelSquared >= UngraspedPushDistance * UngraspedPushDistance
            && cubeCollider.bounds.min.y <= initialCubeBottomY + 0.005f
            && !fingerA.HasOpposingContactWith(fingerB);
    }

    private bool CubeHasFallenOffTable()
    {
        Vector3 cubeInTableSpace =
            tableCollider.transform.InverseTransformPoint(cubeBody.position);
        Vector3 offset = cubeInTableSpace - tableCollider.center;
        Vector3 halfSize = tableCollider.size * 0.5f;

        bool outsideTable = Mathf.Abs(offset.x) > halfSize.x
                         || Mathf.Abs(offset.z) > halfSize.z;
        bool belowSurface = offset.y < halfSize.y;

        return outsideTable && belowSurface;
    }

    public override void Heuristic(in ActionBuffers actionsOut)
    {
        var discreteActions = actionsOut.DiscreteActions;

        if (gripper != null)
        {
            float fingerInput = Input.GetAxisRaw("Fingers");
            discreteActions[controlledJoints.Length] = fingerInput < 0f ? 1 : fingerInput > 0f ? 2 : 0;
        }

        if (controlAllJoints)
        {
            for (int i = 0; i < controlledJoints.Length; i++)
            {
                float input = Input.GetAxisRaw(robotController.joints[i].inputAxis);
                discreteActions[i] = input > 0f ? 1 : input < 0f ? 2 : 0;
            }
            return;
        }

        if (Input.GetKey(KeyCode.RightArrow))
            discreteActions[0] = 1;
        else if (Input.GetKey(KeyCode.LeftArrow))
            discreteActions[0] = 2;
        else
            discreteActions[0] = 0;
    }

    public override void OnEpisodeBegin()
    {
        if (usePhysicalCurriculum && hasGraspEpisode && CompletedEpisodes > completedEpisodesAtReset
            && Academy.Instance.IsCommunicatorOn)
        {
            bool success = physicalLesson switch
            {
                NearPoseLesson => centeredPoseSucceeded,
                0 or FixedCubeGraspLesson or NearGraspLesson => stableGraspBonusGiven,
                TransportLesson => transportSucceeded,
                _ => sustainedLiftSucceeded
            };
            var stats = Academy.Instance.StatsRecorder;
            bool eligiblePoseAttempt = !IsNearPoseLesson || (previousPoseScore.HasValue && !alreadyCenteredAtStart);
            if ((!IsMixedApproachLesson || !seededCurriculumEpisode) && eligiblePoseAttempt && !reviewAttempt)
                stats.Add($"Curriculum/Physical Success/{reportedLesson}", success ? 1f : 0f);
            if (IsNearPoseLesson && previousPoseScore.HasValue)
                stats.Add("Curriculum/Already Centered at Start", alreadyCenteredAtStart ? 1f : 0f);
            if (!seededCurriculumEpisode)
            {
                stats.Add("Full Approach/Valid Pose Rate", reachedValidPose ? 1f : 0f);
                stats.Add("Full Approach/Aligned Closure Rate", closedInValidPose ? 1f : 0f);
                stats.Add("Full Approach/Closure Pause Rate", usedAlignedClosurePause ? 1f : 0f);
                stats.Add("Full Approach/Ungrasped Push Rate", endedForUngraspedPush ? 1f : 0f);
                stats.Add("Full Approach/Confirmed Progress Reward", contactBonusGiven ? precontactProgressReward : 0f);
                if (IsFixedCubeGraspLesson)
                {
                    stats.Add("Full Approach/Best Centering", bestGraspCentering);
                    if (closestAlignedCloseDistance < float.PositiveInfinity)
                        stats.Add("Full Approach/Closest Aligned Close (mm)", closestAlignedCloseDistance * 1000f);
                }
                stats.Add("Full Approach/Bilateral Contact Rate", contactBonusGiven ? 1f : 0f);
                stats.Add("Full Approach/Stable Grasp Rate", stableGraspBonusGiven ? 1f : 0f);
                if (!stableGraspLesson)
                {
                    stats.Add("Full Approach/5 mm Lift Rate", reachedFiveMillimeters ? 1f : 0f);
                    stats.Add("Full Approach/Sustained Lift Rate", sustainedLiftSucceeded ? 1f : 0f);
                }
            }
        }
        completedEpisodesAtReset = CompletedEpisodes;

        if (recordGraspEpisodeStats && hasGraspEpisode)
            RecordGraspEpisode();

        if (handoffComplete)
        {
            if (handoffLiftAgent == null)
                SetModel(handoffBehavior.BehaviorName, approachModel, handoffBehavior.InferenceDevice);
            else
                handoffLiftAgent.EndEpisode();
        }
        handoffComplete = false;

        stableGraspLesson = useGraspCurriculum &&
            Academy.Instance.EnvironmentParameters.GetWithDefault("grasp_lesson", 1f) == 0f;
        if (usePhysicalCurriculum)
        {
            fixedCubeTask = Academy.Instance.EnvironmentParameters.GetWithDefault("fixed_cube_task", 0f) > 0.5f;
            requirePlacement = Academy.Instance.EnvironmentParameters.GetWithDefault("require_placement", 0f) > 0.5f;
            int defaultLesson = transportArea != null ? TransportLesson : 4;
            physicalLesson = Mathf.RoundToInt(
                Academy.Instance.EnvironmentParameters.GetWithDefault("physical_lesson", defaultLesson));
            reportedLesson = physicalLesson;
            gradualTask = Academy.Instance.EnvironmentParameters.GetWithDefault("gradual_task", 0f) > 0.5f;
            reviewAttempt = false;
            if (IsGradualApproach)
            {
                int stage = reportedLesson - 40;
                reviewAttempt = Random.value < 0.15f;
                gradualHomeBlend = reviewAttempt
                    ? (stage == 0 ? 0f : Random.Range(0f, HomeFractions[stage - 1]))
                    : HomeFractions[stage];
                physicalLesson = MidrangeLiftLesson;
            }
            else if (IsGradualCarry)
                physicalLesson = TransportLesson;
            else if (gradualTask && reportedLesson == 30)
                physicalLesson = NearGraspLesson;
            else if (gradualTask && reportedLesson is >= 31 and <= 35)
                physicalLesson = NearLift30mmLesson;
            if (IsTransportLesson && transportArea == null)
                throw new System.InvalidOperationException("The transport lesson requires a target area.");
            seededCurriculumEpisode = physicalLesson < 3 ||
                (IsMixedApproachLesson && Random.value < 0.5f);
            stableGraspLesson = physicalLesson is 0 or FixedCubeGraspLesson or NearGraspLesson;
            bool firstLift = physicalLesson < 2 || physicalLesson == NearLift5mmLesson;
            liftHeight = firstLift ? 0.005f : 0.03f;
            liftHoldSeconds = firstLift ? 0.15f : 0.5f;
            if (gradualTask && reportedLesson is >= 31 and <= 35)
            {
                liftHeight = reportedLesson switch { 31 => .005f, 32 => .010f, 33 => .020f, _ => .030f };
                liftHoldSeconds = reportedLesson == 35 ? .5f : .15f;
            }
        }
        hasGraspEpisode = true;
        reachedValidPose = false;
        closedInValidPose = false;
        longestBilateralContact = 0f;
        sustainedLiftSucceeded = false;
        transportStartDistance = null;
        bestTransportFraction = 0f;
        transportHoldTime = 0f;
        transportSucceeded = false;
        placingCube = false;
        placementHoldTime = 0f;
        bestPlacementProgress = 0f;
        centeredPoseSucceeded = false;
        alreadyCenteredAtStart = false;
        centeredPoseHoldTime = 0f;
        previousPoseScore = null;
        reachedFiveMillimeters = false;
        gripDecisions = 0;
        closeDecisions = 0;
        peakPhysicalGrip = 0f;
        seededCloseUntil = double.NegativeInfinity;
        alignedClosurePauseUntil = double.NegativeInfinity;
        pausedInGraspPose = false;
        usedAlignedClosurePause = false;
        endedForUngraspedPush = false;
        bestGraspCentering = 0f;
        closestAlignedCloseDistance = float.PositiveInfinity;
        pickupPhase = PickupPhase.Approach;
        pickupPhaseTime = 0f;
        pickupContactTime = 0f;

        robotController.ResetJointRotationCommands();

        float homeBlend = usePhysicalCurriculum && physicalLesson == MidrangeLiftLesson ? Random.Range(0.15f, 0.30f) : 0f;
        if (IsGradualApproach)
            homeBlend = gradualHomeBlend;
        bool varyArm = UsesVariedPickupStart && !gradualTask;
        float baseOffset = varyArm ? Random.Range(-0.055f, 0.055f) : 0f;
        float wristOffset = varyArm ? Random.Range(-0.10f, 0.10f) : 0f;
        for (int i = 0; i < controlledJoints.Length; i++)
        {
            ArticulationBody joint = controlledJoints[i];
            var jointPosition = initialJointPositions[i];
            if (seededCurriculumEpisode || UsesVariedPickupStart)
            {
                float angle = Mathf.LerpAngle(pickupSeed.jointRadians[i] * Mathf.Rad2Deg,
                    initialJointPositions[i][0] * Mathf.Rad2Deg, homeBlend) * Mathf.Deg2Rad;
                if (robotController.joints[i].inputAxis == "Base")
                    angle += baseOffset;
                if (robotController.joints[i].inputAxis == "Wrist2")
                    angle += wristOffset;
                jointPosition = new ArticulationReducedSpace(angle);
            }
            joint.jointPosition = jointPosition;
            joint.jointVelocity = new ArticulationReducedSpace(0f);

            var drive = joint.xDrive;
            drive.target = jointPosition[0] * Mathf.Rad2Deg;
            joint.xDrive = drive;
        }
        if (gripper != null)
            gripper.ResetGripToOpen();

        float spawnRadius = usePhysicalCurriculum ? physicalLesson switch
        {
            FixedApproachLesson or FixedCubeGraspLesson or HomeFixedLiftLesson => 0f,
            SmallRadiusApproachLesson => Mathf.Min(0.03f, cubeSpawnRadius),
            _ => cubeSpawnRadius
        } : cubeSpawnRadius;
        bool useSeedCube = fixedCubeTask || seededCurriculumEpisode || UsesVariedPickupStart;
        episodeCubeSpawn = useSeedCube
            ? transform.TransformPoint(pickupSeed.localCubePosition)
            : spawnRadius > 0f ? SampleCubePosition(spawnRadius) : initialCubePosition;
        if (UsesVariedPickupStart && !fixedCubeTask)
        {
            Vector2 offset = Random.insideUnitCircle * 0.012f;
            episodeCubeSpawn += new Vector3(offset.x, 0f, offset.y);
        }
        cubeBody.position = episodeCubeSpawn;
        Quaternion cubeRotation = useSeedCube
            ? transform.rotation * pickupSeed.localCubeRotation
            : initialCubeRotation;
        if (UsesVariedPickupStart && !fixedCubeTask)
            cubeRotation = Quaternion.AngleAxis(Random.Range(-12f, 12f), Vector3.up) * cubeRotation;
        cubeBody.rotation = cubeRotation;
        cubeBody.linearVelocity = Vector3.zero;
        cubeBody.angularVelocity = Vector3.zero;

        previousDistanceToCube = null;
        previousAlignmentScore = null;
        precontactProgressReward = 0f;
        contactBonusGiven = false;
        contactTime = 0f;
        stableGraspBonusGiven = false;
        gripAtPoseEntry = 0f;
        bestClosureProgress = 0f;
        commandedAlignedClosure = false;
        bestLiftFraction = 0f;
        previousValidPose = false;
        fingerA.ResetContactState();
        fingerB.ResetContactState();
        if (tableContactProbe != null)
            tableContactProbe.ConsumeRobotContact();

        liftHoldTime = 0f;
        rewardsActive = true;
    }

    private void RecordGraspEpisode()
    {
        var academy = Academy.Instance;
        if (academy.IsCommunicatorOn)
        {
            var stats = academy.StatsRecorder;
            if (handoffBehavior != null)
                stats.Add("Grasp/Handoff Rate", handoffComplete ? 1f : 0f);
            stats.Add("Grasp/Valid Pose Rate", reachedValidPose ? 1f : 0f);
            stats.Add("Grasp/Valid Closure Rate", closedInValidPose ? 1f : 0f);
            stats.Add("Grasp/Close Command Fraction", closeDecisions / (float)Mathf.Max(1, gripDecisions));
            stats.Add("Grasp/Peak Physical Closure", peakPhysicalGrip);
            stats.Add("Grasp/Bilateral Contact Rate", contactBonusGiven ? 1f : 0f);
            stats.Add("Grasp/Stable Grasp Rate", stableGraspBonusGiven ? 1f : 0f);
            if (!stableGraspLesson)
            {
                stats.Add("Grasp/5 mm Lift Rate", reachedFiveMillimeters ? 1f : 0f);
                stats.Add("Grasp/Sustained Lift Rate", sustainedLiftSucceeded ? 1f : 0f);
            }
            stats.Add("Grasp/Longest Bilateral Contact Seconds", longestBilateralContact);
        }
        else if (handoffBehavior != null || holdCloseCommand || reachedValidPose || contactBonusGiven)
        {
            Debug.Log(
                $"Grasp episode: pose={reachedValidPose}, handoff={handoffComplete}, closure={closedInValidPose}, " +
                $"bilateralContact={contactBonusGiven}, stableGrasp={stableGraspBonusGiven}, " +
                $"sustainedLift={sustainedLiftSucceeded}, longestContact={longestBilateralContact:F3}s.",
                this);
        }
    }

    private Vector3 SampleCubePosition(float spawnRadius)
    {
        Transform table = tableCollider.transform;
        Vector3 spawnCenter = table.InverseTransformPoint(initialCubePosition);
        Vector2 offset = Random.insideUnitCircle * spawnRadius;
        Vector3 candidate = table.InverseTransformPoint(initialCubePosition
            + table.right * offset.x + table.forward * offset.y);

        // Project the cube's initial world bounds into table space to keep its footprint on the table.
        Vector3 xExtent = table.InverseTransformVector(Vector3.right * initialCubeBoundsExtents.x);
        Vector3 yExtent = table.InverseTransformVector(Vector3.up * initialCubeBoundsExtents.y);
        Vector3 zExtent = table.InverseTransformVector(Vector3.forward * initialCubeBoundsExtents.z);
        Vector3 halfSize = tableCollider.size * 0.5f;
        float availableX = Mathf.Max(0f, halfSize.x - Mathf.Abs(xExtent.x) - Mathf.Abs(yExtent.x) - Mathf.Abs(zExtent.x));
        float availableZ = Mathf.Max(0f, halfSize.z - Mathf.Abs(xExtent.z) - Mathf.Abs(yExtent.z) - Mathf.Abs(zExtent.z));
        Vector3 center = tableCollider.center;
        candidate.x = Mathf.Clamp(candidate.x, center.x - availableX, center.x + availableX);
        candidate.z = Mathf.Clamp(candidate.z, center.z - availableZ, center.z + availableZ);
        candidate.y = spawnCenter.y;
        return table.TransformPoint(candidate);
    }
}
