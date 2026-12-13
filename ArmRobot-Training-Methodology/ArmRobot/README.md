# UR3e training methodology

Open the extracted ArmRobot folder in Unity Hub with Unity 6000.6.7f1. In the Project window, open Assets/Scenes/DynamicPickupTraining_PhysicalCurriculum.unity to inspect the simulated arm, gripper, cube, table and target area. The assignment is to explain the training setup. Model demonstrations and experimental results are covered separately.

## Task and environment

The arm must pick up a cube from a fixed position and orientation and leave it inside the target area. The initial arm pose and the physical condition for episode success depend on the lesson. The policy observes the vector from the gripper to the cube, joint angles encoded as sine and cosine, joint velocities and gripper closure. It selects discrete joint movement and gripper commands.

## Curriculum

| Stages | What changes |
| --- | --- |
| 1-6 | Start near the cube. Establish a stable grasp, then lift 5, 10, 20 and 30 mm for 0.15 s. Finally hold the 30 mm lift for 0.50 s. |
| 7-17 | Keep the 30 mm lift and 0.50 s hold. Move the starting arm configuration from 2.5% to 100% of the joint-angle interpolation from the grasp pose toward home. These percentages describe joint angles, not Cartesian distance. |
| 18-22 | Start from home. Carry the grasped cube through 10%, 35% and 65% of the initial horizontal distance to the target. Then hold it above the target. In the final stage, release it and leave it settled inside the area for 0.50 s. |

During the approach stages, roughly 15% of episodes revisit easier starts. They contribute to policy training but do not count toward promotion. The trainer advances after at least 80 physical successes in the latest 100 eligible episodes of the current stage. The window resets at each transition.

## Files for the presentation

- ur3e-gradual-pick-place.yaml specifies the ordered lessons and the PPO configuration. Initial learning rate: 0.00003. Buffer: 1,024 experiences. Mini-batch: 128. Training budget: 80 million steps. The original run used weights from a previous near-cube lifting policy. The init_path entry documents that dependency; the weights are excluded from this methodology package.
- Assets/Scripts/UR3eAgent.cs defines observations, discrete actions, starting poses, reward terms and the physical tests for grasping, lifting, carrying and placement. Some stage IDs reuse the same underlying skill with different start poses or thresholds. Use the YAML order for slide numbering.
- Assets/Scenes/DynamicPickupTraining_PhysicalCurriculum.unity stores the actual component settings and reward weights used by Unity. Check these Inspector values when describing the run because they can override defaults in the C# source.
- train_physical_curriculum.py reads physical outcomes, maintains the rolling window and saves the model at lesson transitions. The promotion metric is physical success, even though the ML-Agents YAML criterion is named reward.

A presentation can follow the same order: task and environment, observations and actions, PPO and rewards, then curriculum and promotion criteria.
