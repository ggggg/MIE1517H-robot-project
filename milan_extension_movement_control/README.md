# Extension: movement control (Milan Saju Samuel)

Part of Team 12's MIE1517 project. A UR3e arm in Unity learns pick-and-place with PPO (Unity ML-Agents). It uses a 3-stage curriculum (Reach → Pick → Place) and a simplified grip: the object attaches when the gripper closes within 3 cm of it. Results on new data are 88/100 held-out test layouts (including a capsule shape never seen in training) and 47/50 validation layouts. Random actions score 0 on both.

| Path | Contents |
|---|---|
| `Assets/Scripts/Team12/PickPlaceAgent.cs` | Observations (27), actions (7), reward, curriculum stages, evaluation and CSV output |
| `Assets/Scripts/Team12/Editor/Team12SceneSetup.cs` | Unity menu **Team12**: scene setup and train / evaluate / baseline modes |
| `Assets/Scripts/Team12/AreaReplicator.cs` | Copies the scene to 12 parallel arms during training |
| `Assets/StreamingAssets/team12_eval_configs.json` | Held-out layouts: 50 validation (seed 1001), 100 test (seed 2002) |
| `Assets/Team12Models/v4_place.onnx` | Final trained policy |
| `config/` | ML-Agents PPO configs: `ur3_v3_full.yaml` (8 M steps) and `ur3_v4c_gentle.yaml` (2 M-step fine-tune) |
| `tools/make_eval_configs.py` | Regenerates the held-out layouts |
| `report_data/` | Evaluation CSVs (final policy and random baseline) and TensorBoard logs used by the report notebook |
| `figures/` | Diagrams and the test-set demo GIF |

## Reproduce

1. Install Unity 6000.6.8f1 and Python 3.10, then run `pip install mlagents==1.1.0`.
2. Clone https://github.com/Unity-Technologies/articulations-robot-demo and copy this folder's `Assets/*` into `ArmRobot/Assets/`. Put `config/` and `tools/` in the repository root.
3. In Unity, open `Assets/Scenes/ArticulationRobot.unity` and run **Team12 → 1. Set Up Scene**.
4. Train: run **Team12 → 2. Mode: Train**, then
   `mlagents-learn config/ur3_v3_full.yaml --run-id=team12_v3_full` (about 2.7 h on our laptop), then
   `mlagents-learn config/ur3_v4c_gentle.yaml --run-id=team12_v4c_gentle --initialize-from=team12_v3_full` (about 1 h). Press Play in Unity when prompted.
5. Evaluate on new data: run **Team12 → 4. Mode: Evaluate trained model on TEST set**, set the agent's Model to `v4_place` and Eval Stage to 2, then press Play. **Team12 → 7** runs the random baseline.
