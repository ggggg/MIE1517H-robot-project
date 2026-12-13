import json
import shutil
import sys
from collections import deque
from pathlib import Path

from mlagents.trainers import learn
from mlagents.trainers.policy.checkpoint_manager import ModelCheckpointManager
from mlagents.trainers.training_status import GlobalTrainingStatus, StatusType
from mlagents_envs.logging_util import get_logger

BEHAVIOR = "UR3eArmGripper"
PARAMETER = "physical_lesson"
WINDOW_SIZE = 100
MIN_SUCCESSES = 80
TRANSPORT_LESSON = 5
STATE_NAME = "physical-curriculum-resume.json"
LOGGER = get_logger(__name__)


class PhysicalResults:
    def __init__(self):
        self.outcomes = deque(maxlen=WINDOW_SIZE)

    def add_steps(self, steps, lesson):
        key = f"Curriculum/Physical Success/{lesson}"
        for step in steps:
            for value, _ in step.environment_stats.get(key, ()):
                if value not in (0.0, 1.0):
                    raise ValueError(f"Expected binary physical outcome, got {value}")
                self.outcomes.append(int(value))

    @property
    def ready(self):
        return len(self.outcomes) == WINDOW_SIZE and sum(self.outcomes) >= MIN_SUCCESSES


def read_resume_state(run_path):
    state = json.loads((run_path / STATE_NAME).read_text(encoding="utf-8"))
    checkpoint = (run_path / state["checkpoint"]).resolve()
    if not checkpoint.is_relative_to(run_path.resolve()) or not checkpoint.is_file():
        raise ValueError(f"Invalid curriculum checkpoint: {checkpoint}")
    if not checkpoint.name.endswith(f'-{state["step"]}.pt'):
        raise ValueError("Curriculum state and checkpoint step differ.")
    return state, checkpoint


class PhysicalEnvironmentManager(learn.SubprocessEnvManager):
    results = None
    parameter_manager = None

    def process_steps(self, new_step_infos):
        lesson_value = active_lesson_value(self.parameter_manager)
        self.results.add_steps(new_step_infos, lesson_value)
        return super().process_steps(new_step_infos)


def active_lesson_value(parameter_manager):
    return int(parameter_manager.get_current_samplers()[PARAMETER].value)


class PhysicalCurriculumController(learn.TrainerController):
    restored_lesson = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.results = PhysicalResults()
        self.saved_pair = None
        self.curriculum_complete = False
        if self.restored_lesson is not None:
            GlobalTrainingStatus.set_parameter_state(
                PARAMETER, StatusType.LESSON_NUM, self.restored_lesson
            )

    def start_learning(self, env_manager):
        env_manager.results = self.results
        env_manager.parameter_manager = self.param_manager
        super().start_learning(env_manager)

    def _not_done_training(self):
        return not self.curriculum_complete and super()._not_done_training()

    def advance(self, env_manager):
        step_count = super().advance(env_manager)
        trainer = self.trainers.get(BEHAVIOR)
        if trainer is not None and self.results.outcomes:
            count = len(self.results.outcomes)
            trainer.stats_reporter.set_stat("Curriculum/Window Episodes", count)
            trainer.stats_reporter.set_stat("Curriculum/Window Success Rate", sum(self.results.outcomes) / count)
        self.save_resume_pair()
        return step_count

    def reset_env_if_ready(self, env):
        if self.curriculum_complete or not self.results.ready or BEHAVIOR not in self.trainers:
            return

        trainer = self.trainers[BEHAVIOR]
        lesson_value = active_lesson_value(self.param_manager)
        if lesson_value == TRANSPORT_LESSON:
            self.curriculum_complete = True
            LOGGER.info(
                "Transport lesson passed at step %d: %d/%d successful episodes. Saving the final model.",
                trainer.get_step, sum(self.results.outcomes), WINDOW_SIZE,
            )
            return

        updated, requires_reset = self.param_manager.update_lessons(
            {BEHAVIOR: int(trainer.get_step)},
            {BEHAVIOR: int(trainer.get_max_steps)},
            {BEHAVIOR: list(self.results.outcomes)},
        )
        if not updated:
            return

        successes = sum(self.results.outcomes)
        LOGGER.info("Physical lesson passed: %d/%d.", successes, WINDOW_SIZE)
        self.results.outcomes.clear()
        trainer.reward_buffer.clear()
        checkpoints = ModelCheckpointManager.get_checkpoints(BEHAVIOR)
        if not checkpoints or checkpoints[-1]["steps"] != trainer.get_step:
            self._save_models()
        else:
            self.save_resume_pair()
        self.retain_best_checkpoint(ModelCheckpointManager.get_checkpoints(BEHAVIOR)[-1], lesson_value, successes)
        if requires_reset:
            self._reset_env(env)
            self.end_trainer_episodes()
        else:
            env.set_env_parameters(self.param_manager.get_current_samplers())

    def _save_models(self):
        super()._save_models()
        self.save_resume_pair()

    def save_resume_pair(self):
        checkpoints = ModelCheckpointManager.get_checkpoints(BEHAVIOR)
        if not checkpoints:
            return
        entry = checkpoints[-1]
        lesson = self.param_manager.get_current_lesson_number()[PARAMETER]
        pair = (entry["steps"], lesson, self.curriculum_complete)
        if pair == self.saved_pair:
            return
        run_path = Path(self.output_path).resolve()
        model = next(Path(path).resolve() for path in entry["auxillary_file_paths"] if path.endswith(".pt"))
        state = {
            "checkpoint": model.relative_to(run_path).as_posix(),
            "step": pair[0],
            "lesson": lesson,
            "lesson_value": active_lesson_value(self.param_manager),
        }
        if self.curriculum_complete:
            state["curriculum_complete"] = True
            state["successful_episodes"] = sum(self.results.outcomes)
            state["window_episodes"] = len(self.results.outcomes)
        pending = run_path / (STATE_NAME + ".tmp")
        pending.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
        pending.replace(run_path / STATE_NAME)
        self.saved_pair = pair
        LOGGER.info("Curriculum checkpoint: step %d, lesson %d, window %d/%d.",
                    pair[0], lesson, sum(self.results.outcomes), len(self.results.outcomes))
        if len(self.results.outcomes) == WINDOW_SIZE:
            self.retain_best_checkpoint(entry, state["lesson_value"], sum(self.results.outcomes))

    def retain_best_checkpoint(self, entry, lesson_value, successes):
        directory = Path(self.output_path) / "best-checkpoints" / f"lesson-{lesson_value}"
        manifest = directory / "best.json"
        if manifest.is_file() and json.loads(manifest.read_text(encoding="utf-8"))["successful_episodes"] >= successes:
            return

        directory.mkdir(parents=True, exist_ok=True)
        paths = [Path(entry["file_path"])]
        paths.extend(Path(path) for path in entry["auxillary_file_paths"] if path.endswith(".pt"))
        for source in paths:
            target = directory / source.name
            temporary = target.with_suffix(target.suffix + ".tmp")
            shutil.copy2(source, temporary)
            temporary.replace(target)
        state = {
            "step": entry["steps"],
            "lesson_value": lesson_value,
            "successful_episodes": successes,
            "window_episodes": WINDOW_SIZE,
            "files": [path.name for path in paths],
        }
        pending = manifest.with_suffix(".tmp")
        pending.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
        pending.replace(manifest)


def main():
    options = learn.parse_command_line(sys.argv[1:])
    lessons = options.environment_parameters[PARAMETER].curriculum
    if list(options.behaviors) != [BEHAVIOR] or options.checkpoint_settings.inference:
        raise ValueError("Use one training behavior with the physical curriculum.")
    if options.behaviors[BEHAVIOR].threaded:
        raise ValueError("The physical curriculum requires synchronous PPO training.")
    lesson_values = [lesson.value.value for lesson in lessons]
    if (len(set(lesson_values)) != len(lesson_values)
            or any(value != int(value) for value in lesson_values)
            or lesson_values[-1] != TRANSPORT_LESSON):
        raise ValueError("Use distinct integer lesson values and end with the transport lesson.")
    for index, lesson in enumerate(lessons):
        if index == len(lessons) - 1:
            break
        criterion = lesson.completion_criteria
        if (
            criterion is None or criterion.behavior != BEHAVIOR
            or criterion.min_lesson_length != WINDOW_SIZE or criterion.signal_smoothing
            or criterion.measure.value != "reward"
            or not (MIN_SUCCESSES - 1) / WINDOW_SIZE < criterion.threshold < MIN_SUCCESSES / WINDOW_SIZE
        ):
            raise ValueError("Promotion gates must represent 80 physical successes out of 100.")

    if options.checkpoint_settings.resume:
        state, checkpoint = read_resume_state(Path(options.checkpoint_settings.write_path))
        if not 0 <= state["lesson"] < len(lessons):
            raise ValueError("The saved curriculum lesson is out of range.")
        if state.get("lesson_value", state["lesson"]) != lesson_values[state["lesson"]]:
            raise ValueError("The saved lesson differs from this curriculum. Use its original configuration.")
        if state.get("curriculum_complete"):
            print(f"Curriculum already completed at step {state['step']}: {checkpoint}", flush=True)
            return
        options.behaviors[BEHAVIOR].init_path = str(checkpoint)
        PhysicalCurriculumController.restored_lesson = state["lesson"]
        print(f"Resume: step {state['step']}, lesson {state['lesson']}, {checkpoint}", flush=True)

    learn.TrainerController = PhysicalCurriculumController
    learn.SubprocessEnvManager = PhysicalEnvironmentManager
    learn.run_cli(options)


if __name__ == "__main__":
    main()
