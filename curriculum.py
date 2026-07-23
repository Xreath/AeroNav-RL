"""Obstacle-count curriculum for PPO training.

The training env starts with few (or zero) obstacles so the agent first
learns goal-seeking, then difficulty ramps up on a timestep schedule.
The eval env is NOT touched — it always runs the full task, so the
evaluation curve measures true task performance throughout training.
"""

from typing import Dict, List, Optional, Tuple

from stable_baselines3.common.callbacks import BaseCallback


def stage_for_timestep(schedule: List[Tuple[int, int]], timestep: int) -> int:
    """Return the obstacle count of the latest stage whose start timestep
    is <= `timestep`. `schedule` is a sorted list of (timestep, count)."""
    current = schedule[0][1]
    for start, count in schedule:
        if timestep >= start:
            current = count
        else:
            break
    return current


class CurriculumCallback(BaseCallback):
    """Sets `num_obstacles` on every training sub-env per the schedule.

    Obstacles are regenerated from `num_obstacles` on each `reset()`, so a
    stage change takes effect at the next episode boundary.
    """

    def __init__(self, schedule: Dict[int, int], verbose: int = 0):
        super().__init__(verbose)
        self.schedule = sorted(schedule.items())
        self._current_count: Optional[int] = None

    def _apply(self, count: int) -> None:
        if count == self._current_count:
            return
        for env in self.training_env.envs:
            env.unwrapped.num_obstacles = count
        self._current_count = count
        if self.verbose:
            print(f"Curriculum: num_obstacles -> {count} (timestep {self.num_timesteps})")

    def _on_training_start(self) -> None:
        self._apply(stage_for_timestep(self.schedule, self.num_timesteps))

    def _on_step(self) -> bool:
        self._apply(stage_for_timestep(self.schedule, self.num_timesteps))
        return True
