"""Tests for the obstacle-count curriculum used during PPO training."""

import numpy as np

from envs.uav_navigation_env import UAVNavigationEnv


def test_stage_for_timestep():
    from curriculum import stage_for_timestep

    schedule = [(0, 0), (300, 2), (800, 5)]
    assert stage_for_timestep(schedule, 0) == 0
    assert stage_for_timestep(schedule, 299) == 0
    assert stage_for_timestep(schedule, 300) == 2
    assert stage_for_timestep(schedule, 799) == 2
    assert stage_for_timestep(schedule, 800) == 5
    assert stage_for_timestep(schedule, 10_000) == 5


def test_curriculum_callback_applies_schedule():
    """A short PPO run with a curriculum ends at the last stage's
    obstacle count, and the env regenerates obstacles accordingly."""
    from stable_baselines3 import PPO
    from curriculum import CurriculumCallback

    env = UAVNavigationEnv(num_obstacles=5)
    model = PPO("MlpPolicy", env, n_steps=64, batch_size=64, n_epochs=1, verbose=0)
    callback = CurriculumCallback({0: 1, 128: 3})

    model.learn(total_timesteps=256, callback=callback)

    inner_env = model.env.envs[0].unwrapped
    assert inner_env.num_obstacles == 3
    inner_env.reset(seed=0)
    assert len(inner_env.obstacles) == 3
