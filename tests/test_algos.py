"""Tests for the algorithm registry shared by train/evaluate/render scripts."""

import numpy as np
import pytest

from envs.uav_navigation_env import UAVNavigationEnv


def test_resolve_algo_returns_classes():
    from sb3_contrib import RecurrentPPO
    from stable_baselines3 import PPO, SAC

    from algos import resolve_algo

    assert resolve_algo("PPO") is PPO
    assert resolve_algo("ppo") is PPO
    assert resolve_algo("RecurrentPPO") is RecurrentPPO
    assert resolve_algo("SAC") is SAC


def test_resolve_algo_rejects_unknown():
    from algos import resolve_algo

    with pytest.raises(ValueError, match="Unknown algo"):
        resolve_algo("DQN")


def test_recurrent_ppo_trains_and_predicts_on_env():
    """RecurrentPPO must train on the env and run a stateful predict loop —
    the same loop evaluate.py and render_demo.py use for both algos."""
    from sb3_contrib import RecurrentPPO

    env = UAVNavigationEnv(num_obstacles=2)
    model = RecurrentPPO("MlpLstmPolicy", env, n_steps=32, batch_size=32,
                         n_epochs=1, verbose=0)
    model.learn(total_timesteps=64)

    obs, _ = env.reset(seed=0)
    state = None
    episode_start = np.ones((1,), dtype=bool)
    for _ in range(5):
        action, state = model.predict(
            obs, state=state, episode_start=episode_start, deterministic=True
        )
        obs, _, terminated, truncated, _ = env.step(action)
        episode_start = np.array([terminated or truncated])
        if terminated or truncated:
            break
    assert state is not None  # LSTM state is threaded through the loop
