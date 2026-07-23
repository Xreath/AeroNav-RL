"""
Unit / Sanity test for UAVNavigationEnv (Milestone 1 acceptance criteria)
"""

import numpy as np
from envs.uav_navigation_env import UAVNavigationEnv


def test_uav_env_initialization():
    env = UAVNavigationEnv()
    assert env.action_space.shape == (2,)
    assert env.observation_space.shape == (16,)  # 4 + 12 rays
    print("✓ UAVNavigationEnv Action & Observation spaces verified.")


def test_uav_env_reset_and_step():
    env = UAVNavigationEnv()
    obs, info = env.reset(seed=42)

    assert obs.shape == (16,)
    assert np.all((obs >= -1.0) & (obs <= 1.0))
    assert "dist_to_target" in info

    # Take 10 steps with random actions
    for step in range(10):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        assert obs.shape == (16,)
        assert isinstance(reward, float)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        if terminated or truncated:
            break

    print("✓ UAVNavigationEnv reset() and step() executed successfully.")


def test_sb3_env_checker():
    from stable_baselines3.common.env_checker import check_env
    env = UAVNavigationEnv()
    check_env(env)
    print("✓ Stable-Baselines3 check_env passed successfully.")


if __name__ == "__main__":
    test_uav_env_initialization()
    test_uav_env_reset_and_step()
    test_sb3_env_checker()
    print("All environment sanity checks passed!")
