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


def test_reward_params_configurable():
    env = UAVNavigationEnv(
        progress_reward_scale=2.0,
        proximity_penalty_scale=1.0,
        proximity_threshold=6.0,
        step_penalty=0.2,
    )
    assert env.progress_reward_scale == 2.0
    assert env.proximity_penalty_scale == 1.0
    assert env.proximity_threshold == 6.0
    assert env.step_penalty == 0.2


def test_default_reward_discourages_obstacle_skimming():
    """Max proximity penalty at contact must exceed max per-step progress
    reward, so skimming an obstacle at full speed is net-negative."""
    env = UAVNavigationEnv()
    max_progress = env.progress_reward_scale * env.max_speed * env.dt
    max_proximity_pen = env.proximity_penalty_scale * env.proximity_threshold
    assert max_proximity_pen > max_progress


def test_proximity_penalty_in_reward():
    """A stationary agent 1 unit from an obstacle surface pays the
    proximity penalty."""
    env = UAVNavigationEnv(num_obstacles=1)
    env.reset(seed=0)

    center, radius = env.obstacles[0]
    env.agent_pos = (center + np.array([radius + 1.0, 0.0])).astype(np.float32)
    env.agent_vel = np.zeros(2, dtype=np.float32)
    env.target_pos = np.array([90.0, 90.0], dtype=np.float32)
    env.prev_dist_to_target = float(np.linalg.norm(env.target_pos - env.agent_pos))

    _, reward, _, _, _ = env.step(np.zeros(2, dtype=np.float32))

    # ~zero progress, so reward ≈ -step_penalty - proximity_penalty
    expected_proximity_pen = env.proximity_penalty_scale * (env.proximity_threshold - 1.0)
    assert reward < -0.5 * expected_proximity_pen


if __name__ == "__main__":
    test_uav_env_initialization()
    test_uav_env_reset_and_step()
    test_sb3_env_checker()
    print("All environment sanity checks passed!")
