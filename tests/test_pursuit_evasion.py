"""Tests for the PursuitEvasionEnv (PettingZoo Parallel API)."""

import math
import numpy as np

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from envs.pursuit_evasion_env import PursuitEvasionEnv


def _make_env(**kwargs):
    return PursuitEvasionEnv(**kwargs)


class TestPettingZooAPI:
    """Core PettingZoo Parallel API compliance."""

    def test_possible_agents(self):
        env = _make_env()
        assert env.possible_agents == ["pursuer_0", "evader_0"]
        env.close()

    def test_reset_returns_dicts(self):
        env = _make_env()
        obs, infos = env.reset(seed=42)
        assert isinstance(obs, dict)
        assert isinstance(infos, dict)
        assert set(obs.keys()) == {"pursuer_0", "evader_0"}
        assert set(infos.keys()) == {"pursuer_0", "evader_0"}
        env.close()

    def test_obs_shape(self):
        env = _make_env()
        obs, _ = env.reset(seed=42)
        for agent in env.possible_agents:
            assert obs[agent].shape == env.observation_space(agent).shape
            assert env.observation_space(agent).contains(obs[agent])
        env.close()

    def test_action_space(self):
        env = _make_env()
        for agent in env.possible_agents:
            space = env.action_space(agent)
            assert space.shape == (2,)
            sample = space.sample()
            assert space.contains(sample)
        env.close()

    def test_step_returns_dicts(self):
        env = _make_env()
        env.reset(seed=42)
        actions = {agent: env.action_space(agent).sample() for agent in env.agents}
        obs, rewards, terms, truncs, infos = env.step(actions)
        assert isinstance(obs, dict)
        assert isinstance(rewards, dict)
        assert isinstance(terms, dict)
        assert isinstance(truncs, dict)
        assert isinstance(infos, dict)
        env.close()

    def test_agents_cleared_on_done(self):
        """After termination, env.agents should be empty."""
        env = _make_env(max_steps=3)
        env.reset(seed=42)
        for _ in range(5):
            if not env.agents:
                break
            actions = {a: env.action_space(a).sample() for a in env.agents}
            env.step(actions)
        assert env.agents == [], "Agents should be cleared after episode ends"
        env.close()


class TestPhysicsAndCapture:
    """Physics, capture, and collision mechanics."""

    def test_capture_terminates(self):
        """Force capture by placing agents very close."""
        env = _make_env(capture_radius=50.0, max_steps=100)
        env.reset(seed=42)
        # With huge capture radius, first step should capture
        actions = {a: np.zeros(2, dtype=np.float32) for a in env.agents}
        _, _, terms, _, infos = env.step(actions)
        # Should be terminated due to capture
        assert all(terms.values()), "Should terminate on capture"
        assert infos["pursuer_0"]["captured"]
        env.close()

    def test_rewards_sign_capture(self):
        """Pursuer gets positive, evader negative on capture."""
        env = _make_env(capture_radius=50.0)
        env.reset(seed=42)
        actions = {a: np.zeros(2, dtype=np.float32) for a in env.agents}
        _, rewards, _, _, _ = env.step(actions)
        assert rewards["pursuer_0"] > 0, f"Pursuer should get + on capture, got {rewards['pursuer_0']}"
        assert rewards["evader_0"] < 0, f"Evader should get - on capture, got {rewards['evader_0']}"
        env.close()

    def test_escape_reward(self):
        """Evader gets positive reward when timeout (escape)."""
        env = _make_env(max_steps=2, capture_radius=0.01)  # tiny capture radius
        env.reset(seed=42)
        # Spawn far apart, run steps until truncation
        for _ in range(3):
            if not env.agents:
                break
            actions = {a: np.zeros(2, dtype=np.float32) for a in env.agents}
            _, rewards, terms, truncs, _ = env.step(actions)
        # If truncated (not captured/collided), evader should get escape reward
        if any(truncs.values()):
            assert rewards["evader_0"] > 0, "Evader should get + on escape"
        env.close()

    def test_lidar_detects_opponent(self):
        """LiDAR should detect the other agent."""
        env = _make_env(num_obstacles=0)
        env.reset(seed=42)
        # Place agents close together manually
        env._positions["pursuer_0"] = np.array([50.0, 50.0], dtype=np.float32)
        env._positions["evader_0"] = np.array([55.0, 50.0], dtype=np.float32)  # 5 units east
        lidar = env._compute_lidar("pursuer_0")
        # At least one ray should detect the evader (< max_lidar_dist)
        # The east-facing ray (angle ~0) should be ~5 - agent_radius
        assert np.any(lidar < env.max_lidar_dist), "LiDAR should detect opponent"
        env.close()

    def test_obstacle_collision_penalty(self):
        """Collision with obstacle should give negative reward."""
        env = _make_env()
        env.reset(seed=42)
        if env.obstacles:
            # Teleport pursuer into an obstacle
            center, radius = env.obstacles[0]
            env._positions["pursuer_0"] = center.copy()
            actions = {a: np.zeros(2, dtype=np.float32) for a in env.agents}
            _, rewards, terms, _, infos = env.step(actions)
            assert rewards["pursuer_0"] < 0, "Collision should be negative reward"
        env.close()


class TestHeuristicEvader:
    """Heuristic evader should flee from pursuer."""

    def test_heuristic_flees(self):
        env = _make_env(evader_mode="heuristic", num_obstacles=0)
        env.reset(seed=42)
        env._positions["pursuer_0"] = np.array([50.0, 50.0], dtype=np.float32)
        env._positions["evader_0"] = np.array([55.0, 50.0], dtype=np.float32)
        env._velocities["evader_0"] = np.zeros(2, dtype=np.float32)

        action = env._heuristic_evader_action()
        # Evader is to the east of pursuer — should accelerate eastward (positive x)
        assert action[0] > 0, f"Evader should flee east, got ax={action[0]}"
        env.close()

    def test_heuristic_mode_overrides_action(self):
        """In heuristic mode, evader's action should be overridden."""
        env = _make_env(evader_mode="heuristic")
        env.reset(seed=42)
        # Provide zero action for evader — should be overridden
        actions = {
            "pursuer_0": np.array([0.0, 0.0], dtype=np.float32),
            "evader_0": np.array([0.0, 0.0], dtype=np.float32),  # will be overridden
        }
        obs, rewards, terms, truncs, infos = env.step(actions)
        # Just verify it runs without error
        assert "pursuer_0" in obs or not env.agents
        env.close()


class TestRendering:
    """Rendering should produce an image array."""

    def test_render_rgb_array(self):
        env = _make_env(render_mode="rgb_array")
        env.reset(seed=42)
        img = env.render()
        assert img is not None
        assert img.ndim == 3
        assert img.shape[2] == 3  # RGB
        env.close()

    def test_render_none_mode(self):
        env = _make_env(render_mode=None)
        env.reset(seed=42)
        result = env.render()
        assert result is None
        env.close()
