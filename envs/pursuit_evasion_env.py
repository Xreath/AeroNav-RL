"""PettingZoo Parallel Environment for 2-agent pursuit-evasion.

One pursuer (blue) tries to catch one evader (red) in the same 2D
obstacle-rich world used by the single-agent ``UAVNavigationEnv``.
Both agents share identical physics (point-mass kinematics with drag)
and LiDAR-based observation spaces.

The evader can be:
  * ``heuristic`` — runs away from the pursuer using a simple rule
  * ``learned``   — controlled by an external policy (for self-play)
"""

from __future__ import annotations

import functools
import math
from typing import Any, Dict, List, Optional, Tuple

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from pettingzoo import ParallelEnv


class PursuitEvasionEnv(ParallelEnv):
    """2-agent pursuit-evasion on a 2D continuous world with obstacles.

    Implements the PettingZoo *Parallel API* — both agents act
    simultaneously each step.
    """

    metadata = {
        "render_modes": ["rgb_array"],
        "name": "pursuit_evasion_v0",
        "is_parallelizable": True,
    }

    def __init__(
        self,
        world_size: float = 100.0,
        max_steps: int = 500,
        num_lidar_rays: int = 12,
        max_lidar_dist: float = 30.0,
        agent_radius: float = 1.5,
        capture_radius: float = 3.0,
        max_speed: float = 5.0,
        max_accel: float = 2.0,
        dt: float = 0.1,
        drag: float = 0.1,
        num_obstacles: int = 5,
        obstacle_min_radius: float = 3.0,
        obstacle_max_radius: float = 8.0,
        # Reward weights
        pursuer_progress_scale: float = 3.0,
        pursuer_proximity_bonus_scale: float = 1.0,
        pursuer_proximity_threshold: float = 10.0,
        evader_distance_scale: float = 2.0,
        evader_survival_reward: float = 0.2,
        step_penalty: float = 0.1,
        capture_reward: float = 100.0,
        collision_penalty: float = 100.0,
        escape_reward: float = 100.0,
        # Evader mode
        evader_mode: str = "learned",  # "heuristic" | "learned"
        render_mode: Optional[str] = None,
    ):
        super().__init__()

        # World parameters
        self.world_size = world_size
        self.max_steps = max_steps
        self.num_lidar_rays = num_lidar_rays
        self.max_lidar_dist = max_lidar_dist
        self.agent_radius = agent_radius
        self.capture_radius = capture_radius
        self.max_speed = max_speed
        self.max_accel = max_accel
        self.dt = dt
        self.drag = drag
        self.num_obstacles = num_obstacles
        self.obstacle_min_radius = obstacle_min_radius
        self.obstacle_max_radius = obstacle_max_radius

        # Reward weights
        self.pursuer_progress_scale = pursuer_progress_scale
        self.pursuer_proximity_bonus_scale = pursuer_proximity_bonus_scale
        self.pursuer_proximity_threshold = pursuer_proximity_threshold
        self.evader_distance_scale = evader_distance_scale
        self.evader_survival_reward = evader_survival_reward
        self.step_penalty = step_penalty
        self.capture_reward = capture_reward
        self.collision_penalty = collision_penalty
        self.escape_reward = escape_reward

        self.evader_mode = evader_mode
        self.render_mode = render_mode

        # PettingZoo required attributes
        self.possible_agents = ["pursuer_0", "evader_0"]
        self.agents = list(self.possible_agents)

        # Obs: [rel_opponent(2) + vel(2) + lidar(N) + opp_rel_pos(2) + opp_rel_vel(2)]
        self._obs_dim = 4 + self.num_lidar_rays + 4  # 20 for 12 rays

        # State per agent: position, velocity
        self._positions: Dict[str, np.ndarray] = {}
        self._velocities: Dict[str, np.ndarray] = {}
        self._prev_dist: float = 0.0
        self.current_step: int = 0
        self.obstacles: List[Tuple[np.ndarray, float]] = []

        # RNG (set in reset via seed)
        self._np_random: Optional[np.random.Generator] = None

    # ------------------------------------------------------------------
    # PettingZoo Parallel API — required properties / methods
    # ------------------------------------------------------------------

    @functools.lru_cache(maxsize=None)
    def observation_space(self, agent: str) -> spaces.Space:
        return spaces.Box(low=-1.0, high=1.0, shape=(self._obs_dim,), dtype=np.float32)

    @functools.lru_cache(maxsize=None)
    def action_space(self, agent: str) -> spaces.Space:
        return spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Dict]]:
        if seed is not None:
            self._np_random = np.random.default_rng(seed)
        elif self._np_random is None:
            self._np_random = np.random.default_rng()

        self.agents = list(self.possible_agents)
        self.current_step = 0

        # Generate obstacles
        self._generate_obstacles()

        # Spawn agents — at least 30 units apart
        self._positions["pursuer_0"] = self._sample_valid_pos()
        while True:
            candidate = self._sample_valid_pos()
            if np.linalg.norm(candidate - self._positions["pursuer_0"]) >= 30.0:
                self._positions["evader_0"] = candidate
                break

        for agent in self.possible_agents:
            self._velocities[agent] = np.zeros(2, dtype=np.float32)

        self._prev_dist = float(
            np.linalg.norm(
                self._positions["pursuer_0"] - self._positions["evader_0"]
            )
        )

        observations = {agent: self._get_obs(agent) for agent in self.agents}
        infos = {agent: {} for agent in self.agents}
        return observations, infos

    def step(
        self, actions: Dict[str, np.ndarray]
    ) -> Tuple[
        Dict[str, np.ndarray],
        Dict[str, float],
        Dict[str, bool],
        Dict[str, bool],
        Dict[str, Dict],
    ]:
        self.current_step += 1

        # If evader is heuristic, override its action
        if self.evader_mode == "heuristic" and "evader_0" in self.agents:
            actions = dict(actions)  # copy to avoid mutating caller's dict
            actions["evader_0"] = self._heuristic_evader_action()

        # 1. Update physics for each agent
        collisions: Dict[str, bool] = {}
        for agent in self.agents:
            if agent not in actions:
                continue
            accel = np.clip(actions[agent], -1.0, 1.0) * self.max_accel
            vel = self._velocities[agent]
            vel = vel + accel * self.dt - self.drag * vel * self.dt
            speed = np.linalg.norm(vel)
            if speed > self.max_speed:
                vel = (vel / speed) * self.max_speed
            self._velocities[agent] = vel
            self._positions[agent] = self._positions[agent] + vel * self.dt

            collisions[agent] = (
                self._check_obstacle_collision(agent)
                or self._check_out_of_bounds(agent)
            )

        # 2. Compute inter-agent distance
        dist = float(
            np.linalg.norm(
                self._positions["pursuer_0"] - self._positions["evader_0"]
            )
        )
        captured = dist < self.capture_radius
        timed_out = self.current_step >= self.max_steps

        # 3. Compute rewards
        rewards: Dict[str, float] = {}
        terminations: Dict[str, bool] = {}
        truncations: Dict[str, bool] = {}

        for agent in self.agents:
            if collisions.get(agent, False):
                rewards[agent] = -self.collision_penalty
                terminations[agent] = True
                truncations[agent] = False
            elif captured:
                if agent == "pursuer_0":
                    rewards[agent] = self.capture_reward
                else:
                    rewards[agent] = -self.capture_reward
                terminations[agent] = True
                truncations[agent] = False
            elif timed_out:
                if agent == "evader_0":
                    rewards[agent] = self.escape_reward
                else:
                    rewards[agent] = -self.step_penalty
                terminations[agent] = False
                truncations[agent] = True
            else:
                rewards[agent] = self._step_reward(agent, dist)
                terminations[agent] = False
                truncations[agent] = False

        self._prev_dist = dist

        # If any agent terminated/truncated, the episode is over for all
        any_done = any(terminations.values()) or any(truncations.values())
        if any_done:
            for agent in self.agents:
                if not terminations[agent] and not truncations[agent]:
                    # The partner's collision/capture ends the episode for both
                    terminations[agent] = any(terminations.values())
                    truncations[agent] = any(truncations.values()) and not terminations[agent]

        observations = {agent: self._get_obs(agent) for agent in self.agents}
        infos = {
            agent: {
                "captured": captured,
                "collision": collisions.get(agent, False),
                "dist": dist,
            }
            for agent in self.agents
        }

        # Remove terminated/truncated agents (PettingZoo convention)
        if any_done:
            self.agents = []

        return observations, rewards, terminations, truncations, infos

    # ------------------------------------------------------------------
    # Rewards
    # ------------------------------------------------------------------

    def _step_reward(self, agent: str, dist: float) -> float:
        """Non-terminal per-step reward."""
        dist_change = self._prev_dist - dist  # positive if agents got closer

        if agent == "pursuer_0":
            reward = dist_change * self.pursuer_progress_scale
            reward -= self.step_penalty
            # Proximity bonus when close to evader
            if dist < self.pursuer_proximity_threshold:
                reward += (self.pursuer_proximity_threshold - dist) * self.pursuer_proximity_bonus_scale
            # Obstacle proximity penalty (reuse single-agent idea)
            min_obs_dist = self._get_min_obstacle_dist(agent)
            if min_obs_dist < 5.0:
                reward -= (5.0 - min_obs_dist) * 0.3
        else:
            # Evader: reward for increasing distance
            reward = -dist_change * self.evader_distance_scale
            reward += self.evader_survival_reward
            # Obstacle proximity penalty
            min_obs_dist = self._get_min_obstacle_dist(agent)
            if min_obs_dist < 5.0:
                reward -= (5.0 - min_obs_dist) * 0.3

        return float(reward)

    # ------------------------------------------------------------------
    # Observations
    # ------------------------------------------------------------------

    def _get_obs(self, agent: str) -> np.ndarray:
        """Build per-agent observation vector."""
        pos = self._positions[agent]
        vel = self._velocities[agent]

        # Opponent info
        opponent = "evader_0" if agent == "pursuer_0" else "pursuer_0"
        opp_pos = self._positions[opponent]
        opp_vel = self._velocities[opponent]

        # Relative opponent offset
        rel_opp = np.clip((opp_pos - pos) / self.world_size, -1.0, 1.0)

        # Normalised velocity
        norm_vel = np.clip(vel / self.max_speed, -1.0, 1.0)

        # LiDAR (detects obstacles, walls, AND the other agent)
        lidar = self._compute_lidar(agent)
        norm_lidar = np.clip(
            (lidar / self.max_lidar_dist) * 2.0 - 1.0, -1.0, 1.0
        )

        # Opponent relative position & velocity (explicit channels)
        opp_rel_pos = np.clip((opp_pos - pos) / self.world_size, -1.0, 1.0)
        opp_rel_vel = np.clip((opp_vel - vel) / self.max_speed, -1.0, 1.0)

        return np.concatenate(
            [rel_opp, norm_vel, norm_lidar, opp_rel_pos, opp_rel_vel],
            dtype=np.float32,
        )

    # ------------------------------------------------------------------
    # LiDAR (adapted from UAVNavigationEnv — also detects the opponent)
    # ------------------------------------------------------------------

    def _compute_lidar(self, agent: str) -> np.ndarray:
        pos = self._positions[agent]
        opponent = "evader_0" if agent == "pursuer_0" else "pursuer_0"
        opp_pos = self._positions[opponent]

        readings = np.full(self.num_lidar_rays, self.max_lidar_dist, dtype=np.float32)
        angles = np.linspace(0, 2 * np.pi, self.num_lidar_rays, endpoint=False)

        for i, angle in enumerate(angles):
            ray_dir = np.array([math.cos(angle), math.sin(angle)], dtype=np.float32)
            ray_dist = self.max_lidar_dist

            # Boundary intersection
            if ray_dir[0] > 0:
                ray_dist = min(ray_dist, (self.world_size - pos[0]) / ray_dir[0])
            elif ray_dir[0] < 0:
                ray_dist = min(ray_dist, -pos[0] / ray_dir[0])
            if ray_dir[1] > 0:
                ray_dist = min(ray_dist, (self.world_size - pos[1]) / ray_dir[1])
            elif ray_dir[1] < 0:
                ray_dist = min(ray_dist, -pos[1] / ray_dir[1])

            # Obstacles
            for center, radius in self.obstacles:
                d = self._ray_circle_intersection(pos, ray_dir, center, radius)
                if d is not None:
                    ray_dist = min(ray_dist, d)

            # Other agent (modelled as a circle with agent_radius)
            d_opp = self._ray_circle_intersection(
                pos, ray_dir, opp_pos, self.agent_radius
            )
            if d_opp is not None:
                ray_dist = min(ray_dist, d_opp)

            readings[i] = max(0.0, ray_dist)

        return readings

    # ------------------------------------------------------------------
    # Heuristic evader
    # ------------------------------------------------------------------

    def _heuristic_evader_action(self) -> np.ndarray:
        """Simple flee rule: accelerate directly away from the pursuer."""
        evader_pos = self._positions["evader_0"]
        pursuer_pos = self._positions["pursuer_0"]
        diff = evader_pos - pursuer_pos
        dist = np.linalg.norm(diff)
        if dist < 1e-6:
            # Random direction if exactly on top
            angle = self._np_random.uniform(0, 2 * np.pi)
            return np.array([math.cos(angle), math.sin(angle)], dtype=np.float32)
        direction = diff / dist

        # Add obstacle avoidance: steer away from nearest obstacle
        min_obs_dist = float("inf")
        nearest_obs_dir = np.zeros(2, dtype=np.float32)
        for center, radius in self.obstacles:
            d = float(np.linalg.norm(evader_pos - center)) - radius
            if d < min_obs_dist:
                min_obs_dist = d
                nearest_obs_dir = evader_pos - center

        if min_obs_dist < 8.0 and np.linalg.norm(nearest_obs_dir) > 1e-6:
            obs_avoid = nearest_obs_dir / np.linalg.norm(nearest_obs_dir)
            # Blend: stronger obstacle avoidance when closer
            blend = max(0.0, 1.0 - min_obs_dist / 8.0)
            direction = (1.0 - blend) * direction + blend * obs_avoid
            norm = np.linalg.norm(direction)
            if norm > 1e-6:
                direction = direction / norm

        return np.clip(direction, -1.0, 1.0).astype(np.float32)

    # ------------------------------------------------------------------
    # Physics helpers (shared with UAVNavigationEnv design)
    # ------------------------------------------------------------------

    @staticmethod
    def _ray_circle_intersection(
        ray_origin: np.ndarray,
        ray_dir: np.ndarray,
        circle_center: np.ndarray,
        radius: float,
    ) -> Optional[float]:
        oc = ray_origin - circle_center
        b = 2.0 * np.dot(oc, ray_dir)
        c = np.dot(oc, oc) - radius * radius
        discriminant = b * b - 4.0 * c
        if discriminant < 0:
            return None
        sqrt_disc = math.sqrt(discriminant)
        t1 = (-b - sqrt_disc) / 2.0
        t2 = (-b + sqrt_disc) / 2.0
        if t1 > 0:
            return t1
        if t2 > 0:
            return t2
        return None

    def _generate_obstacles(self) -> None:
        self.obstacles = []
        margin = 10.0
        for _ in range(self.num_obstacles):
            radius = float(
                self._np_random.uniform(self.obstacle_min_radius, self.obstacle_max_radius)
            )
            center = self._np_random.uniform(
                margin + radius, self.world_size - margin - radius, size=2
            ).astype(np.float32)
            self.obstacles.append((center, radius))

    def _sample_valid_pos(self, min_dist_to_obstacles: float = 5.0) -> np.ndarray:
        margin = 10.0
        while True:
            pos = self._np_random.uniform(
                margin, self.world_size - margin, size=2
            ).astype(np.float32)
            valid = True
            for center, radius in self.obstacles:
                if np.linalg.norm(pos - center) < (radius + min_dist_to_obstacles):
                    valid = False
                    break
            if valid:
                return pos

    def _check_obstacle_collision(self, agent: str) -> bool:
        pos = self._positions[agent]
        for center, radius in self.obstacles:
            if np.linalg.norm(pos - center) < (radius + self.agent_radius):
                return True
        return False

    def _check_out_of_bounds(self, agent: str) -> bool:
        pos = self._positions[agent]
        r = self.agent_radius
        return bool(
            pos[0] - r < 0
            or pos[0] + r > self.world_size
            or pos[1] - r < 0
            or pos[1] + r > self.world_size
        )

    def _get_min_obstacle_dist(self, agent: str) -> float:
        pos = self._positions[agent]
        min_d = float("inf")
        for center, radius in self.obstacles:
            d = float(np.linalg.norm(pos - center)) - radius
            min_d = min(min_d, d)
        return max(0.0, min_d)

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def render(self):
        if self.render_mode != "rgb_array":
            return None

        import matplotlib.pyplot as plt
        import matplotlib.patches as patches
        from matplotlib.backends.backend_agg import FigureCanvasAgg

        if not hasattr(self, "_fig"):
            self._fig, self._ax = plt.subplots(figsize=(6, 6), dpi=100)
            self._canvas = FigureCanvasAgg(self._fig)

        self._ax.clear()
        self._ax.set_xlim(0, self.world_size)
        self._ax.set_ylim(0, self.world_size)
        self._ax.set_aspect("equal")

        # Obstacles
        for center, radius in self.obstacles:
            circ = patches.Circle(center, radius, color="gray", alpha=0.4)
            self._ax.add_patch(circ)

        # Capture zone (dashed circle around pursuer)
        if "pursuer_0" in self._positions:
            cap_zone = patches.Circle(
                self._positions["pursuer_0"],
                self.capture_radius,
                fill=False,
                linestyle="--",
                edgecolor="blue",
                alpha=0.3,
            )
            self._ax.add_patch(cap_zone)

        # Agents
        colors = {"pursuer_0": "blue", "evader_0": "red"}
        labels = {"pursuer_0": "P", "evader_0": "E"}
        for agent_name in self.possible_agents:
            if agent_name not in self._positions:
                continue
            pos = self._positions[agent_name]
            color = colors[agent_name]

            # Agent body
            circ = patches.Circle(pos, self.agent_radius, color=color, alpha=0.8)
            self._ax.add_patch(circ)
            self._ax.text(
                pos[0], pos[1], labels[agent_name],
                ha="center", va="center", color="white", fontsize=8, fontweight="bold",
            )

            # LiDAR rays
            lidar = self._compute_lidar(agent_name)
            angles = np.linspace(0, 2 * np.pi, self.num_lidar_rays, endpoint=False)
            ray_color = "lightblue" if agent_name == "pursuer_0" else "lightsalmon"
            for angle, dist in zip(angles, lidar):
                end = pos + np.array([math.cos(angle), math.sin(angle)]) * dist
                self._ax.plot(
                    [pos[0], end[0]], [pos[1], end[1]],
                    color=ray_color, alpha=0.25, linewidth=0.8,
                )

        dist = np.linalg.norm(
            self._positions.get("pursuer_0", np.zeros(2))
            - self._positions.get("evader_0", np.zeros(2))
        )
        self._ax.set_title(
            f"Step: {self.current_step}  |  Dist: {dist:.1f}", fontsize=10
        )

        self._canvas.draw()
        img = np.array(self._canvas.buffer_rgba())
        return img[:, :, :3]

    def close(self):
        if hasattr(self, "_fig"):
            import matplotlib.pyplot as plt
            plt.close(self._fig)
            del self._fig
