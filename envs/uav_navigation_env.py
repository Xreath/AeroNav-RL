import math
from typing import Dict, List, Optional, Tuple, Any

import gymnasium as gym
from gymnasium import spaces
import numpy as np


class UAVNavigationEnv(gym.Env):
    """
    Custom Gymnasium Environment for 2D UAV-like Autonomous Navigation.
    
    The UAV agent navigates a 2D continuous space to reach a target while
    avoiding static circular obstacles.
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 30}

    def __init__(
        self,
        world_size: float = 100.0,
        max_steps: int = 500,
        num_lidar_rays: int = 12,
        max_lidar_dist: float = 30.0,
        agent_radius: float = 1.5,
        target_radius: float = 2.0,
        max_speed: float = 5.0,
        max_accel: float = 2.0,
        dt: float = 0.1,
        drag: float = 0.1,
        num_obstacles: int = 5,
        obstacle_min_radius: float = 3.0,
        obstacle_max_radius: float = 8.0,
        progress_reward_scale: float = 4.0,
        proximity_penalty_scale: float = 0.5,
        proximity_threshold: float = 5.0,
        step_penalty: float = 0.1,
        render_mode: Optional[str] = None,
    ):
        super().__init__()

        self.world_size = world_size
        self.max_steps = max_steps
        self.num_lidar_rays = num_lidar_rays
        self.max_lidar_dist = max_lidar_dist
        self.agent_radius = agent_radius
        self.target_radius = target_radius
        self.max_speed = max_speed
        self.max_accel = max_accel
        self.dt = dt
        self.drag = drag
        self.num_obstacles = num_obstacles
        self.obstacle_min_radius = obstacle_min_radius
        self.obstacle_max_radius = obstacle_max_radius
        self.progress_reward_scale = progress_reward_scale
        self.proximity_penalty_scale = proximity_penalty_scale
        self.proximity_threshold = proximity_threshold
        self.step_penalty = step_penalty
        self.render_mode = render_mode

        # Continuous Action Space: 2D acceleration [ax, ay] in range [-1, 1]
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(2,), dtype=np.float32
        )

        # Observation Space:
        # [0:2] Relative target offset [dx, dy] normalized by world_size
        # [2:4] UAV velocity [vx, vy] normalized by max_speed
        # [4:4+N] LiDAR ray distances normalized by max_lidar_dist [0, 1]
        obs_dim = 4 + self.num_lidar_rays
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(obs_dim,), dtype=np.float32
        )

        # State Variables
        self.agent_pos = np.zeros(2, dtype=np.float32)
        self.agent_vel = np.zeros(2, dtype=np.float32)
        self.target_pos = np.zeros(2, dtype=np.float32)
        self.obstacles: List[Tuple[np.ndarray, float]] = []  # [(center, radius), ...]
        self.current_step = 0
        self.prev_dist_to_target = 0.0

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)

        self.current_step = 0
        self.agent_vel = np.zeros(2, dtype=np.float32)

        # Generate Obstacles first
        self._generate_obstacles()

        # Generate Start Position (valid, non-colliding)
        self.agent_pos = self._sample_valid_pos(min_dist_to_obstacles=self.agent_radius + 2.0)

        # Generate Target Position (valid, away from agent & obstacles)
        while True:
            target_candidate = self._sample_valid_pos(min_dist_to_obstacles=self.target_radius + 2.0)
            if np.linalg.norm(target_candidate - self.agent_pos) >= 20.0:
                self.target_pos = target_candidate
                break

        self.prev_dist_to_target = float(np.linalg.norm(self.target_pos - self.agent_pos))

        obs = self._get_obs()
        info = self._get_info()

        return obs, info

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        self.current_step += 1

        # 1. Update Physics
        accel = np.clip(action, -1.0, 1.0) * self.max_accel
        self.agent_vel = self.agent_vel + accel * self.dt - self.drag * self.agent_vel * self.dt

        # Speed limit
        speed = np.linalg.norm(self.agent_vel)
        if speed > self.max_speed:
            self.agent_vel = (self.agent_vel / speed) * self.max_speed

        self.agent_pos = self.agent_pos + self.agent_vel * self.dt

        # 2. Check Conditions
        dist_to_target = float(np.linalg.norm(self.target_pos - self.agent_pos))
        is_collision = self._check_collision()
        is_target_reached = dist_to_target < (self.target_radius + self.agent_radius)
        is_out_of_bounds = self._check_out_of_bounds()

        terminated = bool(is_target_reached or is_collision or is_out_of_bounds)
        truncated = bool(self.current_step >= self.max_steps)

        # 3. Compute Reward
        reward = self._compute_reward(
            dist_to_target=dist_to_target,
            is_target_reached=is_target_reached,
            is_collision=is_collision or is_out_of_bounds,
        )

        self.prev_dist_to_target = dist_to_target

        obs = self._get_obs()
        info = self._get_info()
        info["is_success"] = is_target_reached
        info["is_collision"] = is_collision or is_out_of_bounds

        return obs, reward, terminated, truncated, info

    def _compute_reward(
        self, dist_to_target: float, is_target_reached: bool, is_collision: bool
    ) -> float:
        if is_target_reached:
            return 100.0
        if is_collision:
            return -100.0

        # Shaping: progress reward for moving closer to target
        dist_change = self.prev_dist_to_target - dist_to_target
        reward = dist_change * self.progress_reward_scale

        # Step penalty to encourage speed
        reward -= self.step_penalty

        # Safety proximity penalty if close to obstacles
        min_obstacle_dist = self._get_min_obstacle_dist()
        if min_obstacle_dist < self.proximity_threshold:
            reward -= (self.proximity_threshold - min_obstacle_dist) * self.proximity_penalty_scale

        return float(reward)

    def _get_obs(self) -> np.ndarray:
        # Relative target offset normalized and clipped to [-1, 1]
        rel_target = np.clip(
            (self.target_pos - self.agent_pos) / self.world_size, -1.0, 1.0
        )

        # Velocity normalized and clipped to [-1, 1]
        norm_vel = np.clip(self.agent_vel / self.max_speed, -1.0, 1.0)

        # LiDAR readings normalized [0, 1] mapped to [-1, 1] range for consistency
        lidar_readings = self._compute_lidar()
        norm_lidar = np.clip(
            (lidar_readings / self.max_lidar_dist) * 2.0 - 1.0, -1.0, 1.0
        )

        return np.concatenate([rel_target, norm_vel, norm_lidar], dtype=np.float32)

    def _get_info(self) -> Dict[str, Any]:
        return {
            "dist_to_target": float(np.linalg.norm(self.target_pos - self.agent_pos)),
            "step": self.current_step,
            "agent_pos": self.agent_pos.copy(),
            "target_pos": self.target_pos.copy(),
        }

    def _compute_lidar(self) -> np.ndarray:
        readings = np.full(self.num_lidar_rays, self.max_lidar_dist, dtype=np.float32)
        angles = np.linspace(0, 2 * np.pi, self.num_lidar_rays, endpoint=False)

        for i, angle in enumerate(angles):
            ray_dir = np.array([math.cos(angle), math.sin(angle)], dtype=np.float32)
            
            # Check ray intersection with boundaries
            ray_dist = self.max_lidar_dist
            
            # Boundary intersection
            if ray_dir[0] > 0:
                d = (self.world_size - self.agent_pos[0]) / ray_dir[0]
                ray_dist = min(ray_dist, d)
            elif ray_dir[0] < 0:
                d = (-self.agent_pos[0]) / ray_dir[0]
                ray_dist = min(ray_dist, d)

            if ray_dir[1] > 0:
                d = (self.world_size - self.agent_pos[1]) / ray_dir[1]
                ray_dist = min(ray_dist, d)
            elif ray_dir[1] < 0:
                d = (-self.agent_pos[1]) / ray_dir[1]
                ray_dist = min(ray_dist, d)

            # Ray intersection with obstacles
            for center, radius in self.obstacles:
                d_obs = self._ray_circle_intersection(self.agent_pos, ray_dir, center, radius)
                if d_obs is not None:
                    ray_dist = min(ray_dist, d_obs)

            readings[i] = max(0.0, ray_dist)

        return readings

    @staticmethod
    def _ray_circle_intersection(
        ray_origin: np.ndarray, ray_dir: np.ndarray, circle_center: np.ndarray, radius: float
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
            radius = float(self.np_random.uniform(self.obstacle_min_radius, self.obstacle_max_radius))
            center = self.np_random.uniform(
                margin + radius, self.world_size - margin - radius, size=2
            ).astype(np.float32)
            self.obstacles.append((center, radius))

    def _sample_valid_pos(self, min_dist_to_obstacles: float = 5.0) -> np.ndarray:
        margin = 10.0
        while True:
            pos = self.np_random.uniform(margin, self.world_size - margin, size=2).astype(np.float32)
            valid = True
            for center, radius in self.obstacles:
                if np.linalg.norm(pos - center) < (radius + min_dist_to_obstacles):
                    valid = False
                    break
            if valid:
                return pos

    def _check_collision(self) -> bool:
        for center, radius in self.obstacles:
            if np.linalg.norm(self.agent_pos - center) < (radius + self.agent_radius):
                return True
        return False

    def _check_out_of_bounds(self) -> bool:
        return (
            self.agent_pos[0] - self.agent_radius < 0
            or self.agent_pos[0] + self.agent_radius > self.world_size
            or self.agent_pos[1] - self.agent_radius < 0
            or self.agent_pos[1] + self.agent_radius > self.world_size
        )

    def _get_min_obstacle_dist(self) -> float:
        min_d = float("inf")
        for center, radius in self.obstacles:
            d = float(np.linalg.norm(self.agent_pos - center)) - radius
            min_d = min(min_d, d)
        return max(0.0, min_d)

    def render(self):
        if self.render_mode != "rgb_array":
            return None


        import matplotlib.pyplot as plt
        import matplotlib.patches as patches
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        
        if not hasattr(self, "fig"):
            self.fig, self.ax = plt.subplots(figsize=(6, 6), dpi=100)
            self.canvas = FigureCanvasAgg(self.fig)
            
        self.ax.clear()
        self.ax.set_xlim(0, self.world_size)
        self.ax.set_ylim(0, self.world_size)
        self.ax.set_aspect('equal')
        
        # Draw obstacles
        for center, radius in self.obstacles:
            circle = patches.Circle(center, radius, color='red', alpha=0.5)
            self.ax.add_patch(circle)
            
        # Draw target
        target = patches.Circle(self.target_pos, self.target_radius, color='green', alpha=0.5)
        self.ax.add_patch(target)
        
        # Draw agent
        agent = patches.Circle(self.agent_pos, self.agent_radius, color='blue')
        self.ax.add_patch(agent)
        
        # Draw LiDAR rays
        lidar_dists = self._compute_lidar()
        angles = np.linspace(0, 2 * np.pi, self.num_lidar_rays, endpoint=False)
        for angle, dist in zip(angles, lidar_dists):
            end_pos = self.agent_pos + np.array([math.cos(angle), math.sin(angle)]) * dist
            self.ax.plot([self.agent_pos[0], end_pos[0]], [self.agent_pos[1], end_pos[1]], color='gray', alpha=0.3, linewidth=1)
            
        self.ax.set_title(f"Step: {self.current_step}")
        
        self.canvas.draw()
        img = np.array(self.canvas.buffer_rgba())

        return img[:, :, :3]
        
    def close(self):
        if hasattr(self, "fig"):
            import matplotlib.pyplot as plt
            plt.close(self.fig)
            del self.fig
