"""Domain Randomization wrapper for UAVNavigationEnv.

Wraps the single-agent env to inject sensor noise, physics perturbation,
and obstacle variability — improving policy robustness without modifying
the base environment code.

Three levels: none (pass-through), mild, aggressive.
"""

from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
import numpy as np


# ---------- Configuration per level ---------- #

DR_CONFIGS = {
    "none": {
        "lidar_noise_std": 0.0,
        "lidar_dropout_rate": 0.0,
        "obs_bias_range": 0.0,
        "drag_range": None,          # None => use env default
        "max_accel_range": None,
        "max_speed_range": None,
        "num_obstacles_range": None,
        "obstacle_min_radius_range": None,
        "obstacle_max_radius_range": None,
    },
    "mild": {
        "lidar_noise_std": 0.5,
        "lidar_dropout_rate": 0.0,
        "obs_bias_range": 0.0,
        "drag_range": (0.08, 0.12),      # ±20%
        "max_accel_range": (1.8, 2.2),    # ±10%
        "max_speed_range": None,
        "num_obstacles_range": (4, 6),
        "obstacle_min_radius_range": None,
        "obstacle_max_radius_range": None,
    },
    "aggressive": {
        "lidar_noise_std": 1.5,
        "lidar_dropout_rate": 0.05,
        "obs_bias_range": 0.02,
        "drag_range": (0.06, 0.14),       # ±40%
        "max_accel_range": (1.5, 2.5),    # ±25%
        "max_speed_range": (4.25, 5.75),  # ±15%
        "num_obstacles_range": (3, 8),
        "obstacle_min_radius_range": (2.0, 4.0),
        "obstacle_max_radius_range": (6.0, 10.0),
    },
}


class DomainRandomizationWrapper(gym.Wrapper):
    """Gymnasium wrapper that injects domain randomization.

    * **Physics randomization** happens in ``reset()`` — parameters like
      drag, max_accel, max_speed, and obstacle counts are sampled once per
      episode so the agent experiences a diverse family of dynamics.

    * **Sensor noise** happens in ``step()`` — Gaussian noise is added to
      the LiDAR slice of the observation vector, and random rays may be
      dropped (replaced with max-distance).

    The wrapper preserves the original observation/action spaces.
    """

    def __init__(
        self,
        env: gym.Env,
        level: str = "mild",
        seed: Optional[int] = None,
    ):
        super().__init__(env)
        if level not in DR_CONFIGS:
            raise ValueError(
                f"Unknown DR level '{level}'. Available: {sorted(DR_CONFIGS)}"
            )
        self.level = level
        self._cfg = DR_CONFIGS[level]
        self._rng = np.random.default_rng(seed)

        # Cache base-env defaults so we can restore or reference them.
        uw = self.env.unwrapped
        self._base_drag = uw.drag
        self._base_max_accel = uw.max_accel
        self._base_max_speed = uw.max_speed
        self._base_num_obstacles = uw.num_obstacles
        self._base_obstacle_min_radius = uw.obstacle_min_radius
        self._base_obstacle_max_radius = uw.obstacle_max_radius

        # Precompute LiDAR slice indices for fast noise injection.
        self._lidar_start = 4
        self._lidar_end = 4 + uw.num_lidar_rays

        # Per-episode observation bias (sampled in reset).
        self._obs_bias: Optional[np.ndarray] = None

    # ------------------------------------------------------------------
    # Gymnasium API
    # ------------------------------------------------------------------

    def reset(
        self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        self._randomize_physics()
        obs, info = self.env.reset(seed=seed, options=options)
        obs = self._perturb_obs(obs)
        return obs, info

    def step(self, action: np.ndarray):
        obs, reward, terminated, truncated, info = self.env.step(action)
        obs = self._perturb_obs(obs)
        return obs, reward, terminated, truncated, info

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _randomize_physics(self) -> None:
        """Sample new physics parameters for the upcoming episode."""
        cfg = self._cfg
        uw = self.env.unwrapped

        if cfg["drag_range"] is not None:
            uw.drag = float(self._rng.uniform(*cfg["drag_range"]))
        else:
            uw.drag = self._base_drag

        if cfg["max_accel_range"] is not None:
            uw.max_accel = float(self._rng.uniform(*cfg["max_accel_range"]))
        else:
            uw.max_accel = self._base_max_accel

        if cfg["max_speed_range"] is not None:
            uw.max_speed = float(self._rng.uniform(*cfg["max_speed_range"]))
        else:
            uw.max_speed = self._base_max_speed

        if cfg["num_obstacles_range"] is not None:
            lo, hi = cfg["num_obstacles_range"]
            uw.num_obstacles = int(self._rng.integers(lo, hi + 1))
        else:
            uw.num_obstacles = self._base_num_obstacles

        if cfg["obstacle_min_radius_range"] is not None:
            uw.obstacle_min_radius = float(
                self._rng.uniform(*cfg["obstacle_min_radius_range"])
            )
        else:
            uw.obstacle_min_radius = self._base_obstacle_min_radius

        if cfg["obstacle_max_radius_range"] is not None:
            uw.obstacle_max_radius = float(
                self._rng.uniform(*cfg["obstacle_max_radius_range"])
            )
        else:
            uw.obstacle_max_radius = self._base_obstacle_max_radius

        # Ensure min ≤ max for radii.
        if uw.obstacle_min_radius > uw.obstacle_max_radius:
            uw.obstacle_min_radius, uw.obstacle_max_radius = (
                uw.obstacle_max_radius,
                uw.obstacle_min_radius,
            )

        # Per-episode observation bias.
        if cfg["obs_bias_range"] > 0:
            obs_dim = self.observation_space.shape[0]
            self._obs_bias = self._rng.uniform(
                -cfg["obs_bias_range"], cfg["obs_bias_range"], size=obs_dim
            ).astype(np.float32)
        else:
            self._obs_bias = None

    def _perturb_obs(self, obs: np.ndarray) -> np.ndarray:
        """Add sensor noise and observation bias to *obs* (in-place safe)."""
        cfg = self._cfg
        obs = obs.copy()  # avoid mutating the env's internal buffer

        # 1. LiDAR Gaussian noise
        if cfg["lidar_noise_std"] > 0:
            n_lidar = self._lidar_end - self._lidar_start
            noise = self._rng.normal(
                0, cfg["lidar_noise_std"] / self.env.unwrapped.max_lidar_dist,
                size=n_lidar,
            ).astype(np.float32)
            obs[self._lidar_start : self._lidar_end] += noise

        # 2. LiDAR dropout (random rays report max distance)
        if cfg["lidar_dropout_rate"] > 0:
            n_lidar = self._lidar_end - self._lidar_start
            mask = self._rng.random(n_lidar) < cfg["lidar_dropout_rate"]
            obs[self._lidar_start : self._lidar_end][mask] = 1.0  # max dist (normalised)

        # 3. Global observation bias
        if self._obs_bias is not None:
            obs += self._obs_bias

        return np.clip(obs, -1.0, 1.0)
