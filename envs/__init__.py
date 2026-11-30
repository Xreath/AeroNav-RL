from gymnasium.envs.registration import register

from envs.uav_navigation_env import UAVNavigationEnv

register(
    id="UAVNavigation-v0",
    entry_point="envs.uav_navigation_env:UAVNavigationEnv",
)

__all__ = ["UAVNavigationEnv"]

