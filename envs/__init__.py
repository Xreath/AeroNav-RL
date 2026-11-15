from gymnasium.envs.registration import register

from envs.uav_navigation_env import UAVNavigationEnv
from envs.pursuit_evasion_env import PursuitEvasionEnv

register(
    id="UAVNavigation-v0",
    entry_point="envs.uav_navigation_env:UAVNavigationEnv",
)

__all__ = ["UAVNavigationEnv", "PursuitEvasionEnv"]

