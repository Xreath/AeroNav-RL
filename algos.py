"""Algorithm registry shared by train.py, evaluate.py and render_demo.py."""

from sb3_contrib import RecurrentPPO
from stable_baselines3 import PPO

ALGOS = {
    "ppo": PPO,
    "recurrentppo": RecurrentPPO,
}


def resolve_algo(name: str):
    key = name.lower()
    if key not in ALGOS:
        raise ValueError(f"Unknown algo '{name}'. Available: {sorted(ALGOS)}")
    return ALGOS[key]
