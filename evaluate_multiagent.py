"""Evaluate a trained multi-agent pursuit-evasion model.

Reports capture rate, evasion rate, collision rates, average capture
time, and episode length statistics.

Usage:
    python evaluate_multiagent.py \\
        --pursuer-model models_multiagent/pursuer_final.zip \\
        --config configs/pursuit_evasion_config.yaml \\
        --episodes 100
"""

import argparse
from typing import Optional

import numpy as np
import yaml

from algos import resolve_algo
from envs.pursuit_evasion_env import PursuitEvasionEnv


def evaluate(
    pursuer_model_path: str,
    evader_model_path: Optional[str],
    env_config: dict,
    evader_mode: str,
    pursuer_algo: str,
    evader_algo: str = "SAC",
    n_episodes: int = 100,
    seed: int = 0,
    deterministic: bool = True,
):
    """Run *n_episodes* and collect metrics."""

    # Load pursuer model
    PursuerAlgo = resolve_algo(pursuer_algo)
    pursuer_model = PursuerAlgo.load(pursuer_model_path)

    # Load evader model (if learned)
    evader_model = None
    if evader_mode == "learned" and evader_model_path:
        EvaderAlgo = resolve_algo(evader_algo)
        evader_model = EvaderAlgo.load(evader_model_path)

    env = PursuitEvasionEnv(evader_mode=evader_mode, **env_config)

    captures = 0
    escapes = 0
    collisions = {"pursuer_0": 0, "evader_0": 0}
    episode_lengths = []
    pursuer_rewards_total = []
    evader_rewards_total = []

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep)
        ep_len = 0
        p_reward_sum = 0.0
        e_reward_sum = 0.0
        done = False

        while not done:
            # Pursuer action
            p_obs = obs["pursuer_0"]
            p_action, _ = pursuer_model.predict(p_obs, deterministic=deterministic)

            # Evader action
            if evader_mode == "heuristic":
                e_action = np.zeros(2, dtype=np.float32)  # overridden by env
            elif evader_model is not None:
                e_obs = obs["evader_0"]
                e_action, _ = evader_model.predict(e_obs, deterministic=deterministic)
            else:
                e_action = env.action_space("evader_0").sample()

            actions = {"pursuer_0": p_action, "evader_0": e_action}
            obs, rewards, terms, truncs, infos = env.step(actions)

            p_reward_sum += rewards.get("pursuer_0", 0.0)
            e_reward_sum += rewards.get("evader_0", 0.0)
            ep_len += 1

            done = not env.agents  # empty means episode over

            if done:
                info_p = infos.get("pursuer_0", {})
                info_e = infos.get("evader_0", {})

                if info_p.get("captured", False):
                    captures += 1
                elif any(truncs.values()):
                    escapes += 1

                if info_p.get("collision", False):
                    collisions["pursuer_0"] += 1
                if info_e.get("collision", False):
                    collisions["evader_0"] += 1

        episode_lengths.append(ep_len)
        pursuer_rewards_total.append(p_reward_sum)
        evader_rewards_total.append(e_reward_sum)

    env.close()

    # Results
    other_endings = n_episodes - captures - escapes
    print(f"\n{'='*60}")
    print(f"Multi-Agent Evaluation — {n_episodes} episodes")
    print(f"{'='*60}")
    print(f"  Capture rate (pursuer wins):  {captures}/{n_episodes} = {captures/n_episodes*100:.1f}%")
    print(f"  Evasion rate (evader wins):   {escapes}/{n_episodes} = {escapes/n_episodes*100:.1f}%")
    print(f"  Collision endings:            {other_endings}/{n_episodes} = {other_endings/n_episodes*100:.1f}%")
    print(f"    Pursuer collisions:         {collisions['pursuer_0']}")
    print(f"    Evader collisions:          {collisions['evader_0']}")
    print(f"  Avg episode length:           {np.mean(episode_lengths):.1f} ± {np.std(episode_lengths):.1f}")
    print(f"  Avg pursuer reward:           {np.mean(pursuer_rewards_total):.1f} ± {np.std(pursuer_rewards_total):.1f}")
    print(f"  Avg evader reward:            {np.mean(evader_rewards_total):.1f} ± {np.std(evader_rewards_total):.1f}")
    print()

    return {
        "captures": captures,
        "escapes": escapes,
        "collisions": collisions,
        "episode_lengths": episode_lengths,
        "pursuer_rewards": pursuer_rewards_total,
        "evader_rewards": evader_rewards_total,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate multi-agent pursuit-evasion")
    parser.add_argument("--pursuer-model", type=str, required=True)
    parser.add_argument("--evader-model", type=str, default=None)
    parser.add_argument("--config", type=str, default="configs/pursuit_evasion_config.yaml")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    evaluate(
        pursuer_model_path=args.pursuer_model,
        evader_model_path=args.evader_model,
        env_config=config["env"],
        evader_mode=config["evader"]["mode"],
        pursuer_algo=config["pursuer"]["algo"],
        evader_algo=config["evader"].get("algo", "SAC"),
        n_episodes=args.episodes,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
