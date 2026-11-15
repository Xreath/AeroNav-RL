"""Render a multi-agent pursuit-evasion demo to GIF/MP4.

Usage:
    python render_multiagent_demo.py \\
        --pursuer-model models_multiagent/pursuer_final.zip \\
        --config configs/pursuit_evasion_config.yaml \\
        --output results/demos/pursuit_evasion_demo.gif
"""

import argparse
from typing import Optional

import numpy as np
import yaml

from algos import resolve_algo
from envs.pursuit_evasion_env import PursuitEvasionEnv


def render_demo(
    pursuer_model_path: str,
    evader_model_path: Optional[str],
    env_config: dict,
    evader_mode: str,
    pursuer_algo: str,
    evader_algo: str = "SAC",
    output: str = "results/demos/pursuit_evasion_demo.gif",
    seed: int = 2,
    max_steps: int = 500,
):
    """Record one episode as GIF or MP4."""
    import imageio

    PursuerAlgo = resolve_algo(pursuer_algo)
    pursuer_model = PursuerAlgo.load(pursuer_model_path)

    evader_model = None
    if evader_mode == "learned" and evader_model_path:
        EvaderAlgo = resolve_algo(evader_algo)
        evader_model = EvaderAlgo.load(evader_model_path)

    env = PursuitEvasionEnv(
        evader_mode=evader_mode, render_mode="rgb_array", **env_config
    )

    obs, _ = env.reset(seed=seed)
    frames = [env.render()]

    step = 0
    while env.agents and step < max_steps:
        p_obs = obs["pursuer_0"]
        p_action, _ = pursuer_model.predict(p_obs, deterministic=True)

        if evader_mode == "heuristic":
            e_action = np.zeros(2, dtype=np.float32)
        elif evader_model is not None:
            e_obs = obs["evader_0"]
            e_action, _ = evader_model.predict(e_obs, deterministic=True)
        else:
            e_action = env.action_space("evader_0").sample()

        actions = {"pursuer_0": p_action, "evader_0": e_action}
        obs, rewards, terms, truncs, infos = env.step(actions)
        frame = env.render()
        if frame is not None:
            frames.append(frame)
        step += 1

    env.close()

    # Save
    if output.endswith(".gif"):
        imageio.mimsave(output, frames, fps=15, loop=0)
    elif output.endswith(".mp4"):
        imageio.mimsave(output, frames, fps=30)
    else:
        imageio.mimsave(output, frames, fps=15)

    print(f"Demo saved to {output} ({len(frames)} frames, {step} steps)")


def main():
    parser = argparse.ArgumentParser(description="Render multi-agent demo")
    parser.add_argument("--pursuer-model", type=str, required=True)
    parser.add_argument("--evader-model", type=str, default=None)
    parser.add_argument("--config", type=str, default="configs/pursuit_evasion_config.yaml")
    parser.add_argument("--output", type=str, default="results/demos/pursuit_evasion_demo.gif")
    parser.add_argument("--seed", type=int, default=2)
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    render_demo(
        pursuer_model_path=args.pursuer_model,
        evader_model_path=args.evader_model,
        env_config=config["env"],
        evader_mode=config["evader"]["mode"],
        pursuer_algo=config["pursuer"]["algo"],
        evader_algo=config["evader"].get("algo", "SAC"),
        output=args.output,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
