import argparse
import os
import yaml
import imageio

import gymnasium as gym
from stable_baselines3 import PPO

import envs

def main():
    parser = argparse.ArgumentParser(description="Render Demo of PPO Agent for AeroNav-RL")
    parser.add_argument("--model", type=str, required=True, help="Path to the trained model (.zip)")
    parser.add_argument("--config", type=str, default="configs/ppo_config.yaml", help="Path to config file")
    parser.add_argument("--output", type=str, default="results/demos/demo.mp4", help="Output video file path (.mp4 or .gif)")
    parser.add_argument("--seed", type=int, default=42, help="Episode seed (controls layout of obstacles/start/target)")
    args = parser.parse_args()

    # Load Config
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    env_config = config["env"]
    env_kwargs = {k: v for k, v in env_config.items() if k != "id"}

    # Initialize Environment with render mode
    env = gym.make(env_config["id"], render_mode="rgb_array", **env_kwargs)

    # Load Model
    print(f"Loading model from {args.model}")
    model = PPO.load(args.model, env=env)

    print("Running episode and rendering frames...")
    obs, info = env.reset(seed=args.seed)
    done = False
    steps = 0
    frames = []

    # Get initial frame
    frame = env.render()
    if frame is not None:
        frames.append(frame)

    while not done:
        action, _states = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        steps += 1

        frame = env.render()
        if frame is not None:
            frames.append(frame)

    print(f"Episode finished in {steps} steps. Saving video...")

    # Save to file
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    
    # Use imageio to save video
    if args.output.endswith(".gif"):
        imageio.mimsave(args.output, frames, fps=30)
    else:
        # Default to mp4 using imageio-ffmpeg
        imageio.mimsave(args.output, frames, fps=30, codec="libx264")
        
    print(f"Demo saved to {args.output}")

    env.close()

if __name__ == "__main__":
    main()
