import argparse
import yaml
import numpy as np

import gymnasium as gym
from stable_baselines3 import PPO

import envs

def main():
    parser = argparse.ArgumentParser(description="Evaluate PPO Agent for AeroNav-RL")
    parser.add_argument("--model", type=str, required=True, help="Path to the trained model (.zip)")
    parser.add_argument("--config", type=str, default="configs/ppo_config.yaml", help="Path to config file")
    parser.add_argument("--episodes", type=int, default=100, help="Number of episodes to evaluate")
    args = parser.parse_args()

    # Load Config
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    env_config = config["env"]
    env_kwargs = {k: v for k, v in env_config.items() if k != "id"}

    # Initialize Environment
    env = gym.make(env_config["id"], **env_kwargs)

    # Load Model
    print(f"Loading model from {args.model}")
    model = PPO.load(args.model, env=env)

    # Metrics
    success_count = 0
    collision_count = 0
    timeout_count = 0
    episode_rewards = []
    episode_lengths = []

    print(f"Evaluating for {args.episodes} episodes...")
    
    for ep in range(args.episodes):
        obs, info = env.reset()
        done = False
        ep_reward = 0.0
        ep_steps = 0

        while not done:
            action, _states = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward += float(reward)
            ep_steps += 1
            done = terminated or truncated

        episode_rewards.append(ep_reward)
        episode_lengths.append(ep_steps)

        if info.get("is_success", False):
            success_count += 1
        elif info.get("is_collision", False):
            collision_count += 1
        else:
            timeout_count += 1

    # Report
    success_rate = (success_count / args.episodes) * 100.0
    collision_rate = (collision_count / args.episodes) * 100.0
    timeout_rate = (timeout_count / args.episodes) * 100.0
    avg_reward = np.mean(episode_rewards)
    std_reward = np.std(episode_rewards)
    avg_length = np.mean(episode_lengths)

    print("\n--- Evaluation Results ---")
    print(f"Total Episodes: {args.episodes}")
    print(f"Success Rate:   {success_rate:.2f}% ({success_count})")
    print(f"Collision Rate: {collision_rate:.2f}% ({collision_count})")
    print(f"Timeout Rate:   {timeout_rate:.2f}% ({timeout_count})")
    print(f"Average Reward: {avg_reward:.2f} ± {std_reward:.2f}")
    print(f"Average Length: {avg_length:.2f} steps")
    print("--------------------------\n")

    env.close()

if __name__ == "__main__":
    main()
