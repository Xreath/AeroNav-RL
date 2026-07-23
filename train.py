import os
import argparse
import yaml

import gymnasium as gym
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor

import envs  # Ensure environment is registered
from algos import resolve_algo
from curriculum import CurriculumCallback

def main():
    parser = argparse.ArgumentParser(description="Train PPO Agent for AeroNav-RL")
    parser.add_argument(
        "--config", type=str, default="configs/ppo_config.yaml", help="Path to config file"
    )
    args = parser.parse_args()

    # Load Config
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    env_config = config["env"]
    ppo_config = config["ppo"]
    train_config = config["training"]

    print(f"Loaded config from {args.config}")

    # Directories
    os.makedirs(train_config["model_dir"], exist_ok=True)
    os.makedirs(train_config["log_dir"], exist_ok=True)

    # Initialize Environment
    # Pass custom environment kwargs using gym.make
    env_kwargs = {k: v for k, v in env_config.items() if k != "id"}
    env = gym.make(env_config["id"], **env_kwargs)
    env = Monitor(env) # Monitor is required to log episode rewards and lengths

    # Evaluation Environment
    eval_env = gym.make(env_config["id"], **env_kwargs)
    eval_env = Monitor(eval_env)

    # Callbacks
    checkpoint_callback = CheckpointCallback(
        save_freq=train_config["save_freq"],
        save_path=train_config["model_dir"],
        name_prefix="ppo_aeronav",
    )
    
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=train_config["model_dir"],
        log_path=train_config["model_dir"],
        eval_freq=train_config["eval_freq"],
        n_eval_episodes=train_config["n_eval_episodes"],
        deterministic=True,
        render=False,
    )

    callbacks = [checkpoint_callback, eval_callback]

    # Optional obstacle-count curriculum (train env only — eval env always
    # runs the full task)
    if "curriculum" in train_config:
        callbacks.append(CurriculumCallback(train_config["curriculum"], verbose=1))

    # Initialize Model (PPO by default; e.g. RecurrentPPO via ppo.algo)
    AlgoCls = resolve_algo(ppo_config.get("algo", "PPO"))
    model = AlgoCls(
        policy=ppo_config["policy"],
        env=env,
        learning_rate=ppo_config["learning_rate"],
        n_steps=ppo_config["n_steps"],
        batch_size=ppo_config["batch_size"],
        n_epochs=ppo_config["n_epochs"],
        gamma=ppo_config["gamma"],
        gae_lambda=ppo_config["gae_lambda"],
        clip_range=ppo_config["clip_range"],
        ent_coef=ppo_config["ent_coef"],
        vf_coef=ppo_config["vf_coef"],
        max_grad_norm=ppo_config["max_grad_norm"],
        policy_kwargs=ppo_config.get("policy_kwargs"),
        verbose=ppo_config["verbose"],
        tensorboard_log=train_config["log_dir"],
        seed=train_config.get("seed"),
    )

    print("Starting Training...")
    # Train
    model.learn(
        total_timesteps=train_config["total_timesteps"],
        callback=callbacks,
        tb_log_name="PPO"
    )

    # Save final model
    final_model_path = os.path.join(train_config["model_dir"], "ppo_aeronav_final")
    model.save(final_model_path)
    print(f"Training completed. Final model saved to {final_model_path}")

    env.close()
    eval_env.close()

if __name__ == "__main__":
    main()
