import argparse
import os

import gymnasium as gym
import yaml
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor

import envs  # noqa: F401  (registers the Gymnasium env)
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
    algo_config = config["algo"]
    train_config = config["training"]

    print(f"Loaded config from {args.config}")

    # Directories
    os.makedirs(train_config["model_dir"], exist_ok=True)
    os.makedirs(train_config["log_dir"], exist_ok=True)

    # Initialize Environment
    # Pass custom environment kwargs using gym.make
    env_kwargs = {k: v for k, v in env_config.items() if k != "id"}
    env = gym.make(env_config["id"], **env_kwargs)

    # Optional domain randomization wrapper (train env only; eval stays clean
    # so the evaluation curve measures true task performance)
    if "domain_randomization" in config:
        from domain_randomization import DomainRandomizationWrapper
        dr_level = config["domain_randomization"]["level"]
        env = DomainRandomizationWrapper(env, level=dr_level, seed=train_config.get("seed"))
        print(f"Domain randomization: level={dr_level}")

    env = Monitor(env) # Monitor is required to log episode rewards and lengths

    # Evaluation Environment
    eval_env = gym.make(env_config["id"], **env_kwargs)
    eval_env = Monitor(eval_env)

    # Callbacks
    run_prefix = f"{algo_config['name'].lower()}_aeronav"
    checkpoint_callback = CheckpointCallback(
        save_freq=train_config["save_freq"],
        save_path=train_config["model_dir"],
        name_prefix=run_prefix,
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

    # Initialize Model — algo.name selects the class (PPO, RecurrentPPO,
    # SAC); every other key in the algo section is passed through as a
    # constructor kwarg, so each algorithm's config carries its own
    # hyperparameters.
    AlgoCls = resolve_algo(algo_config["name"])
    algo_kwargs = {k: v for k, v in algo_config.items() if k not in ("name", "policy")}
    model = AlgoCls(
        policy=algo_config["policy"],
        env=env,
        tensorboard_log=train_config["log_dir"],
        seed=train_config.get("seed"),
        **algo_kwargs,
    )

    print("Starting Training...")
    # Train
    model.learn(
        total_timesteps=train_config["total_timesteps"],
        callback=callbacks,
        tb_log_name=algo_config["name"]
    )

    # Save final model
    final_model_path = os.path.join(train_config["model_dir"], f"{run_prefix}_final")
    model.save(final_model_path)
    print(f"Training completed. Final model saved to {final_model_path}")

    env.close()
    eval_env.close()

if __name__ == "__main__":
    main()
