"""Multi-agent training script for pursuit-evasion.

Supports three training approaches:
  1. independent  — each agent has its own SAC/PPO; PettingZoo env is
                    wrapped into per-agent Gymnasium envs.
  2. shared       — SuperSuit vectorises the PettingZoo env into a
                    single SB3-compatible VecEnv with parameter sharing.
  3. self_play    — alternating training of pursuer and evader (future).

Usage:
    python train_multiagent.py --config configs/pursuit_evasion_config.yaml
"""

import os
import argparse
from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import yaml
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor

from algos import resolve_algo
from envs.pursuit_evasion_env import PursuitEvasionEnv


# ======================================================================
# Single-agent wrapper around one agent in the PettingZoo env
# ======================================================================


class SingleAgentWrapper(gym.Env):
    """Wraps a PettingZoo ParallelEnv so that a single agent can be
    trained with Stable-Baselines3.

    The *other* agent's actions come from ``partner_policy`` (a callable
    that maps observation → action).  If ``partner_policy`` is None the
    partner samples random actions.
    """

    metadata = {"render_modes": ["rgb_array"]}

    def __init__(
        self,
        env: PursuitEvasionEnv,
        agent_name: str,
        partner_policy=None,
        render_mode: Optional[str] = None,
    ):
        super().__init__()
        self._env = env
        self._agent = agent_name
        self._partner = (
            "evader_0" if agent_name == "pursuer_0" else "pursuer_0"
        )
        self._partner_policy = partner_policy
        self.render_mode = render_mode

        self.observation_space = env.observation_space(agent_name)
        self.action_space = env.action_space(agent_name)

        self._last_obs: Dict[str, np.ndarray] = {}

    def reset(
        self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict]:
        obs_dict, info_dict = self._env.reset(seed=seed, options=options)
        self._last_obs = obs_dict
        return obs_dict[self._agent], info_dict.get(self._agent, {})

    def step(self, action: np.ndarray):
        # Partner action
        if self._partner_policy is not None:
            partner_action = self._partner_policy(self._last_obs.get(self._partner))
        else:
            partner_action = self._env.action_space(self._partner).sample()

        actions = {self._agent: action, self._partner: partner_action}
        obs_dict, rew_dict, term_dict, trunc_dict, info_dict = self._env.step(actions)
        self._last_obs = obs_dict

        obs = obs_dict.get(self._agent, np.zeros(self.observation_space.shape, dtype=np.float32))
        reward = rew_dict.get(self._agent, 0.0)
        terminated = term_dict.get(self._agent, False)
        truncated = trunc_dict.get(self._agent, False)
        info = info_dict.get(self._agent, {})
        info["is_success"] = info.get("captured", False) if self._agent == "pursuer_0" else False

        return obs, reward, terminated, truncated, info

    def render(self):
        return self._env.render()

    def close(self):
        self._env.close()


# ======================================================================
# Curriculum callback adapted for multi-agent
# ======================================================================


class MultiAgentCurriculumCallback:
    """Sets num_obstacles on the PursuitEvasionEnv inside the wrapper."""

    def __init__(self, schedule: Dict[int, int], verbose: int = 0):
        from stable_baselines3.common.callbacks import BaseCallback

        self._schedule = sorted(schedule.items())
        self._current_count: Optional[int] = None
        self._verbose = verbose

        class _Callback(BaseCallback):
            def __init__(cb_self, schedule, verbose):
                super().__init__(verbose)
                cb_self.schedule = schedule
                cb_self._current = None

            def _on_step(cb_self) -> bool:
                ts = cb_self.num_timesteps
                target = cb_self.schedule[0][1]
                for start, count in cb_self.schedule:
                    if ts >= start:
                        target = count
                    else:
                        break
                if target != cb_self._current:
                    for env in cb_self.training_env.envs:
                        uw = env.unwrapped
                        if hasattr(uw, '_env'):
                            uw._env.num_obstacles = target
                        elif hasattr(uw, 'num_obstacles'):
                            uw.num_obstacles = target
                    cb_self._current = target
                    if cb_self.verbose:
                        print(f"MA Curriculum: num_obstacles -> {target} (step {ts})")
                return True

        self.callback = _Callback(self._schedule, self._verbose)


# ======================================================================
# Main
# ======================================================================


def main():
    parser = argparse.ArgumentParser(description="Train multi-agent pursuit-evasion")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/pursuit_evasion_config.yaml",
        help="Path to config file",
    )
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    env_config = config["env"]
    pursuer_config = config["pursuer"]
    evader_config = config["evader"]
    train_config = config["training"]
    approach = train_config.get("approach", "independent")

    print(f"Loaded config from {args.config}")
    print(f"Training approach: {approach}")
    print(f"Evader mode: {evader_config['mode']}")

    os.makedirs(train_config["model_dir"], exist_ok=True)
    os.makedirs(train_config["log_dir"], exist_ok=True)

    if approach == "independent":
        _train_independent(env_config, pursuer_config, evader_config, train_config)
    elif approach == "shared":
        _train_shared(env_config, pursuer_config, train_config)
    else:
        raise ValueError(f"Unknown approach: {approach}")


def _train_independent(env_config, pursuer_config, evader_config, train_config):
    """Independent learners: each agent gets its own SB3 model."""

    evader_mode = evader_config["mode"]

    # --- Pursuer training env ---
    pe_env = PursuitEvasionEnv(evader_mode=evader_mode, **env_config)
    pursuer_env = SingleAgentWrapper(pe_env, "pursuer_0")
    pursuer_env = Monitor(pursuer_env)

    # --- Pursuer eval env ---
    pe_eval = PursuitEvasionEnv(evader_mode=evader_mode, **env_config)
    pursuer_eval = SingleAgentWrapper(pe_eval, "pursuer_0")
    pursuer_eval = Monitor(pursuer_eval)

    # --- Build pursuer model ---
    AlgoCls = resolve_algo(pursuer_config["algo"])
    algo_kwargs = {
        k: v for k, v in pursuer_config.items() if k not in ("algo", "policy")
    }
    pursuer_model = AlgoCls(
        policy=pursuer_config["policy"],
        env=pursuer_env,
        tensorboard_log=train_config["log_dir"],
        seed=train_config.get("seed"),
        **algo_kwargs,
    )

    # Callbacks
    prefix = "pursuer"
    ckpt_cb = CheckpointCallback(
        save_freq=train_config["save_freq"],
        save_path=train_config["model_dir"],
        name_prefix=prefix,
    )
    eval_cb = EvalCallback(
        pursuer_eval,
        best_model_save_path=train_config["model_dir"],
        log_path=train_config["model_dir"],
        eval_freq=train_config["eval_freq"],
        n_eval_episodes=train_config["n_eval_episodes"],
        deterministic=True,
        render=False,
    )
    callbacks = [ckpt_cb, eval_cb]

    if "curriculum" in train_config:
        ma_cur = MultiAgentCurriculumCallback(train_config["curriculum"], verbose=1)
        callbacks.append(ma_cur.callback)

    print(f"\n{'='*60}")
    print(f"Training PURSUER ({pursuer_config['algo']}) vs {evader_mode} evader")
    print(f"{'='*60}")
    pursuer_model.learn(
        total_timesteps=train_config["total_timesteps"],
        callback=callbacks,
        tb_log_name="pursuer",
    )

    final_path = os.path.join(train_config["model_dir"], f"{prefix}_final")
    pursuer_model.save(final_path)
    print(f"Pursuer model saved to {final_path}")

    # --- If evader is learned, train it too ---
    if evader_mode == "learned":
        print(f"\n{'='*60}")
        print(f"Training EVADER ({evader_config['algo']})")
        print(f"{'='*60}")

        # Load trained pursuer as partner
        def pursuer_policy(obs):
            if obs is None:
                return np.zeros(2, dtype=np.float32)
            action, _ = pursuer_model.predict(obs, deterministic=True)
            return action

        pe_env2 = PursuitEvasionEnv(evader_mode="learned", **env_config)
        evader_env = SingleAgentWrapper(pe_env2, "evader_0", partner_policy=pursuer_policy)
        evader_env = Monitor(evader_env)

        pe_eval2 = PursuitEvasionEnv(evader_mode="learned", **env_config)
        evader_eval = SingleAgentWrapper(pe_eval2, "evader_0", partner_policy=pursuer_policy)
        evader_eval = Monitor(evader_eval)

        EvaderAlgoCls = resolve_algo(evader_config["algo"])
        evader_kwargs = {
            k: v for k, v in evader_config.items() if k not in ("algo", "policy", "mode")
        }
        evader_model = EvaderAlgoCls(
            policy=evader_config["policy"],
            env=evader_env,
            tensorboard_log=train_config["log_dir"],
            seed=train_config.get("seed"),
            **evader_kwargs,
        )

        evader_prefix = "evader"
        evader_ckpt = CheckpointCallback(
            save_freq=train_config["save_freq"],
            save_path=train_config["model_dir"],
            name_prefix=evader_prefix,
        )
        evader_eval_cb = EvalCallback(
            evader_eval,
            best_model_save_path=train_config["model_dir"],
            log_path=train_config["model_dir"],
            eval_freq=train_config["eval_freq"],
            n_eval_episodes=train_config["n_eval_episodes"],
            deterministic=True,
            render=False,
        )
        evader_model.learn(
            total_timesteps=train_config["total_timesteps"],
            callback=[evader_ckpt, evader_eval_cb],
            tb_log_name="evader",
        )
        evader_final = os.path.join(train_config["model_dir"], f"{evader_prefix}_final")
        evader_model.save(evader_final)
        print(f"Evader model saved to {evader_final}")

        evader_env.close()
        evader_eval.close()

    pursuer_env.close()
    pursuer_eval.close()
    print("\nTraining complete!")


def _train_shared(env_config, pursuer_config, train_config):
    """Parameter sharing via SuperSuit — all agents use the same policy."""
    import supersuit as ss

    pe_env = PursuitEvasionEnv(evader_mode="learned", **env_config)
    env = ss.pettingzoo_env_to_vec_env_v1(pe_env)
    env = ss.concat_vec_envs_v1(env, 4, base_class="stable_baselines3")

    AlgoCls = resolve_algo(pursuer_config["algo"])
    algo_kwargs = {
        k: v for k, v in pursuer_config.items() if k not in ("algo", "policy")
    }
    model = AlgoCls(
        policy=pursuer_config["policy"],
        env=env,
        tensorboard_log=train_config["log_dir"],
        seed=train_config.get("seed"),
        **algo_kwargs,
    )

    prefix = "shared_policy"
    ckpt_cb = CheckpointCallback(
        save_freq=train_config["save_freq"],
        save_path=train_config["model_dir"],
        name_prefix=prefix,
    )

    print(f"\n{'='*60}")
    print(f"Training SHARED POLICY ({pursuer_config['algo']}) — parameter sharing")
    print(f"{'='*60}")
    model.learn(
        total_timesteps=train_config["total_timesteps"],
        callback=[ckpt_cb],
        tb_log_name="shared",
    )

    final_path = os.path.join(train_config["model_dir"], f"{prefix}_final")
    model.save(final_path)
    print(f"Shared model saved to {final_path}")
    env.close()


if __name__ == "__main__":
    main()
