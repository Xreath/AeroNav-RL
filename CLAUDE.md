# Project: AeroNav-RL

## Current Status

Milestones 1–3 + 5 complete; Milestone 4 in progress. Custom Gymnasium env (`envs/uav_navigation_env.py`, LiDAR obs + continuous accel actions, reward weights as constructor params), obstacle-count curriculum (`curriculum.py`, eval env always full task), README with results/plots/demo GIF. Tests: `python -m pytest tests/` from repo root (`import envs` needs cwd on path).
**Target (literature-based): ≥90% success, ≤5% collision** — comparable LiDAR/PPO navigation papers report 90–94%.
Progress (100-ep evals): baseline 47% → reward rebalance + curriculum (3M) 61% → 256×256 + ent 0.01 (4M) 85% → **champion: 8M run best ckpt = 86% / 8% collision / 6% timeout** (`models/best_model.zip`, config at 8M steps). Recipe is **saturated at ~85–86%**: 24-ray ablation 61%, RecurrentPPO 79% (~8× slower), ×2 budget +1 point — all logged in `docs/experiment_notes.md`.
**Decision (Jul 23, 2026):** ship the PPO track at 86% — the saturation analysis and negative results are part of the portfolio story. Safety layer / action shielding stays in Future Work as the documented path to ≥90%.
**Optional next:** SAC comparison (Milestone 4's remaining item), make the repo public.

## Commands (intended interface)

```bash
uv venv && source .venv/bin/activate                # Python 3.10+
uv pip install -r requirements.txt
uv run python train.py --config configs/ppo_config.yaml    # train PPO, checkpoints -> models/
uv run python evaluate.py --model models/<run>.zip          # success/collision/reward metrics
uv run python render_demo.py --model models/<run>.zip        # GIF -> results/demos/
```

## Goal

Build a portfolio-ready reinforcement learning project focused on UAV-like autonomous navigation.

The project should demonstrate that I can design a custom simulation environment, train reinforcement learning agents, evaluate their behavior, and present the results clearly through GitHub, visual demos, and a technical write-up.

This is not intended to be a large-scale production simulator. The goal is to build a clean, understandable, well-documented RL project that can be added to my CV and used as a transition project toward autonomy, reinforcement learning, and decision-making roles.

## Core Idea

Create a custom Gymnasium environment where a 2D UAV-like agent learns to navigate from a starting position to a target while avoiding obstacles.

The agent should learn using reinforcement learning algorithms such as PPO and, optionally, SAC through Stable-Baselines3.

## Main Objectives

* Implement a custom Gymnasium-compatible environment.
* Train an agent using Stable-Baselines3.
* Start with PPO as the main algorithm.
* Add SAC only after PPO works reliably.
* Design a clear reward function for autonomous navigation.
* Include obstacle avoidance.
* Track success rate, collision rate, average episode reward, and episode length.
* Visualize training curves.
* Generate demo rollouts as GIF/video.
* Write a clean README explaining the environment, reward design, training setup, results, and limitations.

## MVP Scope

The first version should be simple and complete.

The environment should include:

* A 2D continuous or discrete world.
* One controllable UAV-like agent.
* One target position.
* Static obstacles.
* Episode termination when:

  * The agent reaches the target.
  * The agent collides with an obstacle.
  * The maximum step limit is reached.

The first working version should focus on:

* Custom Gymnasium environment.
* PPO training.
* Evaluation script.
* Basic rendering.
* Training plots.
* README documentation.

Avoid starting with AirSim, Unreal Engine, FlightGear, or JSBSim. These can be listed as future work after the core project is completed.

## Technical Stack

Use the following technologies:

* Python
* Gymnasium
* Stable-Baselines3
* PyTorch
* NumPy
* Matplotlib
* Optional: OpenCV or imageio for GIF/video generation
* Optional: Weights & Biases or TensorBoard for experiment tracking

## Reward Design

The reward function should be simple but meaningful.

Possible reward components:

* Positive reward for reaching the target.
* Negative reward for collision.
* Small negative step penalty to encourage shorter paths.
* Reward for reducing distance to the target.
* Penalty for moving away from the target.
* Optional penalty for getting too close to obstacles.

The reward function should be documented clearly in the README.

## Suggested Project Structure

```text
aeronav-rl/
├── README.md
├── requirements.txt
├── train.py
├── evaluate.py
├── render_demo.py
├── configs/
│   └── ppo_config.yaml
├── envs/
│   ├── __init__.py
│   └── uav_navigation_env.py
├── models/
│   └── .gitkeep
├── results/
│   ├── plots/
│   └── demos/
└── docs/
    └── experiment_notes.md
```

## Milestones

### Milestone 1: Environment

Implement the custom Gymnasium environment.

Acceptance criteria:

* Environment follows Gymnasium API.
* `reset()` works correctly.
* `step()` returns observation, reward, terminated, truncated, and info.
* Agent, target, and obstacles are represented clearly.
* Randomized start and target positions are supported.
* Basic rendering works.

### Milestone 2: PPO Training

Train a PPO agent using Stable-Baselines3.

Acceptance criteria:

* Training script runs without errors.
* Model checkpoints are saved.
* Training reward curve is generated.
* Evaluation script reports success rate and collision rate.

### Milestone 3: Evaluation and Visualization

Create evaluation and demo scripts.

Acceptance criteria:

* Run trained model for multiple episodes.
* Report:

  * Success rate
  * Collision rate
  * Average reward
  * Average episode length
* Generate at least one GIF or video showing the trained agent navigating toward the target.

### Milestone 4: Improvements

Add controlled improvements after the MVP works.

Possible improvements:

* Domain randomization:

  * Random target positions
  * Random obstacle positions
  * Random initial positions
* Compare PPO and SAC.
* Add simple sensor-like observations.
* Add noisy observations.
* Add curriculum learning:

  * Start with no obstacles.
  * Then add fewer obstacles.
  * Then increase difficulty.

### Milestone 5: Documentation

Prepare the project for GitHub and CV.

Acceptance criteria:

* README explains:

  * Project motivation
  * Environment design
  * Observation space
  * Action space
  * Reward function
  * Training setup
  * Results
  * Demo output
  * Limitations
  * Future work
* Include training plots.
* Include demo GIF/video.
* Include clean installation and run instructions.

## Development Principles

* Keep the first version simple.
* Prefer a finished project over an over-engineered project.
* Do not start with complex simulators.
* Do not add multi-agent RL before the single-agent version is complete.
* Do not add too many features before PPO works.
* Every major decision should be documented.
* Code should be readable and portfolio-quality.
* The final project should be understandable to a recruiter or engineering manager reviewing my GitHub.

## Future Work

After the MVP is complete, possible future directions:

* AirSim integration.
* Multi-agent pursuit/evasion scenario.
* PettingZoo or RLlib-based multi-agent environment.
* Sim2Real-inspired domain randomization.
* Jetson deployment for inference demonstration.
* Model versioning and experiment tracking.
* Safety constraints and failure case analysis.

## CV Bullet After Completion

After the project is completed, the following bullet can be added to my CV:

Developed a reinforcement learning simulation pipeline using Gymnasium and Stable-Baselines3, training PPO/SAC agents for autonomous UAV-like navigation with reward shaping, randomized scenarios, and evaluation metrics such as success rate, collision rate, and average episode reward.

## Final Expected Outcome

A clean GitHub project that demonstrates practical reinforcement learning knowledge through a custom UAV-like navigation simulation, trained RL agents, evaluation metrics, visual demos, and clear technical documentation.
