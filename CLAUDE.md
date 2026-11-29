# Project: AeroNav-RL

## Current Status

### Phase 1 — Single-Agent Navigation ✅ COMPLETE

All 5 milestones delivered. Custom Gymnasium env (`envs/uav_navigation_env.py`, LiDAR obs + continuous accel actions, reward weights as constructor params), obstacle-count curriculum (`curriculum.py`, eval env always full task), README with results/plots/demo GIF. Tests: `python -m pytest tests/` from repo root (`import envs` needs cwd on path).
**Target (literature-based): ≥90% success, ≤5% collision — MET by SAC: 97% / 3% / 0% timeout** (1.5M steps, `models_sac/sac_aeronav_final.zip`, 100-ep eval).
PPO track (100-ep evals): baseline 47% → reward rebalance + curriculum (3M) 61% → 256×256 + ent 0.01 (4M) 85% → 8M best ckpt 86% — saturated (24-ray ablation 61%, RecurrentPPO 79%, ×2 budget +1 point). **SAC broke the ceiling: 97% in 1.5M steps.** Full run log in `docs/experiment_notes.md`.

### Phase 2 — Multi-Agent RL + Domain Randomization 🔄 IN PROGRESS

Building on the completed single-agent foundation. Two parallel tracks:
1. **Multi-Agent RL**: PettingZoo-based pursuit-evasion / cooperative navigation environment.
2. **Domain Randomization**: Sensor noise, physics perturbation, obstacle variability for transfer robustness.

Status: Code + tests done (DR wrapper `domain_randomization.py`, PettingZoo `envs/pursuit_evasion_env.py`, `train_multiagent.py` / `evaluate_multiagent.py` / `render_multiagent_demo.py`; 39/39 tests pass). First full run done: `configs/sac_dr_mild_config.yaml` → `models_sac_dr_mild/` (1.5M steps). 100-ep cross-eval (single seed): champion SAC 100/98/94% success on none/mild/aggressive DR; SAC+DR-mild 100/98/100%. Current DR levels barely stress the champion → add a harsher unseen eval level and multi-seed / 300+ episode evals before claiming robustness. Remaining: aggressive-DR run, multi-agent training (independent vs shared), cooperative mode, demos, README Phase 2 results. **Scope: full Milestones 6–10, quality over speed — do not cut scope.**

### Working mode for Phase 2

This repo is one module of a larger personal learning program; program-level rules live in the parent folder's `CLAUDE.md` (after the folder move). Key rules that apply here:
* **Understanding over output.** Before each significant step, explain what and why, then do it. Go one topic at a time and wait for feedback.
* **Long training runs go to Google Colab** (checkpoints to Google Drive, resumable). Do not start heavy local jobs without asking.
* **Learning artifacts required before Phase 2 counts as done:** `docs/decisions.md` (each major choice + at least two alternatives + why), `docs/explain.md` (2-minute explanation, system diagram, likely interview questions with answers), a predict-then-break log (prediction written before each ablation, then the real result).
* README states plainly that the code was written with AI assistance.
* Python env: `uv venv && uv pip install -r requirements.txt`; run tests with `.venv/bin/python -m pytest tests/ -q`.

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

## Phase 2 Milestones

### Milestone 6: Multi-Agent Environment

Extend the existing 2D world into a PettingZoo-compatible multi-agent environment.

Acceptance criteria:

* PettingZoo Parallel API compliance (`reset()`, `step()` with agent-keyed dicts).
* At least two scenario modes: pursuit-evasion (adversarial) and cooperative navigation.
* Each agent has its own LiDAR observations + relative positions of other agents.
* Configurable number of agents (2–4).
* Episode termination: capture/evasion timeout, all targets reached, or max steps.
* Rendering shows all agents with distinct colors and their interactions.
* Unit tests for the multi-agent env API.

Do not over-engineer. Start with 2-agent pursuit-evasion, add cooperative mode after it works.

### Milestone 7: Multi-Agent Training

Train multi-agent policies using appropriate MARL algorithms.

Acceptance criteria:

* Independent learners baseline (each agent trains its own SAC/PPO against the others).
* Optional: parameter sharing or centralized-critic approach.
* Training script supports multi-agent configs.
* Evaluation metrics: capture rate, evasion rate, cooperative success rate.
* Training curves comparing independent vs. shared approaches.
* Checkpoint saving per agent.

### Milestone 8: Domain Randomization

Add systematic randomization to improve policy robustness.

Acceptance criteria:

* Sensor noise: Gaussian noise on LiDAR readings, observation dropout.
* Physics perturbation: randomized drag, max_accel, max_speed per episode.
* Obstacle variability: randomized sizes, densities (5–10 obstacles), shapes.
* Configurable randomization levels (none / mild / aggressive) via YAML config.
* Evaluate single-agent SAC with and without domain randomization — measure robustness.
* Apply domain randomization to multi-agent training.

### Milestone 9: Evaluation & Visualization (Phase 2)

Comprehensive evaluation and demo generation for the multi-agent + DR work.

Acceptance criteria:

* Multi-agent demo GIFs/videos showing pursuit-evasion and cooperative scenarios.
* Comparative plots: with/without domain randomization.
* Cross-evaluation: policies trained under DR tested on unseen randomization levels.
* Updated README with Phase 2 results, new architecture diagrams, and demos.
* Updated experiment notes with all run logs.

### Milestone 10: Documentation (Phase 2)

Prepare Phase 2 for GitHub and CV.

Acceptance criteria:

* README extended with multi-agent environment design, MARL approach, DR methodology.
* New demo GIFs showing multi-agent scenarios.
* Results tables for MARL experiments.
* Updated project structure reflecting new files.
* Clean commit history with meaningful messages.

## Future Work (Phase 3+)

Directions to explore after Phase 2:

* AirSim / 3D simulator integration.
* Sim2Real transfer with real drone hardware.
* Jetson deployment for edge inference demonstration.
* Safety constraints (constrained RL, action shielding).
* Communication-based MARL (agents sharing observations).
* Heterogeneous agents (different speeds, sensor ranges).

## Development Principles

* Keep the first version simple.
* Prefer a finished project over an over-engineered project.
* Do not start with complex simulators.
* Do not add multi-agent RL before the single-agent version is complete. ✅ Single-agent complete.
* Do not add too many features before PPO works. ✅ PPO + SAC both work.
* Every major decision should be documented.
* Code should be readable and portfolio-quality.
* The final project should be understandable to a recruiter or engineering manager reviewing my GitHub.
* Do not start Phase 3 before Phase 2 multi-agent + DR is complete and documented.

## CV Bullet After Completion

After Phase 2 is completed, the following bullet can be added to my CV:

Designed and trained single-agent and multi-agent reinforcement learning systems for autonomous UAV navigation using Gymnasium, PettingZoo, and Stable-Baselines3. Achieved 97% success rate with SAC on obstacle-rich environments, extended to multi-agent pursuit-evasion and cooperative scenarios with domain randomization for transfer robustness.

## Final Expected Outcome

A portfolio-grade GitHub project demonstrating end-to-end reinforcement learning: custom environments (single & multi-agent), algorithm comparison (PPO vs SAC), multi-agent coordination (pursuit-evasion, cooperation), domain randomization for robustness, and clear technical documentation with visual demos.
