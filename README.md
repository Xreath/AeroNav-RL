# AeroNav-RL

[![CI](https://github.com/Xreath/AeroNav-RL/actions/workflows/ci.yml/badge.svg)](https://github.com/Xreath/AeroNav-RL/actions/workflows/ci.yml)

**Reinforcement learning for 2D UAV-like autonomous navigation** — a custom Gymnasium environment where a point-mass agent with simulated LiDAR learns to reach a target while avoiding obstacles, trained with PPO and SAC (Stable-Baselines3). **Final result: 97% success / 3% collision** (SAC, 100-episode eval), beating the literature-derived target of ≥ 90%.

> **Status: v1.0 rework in progress — results are being re-verified.** An audit of v0 found a reward-shaping bug (obstacle skimming is net-positive, contrary to the claim below), domain randomization overriding the curriculum, LiDAR noise at half the documented σ, and unseeded evaluation. The 97% figure is a single-seed, 100-episode result (Wilson 95% CI ≈ 91.5–99.0%). The v0 code is frozen under the `v0-legacy` tag; fixes land with failing tests first. See [`docs/error_gallery.md`](docs/error_gallery.md).

![Trained agent navigating to the target](results/demos/demo.gif)

*Trained SAC agent (blue) navigating around obstacles (red) to the target (green). Gray lines are the 12 LiDAR rays.*

## Motivation

This project demonstrates the full RL workflow on an autonomy-flavored problem: designing a simulation environment from scratch, shaping a reward function, training and evaluating agents, and analyzing failure modes. It is intentionally scoped as a clean, understandable portfolio project rather than a production simulator — a stepping stone toward autonomy and decision-making work.

## Environment Design

A 2D continuous world of size 100×100. Each episode randomizes the obstacle layout, start position, and target position (target spawns ≥ 20 units from the start). The episode ends when the agent reaches the target, hits an obstacle or the world boundary, or exceeds 500 steps.

**Physics** — point-mass kinematics with drag:
`v ← v + a·dt − drag·v·dt` (speed capped at 5.0), `p ← p + v·dt`, with `dt = 0.1`.

### Observation Space — `Box(-1, 1, shape=(16,))`

| Index | Component | Normalization |
|---|---|---|
| 0–1 | Relative target offset (Δx, Δy) | ÷ world size |
| 2–3 | Agent velocity (vx, vy) | ÷ max speed |
| 4–15 | 12 LiDAR ray distances (obstacles + walls, max range 30) | mapped to [−1, 1] |

### Action Space — `Box(-1, 1, shape=(2,))`

Continuous 2D acceleration command, scaled by `max_accel = 2.0`.

### Reward Function

| Component | Value | When |
|---|---|---|
| Target reached | **+100** | terminal |
| Collision / out of bounds | **−100** | terminal |
| Progress shaping | +4.0 × (distance reduced this step) | every step |
| Step penalty | −0.1 | every step |
| Obstacle proximity | −0.5 × (5 − d) | when nearest obstacle surface d < 5 units |

The dense progress term guides early exploration; the proximity term teaches clearance before collisions happen; the step penalty discourages loitering. All weights are constructor parameters set from the YAML config. The weights are deliberately balanced so that the maximum proximity penalty (0.5 × 5 = 2.5/step) **exceeds** the maximum progress reward (4.0 × 0.5 = 2.0/step) — skimming an obstacle at full speed is always net-negative, a property enforced by a unit test.

## Installation

```bash
uv sync            # creates .venv from uv.lock (Python 3.11+)
uv run pytest      # 24 tests
```

## Usage

```bash
# Train SAC — the winning algorithm (1.5M steps, checkpoints -> models_sac/)
uv run python train.py --config configs/sac_config.yaml

# Train PPO (8M steps, checkpoints -> models/)
uv run python train.py --config configs/ppo_config.yaml

# Evaluate a trained model
uv run python evaluate.py --model models_sac/sac_aeronav_final.zip --config configs/sac_config.yaml --algo SAC --episodes 100

# Render a demo episode to GIF/MP4
uv run python render_demo.py --model models_sac/sac_aeronav_final.zip --algo SAC --seed 2 --output results/demos/demo.gif

# Run environment tests (from repo root)
uv run pytest

# Training curves
uv run tensorboard --logdir tb_logs
```

## Training Setup

PPO (`MlpPolicy`, **256×256 network**, entropy bonus 0.01) — lr 3e-4, 2048 steps/rollout, batch 64, γ 0.99, GAE λ 0.95, clip 0.2 — for 8M timesteps with an **obstacle-count curriculum**: the training env starts with 0 obstacles (pure goal-seeking) and ramps to the full 5 on a timestep schedule (0 → 2 → 3 → 4 → 5 at 0 / 200k / 500k / 900k / 1.4M steps, leaving 6.6M steps at full difficulty). The eval env always runs the full 5-obstacle task, so the evaluation curve measures true task performance throughout. An `EvalCallback` evaluates 20 episodes every 25k steps. Full configuration in [`configs/ppo_config.yaml`](configs/ppo_config.yaml).

The capacity and exploration settings matter on this task: with the default 64×64 network and no entropy bonus, success plateaus around 60%; the 256×256 network with `ent_coef = 0.01` reaches 85% under the same reward and curriculum.

**SAC** (`MlpPolicy`, 256×256, auto-tuned entropy, replay buffer 1M, batch 256) trains for only **1.5M steps** with a proportionally compressed curriculum — being off-policy, it reuses every transition many times. Full configuration in [`configs/sac_config.yaml`](configs/sac_config.yaml).

## Results

![Training curves](results/plots/training_curves.png)

*Evaluation always runs the full 5-obstacle task. SAC clears the 90% target inside 1M steps; PPO oscillates in the 60–100% band through 8M without converging above it.*

Each iteration's best deliverable, evaluated over **100 randomized episodes**:

| Metric | PPO baseline (300k, old reward, 64×64) | + reward rebalance + curriculum (3M) | + 256×256 net + entropy 0.01 (4M) | + ×2 budget (8M, best ckpt) | **SAC (1.5M)** | Target |
|---|---|---|---|---|---|---|
| Success rate | 47% | 61% | 85% | 86% | **97%** ✅ | ≥ 90% |
| Collision rate | 31% | 28% | 10% | 8% | **3%** ✅ | ≤ 5% |
| Timeout rate | 22% | 11% | 5% | 6% | **0%** | — |
| Avg. episode length | 191 steps | 147 steps | 136 steps | 140 steps | 117 steps | — |
| Avg. episode reward | — | 145.9 ± 140.6 | 221.8 ± 114.4 | 226.7 ± 110.0 | **258.5 ± 79.0** | — |

Two ablations of the champion recipe were also run and *lost* (full write-ups in [`docs/experiment_notes.md`](docs/experiment_notes.md)): doubling LiDAR to 24 rays dropped success to 61% at equal compute (larger observations slow learning), and RecurrentPPO reached 79% while training ~8× slower per step (the task is Markovian enough that memory buys no information).

### Target: why ≥ 90%?

Published results for comparable LiDAR/PPO-based navigation tasks consistently land in the **90–94%** range: a [comparative PPO vs. DQN study for UAV obstacle avoidance](https://www.sciencedirect.com/science/article/pii/S2405896325010201) reports 94% for PPO, [LiDAR-based drone navigation with SB3 PPO](https://arxiv.org/pdf/2307.14313) reaches 91%, [PPO navigation in urban environments](https://www.academia.edu/114420226/PPO_based_Reinforcement_Learning_for_UAV_Navigation_in_Urban_Environments) reports ~90%, and a [temporally-aware DRL approach for dynamic obstacle avoidance](https://www.mdpi.com/2504-446X/10/7/505) achieves 91.9% — the latter on *harder, dynamic* scenes. Since this environment uses only static obstacles, **≥ 90% success with ≤ 5% collisions** is the appropriate bar. The final SAC agent clears it on both counts (97% / 3%).

### How the result was reached

Three PPO iterations closed most of the distance (47% → 61% → 85%): reward rebalancing + curriculum fixed the skimming incentive and halved timeouts; the larger network + entropy bonus broke the ~60% capacity/exploration plateau. PPO then **saturated at ~85–86%**, and three experiments bounded the failure mode:

1. **Not perception** — doubling LiDAR resolution (24 rays) *hurt* at equal compute (61%).
2. **Not memory** — RecurrentPPO trailed the feedforward policy (79%) at ~8× the cost per step.
3. **Not budget** — doubling training to 8M steps moved success only 85% → 86% (within sampling noise).

What broke the ceiling was **switching to SAC**: 97% success in 1.5M steps — a 5× smaller environment budget. Two mechanisms plausibly explain the jump: the replay buffer keeps rare hard layouts (obstacle clusters on the start–target line) in the training distribution instead of discarding them after one on-policy pass, and auto-tuned entropy sustains exploration exactly where the policy is still uncertain. The full run log, including negative results, lives in [`docs/experiment_notes.md`](docs/experiment_notes.md).

## Limitations

- Point-mass dynamics — no orientation, thrust model, or wind; not a flight simulator.
- Static obstacles only; the world is fully observable through LiDAR + target vector.
- Single fixed difficulty (5 obstacles); success rate is sensitive to obstacle density.
- Single-seed training runs; a rigorous comparison would average over 3–5 seeds.

## Future Work

- Safety layer / action shielding (clip actions that steer into near obstacles) — the literature's lever for pushing the remaining 3% collisions toward zero.
- Multi-seed runs for statistically rigorous PPO vs. SAC curves.
- Sensor noise and domain randomization for robustness.
- Longer term: AirSim integration, Jetson inference demo.
- An experimental multi-agent pursuit-evasion environment (PettingZoo) is archived on the `experimental/pursuit-evasion` branch; it is unfinished and not part of v1.0.

## Project Structure

```text
├── configs/                    # ppo_config.yaml, sac_config.yaml
├── envs/uav_navigation_env.py  # custom Gymnasium environment
├── algos.py                    # PPO / RecurrentPPO / SAC registry
├── curriculum.py               # obstacle-count curriculum callback
├── train.py                    # config-driven training (checkpoints + eval)
├── evaluate.py                 # success/collision/timeout metrics
├── render_demo.py              # rollout -> GIF/MP4
├── tests/                      # env API, reward invariants, curriculum, algos
├── docs/experiment_notes.md    # full run log incl. negative results
└── results/                    # plots and demo media
```
