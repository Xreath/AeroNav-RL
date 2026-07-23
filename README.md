# AeroNav-RL

**Reinforcement learning for 2D UAV-like autonomous navigation** — a custom Gymnasium environment where a point-mass agent with simulated LiDAR learns to reach a target while avoiding obstacles, trained with PPO (Stable-Baselines3).

![Trained agent navigating to the target](results/demos/demo.gif)

*Trained PPO agent (blue) navigating around obstacles (red) to the target (green). Gray lines are the 12 LiDAR rays.*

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
uv venv && source .venv/bin/activate   # Python 3.10+
uv pip install -r requirements.txt
```

## Usage

```bash
# Train PPO (300k steps by default, checkpoints -> models/)
python train.py --config configs/ppo_config.yaml

# Evaluate a trained model
python evaluate.py --model models/best_model.zip --episodes 100

# Render a demo episode to GIF/MP4
python render_demo.py --model models/ppo_aeronav_final.zip --seed 14 --output results/demos/demo.gif

# Run environment tests (from repo root)
python -m pytest tests/

# Training curves
tensorboard --logdir tb_logs
```

## Training Setup

PPO (`MlpPolicy`) with standard hyperparameters — lr 3e-4, 2048 steps/rollout, batch 64, γ 0.99, GAE λ 0.95, clip 0.2 — for 3M timesteps with an **obstacle-count curriculum**: the training env starts with 0 obstacles (pure goal-seeking) and ramps to the full 5 on a timestep schedule (0 → 2 → 3 → 4 → 5 at 0 / 300k / 800k / 1.4M / 2M steps). The eval env always runs the full 5-obstacle task, so the evaluation curve measures true task performance throughout. An `EvalCallback` evaluates 20 episodes every 25k steps. Full configuration in [`configs/ppo_config.yaml`](configs/ppo_config.yaml).

## Results

![Training curves](results/plots/training_curves.png)

*Dotted vertical lines mark curriculum stage changes (train-env obstacle count). Evaluation always runs the full 5-obstacle task.*

Final model (3M steps), evaluated over **100 randomized episodes**:

| Metric | Baseline (300k, old reward) | + reward rebalance + curriculum (3M) | Target |
|---|---|---|---|
| Success rate | 47% | **61%** | ≥ 90% |
| Collision rate | 31% | 28% | ≤ 5% |
| Timeout rate | 22% | **11%** | — |
| Avg. episode length | 191 steps | 147 steps | — |

### Target: why ≥ 90%?

Published results for comparable LiDAR/PPO-based navigation tasks consistently land in the **90–94%** range: a [comparative PPO vs. DQN study for UAV obstacle avoidance](https://www.sciencedirect.com/science/article/pii/S2405896325010201) reports 94% for PPO, [LiDAR-based drone navigation with SB3 PPO](https://arxiv.org/pdf/2307.14313) reaches 91%, [PPO navigation in urban environments](https://www.academia.edu/114420226/PPO_based_Reinforcement_Learning_for_UAV_Navigation_in_Urban_Environments) reports ~90%, and a [temporally-aware DRL approach for dynamic obstacle avoidance](https://www.mdpi.com/2504-446X/10/7/505) achieves 91.9% — the latter on *harder, dynamic* scenes. Since this environment uses only static obstacles, **≥ 90% success with ≤ 5% collisions** is the appropriate bar, and the current 47% marks this model as a baseline, not a finished result.

### Analysis of the gap

Reward rebalancing and the curriculum lifted success from 47% → 61% and halved timeouts, but the curve plateaus around 55–70% with high variance after ~1.5M steps — the remaining bottleneck looks like policy capacity and exploration, not the training budget:

1. **Network capacity** — the default 64×64 MLP may be too small to map 12 LiDAR rays to routing decisions around obstacle clusters (an experiment with a 256×256 network + entropy bonus 0.01 is in progress).
2. **Local optima** — with purely reactive (memoryless) control, the greedy progress term can trap the agent oscillating in front of obstacle clusters that block the direct path; ~11% of episodes still time out.
3. **Perception** — 12 rays at 30 range leave large angular gaps; more rays or frame-stacking would give the policy a richer picture.

## Limitations

- Point-mass dynamics — no orientation, thrust model, or wind; not a flight simulator.
- Static obstacles only; the world is fully observable through LiDAR + target vector.
- Single fixed difficulty (5 obstacles); success rate is sensitive to obstacle density.
- PPO only so far; SAC comparison is planned once the PPO baseline hits target.

## Future Work

- Larger policy network and entropy-bonus tuning (in progress).
- More LiDAR rays / frame stacking against reactive-control local optima.
- PPO vs. SAC comparison.
- Sensor noise and domain randomization for robustness.
- Longer term: AirSim integration, multi-agent scenarios, Jetson inference demo.

## Project Structure

```text
├── configs/ppo_config.yaml     # env + PPO + training hyperparameters
├── envs/uav_navigation_env.py  # custom Gymnasium environment
├── train.py                    # PPO training with checkpoints + eval callback
├── evaluate.py                 # success/collision/timeout metrics
├── render_demo.py              # rollout -> GIF/MP4
├── tests/test_env.py           # Gymnasium API + SB3 check_env tests
└── results/                    # plots and demo media
```
