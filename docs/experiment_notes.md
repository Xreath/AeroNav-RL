# AeroNav-RL Experiment Notes

## Project Setup
- Python 3.10+ virtual environment created via `uv venv`.
- Core dependencies: `gymnasium`, `stable-baselines3`, `sb3-contrib`, `torch`, `numpy`, `matplotlib`, `pyyaml`.

## Environment Architecture (Milestone 1)
- **Environment Class**: `UAVNavigationEnv` in `envs/uav_navigation_env.py`
- **Observation Space**: Continuous vector containing relative target offset $[\Delta x, \Delta y]$, agent velocity $[v_x, v_y]$, and $N$ LiDAR distance readings.
- **Action Space**: Continuous 2D acceleration $[a_x, a_y] \in [-1.0, 1.0]$.
- **Physics**: 2D point-mass kinematics with damping.

## Run Log (Milestone 4)

All numbers are 100-episode evaluations of each run's final model on the
full 5-obstacle task. Target (literature-based): ≥90% success, ≤5% collision.

| Run | Change vs. previous | Success | Collision | Timeout |
|---|---|---|---|---|
| 1. Baseline | 300k steps, old reward (progress 5.0 / proximity 0.2), 64×64 | 47% | 31% | 22% |
| 2. Reward + curriculum | progress 4.0 / proximity 0.5 (skimming net-negative), obstacle curriculum 0→5, 3M steps | 61% | 28% | 11% |
| 3. Capacity + exploration | net_arch 256×256, ent_coef 0.01, compressed curriculum, 4M steps | **85%** | **10%** | 5% |
| A. 24 LiDAR rays | num_lidar_rays 12→24 (obs 16→28 dims), otherwise = run 3 | 61% | 17% | 22% |
| B. RecurrentPPO | MlpLstmPolicy (LSTM memory), 12 rays, 3M steps | 79% | 18% | 3% |
| 4. ×2 budget | run 3 recipe, 8M steps (6.6M at full difficulty); best ckpt | 86% | 8% | 6% |
| 5. SAC | off-policy, auto entropy, 256×256, 1.5M steps | **97%** | **3%** | **0%** |

**Negative result (run A):** doubling LiDAR resolution *hurt* (85% → 61%)
within the same 4M-step budget. The eval curve was still slowly rising at
4M, suggesting the larger observation slows learning rather than breaking
it — but at equal compute, 12 rays is clearly the better trade. Timeouts
quadrupled (5% → 22%): the policy is less decisive, consistent with a
harder credit-assignment problem, not with a perception win.

**Negative result (run B):** LSTM memory did not beat the feedforward
champion (79% vs 85%) while costing ~8× more wall-clock per step
(330–470 fps vs ~2900). Timeouts nearly vanished (3%) but collisions
nearly doubled (18% vs 10%) — the recurrent policy commits to motion but
not more safely. The task appears sufficiently Markovian with LiDAR +
target vector; memory adds optimization cost without an information gain.
At equal wall-clock, feedforward PPO wins decisively.

**Saturation (run 4):** doubling the budget moved success only 85% → 86%
(n=100, within sampling noise; SE ≈ 3.5%). The eval curve oscillates
60–100% per 20-episode sample from ~2M steps onward without converging
above 90%. Together with runs A and B this bounds the failure mode: not
perception, not memory, not compute — the residual ~8% collisions happen
on hard layouts (obstacle clusters on the start–target line), and reward
shaping alone does not eliminate them.

**Target met (run 5, SAC):** 97% / 3% / 0% at 1.5M steps — a 5× smaller
env budget than PPO's 8M, clearing both targets (≥90% success, ≤5%
collision). Eval curve reaches ~100% per 20-ep sample before 1M steps and
stays there (98% average after the curriculum completes). Interpretation:
the replay buffer keeps rare hard layouts in the training distribution
(on-policy PPO sees each once and moves on), and auto-tuned entropy keeps
exploration alive precisely where the policy is uncertain. Same env,
reward, and curriculum idea as PPO — the algorithm switch alone closed
the gap that architecture, perception, and budget scaling could not.
