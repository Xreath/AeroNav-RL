# AeroNav-RL Experiment Notes

## Project Setup
- Python 3.10+ virtual environment created via `uv venv`.
- Core dependencies: `gymnasium`, `stable-baselines3`, `torch`, `numpy`, `matplotlib`, `pyyaml`.

## Environment Architecture (Milestone 1)
- **Environment Class**: `UAVNavigationEnv` in `envs/uav_navigation_env.py`
- **Observation Space**: Continuous vector containing relative target offset $[\Delta x, \Delta y]$, agent velocity $[v_x, v_y]$, and $N$ LiDAR distance readings.
- **Action Space**: Continuous 2D acceleration $[a_x, a_y] \in [-1.0, 1.0]$.
- **Physics**: 2D point-mass kinematics with damping.
