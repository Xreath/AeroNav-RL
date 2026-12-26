# Error gallery

Bugs found in this project, what they looked like, and how they were caught. Each fix is preceded by a failing test.

| # | Bug | Symptom / why it mattered | How found | Status |
|---|---|---|---|---|
| E1 | Proximity penalty uses distance to obstacle surface, but collision happens at `agent_radius` = 1.5. Max live penalty 0.5·(5−1.5) = 1.75 < progress 2.0 → skimming nets +0.15/step. Walls are not penalised at all. | README claimed skimming is always net-negative. | Blind code review (2026-11-30) | open — Phase 1 |
| E2 | `test_default_reward_discourages_obstacle_skimming` compares two constants, not a real `step()` reward. | Test stayed green while E1 existed. | Blind code review | open — Phase 1 |
| E3 | DR wrapper writes `num_obstacles` on every `reset`, overriding the curriculum stage. | The DR run effectively trained without a curriculum. | Blind code review | open — Phase 1 |
| E4 | LiDAR noise added as `σ / max_dist` to an observation scaled by `2 / max_dist` → effective σ is half the documented value; `obs_bias` applied to all channels, not only LiDAR. | DR "robustness" was measured under weaker noise than reported. | Blind code review | open — Phase 1 |
| E5 | `evaluate.py` resets without a seed. | Evaluations are not reproducible; two runs of the same model give different numbers. | Blind code review | open — Phase 1 |
| E6 | Goal is checked before collision in the same step; position/goal sampling loops are unbounded `while True`. | A crash-into-goal counts as success; a dense layout could hang `reset`. | Blind code review | open — Phase 1 |
| E7 | `test_sensor_noise_applied` computes a LiDAR difference but asserts nothing about it. | Noise could be absent and the test would pass. | `ruff` F841 (unused variable), Phase 0 | open — replaced by a measured-σ test in Phase 1 |
| E8 | `test_proximity_penalty_in_reward` places the agent at `r + 1.0` from the obstacle centre, inside the `r + 1.5` collision radius, so the step terminates with −100 and the assertion passes for the wrong reason. | The proximity penalty is effectively untested. | Independent fact-check of learning notes (2026-12-09) | open — Phase 1 (place agent at 1 m clearance, also assert `terminated is False`) |
