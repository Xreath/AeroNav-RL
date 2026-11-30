# Predict-then-break log

Before each change or experiment: write the prediction, then the observed result. A wrong prediction is the useful part.

| # | Date | Question | Prediction (written before) | Observed | Lesson |
|---|---|---|---|---|---|
| P1 | 2026-11-30 | Removing the multi-agent files but forgetting the `envs/__init__.py` import: how many tests fail? | — | Not run deliberately; by inspection every test does `import envs`, so collection would stop with `ModuleNotFoundError` for all 24. | A package `__init__` is a single point of failure for every importer. |
| P2 | 2026-11-30 | A lockfile-free install today: which SB3 / gymnasium versions, do tests pass? | — | Lock resolved SB3 2.9.2, gymnasium 1.4.0, torch 2.15.0, numpy 2.5.5; 24/24 pass. | Today it works; the lock is what keeps it working next year. |
