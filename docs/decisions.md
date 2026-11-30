# Design decisions

Each entry: what was chosen, at least two alternatives, and why. Newest last.

## D1 — Freeze v0 with an annotated tag (`v0-legacy`)
- **Chosen:** annotated tag on `8aed88e`, the commit that produced the original results.
- **Alternatives:** (a) a `v0` branch; (b) no marker, rely on commit hashes in notes.
- **Why:** a tag never moves, so "these numbers came from `v0-legacy`" stays true after fixes land. A branch can silently advance; a bare hash is easy to lose.

## D2 — Archive multi-agent work on a branch instead of keeping it on `main`
- **Chosen:** `experimental/pursuit-evasion` branch; removed from `main` with its tests and the PettingZoo/SuperSuit dependencies.
- **Alternatives:** (a) keep it on `main` labelled "experimental"; (b) delete it outright.
- **Why:** it has known bugs (evader ignores walls, exploitable pursuer proximity bonus) and is out of scope for v1.0. Unfinished code on `main` sets the bar for the whole repo; deleting it throws away working code that may be revisited.

## D3 — `pyproject.toml` + `uv.lock` instead of `requirements.txt`
- **Chosen:** uv with a committed lockfile; CI runs `uv sync --frozen`, CPU-only torch on Linux.
- **Alternatives:** (a) `requirements.txt` with `>=` bounds (previous state); (b) `pip-tools` compiled requirements; (c) conda environment file.
- **Why:** `>=` bounds resolve to whatever is newest on install day, so results and tests can change without a code change. uv was already the program's tool; one file declares, one file pins, `--frozen` makes CI fail instead of silently re-resolving.

## D4 — Ruff with a narrow rule set (E4/E7/E9/F/I)
- **Chosen:** pyflakes errors, import sorting and syntax-level pycodestyle rules only.
- **Alternatives:** (a) ruff's current default set (63 findings, mostly typing-style modernisation); (b) no linter.
- **Why:** catches real defects (unused/undefined names) without a style-only diff mixing into the correctness fixes. Broader rules can be added once v1 code exists.
