# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

ETH IVIA Lab semester project: a controlled comparison of RL design choices for 2D indoor navigation (observation encoding, memory backbone, auxiliary losses, action space, reward). PPO agents are egocentric and see only ray casts in room floorplans (`rooms/*.json`). Results feed a semester report and the workshop paper "Perceive, Remember, or Be Told".

**Load the `semproj-rl-navigation` skill (`.claude/skills/semproj-rl-navigation/`) for any task here.** It holds the code map, experiment knobs, validity pitfalls, Euler sweep template, statistics conventions and house style. Don't duplicate it here; update it when it goes stale. `reports/Final paper and experiment plan.md` is the source of truth for what to run (experiments E0–E9; specs for newer ones are in `reports/E*.md`).

## Ground rules

- No git commits or pushes unless asked in that conversation.
- Fix bugs you come across and list each one (file:line) in your final message.
- Training runs go to Euler via SLURM. Locally, only smoke tests and short timing probes; ask before anything longer. Sweeps never run locally. When suggesting a run, give a ready-to-run command or script.
- For coding work, also load the user-level `ponytail` skill (smallest complete change, short reply) and use `ponytail-review` for reviews. The ground rules here and the project skill's validity pitfalls still apply on top of it.
- LSTM is the default recurrent backbone; GRU only where the plan says. Never report "best of LSTM and GRU".

## Environment and commands

This checkout lives on Euler (`/cluster/home/eazevedo`); `scratch` is a symlink to `/cluster/scratch/eazevedo`, where sweep outputs go (`/cluster/scratch/eazevedo/semproj/<group>`; purged periodically).

```bash
# Python venv (uv, pinned requirements.txt, Python 3.11): ~/venvs/semproj
bash scripts/build_venv.sh                       # rebuild from scratch
uv pip install --python ~/venvs/semproj/bin/python <pkg>   # then add the pin to requirements.txt

# Smoke test: 2 PPO iterations, tiny env counts, W&B off, temp output dir
bash .claude/skills/semproj-rl-navigation/scripts/smoke_test.sh ~/venvs/semproj/bin/python
bash .claude/skills/semproj-rl-navigation/scripts/smoke_test.sh ~/venvs/semproj/bin/python backbone=lstm_backbone

# Tests: only these are current (≈7 min, all pass); the other files in tests/ use old config keys and are stale
~/venvs/semproj/bin/python -m pytest -q tests/test_experiment_features.py tests/test_multi_goal.py \
    tests/test_multi_object.py tests/test_loop_closure_respawn.py tests/test_transfer_and_encodings.py
~/venvs/semproj/bin/python -m pytest -q tests/test_multi_goal.py -k <name>    # single test

# Single training run (Hydra; overrides as key=value)
~/venvs/semproj/bin/python scripts/train.py env.room_path=rooms/four_room.json backbone=lstm_backbone seed=0
# Sweeps: self-contained scripts/e*.sh, sbatch'd with --time=24:00:00 (they block on hydra/launcher=euler)
```

**Google Cloud** (IVIA JIT Slurm cluster, second cluster): repo at `/projects/active-grace-5160/semproj-rl-comparison`, venv `/projects/active-grace-5160/venvs/semproj`, `hydra/launcher=gcloud`. Its scripts live in `gcloud_scripts/`; keep `scripts/` for Euler. The sweep copies there are generated: edit `scripts/<name>.sh`, then `bash gcloud_scripts/convert_euler_scripts.sh`. Access, capacity and the 10 Jan 2027 expiry are in the skill's `references/gcloud.md`.

## Architecture (big picture)

- **`scripts/train.py`** is the Hydra entry point (`configs/base.yaml` composes `algorithm/ env/ observation/ backbone/ head/`). It builds agent → env + eval env → buffer → algorithm through `utils/factory.py`, trains, reloads `best.pt`, records a video and writes per-seed metric arrays. Device is forced to CPU.
- **Run naming:** `variant_name(cfg)` / `run_names(cfg)` in `train.py` build the storage and W&B name from every varied setting; outputs land in `<storage>/{models,eval_metrics}/<timestamp>/<room>/<architecture>/seed_<s>`. Every new config knob must be added there, or sweep runs overwrite each other. Analysis scripts (`e4_promotion.py`, `seed_stats.py`, `report_to_wandb.py`) parse these names, and folder names must stay under 255 bytes.
- **`envs/navigation_env.py`**: one vectorised env where all state is `(num_envs, …)` torch tensors; resets are masked by `done`. Rays `(E, 7, R)` come from `envs/env_utils.RayCast`; `info["success"]`, not `terminated`, marks success.
- **Algorithms (`algorithms/ppo.py`):** `MLPPPO` for the MLP backbone, `RecurrentPPO` (truncated-BPTT windows, needs `env.num_envs % algorithm.minibatch_size == 0`) for LSTM/GRU. Buffers in `algorithms/buffers/`, early stopping on an EMA of eval success.
- **Models (`models/`):** embeddings (MLP, CNN, frame-stack, grid cell) → backbone (MLP, LSTM/GRU) → heads (policy, value, depth / loop-closure aux). `cfg.env.proprio_dim` and `ray_dim` size both the agent and the buffers.
- **Evaluation:** `utils/metrics.py` + `utils/navigation_mesh.py` (navmesh shortest path, SPL, nDTW); `scripts/evaluate_metrics.py` aggregates a sweep; `scripts/seed_stats.py` and `scripts/paper_figures.py` give paper statistics (IQM, bootstrap CIs, Welch + Holm) and figures. The primary metric is the budget-padded success AUC; the statistical unit is the training seed.

## Hydra gotchas

- `timestamp=20261105_101500` is parsed as the integer `20261105101500`; code uses `str(cfg.timestamp)`.
- Quote list values (`'observation.masked_channels=[3]'`): a bare comma is a sweep separator. Keys not declared in a config need `+key=value`; overriding a removed key fails the whole multirun.
