#!/usr/bin/env bash
# Google Cloud copy of scripts/e8_lc_coeff.sh, written by gcloud_scripts/convert_euler_scripts.sh: edit the
# Euler script and rerun the converter. Times and memory in the comments were measured on Euler.
set -euo pipefail

JIT_ID=active-grace-5160
PROJECT_NAME=semproj
SCRATCH=/projects/${JIT_ID}/results/${PROJECT_NAME}   # project disk, deleted when the JIT project expires
VENV=/projects/${JIT_ID}/venvs/${PROJECT_NAME}   # gcloud_scripts/build_venv.sh
export SBATCH_ACCOUNT=${JIT_ID} SBATCH_PARTITION=cpun4s80   # for every sbatch in this script
# W&B offline: ~140 runs initialising online at once all died in wandb.login / wandb.init (Dec 7, even at
# a 600 s timeout; one run alone took 2 s) and still ended COMPLETED. Each training run uploads itself
# while it trains (train.py: wandb beta sync --live); the end-of-sweep summary runs need a wandb sync.
# The submitit jobs inherit these
export WANDB_MODE=offline WANDB_LIVE_SYNC=1 WANDB_INIT_TIMEOUT=600 WANDB_X_SERVICE_WAIT=300
# Under sbatch the script runs from a copy in /var/spool/slurm, so BASH_SOURCE
# points there; resolve the repo from the submission directory instead.
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    PROJECT_ROOT="$(git -C "${SLURM_SUBMIT_DIR}" rev-parse --show-toplevel)"
else
    PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
fi


if [ ! -x "${VENV}/bin/python" ]; then
    echo "No venv at ${VENV}. Create it with uv first:" >&2
    echo "  uv venv --python 3.11 ${VENV}" >&2
    echo "  uv pip install --python ${VENV}/bin/python --no-deps -r ${PROJECT_ROOT}/requirements.txt" >&2
    exit 1
fi
# The submitit jobs run the launcher's sys.executable, i.e. this venv's python
set +u
source "${VENV}/bin/activate"
set -u

# E8 loop closure coefficient ablation (report: reports/Loop closure auxiliary loss gradients.md, "Update Nov 29";
# reports/E8 LSTM training failure.md, section 4). The medium_maze pilot's told-nothing LSTM-BPTT64 (scripts/
# e8_multi_goal.sh, timestamp 20261129_104259, clip head) plus the loop closure head, at 5 coefficients. Told nothing
# is the arm loop closure is for: it should make the LSTM integrate its own path (Mirowski et al. 2017), the
# information the told-position arm gets as an input. Nov 29, user: "make do an ablation loop closure coeficients".
# Settings from the Nov 29 re-check against Mirowski et al. 2017:
#   - thresholds of one and two corridor widths of medium_maze (eta1 80, eta2 160), the paper's 1 and 2 squares.
#     E4's 20 / 40 labelled 54-77% of the first iterations' steps as loops (an agent dithering near its start);
#   - loop_closure_grad=backbone: the supervisor's rule, and in e4_lc_routing the encoder path was what made full
#     routing at 1.0 stop moving (4 of 5 seeds), while backbone routing solved 5 of 5;
#   - coefficients 0.01-1.0: at 1.0 the loop closure gradient on the LSTM was ~5x the task's, at 0.1 about equal,
#     and the paper's grid ({1, 3.33, 10}) sits on unclipped rewards of 1-10 against this env's 1 per goal;
#   - depth off (its target is in the input unless masked, and masked + colour off is blind);
#   - the label history restarts at every respawn (algorithms/ppo.py, collect_rollout).
# One more run at E4's 20 / 40 and coefficient 0.1 separates the threshold change from the coefficient.
# The reference at coefficient 0 is the pilot's run itself (seed 100, same config otherwise): 10.84 eval goals per
# episode at iteration ~375, then the clip-head collapse (speed mean below 0). The clip head is kept so the runs
# compare with it; the Beta pilot (gcloud_scripts/e8_lstm_beta_pilot.sh) tests the head separately.
#   sbatch -A active-grace-5160 -p cpun4s80 --job-name=e8_lc_coeff_launcher --time=40:00:00 --ntasks=1 --cpus-per-task=1 --mem-per-cpu=2G \
#       --output=/projects/active-grace-5160/results/semproj/e8_lc_coeff/launcher_%j.out gcloud_scripts/e8_lc_coeff.sh
# More seeds of one coefficient at 80 / 160 on the ablation's timestamp, without the 20 / 40 run (Nov 30, user: "launch
# 4 more seeds of LC 0.1 at 80/160"; 0.1 reached 12.4 goals per episode on seed 100):
#   E8_LC_TIMESTAMP=20261129_225643 E8_LC_SEEDS="101 102 103 104" E8_LC_COEFFS=0.1 E8_LC_ETA20=0 sbatch -A active-grace-5160 -p cpun4s80 ... (as above)
# The matched reference on those seeds, the same config with the aux head off, i.e. the medium_maze pilot's told-nothing
# LSTM (its seed 100 is the pilot run itself; Nov 30, user: "Yes, launch it"):
#   E8_LC_TIMESTAMP=20261129_225643 E8_LC_SEEDS="101 102 103 104" E8_LC_REFERENCE=1 E8_LC_ETA20=0 sbatch -A active-grace-5160 -p cpun4s80 ... (as above)
GROUP_NAME="e8_lc_coeff"
read -r -a SEEDS <<< "${E8_LC_SEEDS:-100}"        # the pilot run's seed
read -r -a COEFFS <<< "${E8_LC_COEFFS:-0.01 0.03 0.1 0.3 1.0}"
EPISODE=4096
TARGET_EPISODE=4096
LR=3e-4
GOAL_RADIUS=16
TIMEOUT=1440                      # min, as the pilot's LSTM-BPTT64 (4 h 05 min with its scoring)
NOW=${E8_LC_TIMESTAMP:-$(date +"%Y%m%d_%H%M%S")}
STORAGE=${SCRATCH}/${GROUP_NAME}

# Keep W&B and Hydra off the home folder's file quota
export WANDB_DIR=${STORAGE}/wandb
export WANDB_CACHE_DIR=${STORAGE}/wandb/cache
export WANDB_DATA_DIR=${STORAGE}/wandb/data
mkdir -p "${WANDB_DIR}" "${WANDB_CACHE_DIR}" "${WANDB_DATA_DIR}"

join() { local IFS=","; echo "$*"; }

# Extra seeds on the same timestamp get their own sweep folder: Hydra numbers its jobs from 0, so reusing the folder
# would overwrite the first sweep's job configs (the model and metric folders are per seed and don't collide)
SWEEP_SUFFIX=${E8_LC_SEEDS:+_seeds$(IFS=-; echo "${SEEDS[*]}")}

# The E8 maze since Nov 29, and the pilot's transfer targets
MAZE="rooms/medium_maze.json"
TARGETS="[$(cd "${PROJECT_ROOT}" && ls rooms/procgen/hard15x6_*.json rooms/procgen/perfect15x6_*.json \
    rooms/medium_maze.json rooms/hard_maze.json | grep -v "${MAZE}" | paste -sd, -)]"

# run <label> <eta1> <eta2> <coefficients> [aux head on: true | false]
run() {
    local label=$1 eta1=$2 eta2=$3 coeffs=$4 enabled=${5:-true}
    python scripts/train.py --multirun \
        hydra/launcher=gcloud \
        hydra.sweep.dir="${STORAGE}/multirun/${NOW}/${label}${SWEEP_SUFFIX}" \
        hydra.launcher.submitit_folder="${STORAGE}/logs/%j" \
        hydra.launcher.timeout_min="${TIMEOUT}" \
        hydra.launcher.mem_per_cpu=4G \
        backbone=lstm_backbone \
        backbone.bptt_window_size=64 \
        algorithm.minibatch_size=16 \
        algorithm.lr="${LR}" \
        env.action_type=continuous \
        head.auxiliary_head.enabled="${enabled}" \
        head.auxiliary_head.depth_coeff=0.0 \
        head.auxiliary_head.loop_closure_coeff="${coeffs}" \
        head.auxiliary_head.loop_closure_grad=backbone \
        head.auxiliary_head.eta1="${eta1}" \
        head.auxiliary_head.eta2="${eta2}" \
        env.room_path="${MAZE}" \
        env.on_goal=respawn \
        env.information.goal_event_slot=true \
        algorithm.early_stopping.enabled=false \
        env.range_type=fixed \
        env.max_range=1000 \
        "env.transfer.rooms=${TARGETS}" \
        env.transfer.max_steps="${TARGET_EPISODE}" \
        env.goal_radius="${GOAL_RADIUS}" \
        env.colour_mode=off \
        env.goal_mode=random \
        env.information.reserve_info_slots=true \
        env.information.goal_info=none \
        env.information.position_info=none \
        env.gamma=0.999 \
        algorithm.max_steps="${EPISODE}" \
        wandb.group="${GROUP_NAME}" \
        seed="$(join "${SEEDS[@]}")" \
        storage="${STORAGE}" \
        timestamp="${NOW}" \
        || echo "Some training jobs failed or hit the timeout" >&2
}

cd "${PROJECT_ROOT}"
if [[ "${E8_LC_REFERENCE:-0}" == 1 ]]; then
    # Aux head off: the loop closure settings are then unused and out of the storage name
    run A_nothing_lstm64_noaux 80 160 0.0 false &
else
    run A_nothing_lstm64_lc_eta80 80 160 "$(join "${COEFFS[@]}")" &
fi
if [[ "${E8_LC_ETA20:-1}" == 1 ]]; then
    run A_nothing_lstm64_lc_eta20 20 40 0.1 &
fi
wait
