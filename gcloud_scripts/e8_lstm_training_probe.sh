#!/usr/bin/env bash
# Google Cloud copy of scripts/e8_lstm_training_probe.sh, written by gcloud_scripts/convert_euler_scripts.sh: edit the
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

# E8 LSTM training probe (reports/LSTM training fixes and memory architectures.md, section 4; Dec 1, user: "Add also
# runs using sepparate policy and value networks"). In medium_maze the told-nothing LSTM-BPTT64 learns in 1 seed of
# 5 (e8_lc_coeff reference, seeds 100-104), and every failed run checked sits with its policy mean past the action
# clamp. Each arm changes one thing against that reference, the medium_maze pilot's arm A told-nothing config:
#   lstm_disc   discrete 3 actions: no clamp to drift past (E4 Stage 3's most reliable choice)
#   gru         GRU-BPTT64: bounded state, no cell to accumulate an offset (POPGym's best general-purpose model)
#   lstm_capg   clip head scored with the Clipped Action Policy Gradient log-prob (Fujita & Maeda 2018)
#   lstm_vnorm  value normalisation (algorithm.value_norm; the returns are -1/4096 per step and +1 per rare goal)
#   lstm_sep    separate actor and critic encoders + LSTMs (backbone.separate_critic; Ni et al. 2022)
#   mlp         the MLP on the same seeds, as the reactive reference (its seed 100 should reproduce the pilot's 7.6)
# Read by seeds that learn (eval goals per episode above 2 by iteration 1000) and by the clamp diagnostic
# (e8_multi_goal/medium_diag.py: share of states past the clamp at iterations 200 / 400 / 600).
#   sbatch -A active-grace-5160 -p cpun4s80 --job-name=e8_lstm_probe_launcher --time=40:00:00 --ntasks=1 --cpus-per-task=1 --mem-per-cpu=8G \
#       --output=/projects/active-grace-5160/results/semproj/e8_lstm_probe/launcher_%j.out gcloud_scripts/e8_lstm_training_probe.sh
# 8G for the launcher: its 6 Hydra/submitit processes start together and each imports torch (e8_action_heads.sh)
GROUP_NAME="e8_lstm_probe"
read -r -a SEEDS <<< "${E8_PROBE_SEEDS:-100 101 102 103 104}"
EPISODE=4096
TARGET_EPISODE=4096
LSTM_LR=3e-4                      # E0's LSTM rate, the pilot's arm A
MLP_LR=1e-4
GOAL_RADIUS=16
TIMEOUT=1440                      # min; the pilot's LSTM-BPTT64 took 4 h 05 min with its scoring, the separate
                                  # critic runs two LSTMs
NOW=${E8_PROBE_TIMESTAMP:-$(date +"%Y%m%d_%H%M%S")}
STORAGE=${SCRATCH}/${GROUP_NAME}

# Keep W&B and Hydra off the home folder's file quota
export WANDB_DIR=${STORAGE}/wandb
export WANDB_CACHE_DIR=${STORAGE}/wandb/cache
export WANDB_DATA_DIR=${STORAGE}/wandb/data
mkdir -p "${WANDB_DIR}" "${WANDB_CACHE_DIR}" "${WANDB_DATA_DIR}"

join() { local IFS=","; echo "$*"; }

# The E8 maze since Nov 29, and the pilot's transfer targets
MAZE="rooms/medium_maze.json"
TARGETS="[$(cd "${PROJECT_ROOT}" && ls rooms/procgen/hard15x6_*.json rooms/procgen/perfect15x6_*.json \
    rooms/medium_maze.json rooms/hard_maze.json | grep -v "${MAZE}" | paste -sd, -)]"

# run <label> <memory per job> [overrides...]: arm A told nothing (respawn after each goal), the pilot's settings
run() {
    local label=$1 mem=$2
    shift 2
    python scripts/train.py --multirun \
        hydra/launcher=gcloud \
        hydra.sweep.dir="${STORAGE}/multirun/${NOW}/${label}" \
        hydra.launcher.submitit_folder="${STORAGE}/logs/%j" \
        hydra.launcher.timeout_min="${TIMEOUT}" \
        hydra.launcher.mem_per_cpu="${mem}" \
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
        "$@" \
        || echo "Some training jobs failed or hit the timeout" >&2
}

# The pilot's recurrent arm A: BPTT64 with 16 envs per minibatch (128 updates of 1024 samples), clip head
LSTM64=(backbone.bptt_window_size=64 algorithm.minibatch_size=16 algorithm.lr="${LSTM_LR}")

cd "${PROJECT_ROOT}"
run lstm_disc  4G backbone=lstm_backbone "${LSTM64[@]}" env.action_type=discrete &
run gru        4G backbone=gru_backbone  "${LSTM64[@]}" env.action_type=continuous &
run lstm_capg  4G backbone=lstm_backbone "${LSTM64[@]}" env.action_type=continuous head.action_bound=capg &
run lstm_vnorm 4G backbone=lstm_backbone "${LSTM64[@]}" env.action_type=continuous algorithm.value_norm=true &
run lstm_sep   6G backbone=lstm_backbone "${LSTM64[@]}" env.action_type=continuous backbone.separate_critic=true &
run mlp        4G backbone=mlp_backbone  algorithm.lr="${MLP_LR}" env.action_type=continuous &
wait
