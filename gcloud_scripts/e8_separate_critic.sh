#!/usr/bin/env bash
# Google Cloud copy of scripts/e8_separate_critic.sh, written by gcloud_scripts/convert_euler_scripts.sh: edit the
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

# E8 separate critic follow-up (Dec 2, user: "both separate critic and discrete action, so one run with separate critic
# with continueous and another with separate critic and discrete acitons. Aslo for the LSTM case, run separate critic
# with auxiliary losses. Also do GRU with separate critic"). In the training probe (gcloud_scripts/e8_lstm_training_probe.sh,
# 20261201_103322) the told-nothing LSTM-BPTT64 learned in 5 of 5 seeds with discrete actions (13-25 eval goals per
# episode) and in every finished seed with separate actor and critic networks (17-21), against 1 of 5 before. The
# separate critic with continuous actions is that probe's lstm_sep arm and is not rerun here. Each arm below is a
# separate critic run on the probe's seeds and settings:
#   lstm_sep_disc     LSTM, discrete 3 actions
#   lstm_sep_lc       LSTM + loop closure aux 0.1 (E8's 80 / 160 thresholds, backbone routing, depth off since its
#   lstm_sep_lc_disc  target is in the input unless masked), continuous / discrete; e8_lc_coeff's best setting
#   gru_sep           GRU-BPTT64, continuous / discrete
#   gru_sep_disc
#   lstm_sep_lcfull_disc   LSTM discrete + loop closure with full routing (Mirowski et al. 2017: into the encoder too)
#   lstm_sep_lcfull1_disc  at 0.1 / 1.0 (added Dec 7, run on Google Cloud with E8_SEP_ARMS into a new timestamp)
# Read like the probe: seeds that learn (eval goals per episode above 2 by iteration 1000) and the final level.
#   sbatch -A active-grace-5160 -p cpun4s80 --job-name=e8_separate_critic_launcher --time=72:00:00 --ntasks=1 --cpus-per-task=1 --mem-per-cpu=4G \
#       --output=/projects/active-grace-5160/results/semproj/e8_separate_critic/launcher_%j.out gcloud_scripts/e8_separate_critic.sh
# 4G for the launcher: its Hydra/submitit processes (one per arm) each hold ~0.45 GB once torch is imported;
# the 5-arm launcher peaked at 2.3 GB, the probe's 6 at 2.6 GB (sacct MaxRSS)
# 4G per job: the probe's separate critic runs peaked at 1.4-2.1 GB (sacct MaxRSS), and at 6G the per-user memory
# cap (QOSMaxMemoryPerUser) let only ~4 run at once
GROUP_NAME="e8_separate_critic"
read -r -a SEEDS <<< "${E8_SEP_SEEDS:-100 101 102 103 104}"
EPISODE=4096
TARGET_EPISODE=4096
LSTM_LR=3e-4                      # E0's LSTM rate, the pilot's arm A
GOAL_RADIUS=16
TIMEOUT=1440                      # min; the probe's separate critic runs took 6 h 46-50 min with their scoring
NOW=${E8_SEP_TIMESTAMP:-$(date +"%Y%m%d_%H%M%S")}
# Only these arms when set, e.g. to rerun one into the same timestamp (E8_SEP_ARMS="lstm_sep_lc_disc"). The first
# attempt's W&B runs stay in the group: log_metrics_to_wandb.py logs only the newest run of each seed
ARMS=${E8_SEP_ARMS:-}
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
    [[ -n "${ARMS}" && " ${ARMS} " != *" ${label} "* ]] && return 0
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

# The pilot's recurrent arm A: BPTT64 with 16 envs per minibatch (128 updates of 1024 samples), clip head, here with
# separate actor and critic networks
SEP64=(backbone.bptt_window_size=64 algorithm.minibatch_size=16 algorithm.lr="${LSTM_LR}" backbone.separate_critic=true)
# e8_lc_coeff's loop closure setting (12.4 goals per episode on seed 100 at 0.1)
LC=(head.auxiliary_head.enabled=true head.auxiliary_head.depth_coeff=0.0 head.auxiliary_head.loop_closure_coeff=0.1
    head.auxiliary_head.loop_closure_grad=backbone head.auxiliary_head.eta1=80 head.auxiliary_head.eta2=160)
# Mirowski et al. 2017's routing: loop closure also trains the (actor's) encoder. e4_lc_routing collapsed at full 1.0
# with a shared actor-critic trunk; with the critic separate it only reaches the actor's encoder + LSTM (Dec 7)
LC_FULL=(head.auxiliary_head.enabled=true head.auxiliary_head.depth_coeff=0.0 head.auxiliary_head.loop_closure_grad=full
         head.auxiliary_head.eta1=80 head.auxiliary_head.eta2=160)

# A mistyped arm would skip every arm and still end COMPLETED
LABELS="lstm_sep_disc lstm_sep_lc lstm_sep_lc_disc gru_sep gru_sep_disc lstm_sep_lcfull_disc lstm_sep_lcfull1_disc"
for arm in ${ARMS}; do
    [[ " ${LABELS} " == *" ${arm} "* ]] || { echo "Unknown arm in E8_SEP_ARMS: ${arm} (arms: ${LABELS})" >&2; exit 1; }
done

cd "${PROJECT_ROOT}"
run lstm_sep_disc    4G backbone=lstm_backbone "${SEP64[@]}" env.action_type=discrete &
run lstm_sep_lc      4G backbone=lstm_backbone "${SEP64[@]}" "${LC[@]}" env.action_type=continuous &
run lstm_sep_lc_disc 4G backbone=lstm_backbone "${SEP64[@]}" "${LC[@]}" env.action_type=discrete &
run gru_sep          4G backbone=gru_backbone  "${SEP64[@]}" env.action_type=continuous &
run gru_sep_disc     4G backbone=gru_backbone  "${SEP64[@]}" env.action_type=discrete &
run lstm_sep_lcfull_disc  4G backbone=lstm_backbone "${SEP64[@]}" "${LC_FULL[@]}" \
    head.auxiliary_head.loop_closure_coeff=0.1 env.action_type=discrete &
run lstm_sep_lcfull1_disc 4G backbone=lstm_backbone "${SEP64[@]}" "${LC_FULL[@]}" \
    head.auxiliary_head.loop_closure_coeff=1.0 env.action_type=discrete &
wait
