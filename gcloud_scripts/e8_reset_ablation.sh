#!/usr/bin/env bash
# Google Cloud copy of scripts/e8_reset_ablation.sh, written by gcloud_scripts/convert_euler_scripts.sh: edit the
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

# E8 reset type ablation (Dec 4, user: "After the auxiliary loss ablations, do a reset type ablation too. For each
# reset type, choose also the best combination with auxiliary loos and one without"). Every E8 run so far used
# env.on_goal=respawn (the goal stays, the agent restarts elsewhere, its memory kept). Here the same arms with:
#   new_goal  the agent stays, the goal is redrawn (min_goal_distance away): remembering the old goal doesn't help
#   end       the episode ends at the goal (one goal per episode, memory reset): no trial to carry anything to
# respawn is the reference and not rerun: e8_separate_critic (lstm_sep_disc, lstm_sep_lc_disc) and e8_sep_depth.
# Arms, all LSTM-BPTT64 with the separate critic and discrete actions (the aux comparison is read in one action space):
#   nores_<reset>  no aux: e8_separate_critic's lstm_sep_disc, the best no-aux arm (23-28.5 goals per episode with
#                  respawn; the GRU's 22-26 doesn't meet the plan's GRU trigger)
#   lc_<reset>     loop closure 0.1 (80 / 160, backbone): e8_separate_critic's lstm_sep_lc_disc
#   dlc_<reset>    depth 1.0 + loop closure 0.1, depth masked, room_local colour: e8_sep_depth's lstm_sep_dlc_disc
# Only the better of lc / dlc runs (by the respawn results), picked with E8_RESET_ARMS into the same timestamp:
#   E8_RESET_ARMS="nores_new_goal nores_end" sbatch -A active-grace-5160 -p cpun4s80 --job-name=e8_reset_launcher --time=72:00:00 --ntasks=1 \
#       --cpus-per-task=1 --mem-per-cpu=4G --output=/projects/active-grace-5160/results/semproj/e8_reset/launcher_%j.out \
#       gcloud_scripts/e8_reset_ablation.sh
# 4G for the launcher (~0.45 GB per Hydra/submitit process, up to 6 arms). 3G per job: the separate critic runs
# peaked at 1.1-2.1 GB (sacct MaxRSS)
GROUP_NAME="e8_reset"
read -r -a SEEDS <<< "${E8_RESET_SEEDS:-100 101 102 103 104}"
EPISODE=4096
TARGET_EPISODE=4096
LSTM_LR=3e-4                      # E0's LSTM rate, the pilot's arm A
GOAL_RADIUS=16
TIMEOUT=1440                      # min; lstm_sep_disc took ~7 h, lstm_sep_lc ~9.8 h with their scoring
NOW=${E8_RESET_TIMESTAMP:-$(date +"%Y%m%d_%H%M%S")}
# Only these arms when set (E8_RESET_ARMS="nores_new_goal nores_end"); a later call with the same
# E8_RESET_TIMESTAMP adds the aux arm next to them
ARMS=${E8_RESET_ARMS:-}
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

# run <label> <memory per job> [overrides...]: arm A told nothing, the pilot's settings; the reset type and colour
# come with the arm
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
        env.information.goal_event_slot=true \
        algorithm.early_stopping.enabled=false \
        env.range_type=fixed \
        env.max_range=1000 \
        "env.transfer.rooms=${TARGETS}" \
        env.transfer.max_steps="${TARGET_EPISODE}" \
        env.goal_radius="${GOAL_RADIUS}" \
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

# The pilot's recurrent arm A: BPTT64 with 16 envs per minibatch, separate actor and critic networks, discrete actions
SEP64=(backbone=lstm_backbone backbone.bptt_window_size=64 algorithm.minibatch_size=16 algorithm.lr="${LSTM_LR}"
       backbone.separate_critic=true env.action_type=discrete)
# e8_lc_coeff's loop closure setting; dlc adds depth, whose target is only hidden with channel 3 masked
LC=(head.auxiliary_head.enabled=true head.auxiliary_head.depth_coeff=0.0 head.auxiliary_head.loop_closure_coeff=0.1
    head.auxiliary_head.loop_closure_grad=backbone head.auxiliary_head.eta1=80 head.auxiliary_head.eta2=160)
DLC=(head.auxiliary_head.enabled=true head.auxiliary_head.depth_coeff=1.0 head.auxiliary_head.loop_closure_coeff=0.1
     head.auxiliary_head.loop_closure_grad=backbone head.auxiliary_head.eta1=80 head.auxiliary_head.eta2=160
     env.colour_mode=room_local 'observation.masked_channels=[3]')

cd "${PROJECT_ROOT}"
for RESET in new_goal end; do
    run "nores_${RESET}" 3G "${SEP64[@]}" env.on_goal="${RESET}" env.colour_mode=off &
    run "lc_${RESET}"    3G "${SEP64[@]}" "${LC[@]}" env.on_goal="${RESET}" env.colour_mode=off &
    run "dlc_${RESET}"   3G "${SEP64[@]}" "${DLC[@]}" env.on_goal="${RESET}" &
done
wait
