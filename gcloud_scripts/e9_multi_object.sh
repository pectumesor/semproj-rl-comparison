#!/usr/bin/env bash
# Google Cloud copy of scripts/e9_multi_object.sh, written by gcloud_scripts/convert_euler_scripts.sh: edit the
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

# E9 several objects fetched in turn (spec: reports/E9 multi-object memory spec.md). K = 4 coloured disks per episode in
# rooms/medium_maze.json (fixed layout, as E8), at least 160 apart, fixed for the episode. The agent is told the colour
# to fetch (target slot); touching it pays +1 and makes another object the target, the agent staying where it is
# (env.on_goal=next_object), until the 4096-step time limit. Memory pays when the next target was passed earlier:
# the seen / unseen latency (utils/metrics.seen_latency_summary) is the measure, with the memory wiped at every pickup
# as the causal check. Nov 30, user: "draft this new spec and start running tests".
#   R  told the target's colour only: MLP / FS16 / LSTM-BPTT64 / LSTM-BPTT64 + loop closure (0.1, 80 / 160, LSTM
#      only: the best E8 setting, e8_lc_coeff)
#   T  told the colour and the target's distance and bearing (goal_info=oracle, a sign): MLP / LSTM-BPTT64
# The E4-tuned defaults otherwise (entropy 0.005, MLP lr 1e-4, LSTM lr 3e-4), E8's env settings.
# Since Dec 7: discrete 3 actions, and the LSTMs with a separate critic (backbone.separate_critic, recurrent only).
# The Nov 30 pilot (continuous clip head, shared critic, 20261130_103610) collapsed at the action clamp in every arm;
# in E8 discrete actions (MLP, LSTM) and the separate critic (LSTM) fixed that (e8_lstm_training_probe, Dec 2).
# The launcher holds 6 Hydra processes at once: at 2G one was OOM-killed before submitting (Nov 30, job 23059468),
# so 8G, as gcloud_scripts/e8_action_heads.sh.
# Pilot (seed 100, 6 runs):
#   E9_PILOT=1 sbatch -A active-grace-5160 -p cpun4s80 --job-name=e9_pilot_launcher --time=48:00:00 --ntasks=1 --cpus-per-task=1 --mem-per-cpu=8G \
#       --output=/projects/active-grace-5160/results/semproj/e9_multi_object/launcher_%j.out gcloud_scripts/e9_multi_object.sh
# Full sweep on the pilot's timestamp (the pilot configs then only run seeds 101-104), only on the user's go-ahead:
#   E9_TIMESTAMP=<pilot timestamp> sbatch -A active-grace-5160 -p cpun4s80 --job-name=e9_multi_object_launcher --time=72:00:00 --ntasks=1 \
#       --cpus-per-task=1 --mem-per-cpu=8G \
#       --output=/projects/active-grace-5160/results/semproj/e9_multi_object/launcher_%j.out gcloud_scripts/e9_multi_object.sh
GROUP_NAME="e9_multi_object"
PILOT=${E9_PILOT:-}
SEEDS=(100 101 102 103 104)       # stage-2 seed set
EPISODE=4096
MLP_LR=1e-4                       # E0 learning rates, as E3, E4, E6 and E8
RECURRENT_LR=3e-4
GOAL_RADIUS=16
NUM_OBJECTS=4
NOW=${E9_TIMESTAMP:-$(date +"%Y%m%d_%H%M%S")}
STORAGE=${SCRATCH}/${GROUP_NAME}

# Keep W&B and Hydra off the home folder's file quota
export WANDB_DIR=${STORAGE}/wandb
export WANDB_CACHE_DIR=${STORAGE}/wandb/cache
export WANDB_DATA_DIR=${STORAGE}/wandb/data
mkdir -p "${WANDB_DIR}" "${WANDB_CACHE_DIR}" "${WANDB_DATA_DIR}"

join() { local IFS=","; echo "$*"; }

# backbone name|training timeout (min)|overrides. E8 timings at 4096-step episodes: MLP ~2 h, LSTM-BPTT64 ~4 h,
# with loop closure ~7 h, each with its final scoring
MLP="mlp|1440|backbone=mlp_backbone algorithm.lr=${MLP_LR}"
FS16="fs16|1440|backbone=mlp_backbone algorithm.lr=${MLP_LR} observation.frame_stack.enabled=true observation.frame_stack.size=16"
LSTM64="lstm64|1440|backbone=lstm_backbone algorithm.lr=${RECURRENT_LR} backbone.bptt_window_size=64 algorithm.minibatch_size=16 backbone.separate_critic=true"
LSTM64_LC="lstm64lc|1440|backbone=lstm_backbone algorithm.lr=${RECURRENT_LR} backbone.bptt_window_size=64 algorithm.minibatch_size=16 backbone.separate_critic=true head.auxiliary_head.enabled=true head.auxiliary_head.depth_coeff=0.0 head.auxiliary_head.loop_closure_coeff=0.1 head.auxiliary_head.loop_closure_grad=backbone head.auxiliary_head.eta1=80 head.auxiliary_head.eta2=160"

# What the agent is told besides the target's colour, as "label overrides"
COLOUR="colour env.information.goal_info=none env.information.position_info=none"
SIGN="sign env.information.goal_info=oracle env.information.position_info=none"

MAZE="rooms/medium_maze.json"

# run <arm> <pilot: 1|0> <told> <backbone>
run() {
    local arm=$1 pilot=$2 told=$3 backbone=$4
    local told_label told_overrides name timeout overrides
    read -r told_label told_overrides <<< "${told}"
    IFS="|" read -r name timeout overrides <<< "${backbone}"
    # FS16 was OOM-killed at 4G twice (Nov 30 in the final scoring, Dec 8 at iteration 995 at 4.18 GB)
    local mem=4G
    [[ "${name}" == fs16 ]] && mem=8G
    # The pilot ran seed 100 of its configs on this timestamp already
    local seeds=("${SEEDS[@]}")
    if [[ -n "${PILOT}" ]]; then
        [[ "${pilot}" == "1" ]] || return 0
        seeds=(100)
    elif [[ -n "${E9_TIMESTAMP:-}" && "${pilot}" == "1" ]]; then
        seeds=(101 102 103 104)
    fi
    python scripts/train.py --multirun \
        hydra/launcher=gcloud \
        hydra.sweep.dir="${STORAGE}/multirun/${NOW}/${arm}_${told_label}_${name}" \
        hydra.launcher.submitit_folder="${STORAGE}/logs/%j" \
        hydra.launcher.timeout_min="${timeout}" \
        hydra.launcher.mem_per_cpu="${mem}" \
        env.room_path="${MAZE}" \
        env.objects.count="${NUM_OBJECTS}" \
        env.on_goal=next_object \
        env.information.target_slot=true \
        env.information.goal_event_slot=true \
        algorithm.early_stopping.enabled=false \
        env.range_type=fixed \
        env.max_range=1000 \
        env.goal_radius="${GOAL_RADIUS}" \
        env.colour_mode=off \
        env.goal_mode=random \
        env.information.reserve_info_slots=true \
        ${told_overrides} \
        env.gamma=0.999 \
        env.action_type=discrete \
        algorithm.max_steps="${EPISODE}" \
        ${overrides} \
        wandb.group="${GROUP_NAME}" \
        seed="$(join "${seeds[@]}")" \
        storage="${STORAGE}" \
        timestamp="${NOW}" \
        || echo "Some training jobs failed, plotting the seeds that finished" >&2
}

cd "${PROJECT_ROOT}"
# Arm R: told the colour only
run R 1 "${COLOUR}" "${MLP}" &
run R 1 "${COLOUR}" "${FS16}" &
run R 1 "${COLOUR}" "${LSTM64}" &
run R 1 "${COLOUR}" "${LSTM64_LC}" &
# Arm T: told the colour and the target's bearing and distance
run T 1 "${SIGN}" "${MLP}" &
run T 1 "${SIGN}" "${LSTM64}" &
wait

python scripts/evaluate_metrics.py \
    wandb.group="${GROUP_NAME}" \
    storage="${STORAGE}" \
    timestamp="${NOW}" \
    hydra.run.dir="${STORAGE}/hydra" \
    hydra.output_subdir=null
