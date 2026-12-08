#!/usr/bin/env bash
# Google Cloud copy of scripts/e8_action_heads.sh, written by gcloud_scripts/convert_euler_scripts.sh: edit the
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

# E8 action heads (spec: reports/E8 multi-goal episodes spec.md, section 7). In the E8 single-maze pilot
# (timestamp 20261124_140957) every run that learned nothing had its deterministic action at the clamp: speed <= 0 on
# 84-100% of steps and |turn| = 1, with the speed std growing to 1.3-2.4. The policy is a Gaussian with an unbounded
# mean that the env clamps to [-1, 1] x [0, 1] (head.action_bound: clip), so once the mean is past a bound most
# samples are the same action and PPO has no signal to bring it back. This sweep asks whether bounding the policy
# lets the runs learn, before E8 measures memory with it:
#   clip        the pilot's head (reference)
#   bound_loss  clip + a loss on the mean beyond the bounds (rl_games)
#   tanh        tanh-squashed Gaussian
#   beta        Beta policy (Chou et al. 2017, Hsu et al. 2020)
#   discrete 3  E4 Stage 3's action winner, (turn -0.5 / 0 / 0.5, full speed): can't stand still, so it also
#               changes the action space, not only the bounding
# Each with the MLP and the LSTM-BPTT256, in E8 arm A told its position (goal stays, agent respawns, grid code), the
# pilot's settings otherwise: rooms/procgen/hard15x6_00.json, fixed for all of E8, 4096-step episodes, goal event
# slot, no early stopping. Screening seeds 0-2, 30 runs. No transfer targets: this only screens training.
#   sbatch -A active-grace-5160 -p cpun4s80 --job-name=e8_action_heads_launcher --time=96:00:00 --ntasks=1 --cpus-per-task=1 --mem-per-cpu=8G \
#       --output=/projects/active-grace-5160/results/semproj/e8_action_heads/launcher_%j.out gcloud_scripts/e8_action_heads.sh
# 8G for the launcher: its 10 Hydra/submitit processes start together and each imports torch, and at 4G one of them
# was OOM-killed before it submitted (clip_mlp, Nov 25)
GROUP_NAME="e8_action_heads"
SEEDS=(0 1 2)                     # screening seed set
EPISODE=4096
MLP_LR=1e-4                       # as the E8 pilot
RECURRENT_LR=3e-4
GOAL_RADIUS=16
NOW=$(date +"%Y%m%d_%H%M%S")
STORAGE=${SCRATCH}/${GROUP_NAME}

# Keep W&B and Hydra off the home folder's file quota
export WANDB_DIR=${STORAGE}/wandb
export WANDB_CACHE_DIR=${STORAGE}/wandb/cache
export WANDB_DATA_DIR=${STORAGE}/wandb/data
mkdir -p "${WANDB_DIR}" "${WANDB_CACHE_DIR}" "${WANDB_DATA_DIR}"

MAX_MULTIRUNS=10
throttle() { while (( $(jobs -rp | wc -l) >= MAX_MULTIRUNS )); do wait -n || true; done; }

join() { local IFS=","; echo "$*"; }

# backbone name|training timeout (min)|overrides, as gcloud_scripts/e8_multi_goal.sh. The pilot's MLPs took about 4 h,
# its LSTM-BPTT256 about 12 h
MLP="mlp|1440|backbone=mlp_backbone algorithm.lr=${MLP_LR}"
LSTM256="lstm256|4320|backbone=lstm_backbone algorithm.lr=${RECURRENT_LR} backbone.bptt_window_size=256 algorithm.minibatch_size=4"

# Action heads, as "label overrides"
CLIP="clip env.action_type=continuous head.action_bound=clip"
BOUND_LOSS="bl env.action_type=continuous head.action_bound=bound_loss"
TANH="tanh env.action_type=continuous head.action_bound=tanh"
BETA="beta env.action_type=continuous head.action_bound=beta"
DISCRETE3="disc3 env.action_type=discrete env.discrete_actions=3"

# The one E8 maze
MAZE="rooms/procgen/hard15x6_00.json"

# run <head> <backbone>
run() {
    local head=$1 backbone=$2
    local head_label head_overrides name timeout overrides
    read -r head_label head_overrides <<< "${head}"
    IFS="|" read -r name timeout overrides <<< "${backbone}"
    # 8G: the final single-goal scoring's DTW of a 4096-step episode builds a (4097, 4097, 2) float64 array, about
    # 1 GB at its peak, and OOM-killed half the pilot's runs at 4G (Nov 24)
    python scripts/train.py --multirun \
        hydra/launcher=gcloud \
        hydra.sweep.dir="${STORAGE}/multirun/${NOW}/${head_label}_${name}" \
        hydra.launcher.submitit_folder="${STORAGE}/logs/%j" \
        hydra.launcher.timeout_min="${timeout}" \
        hydra.launcher.mem_per_cpu=8G \
        env.room_path="${MAZE}" \
        env.on_goal=respawn \
        env.information.goal_event_slot=true \
        algorithm.early_stopping.enabled=false \
        env.range_type=fixed \
        env.max_range=1000 \
        env.goal_radius="${GOAL_RADIUS}" \
        env.colour_mode=off \
        env.goal_mode=random \
        env.information.reserve_info_slots=true \
        env.information.goal_info=none \
        env.information.position_info=grid \
        env.gamma=0.999 \
        algorithm.max_steps="${EPISODE}" \
        ${head_overrides} \
        ${overrides} \
        wandb.group="${GROUP_NAME}" \
        seed="$(join "${SEEDS[@]}")" \
        storage="${STORAGE}" \
        timestamp="${NOW}" \
        || echo "Some training jobs failed, plotting the seeds that finished" >&2
}

cd "${PROJECT_ROOT}"
for backbone in "${LSTM256}" "${MLP}"; do
    for head in "${CLIP}" "${BOUND_LOSS}" "${TANH}" "${BETA}" "${DISCRETE3}"; do
        throttle; run "${head}" "${backbone}" &
    done
done
wait

python scripts/evaluate_metrics.py \
    wandb.group="${GROUP_NAME}" \
    storage="${STORAGE}" \
    timestamp="${NOW}" \
    hydra.run.dir="${STORAGE}/hydra" \
    hydra.output_subdir=null
