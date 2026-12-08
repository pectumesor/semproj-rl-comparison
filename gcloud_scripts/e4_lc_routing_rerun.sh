#!/usr/bin/env bash
# Google Cloud copy of scripts/e4_lc_routing_rerun.sh, written by gcloud_scripts/convert_euler_scripts.sh: edit the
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

# Reruns the 9 seeds of e4_lc_routing.sh that a home `Disk quota exceeded` killed at 07:39 on Nov 21 (plan: "Loop
# closure gradient routing"): no aux 100-101, full 1.0 all five, full 0.1 101, backbone 0.1 101. Same settings,
# storage and timestamp as the sweep, so each seed rewrites its own folder and evaluate_metrics.py at the end scores
# all 30 runs together. W&B then holds two runs for these seeds, group by storage_name + seed and take the newer.
# Check the home quota first (lquota), or the reruns die the same way:
#   sbatch -A active-grace-5160 -p cpun4s80 --job-name=e4_lc_routing_rerun --time=24:00:00 --ntasks=1 --cpus-per-task=1 --mem-per-cpu=4G \
#       --output=/projects/active-grace-5160/results/semproj/e4_lc_routing/launcher_rerun_%j.out gcloud_scripts/e4_lc_routing_rerun.sh
# 9 runs, about 9-16 h each.
GROUP_NAME=e4_lc_routing
STORAGE=${SCRATCH}/${GROUP_NAME}
NOW=20261120152216
GOAL_RADIUS=16
LSTM_LR=3e-4

# Keep W&B and Hydra off the home folder's file quota
export WANDB_DIR=${STORAGE}/wandb
export WANDB_CACHE_DIR=${STORAGE}/wandb/cache
export WANDB_DATA_DIR=${STORAGE}/wandb/data
mkdir -p "${WANDB_DIR}" "${WANDB_CACHE_DIR}" "${WANDB_DATA_DIR}"

run() {
    local name=$1 aux=$2 coeff=$3 grad=$4 seeds=$5
    python scripts/train.py --multirun \
        hydra/launcher=gcloud \
        hydra.sweep.dir="${STORAGE}/multirun/${NOW}/rerun_${name}" \
        hydra.launcher.submitit_folder="${STORAGE}/logs/%j" \
        hydra.launcher.timeout_min=1440 \
        env.room_path=rooms/medium_maze.json \
        env.goal_radius="${GOAL_RADIUS}" \
        env.colour_mode=off \
        env.goal_mode=random \
        algorithm.max_steps=4096 \
        algorithm.lr="${LSTM_LR}" \
        wandb.group="${GROUP_NAME}" \
        seed="${seeds}" \
        storage="${STORAGE}" \
        timestamp="${NOW}" \
        env.gamma=0.999 \
        observation=cnn_observation \
        env.fov=180 \
        env.collision_penalty=0.01 \
        backbone=lstm_backbone \
        head.auxiliary_head.enabled="${aux}" \
        head.auxiliary_head.depth_coeff=0.0 \
        head.auxiliary_head.loop_closure_coeff="${coeff}" \
        head.auxiliary_head.loop_closure_grad="${grad}" \
        || echo "Some training jobs failed, plotting the seeds that finished" >&2
}

cd "${PROJECT_ROOT}"
run no_aux       false 1.0 full     100,101 &
run full_c1      true  1.0 full     100,101,102,103,104 &
run full_c01     true  0.1 full     101 &
run backbone_c01 true  0.1 backbone 101 &
wait

python scripts/evaluate_metrics.py \
    wandb.group="${GROUP_NAME}" \
    storage="${STORAGE}" \
    timestamp="${NOW}" \
    hydra.run.dir="${STORAGE}/hydra" \
    hydra.output_subdir=null
