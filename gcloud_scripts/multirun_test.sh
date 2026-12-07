#!/usr/bin/env bash
# Google Cloud version of scripts/euler_multirun_test.sh: checks hydra/launcher=gcloud end to end with two tiny
# seeds (smoke-test sizes, W&B off). Run on the login node; it blocks until both jobs are done (~15 min if a
# node has to boot):
#     bash gcloud_scripts/multirun_test.sh
# Template for Google Cloud sweeps: take the header from here (paths, venv, launcher) and the run settings from
# the scripts/e*.sh sweep. Long sweeps run the launcher itself as a job, like on Euler:
#     sbatch -A active-grace-5160 -p cpun4s80 --time=24:00:00 --ntasks=1 --cpus-per-task=1 --mem-per-cpu=4G \
#         --output=/projects/active-grace-5160/results/<group>/launcher_%j.out gcloud_scripts/<sweep>.sh
set -euo pipefail

JIT_ID=active-grace-5160
PROJECT_NAME=semproj
RESULTS=/projects/${JIT_ID}/results/${PROJECT_NAME}
VENV=/projects/${JIT_ID}/venvs/${PROJECT_NAME}   # gcloud_scripts/build_venv.sh
# Under sbatch the script runs from a copy in the spool dir, so BASH_SOURCE
# points there; resolve the repo from the submission directory instead.
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    PROJECT_ROOT="$(git -C "${SLURM_SUBMIT_DIR}" rev-parse --show-toplevel)"
else
    PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
fi

if [ ! -x "${VENV}/bin/python" ]; then
    echo "No venv at ${VENV}. Build it with: bash gcloud_scripts/build_venv.sh" >&2
    exit 1
fi
# The submitit jobs run the launcher's sys.executable, i.e. this venv's python
set +u
source "${VENV}/bin/activate"
set -u

GROUP_NAME="gcloud_multirun_test"
NOW=$(date +"%Y%m%d_%H%M%S")
STORAGE=${RESULTS}/${GROUP_NAME}
export WANDB_MODE=disabled
export SDL_VIDEODRIVER=dummy

cd "${PROJECT_ROOT}"
python scripts/train.py --multirun \
    hydra/launcher=gcloud \
    hydra.sweep.dir="${STORAGE}/multirun/${NOW}" \
    hydra.launcher.submitit_folder="${STORAGE}/logs/%j" \
    hydra.launcher.timeout_min=30 \
    env.room_path="rooms/one_room.json" \
    env.num_envs=8 \
    env.num_eval_envs=4 \
    env.completion_rate_eps=2 \
    env.mean_of_means_runs=1 \
    algorithm.n_iterations=2 \
    algorithm.num_steps=16 \
    algorithm.max_steps=32 \
    algorithm.eval_interval=1 \
    algorithm.minibatch_size=4 \
    algorithm.mini_batch_size=32 \
    backbone=lstm_backbone \
    wandb.mode=disabled \
    seed=0,1 \
    storage="${STORAGE}" \
    timestamp="${NOW}"

echo "Multirun test passed: outputs in ${STORAGE}, job logs (with nproc) in ${STORAGE}/logs"
