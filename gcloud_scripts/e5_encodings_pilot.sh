#!/usr/bin/env bash
# Google Cloud copy of scripts/e5_encodings_pilot.sh, written by gcloud_scripts/convert_euler_scripts.sh: edit the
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

# E5 Stage 0 pilot (supervisor's point 4, plan: E5): the ray distances in a Fourier basis, which bands to carry
# forward. medium_maze, MLP encoder + MLP backbone at E4 Stage 2's settings (continuous, collision penalty 0.01,
# width 64, random goals, colour off), screening seeds 0-1. The encodings (models/embeddings/ray_encoding.py) append
# 2K channels to the 7 raw ones; "raw" and the learned linear lift to the same 2K channels are the controls (no
# basis / more channels without the basis). After training best.pt is also scored zero-shot on C_maze, hard_maze and
# the held-out procedural mazes (env.transfer.rooms), where input encodings showed their effects in the literature.
# Pick the band setting for Stage 1 by AUC IQM; the pilot is screening only and never reported as a result.
#   sbatch -A active-grace-5160 -p cpun4s80 --job-name=e5_pilot_launcher --time=24:00:00 --ntasks=1 --cpus-per-task=1 --mem-per-cpu=4G \
#       --output=/projects/active-grace-5160/results/semproj/e5_encodings_pilot/launcher_%j.out gcloud_scripts/e5_encodings_pilot.sh
GROUP_NAME="e5_encodings_pilot"
SEEDS=(0 1)                       # screening seeds
GOAL_RADIUS=16
NOW=$(date +"%Y%m%d_%H%M%S")
STORAGE=${SCRATCH}/${GROUP_NAME}

# Keep W&B and Hydra off the home folder's file quota
export WANDB_DIR=${STORAGE}/wandb
export WANDB_CACHE_DIR=${STORAGE}/wandb/cache
export WANDB_DATA_DIR=${STORAGE}/wandb/data
mkdir -p "${WANDB_DIR}" "${WANDB_CACHE_DIR}" "${WANDB_DATA_DIR}"

# "label distance_encoding overrides"
ENCODINGS=(
    "raw|observation.distance_encoding.kind=none"
    "lin8|observation.distance_encoding.kind=linear observation.distance_encoding.bands=8"
    "sin4|observation.distance_encoding.kind=sinusoid observation.distance_encoding.bands=4"
    "sin8|observation.distance_encoding.kind=sinusoid observation.distance_encoding.bands=8"
    "rff8s2|observation.distance_encoding.kind=rff observation.distance_encoding.bands=8 observation.distance_encoding.sigma=2"
    "rff8s8|observation.distance_encoding.kind=rff observation.distance_encoding.bands=8 observation.distance_encoding.sigma=8"
)
TARGETS="[rooms/C_maze.json,rooms/hard_maze.json,$(cd "${PROJECT_ROOT}" && ls rooms/procgen/test_*.json | paste -sd, -)]"

join() { local IFS=","; echo "$*"; }

run() {
    local name=$1; shift
    python scripts/train.py --multirun \
        hydra/launcher=gcloud \
        hydra.sweep.dir="${STORAGE}/multirun/${NOW}/${name}" \
        hydra.launcher.submitit_folder="${STORAGE}/logs/%j" \
        hydra.launcher.timeout_min=720 \
        env.room_path=rooms/medium_maze.json \
        "env.transfer.rooms=${TARGETS}" \
        env.transfer.max_steps=4096 \
        env.goal_radius="${GOAL_RADIUS}" \
        env.colour_mode=off \
        env.goal_mode=random \
        env.collision_penalty=0.01 \
        env.gamma=0.999 \
        env.fov=180 \
        algorithm.max_steps=4096 \
        observation=mlp_observation \
        backbone=mlp_backbone \
        algorithm.lr=1e-4 \
        wandb.group="${GROUP_NAME}" \
        seed="$(join "${SEEDS[@]}")" \
        storage="${STORAGE}" \
        timestamp="${NOW}" \
        "$@" \
        || echo "Some training jobs failed, plotting the seeds that finished" >&2
}

cd "${PROJECT_ROOT}"
for encoding in "${ENCODINGS[@]}"; do
    # shellcheck disable=SC2086
    run "${encoding%%|*}" ${encoding#*|} &
done
wait

python scripts/evaluate_metrics.py \
    wandb.group="${GROUP_NAME}" \
    storage="${STORAGE}" \
    timestamp="${NOW}" \
    hydra.run.dir="${STORAGE}/hydra" \
    hydra.output_subdir=null

python scripts/transfer_eval.py --root "${SCRATCH}" --sweep "${GROUP_NAME}" --timestamp "${NOW}" --summary
