#!/usr/bin/env bash
# Google Cloud copy of scripts/e4_lc_routing.sh, written by gcloud_scripts/convert_euler_scripts.sh: edit the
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

# Which modules the loop closure loss may train (reports/Loop closure auxiliary loss gradients.md). The supervisor's
# rule is that it trains the LSTM only. Mirowski et al. 2017 send it into the encoder too, and that is what every
# earlier aux run did. Six arms on Stage 2's CNN + LSTM at collision penalty 0.01, where loop closure at coefficient
# 1.0 stopped 9 of 10 agents:
#   no_aux:        aux head off, the matched reference
#   full_c1:       head + LSTM + encoder, coefficient 1.0 (Stage 2's collapsed config)
#   full_c01:      head + LSTM + encoder, coefficient 0.1 (removed the collapse on 3 seeds, e4_aux_collapse.sh)
#   backbone_c1:   head + LSTM, coefficient 1.0. Same LSTM gradient as full_c1, none on the encoder: if it still
#                  collapses, the aux dominance in the LSTM is the cause, not encoder drift
#   backbone_c01:  head + LSTM, coefficient 0.1
#   probe:         head only on the detached LSTM output, measures what the memory holds without shaping it.
#                  Adam makes a head with its own parameters nearly scale-invariant, so one coefficient is enough
# Every arm reruns at one commit and timestamp, so all six log the per-loss gradient norms, Zero Speed Fraction and
# Loop Closure Positive Rate on W&B. Stage 2 (20261104133601) and e4_aux_collapse.sh ran no_aux, full_c1 and
# full_c01 earlier; their AUCs are a cross-check, not the reference. Not a pre-registered hypothesis: an exploratory
# ablation, reported as such.
#   sbatch -A active-grace-5160 -p cpun4s80 --job-name=e4_lc_routing_launcher --time=24:00:00 --ntasks=1 --cpus-per-task=1 --mem-per-cpu=4G \
#       --output=/projects/active-grace-5160/results/semproj/e4_lc_routing/launcher_%j.out gcloud_scripts/e4_lc_routing.sh
# 30 runs, about 9 h each at Stage 2's 32 s/it for CNN + LSTM + aux, about 270 CPU hours.
GROUP_NAME=e4_lc_routing
STORAGE=${SCRATCH}/${GROUP_NAME}
NOW=$(date +"%Y%m%d_%H%M%S")
GOAL_RADIUS=16
LSTM_LR=3e-4
SEEDS=(100 101 102 103 104)

join() { local IFS=","; echo "$*"; }

# Keep W&B and Hydra off the home folder's file quota
export WANDB_DIR=${STORAGE}/wandb
export WANDB_CACHE_DIR=${STORAGE}/wandb/cache
export WANDB_DATA_DIR=${STORAGE}/wandb/data
mkdir -p "${WANDB_DIR}" "${WANDB_CACHE_DIR}" "${WANDB_DATA_DIR}"

run() {
    local name=$1 aux=$2 coeff=$3 grad=$4
    python scripts/train.py --multirun \
        hydra/launcher=gcloud \
        hydra.sweep.dir="${STORAGE}/multirun/${NOW}/${name}" \
        hydra.launcher.submitit_folder="${STORAGE}/logs/%j" \
        hydra.launcher.timeout_min=1440 \
        env.room_path=rooms/medium_maze.json \
        env.goal_radius="${GOAL_RADIUS}" \
        env.colour_mode=off \
        env.goal_mode=random \
        algorithm.max_steps=4096 \
        algorithm.lr="${LSTM_LR}" \
        wandb.group="${GROUP_NAME}" \
        seed="$(join "${SEEDS[@]}")" \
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
run no_aux       false 1.0 full &
run full_c1      true  1.0 full &
run full_c01     true  0.1 full &
run backbone_c1  true  1.0 backbone &
run backbone_c01 true  0.1 backbone &
run probe        true  1.0 probe &
wait

python scripts/evaluate_metrics.py \
    wandb.group="${GROUP_NAME}" \
    storage="${STORAGE}" \
    timestamp="${NOW}" \
    hydra.run.dir="${STORAGE}/hydra" \
    hydra.output_subdir=null
