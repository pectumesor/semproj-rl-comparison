#!/usr/bin/env bash
# Google Cloud copy of scripts/test_scatter_plot.sh, written by gcloud_scripts/convert_euler_scripts.sh: edit the
# Euler script and rerun the converter. Times and memory in the comments were measured on Euler.
set -euo pipefail

JIT_ID=active-grace-5160
PROJECT_NAME=semproj
SCRATCH=/projects/${JIT_ID}/results/${PROJECT_NAME}   # project disk, deleted when the JIT project expires
VENV=/projects/${JIT_ID}/venvs/${PROJECT_NAME}   # gcloud_scripts/build_venv.sh
export SBATCH_ACCOUNT=${JIT_ID} SBATCH_PARTITION=cpun4s80   # for every sbatch in this script
# Under sbatch the script runs from a copy in /var/spool/slurm, so BASH_SOURCE
# points there; resolve the repo from the submission directory instead.
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    PROJECT_ROOT="$(git -C "${SLURM_SUBMIT_DIR}" rev-parse --show-toplevel)"
else
    PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
fi

# Re-plots the mean of means of an already finished sweep, e.g. if the node that launched
# it died before running evaluate_metrics.py. Reads ${STORAGE}/eval_metrics/${TIMESTAMP}/
# Usage: ./test_scatter_plot.sh GROUP_NAME TIMESTAMP [STORAGE]
#   TIMESTAMP is the sweep's folder name, e.g. 20261019_182907
#   STORAGE defaults to ${SCRATCH}/${GROUP_NAME}, as in the sweep scripts
GROUP_NAME="$1"
TIMESTAMP="$2"
STORAGE="${3:-${SCRATCH}/${GROUP_NAME}}"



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

cd "${PROJECT_ROOT}"
python scripts/evaluate_metrics.py \
    wandb.group="${GROUP_NAME}" \
    storage="${STORAGE}" \
    timestamp="${TIMESTAMP}"
