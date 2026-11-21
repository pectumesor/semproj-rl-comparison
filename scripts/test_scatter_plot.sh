#!/usr/bin/env bash
set -euo pipefail

ETH_USERNAME=eazevedo
PROJECT_NAME=semproj
SCRATCH=/cluster/scratch/${ETH_USERNAME}/${PROJECT_NAME}
VENV=${HOME}/venvs/semproj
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


# eth_proxy gives the login node outbound internet (needed by pip/wandb).
module load eth_proxy

if [ ! -f "${VENV}/bin/activate" ]; then
    echo "No venv at ${VENV}. Build it first: ${PROJECT_ROOT}/scripts/build_venv.sh" >&2
    exit 1
fi
source "${VENV}/bin/activate"

cd "${PROJECT_ROOT}"
python scripts/evaluate_metrics.py \
    wandb.group="${GROUP_NAME}" \
    storage="${STORAGE}" \
    timestamp="${TIMESTAMP}"
