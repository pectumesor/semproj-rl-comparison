#!/usr/bin/env bash
# Google Cloud copy of scripts/report_to_wandb.sh, written by gcloud_scripts/convert_euler_scripts.sh: edit the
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
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Report material in one W&B group (scripts/report_to_wandb.py): one SLURM job per section of the supervisor report,
# each one W&B run with the report's figures, room pictures, learning curves, tables and rollout videos of whole
# episodes from the saved checkpoints. Only reads the sweeps' seed folders; the training runs keep their groups.
# The figures are the ones embedded in the report PDF (pdfimages -png), copied to ${FIGURES} beforehand.
#     bash gcloud_scripts/report_to_wandb.sh [group] [section ...]      (default: report_nov19, every section)
GROUP=${1:-report_nov19}
shift || true
SECTIONS=("$@")
if [ ${#SECTIONS[@]} -eq 0 ]; then
    SECTIONS=(overview E1 E1b E2 E2K4 E3 E3T E4 findings E5 E6 E7)   # the last four added Nov 23
fi
# The venv's python directly, no activate inside --wrap (conda's left the jobs on the system python, Nov 19)
PYTHON=${VENV}/bin/python   # uv's standalone python: no LD_LIBRARY_PATH needed, unlike conda's
FIGURES=${SCRATCH}/report_wandb/figs
OUT=${SCRATCH}/report_wandb/logs
mkdir -p "${OUT}"

for SECTION in "${SECTIONS[@]}"; do
    # W&B files on scratch, not in home (the home inode quota, Nov 6)
    sbatch --job-name="report_${SECTION}" --time=08:00:00 --ntasks=1 --cpus-per-task=2 --mem-per-cpu=4G \
        --output="${OUT}/${SECTION}_%j.out" --wrap="
        export OMP_NUM_THREADS=2 WANDB_DIR=${SCRATCH}/report_wandb
        cd ${PROJECT_ROOT}
        ${PYTHON} scripts/report_to_wandb.py --section ${SECTION} --root ${SCRATCH} --figures ${FIGURES} --group ${GROUP}"
done
