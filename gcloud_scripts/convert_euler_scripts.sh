#!/usr/bin/env bash
# Writes the Google Cloud copy of every Euler sweep script: scripts/<name>.sh -> gcloud_scripts/<name>.sh.
# Rerun after editing an Euler script (the copies are overwritten, so edit scripts/, not the copies):
#     bash gcloud_scripts/convert_euler_scripts.sh
# Only scripts with the Euler header (ETH_USERNAME=eazevedo) are converted. Changes: scratch -> project disk,
# venv -> gcloud_scripts/build_venv.sh's, no eth_proxy module, hydra/launcher=gcloud, sbatch account and
# partition (exported for the scripts' own sbatch calls, spelled out in the usage comments).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
JIT_ID=active-grace-5160
PARTITION=cpun4s80

n=0
for src in "${ROOT}"/scripts/*.sh; do
    name=$(basename "${src}")
    grep -q '^ETH_USERNAME=eazevedo' "${src}" || continue
    [[ ${name} == euler_multirun_test.sh ]] && continue   # gcloud_scripts/multirun_test.sh
    dst="${ROOT}/gcloud_scripts/${name}"
    sed -e "s#^ETH_USERNAME=eazevedo\$#JIT_ID=${JIT_ID}#" \
        -e 's|^SCRATCH=/cluster/scratch/${ETH_USERNAME}/${PROJECT_NAME}$|SCRATCH=/projects/${JIT_ID}/results/${PROJECT_NAME}   # project disk, deleted when the JIT project expires|' \
        -e 's|^VENV=${HOME}/venvs/${PROJECT_NAME}.*|VENV=/projects/${JIT_ID}/venvs/${PROJECT_NAME}   # gcloud_scripts/build_venv.sh|' \
        -e '/^module load eth_proxy$/d' \
        -e '/^# eth_proxy gives/d' \
        -e 's#hydra/launcher=euler#hydra/launcher=gcloud#g' \
        -e 's#LAUNCH:-euler#LAUNCH:-gcloud#g' \
        -e "s#/cluster/scratch/eazevedo/semproj#/projects/${JIT_ID}/results/semproj#g" \
        -e 's#\([^_a-z/]\)scripts/\([a-z0-9_]*\.sh\)#\1gcloud_scripts/\2#g' \
        -e 's#repo root on Euler#repo root on the login node#g' \
        -e "/^ *#/s#sbatch --#sbatch -A ${JIT_ID} -p ${PARTITION} --#g" \
        -e "/^ *#/s#sbatch \.\.\.#sbatch -A ${JIT_ID} -p ${PARTITION} ...#g" \
        "${src}" |
    awk -v name="${name}" -v part="${PARTITION}" '
        NR == 2 { print "# Google Cloud copy of scripts/" name ", written by gcloud_scripts/convert_euler_scripts.sh: edit the"
                  print "# Euler script and rerun the converter. Times and memory in the comments were measured on Euler." }
        { print }
        /^VENV=/ { print "export SBATCH_ACCOUNT=${JIT_ID} SBATCH_PARTITION=" part "   # for every sbatch in this script"
                   print "# W&B offline: ~140 runs initialising online at once all died in wandb.login / wandb.init (Dec 7, even at"
                   print "# a 600 s timeout; one run alone took 2 s) and still ended COMPLETED. Each training run uploads itself"
                   print "# while it trains (train.py: wandb beta sync --live); the end-of-sweep summary runs need a wandb sync."
                   print "# The submitit jobs inherit these"
                   print "export WANDB_MODE=offline WANDB_LIVE_SYNC=1 WANDB_INIT_TIMEOUT=600 WANDB_X_SERVICE_WAIT=300" }
    ' > "${dst}"
    [[ -x ${src} ]] && chmod +x "${dst}"
    n=$((n + 1))
done
echo "Wrote ${n} scripts to ${ROOT}/gcloud_scripts"

# Self-check: no Euler path, module or launcher left outside comments
if grep -n -E 'cluster/scratch|eth_proxy|launcher=euler|ETH_USERNAME' "${ROOT}"/gcloud_scripts/*.sh |
        grep -v -E '^[^:]+:[0-9]+: *#' | grep -v convert_euler_scripts.sh; then
    echo "ERROR: Euler-specific lines left (above)" >&2
    exit 1
fi
