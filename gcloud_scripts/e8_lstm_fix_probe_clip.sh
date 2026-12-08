#!/usr/bin/env bash
# Google Cloud copy of scripts/e8_lstm_fix_probe_clip.sh, written by gcloud_scripts/convert_euler_scripts.sh: edit the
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

# E8 LSTM fix probe (report: reports/E8 LSTM training failure.md, section 4; spec: reports/E8 multi-goal episodes
# spec.md, section 7). Every E8 LSTM so far collapsed to a constant action by iteration 100: its input became nearly
# constant, the cell summed it until 30-75% of the units saturated within ~30 steps, and the output stopped depending
# on the observation. The learning rate (gcloud_scripts/e8_lstm_probe.sh, Nov 26) and the entropy bonus didn't change that.
# This probe tests three fixes, each alone and all together.
# Clip-head copy (Nov 27, user: "Also launch probe runs using the gaussian policy head, and relying on the environment
# clamping (like most libraries do)"): the same four arms as gcloud_scripts/e8_lstm_fix_probe.sh (tanh head, timestamp
# 20261127_112139, still running when this was written, so its file stays untouched), with head.action_bound=clip,
# the unbounded Gaussian whose action the env clamps, as SB3, CleanRL and rsl_rl do:
#   orth   weight_init=orthogonal        SB3 / CleanRL init (Huang et al. 2022, Andrychowicz et al. 2021)
#   skip   backbone.obs_skip=true        the heads also read the observation embedding (Ni et al. 2022)
#   ln     backbone.layer_norm=cell      LayerNormLSTM (Ba et al. 2016): normalised gates and cell
#   all    the three together
# All with the clip head, lr 1e-4 and no entropy bonus, LSTM-BPTT256, seed 0, the
# E8 settings otherwise (rooms/procgen/hard15x6_00.json, arm A told its position, 4096-step episodes, goal event
# slot, no early stopping). As the first probe, each run is cut by the SLURM timeout (no requeue) with n_iterations
# left at 1000, so the LR schedule matches the screen's. 360 min: ~520 iterations for the plain LSTM (0.69 min per
# iteration), and room for the LayerNormLSTM's slower Python cell to pass iteration 300. Read iter_100 / iter_300 with
# probe_diag.py / gate_diag.py / cell_time_diag.py and the W&B eval curves. Reference: the first probe's clip run at
# lr 1e-4 without entropy (timestamp 20261126_120403): spun in place (turn 1.00, speed 0) from iteration 100 on.
# 2G per job: the first probe's runs peaked at ~0.84 GB and these never reach the final scoring (whose DTW needs 8G),
# so all eight probe jobs fit under the group memory cap at once.
#   sbatch -A active-grace-5160 -p cpun4s80 --job-name=e8_lstm_fix_probe_clip_launcher --time=10:00:00 --ntasks=1 --cpus-per-task=1 --mem-per-cpu=4G \
#       --output=/projects/active-grace-5160/results/semproj/e8_lstm_fix_probe/launcher_clip_%j.out gcloud_scripts/e8_lstm_fix_probe_clip.sh
GROUP_NAME="e8_lstm_fix_probe"
SEEDS=(0)                         # screening seed
EPISODE=4096
LR=1e-4
GOAL_RADIUS=16
TIMEOUT=360                       # min
NOW=$(date +"%Y%m%d_%H%M%S")
STORAGE=${SCRATCH}/${GROUP_NAME}

# Keep W&B and Hydra off the home folder's file quota
export WANDB_DIR=${STORAGE}/wandb
export WANDB_CACHE_DIR=${STORAGE}/wandb/cache
export WANDB_DATA_DIR=${STORAGE}/wandb/data
mkdir -p "${WANDB_DIR}" "${WANDB_CACHE_DIR}" "${WANDB_DATA_DIR}"

join() { local IFS=","; echo "$*"; }

# The one E8 maze
MAZE="rooms/procgen/hard15x6_00.json"

# Fixes, as "label overrides". Each arm's run name carries its fixes (_fx:o / s / c) and its head (no suffix for
# clip, -tanh for the tanh copy), so both probes share one storage folder
ORTH="orth weight_init=orthogonal"
SKIP="skip backbone.obs_skip=true"
LN="ln backbone.layer_norm=cell"
ALL="all weight_init=orthogonal backbone.obs_skip=true backbone.layer_norm=cell"

# run <fix>
run() {
    local fix=$1
    local fix_label fix_overrides
    read -r fix_label fix_overrides <<< "${fix}"
    python scripts/train.py --multirun \
        hydra/launcher=gcloud \
        hydra.sweep.dir="${STORAGE}/multirun/${NOW}/${fix_label}_clip_lstm256" \
        hydra.launcher.submitit_folder="${STORAGE}/logs/%j" \
        hydra.launcher.timeout_min="${TIMEOUT}" \
        hydra.launcher.mem_per_cpu=2G \
        backbone=lstm_backbone \
        backbone.bptt_window_size=256 \
        algorithm.minibatch_size=4 \
        algorithm.lr="${LR}" \
        algorithm.entropy_coeff=0 \
        env.action_type=continuous \
        head.action_bound=clip \
        ${fix_overrides} \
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
        wandb.group="${GROUP_NAME}" \
        seed="$(join "${SEEDS[@]}")" \
        storage="${STORAGE}" \
        timestamp="${NOW}" \
        || echo "Some training jobs failed or hit the timeout (expected here)" >&2
}

cd "${PROJECT_ROOT}"
for fix in "${ORTH}" "${SKIP}" "${LN}" "${ALL}"; do
    run "${fix}" &
done
wait
