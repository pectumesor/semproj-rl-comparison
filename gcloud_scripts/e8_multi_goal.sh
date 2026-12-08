#!/usr/bin/env bash
# Google Cloud copy of scripts/e8_multi_goal.sh, written by gcloud_scripts/convert_euler_scripts.sh: edit the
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

# E8 several goals per episode (plan: E8, spec: reports/E8 multi-goal episodes spec.md). Reaching the goal starts the
# next trial in the same layout instead of ending the episode, and the episode runs for a fixed number of steps.
# Every run trains in ONE fixed maze, rooms/procgen/hard15x6_00.json (15 x 6 cells of 80, no loops, 112 walls; made
# by scripts/generate_mazes.py --train-name hard15x6), the same layout in every episode:
#   A  the goal stays and the agent respawns (env.on_goal=respawn): memory of where the goal is. Told nothing or
#      the agent's own position (grid code), MLP / FS16 / LSTM-BPTT256
#   B  the agent stays and a new goal is drawn (env.on_goal=new_goal), told the goal vector: the control, the map
#      fits in the weights, MLP / LSTM-BPTT64
# Why one maze (Nov 24): on 16 layouts redrawn every episode every pilot run collapsed to about 0 goals (the trained
# MLP turns at full lock and circles in place), while an untrained agent reaches a goal in 3-5% of episodes in
# hard15x6_00 and in hard_maze alike, and E4 learns hard_maze from that. On E6's 6 x 4 braided mazes (Nov 23) memory
# had nothing to do (the MLP's first goal as fast as the later ones). Other settings as E6 tier 2: colour off,
# fixed sensor range 1000, random goals, goal radius 16, gamma 0.999, reserve_info_slots, 4096-step episodes.
# Every run also has the goal event slot (1 in the observation that starts a trial) and no early stopping: the eval
# score is goals per episode. train.py then scores CR / SPL / transfer with one goal per episode, and the latency of
# every trial as trained, with and without the memory wiped at every goal (lat_values.npy / lat_wiped_values.npy).
#
# Pilot (seed 100, 6 runs: A x {nothing, position} x {MLP, LSTM-BPTT256}, B x goal vector x {MLP, LSTM-BPTT64}):
#   E8_PILOT=1 sbatch -A active-grace-5160 -p cpun4s80 --job-name=e8_pilot_launcher --time=96:00:00 --ntasks=1 --cpus-per-task=1 --mem-per-cpu=4G \
#       --output=/projects/active-grace-5160/results/semproj/e8_multi_goal/launcher_%j.out gcloud_scripts/e8_multi_goal.sh
# Full sweep on the pilot's timestamp (the pilot configs then only run seeds 101-104):
#   E8_TIMESTAMP=<pilot timestamp> sbatch -A active-grace-5160 -p cpun4s80 --job-name=e8_multi_goal_launcher --time=120:00:00 --ntasks=1 \
#       --cpus-per-task=1 --mem-per-cpu=4G --output=/projects/active-grace-5160/results/semproj/e8_multi_goal/launcher_%j.out \
#       gcloud_scripts/e8_multi_goal.sh
# Options: E8_EPISODE (steps per episode, default 4096; 8192 if the pilot reaches < 4 goals in 90% of episodes),
# E8_GOAL_LSTM_LR (LSTM learning rate of B, default 1e-4: e6_goal_lr, timestamp 20261123_175830, showed the one-maze
# goal-vector LSTM stops stalling there; confirmed by the user, Nov 24), E8_A_BPTT64=1 (arm A's LSTM at BPTT64 as
# well, +10 runs), E8_MAZE (the training maze, default rooms/procgen/hard15x6_00.json), E8_A_LSTM=64 (arm A's
# LSTM at BPTT64 instead of BPTT256, pilot included).
# medium_maze pilot (Nov 29, user: "Yes, pilot medium_maze"; report: reports/E8 LSTM training failure.md, section 4,
# "Why the LSTM learned in E0-E4 but not in E8"). No E8 LSTM learned in hard15x6_00, and the LSTM never learned a hard
# maze before either (hard_maze AUC 0.00 in E0, 0.03-0.11 in E4), so the pilot moves to rooms/medium_maze.json, where
# it did (E0 AUC 0.81), with arm A's LSTM at BPTT64 (E4: window 256 worst on the hard maze, 64 level with 16 at equal
# updates) and the E4-tuned settings otherwise (lr 3e-4, clip head, entropy 0.005: the config defaults):
#   E8_PILOT=1 E8_MAZE=rooms/medium_maze.json E8_A_LSTM=64 sbatch -A active-grace-5160 -p cpun4s80 --job-name=e8_pilot_medium_launcher \
#       --time=96:00:00 --ntasks=1 --cpus-per-task=1 --mem-per-cpu=4G \
#       --output=/projects/active-grace-5160/results/semproj/e8_multi_goal/launcher_%j.out gcloud_scripts/e8_multi_goal.sh
GROUP_NAME="e8_multi_goal"
PILOT=${E8_PILOT:-}
SEEDS=(100 101 102 103 104)       # stage-2 seed set
EPISODE=${E8_EPISODE:-4096}
TARGET_EPISODE=4096               # transfer targets, as E6
MLP_LR=1e-4                       # E0 learning rates, as E3, E4 and E6
RECURRENT_LR=3e-4
GOAL_LSTM_LR=${E8_GOAL_LSTM_LR:-1e-4}
GOAL_RADIUS=16
NOW=${E8_TIMESTAMP:-$(date +"%Y%m%d_%H%M%S")}
STORAGE=${SCRATCH}/${GROUP_NAME}

# Keep W&B and Hydra off the home folder's file quota
export WANDB_DIR=${STORAGE}/wandb
export WANDB_CACHE_DIR=${STORAGE}/wandb/cache
export WANDB_DATA_DIR=${STORAGE}/wandb/data
mkdir -p "${WANDB_DIR}" "${WANDB_CACHE_DIR}" "${WANDB_DATA_DIR}"

MAX_MULTIRUNS=6
throttle() { while (( $(jobs -rp | wc -l) >= MAX_MULTIRUNS )); do wait -n || true; done; }

join() { local IFS=","; echo "$*"; }

# 4G per run: the hard-tier pilot's MLPs were OOM-killed at the default 2G in the final single-goal scoring
# ("Evaluating completion rate", Nov 24), and the LSTMs train at about 1G already.
# backbone name|training timeout (min)|overrides. Window and envs per minibatch as in E2 (1024 / window, so 128
# updates of 1024 samples per iteration). No E8 run stops early. Timing probe on the hard mazes (Nov 23, 10
# iterations): MLP 13 s/it, FS16 and LSTM-BPTT64 22 s/it (4-6 h per run), LSTM-BPTT256 90-100 s/it (25-28 h, so 72 h
# leaves room for Euler's 2x node-to-node spread); the final scoring adds 5-25 min
MLP="mlp|1440|backbone=mlp_backbone algorithm.lr=${MLP_LR}"
FS16="fs16|1440|backbone=mlp_backbone algorithm.lr=${MLP_LR} observation.frame_stack.enabled=true observation.frame_stack.size=16"
LSTM256="lstm256|4320|backbone=lstm_backbone algorithm.lr=${RECURRENT_LR} backbone.bptt_window_size=256 algorithm.minibatch_size=4"
LSTM64_A="lstm64|1440|backbone=lstm_backbone algorithm.lr=${RECURRENT_LR} backbone.bptt_window_size=64 algorithm.minibatch_size=16"
LSTM64_GOAL="lstm64|1440|backbone=lstm_backbone algorithm.lr=${GOAL_LSTM_LR} backbone.bptt_window_size=64 algorithm.minibatch_size=16"

# What the agent is told, as "label overrides"
NOTHING="nothing env.information.goal_info=none env.information.position_info=none"
POSITION="position env.information.goal_info=none env.information.position_info=grid"
GOAL_VECTOR="goal env.information.goal_info=oracle env.information.position_info=none"

# The one training maze, fixed for all of E8
MAZE=${E8_MAZE:-rooms/procgen/hard15x6_00.json}
# Unseen mazes of the same shape (the other 15 hard15x6 layouts, generator seeds 1-15, and perfect15x6_*, seeds
# 1000-1007) and the hand-made braided mazes
TARGETS="[$(cd "${PROJECT_ROOT}" && ls rooms/procgen/hard15x6_*.json rooms/procgen/perfect15x6_*.json \
    rooms/medium_maze.json rooms/hard_maze.json | grep -v "${MAZE}" | paste -sd, -)]"

# run <arm> <on_goal> <pilot: 1|0> <told> <backbone>
run() {
    local arm=$1 on_goal=$2 pilot=$3 told=$4 backbone=$5
    local told_label told_overrides name timeout overrides
    read -r told_label told_overrides <<< "${told}"
    IFS="|" read -r name timeout overrides <<< "${backbone}"
    # The pilot ran seed 100 of its configs on this timestamp already
    local seeds=("${SEEDS[@]}")
    if [[ -n "${PILOT}" ]]; then
        [[ "${pilot}" == "1" ]] || return 0
        seeds=(100)
    elif [[ -n "${E8_TIMESTAMP:-}" && "${pilot}" == "1" ]]; then
        seeds=(101 102 103 104)
    fi
    python scripts/train.py --multirun \
        hydra/launcher=gcloud \
        hydra.sweep.dir="${STORAGE}/multirun/${NOW}/${arm}_${told_label}_${name}" \
        hydra.launcher.submitit_folder="${STORAGE}/logs/%j" \
        hydra.launcher.timeout_min="${timeout}" \
        hydra.launcher.mem_per_cpu=4G \
        env.room_path="${MAZE}" \
        env.on_goal="${on_goal}" \
        env.information.goal_event_slot=true \
        algorithm.early_stopping.enabled=false \
        env.range_type=fixed \
        env.max_range=1000 \
        "env.transfer.rooms=${TARGETS}" \
        env.transfer.max_steps="${TARGET_EPISODE}" \
        env.goal_radius="${GOAL_RADIUS}" \
        env.colour_mode=off \
        env.goal_mode=random \
        env.information.reserve_info_slots=true \
        ${told_overrides} \
        env.gamma=0.999 \
        algorithm.max_steps="${EPISODE}" \
        ${overrides} \
        wandb.group="${GROUP_NAME}" \
        seed="$(join "${seeds[@]}")" \
        storage="${STORAGE}" \
        timestamp="${NOW}" \
        || echo "Some training jobs failed, plotting the seeds that finished" >&2
}

cd "${PROJECT_ROOT}"
# Arm A: the goal stays, the agent respawns
for told in "${NOTHING}" "${POSITION}"; do
    throttle; run A respawn 1 "${told}" "${MLP}" &
    throttle; run A respawn 0 "${told}" "${FS16}" &
    if [[ "${E8_A_LSTM:-256}" == 64 ]]; then
        throttle; run A respawn 1 "${told}" "${LSTM64_A}" &
    else
        throttle; run A respawn 1 "${told}" "${LSTM256}" &
    fi
    if [[ -n "${E8_A_BPTT64:-}" && "${E8_A_LSTM:-256}" != 64 ]]; then
        throttle; run A respawn 0 "${told}" "${LSTM64_A}" &
    fi
done
# Arm B (control): the agent stays, a new goal is drawn, told the goal vector
throttle; run B new_goal 1 "${GOAL_VECTOR}" "${MLP}" &
throttle; run B new_goal 1 "${GOAL_VECTOR}" "${LSTM64_GOAL}" &
wait

python scripts/evaluate_metrics.py \
    wandb.group="${GROUP_NAME}" \
    storage="${STORAGE}" \
    timestamp="${NOW}" \
    hydra.run.dir="${STORAGE}/hydra" \
    hydra.output_subdir=null

# Transfer table: CR / SPL per arm, condition and target room (one goal per episode)
python scripts/transfer_eval.py --root "${SCRATCH}" --sweep "${GROUP_NAME}" --timestamp "${NOW}" --summary
