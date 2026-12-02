"""
Loop closure with several goals per episode (E8):

    env.on_goal=respawn: a goal teleports the agent, so its label history restarts on the next step, also when the
                         goal falls on a rollout's last step
    env.on_goal=end / new_goal: only episode starts restart it (new_goal keeps the agent where it is)

and the thresholds' storage name suffix (only when they aren't E4's 20 / 40).

    python -m pytest tests/test_loop_closure_respawn.py -q
"""
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "tests"))

import pytest
import torch

from test_loop_closure_grad import make_cfg, make_algorithm

E8 = ("backbone=lstm_backbone", "head.auxiliary_head.enabled=true", "head.auxiliary_head.depth_coeff=0.0",
      "env.room_path=rooms/medium_maze.json", "env.num_envs=4", "env.num_eval_envs=2", "algorithm.num_steps=8", "algorithm.minibatch_size=2",
      "backbone.bptt_window_size=4", "env.goal_mode=random", "env.information.goal_event_slot=true",
      "algorithm.early_stopping.enabled=false", "wandb.mode=disabled")


def recorded_resets(on_goal, goal_steps):
    """Masks passed to LoopLabeler.reset_traj over two rollouts, with env 0 reaching a goal on the given env.step
    calls (1-based, counted over both rollouts)"""
    algorithm = make_algorithm(make_cfg(*E8, f"env.on_goal={on_goal}"))
    resets, calls = [], [0]
    reset_traj = algorithm.loop_labeler.reset_traj
    def record(starts):
        resets.append(starts.clone())
        reset_traj(starts)
    algorithm.loop_labeler.reset_traj = record

    step = algorithm.env.step
    def step_with_goal(action):
        obs, rew, term, trunc, info = step(action)
        calls[0] += 1
        info = dict(info)
        goal_event = torch.zeros_like(info["goal_event"])
        goal_event[0] = calls[0] in goal_steps
        info["goal_event"] = goal_event
        return obs, rew, term, trunc, info
    algorithm.env.step = step_with_goal

    obs, _ = algorithm.env.reset()
    num_envs = algorithm.buffer.num_envs
    state = tuple(torch.zeros(algorithm.num_layers, num_envs, algorithm.hidden_size) for _ in range(2))
    done = torch.zeros(num_envs, dtype=torch.bool)
    episode_starts = torch.ones(num_envs, dtype=torch.bool)
    for _ in range(2):
        obs, state, done, episode_starts = algorithm.collect_rollout(obs, state, done, episode_starts)
        algorithm.buffer.get()                                                    # empties it for the next rollout
    return torch.stack(resets)                                                    # (2 * num_steps, E)


def test_respawn_restarts_the_label_history():
    num_steps = 8
    # A goal on step 3 and on the first rollout's last step (8)
    resets = recorded_resets("respawn", goal_steps={3, num_steps})
    assert resets[0].all()                                     # every env starts an episode
    assert resets[3, 0] and not resets[3, 1:].any()            # env 0 restarts on the step after its goal
    assert resets[num_steps, 0]                                # carried over into the next rollout
    others = [t for t in range(1, 2 * num_steps) if t not in (3, num_steps)]
    assert not resets[others, 0].any()


@pytest.mark.parametrize("on_goal", ["end", "new_goal"])
def test_other_protocols_keep_the_history(on_goal):
    resets = recorded_resets(on_goal, goal_steps={3})
    assert not resets[1:, 0].any()


def test_thresholds_in_storage_name():
    from scripts.train import run_names
    from scripts.e4_promotion import parse_storage_name

    common = ("backbone=lstm_backbone", "head.auxiliary_head.enabled=true",
              "head.auxiliary_head.loop_closure_grad=backbone")
    default = run_names(make_cfg(*common))[1]
    paper = run_names(make_cfg(*common, "head.auxiliary_head.eta1=80", "head.auxiliary_head.eta2=160"))[1]
    assert "-e80" not in default
    assert parse_storage_name(paper)["aux"] == "1.0-1.0-backbone-e80-160"
    # Aux off: no aux field at all, whatever the thresholds
    assert "_aux:" not in run_names(make_cfg("backbone=lstm_backbone", "head.auxiliary_head.eta1=80"))[1]


def test_e8_loop_closure_name_fits():
    # scripts/e8_lc_coeff.sh's config: 270 bytes before the fs / bb short forms
    from scripts.train import run_names
    from scripts.e4_promotion import parse_storage_name

    e8 = ("backbone=lstm_backbone", "backbone.bptt_window_size=64", "algorithm.minibatch_size=16", "algorithm.lr=3e-4",
          "head.auxiliary_head.enabled=true", "head.auxiliary_head.depth_coeff=0.0",
          "head.auxiliary_head.loop_closure_coeff=0.03", "head.auxiliary_head.loop_closure_grad=backbone",
          "head.auxiliary_head.eta1=80", "head.auxiliary_head.eta2=160", "env.room_path=rooms/medium_maze.json",
          "env.on_goal=respawn", "env.information.goal_event_slot=true", "env.range_type=fixed", "env.max_range=1000",
          "env.colour_mode=off", "env.goal_mode=random", "env.gamma=0.999", "algorithm.max_steps=4096")
    name = run_names(make_cfg(*e8))[1]
    assert len(name.encode()) <= 255
    fields = parse_storage_name(name)
    assert fields["frame_stack"] == "False" and fields["aux"] == "0.0-0.03-bb-e80-160"
    # Names under the limit keep the long forms
    short = run_names(make_cfg("backbone=lstm_backbone", "head.auxiliary_head.enabled=true",
                               "head.auxiliary_head.loop_closure_grad=backbone"))[1]
    assert "_frame_stack:" in short and "-backbone" in short
