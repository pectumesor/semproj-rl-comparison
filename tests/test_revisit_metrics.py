"""
Checks for the path metrics (utils/metrics.py): a step revisits if the agent left a place (farther than
REVISIT_LEAVE) and came back to it (within REVISIT_RADIUS), the loop closure label's definition, and the revisited
path fraction weights those steps by the distance walked. DTW, nDTW, NPL and rev score every goal-reaching episode
of the CR rollouts (score_episodes), not only the quickest ones.

    python -m pytest tests/test_revisit_metrics.py -q
"""
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import open_dict

import utils  # noqa: F401  -- must come before envs (circular import)
from utils import evaluate_model_on_metrics, evaluate_path_metrics
from utils.metrics import (revisit_steps, revisited_path_fraction, completion_rate_mlp, mean_revisits, score_episodes,
                           dynamic_time_warping, _resample_polyline)
from envs import NavigationEnv, compute_num_rays, compute_proprio_dim
from envs.env_utils import LoopLabeler


def make_cfg(*overrides):
    with initialize_config_dir(config_dir=str(ROOT_DIR / "configs"), version_base=None):
        cfg = compose(config_name="base", overrides=["wandb.mode=disabled", *overrides])
    with open_dict(cfg):
        cfg.env.proprio_dim = compute_proprio_dim(cfg)
    return cfg

def make_env(cfg, num_envs=8):
    num_rays = compute_num_rays(cfg.env.fov, cfg.env.ray_density)
    return NavigationEnv(cfg, None, num_rays, np.array([cfg.env.ray_encoding, num_rays]), num_envs)

def line(start, end, step=5.0):
    """Points from start to end, `step` apart (end included)."""
    start, end = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
    n = int(round(np.linalg.norm(end - start) / step))
    return start + np.linspace(0, 1, n + 1)[:, None] * (end - start)

def circle(radius=100.0, laps=1.0, step=5.0):
    n = int(round(2 * np.pi * radius * laps / step))
    angle = np.linspace(0, 2 * np.pi * laps, n + 1)
    return radius * np.stack([np.cos(angle), np.sin(angle)], axis=1)


@pytest.fixture(autouse=True)
def run_from_repo_root(monkeypatch):
    monkeypatch.chdir(ROOT_DIR)  # room paths in the configs are relative to the repo


def test_straight_path_never_revisits():
    path = line([0, 0], [500, 0])
    assert not revisit_steps(path).any()
    assert revisited_path_fraction(path) == 0.0


def test_dead_end_backtrack_is_revisited():
    # 200 out, 200 back: the way back counts once the agent is more than REVISIT_LEAVE = 40 from the tip
    path = np.concatenate([line([0, 0], [200, 0]), line([200, 0], [0, 0])[1:]])
    assert revisited_path_fraction(path) == pytest.approx(160 / 400, abs=0.03)


def test_second_lap_is_revisited():
    one, two = revisited_path_fraction(circle(laps=1.0)), revisited_path_fraction(circle(laps=2.0))
    # One lap only closes the loop over its last few steps, a second lap walks old ground all the way
    assert one < 0.05
    assert two == pytest.approx(0.5, abs=0.05)


def test_standing_and_turning_on_the_spot_are_not_revisits():
    rng = np.random.default_rng(0)
    still = np.zeros((300, 2))
    jitter = rng.normal(0, 3.0, size=(300, 2))   # never farther than REVISIT_LEAVE from where it started
    assert not revisit_steps(still).any() and not revisit_steps(jitter).any()
    assert np.isnan(revisited_path_fraction(still))   # no path to split


def test_blocks_do_not_change_the_result():
    walk = np.cumsum(np.random.default_rng(1).normal(0, 8.0, size=(700, 2)), axis=0)
    assert (revisit_steps(walk, block=7) == revisit_steps(walk, block=512)).all()


def test_matches_loop_closure_labels():
    # The same trajectory through LoopLabeler, one step at a time, as during training
    walk = np.cumsum(np.random.default_rng(2).normal(0, 8.0, size=(400, 2)), axis=0).astype(np.float32)
    env = SimpleNamespace(agent_pos=None)
    labeler = LoopLabeler(num_envs=1, max_len=len(walk), eta1=20.0, eta2=40.0, env=env, device="cpu")
    labels = []
    for point in walk:
        env.agent_pos = torch.tensor(point[None])
        labels.append(labeler.step().item())
    assert (np.array(labels, dtype=bool) == revisit_steps(walk)).all()
    assert 0 < np.mean(labels) < 1   # the walk does both


class GoalSeekingAgent:
    """Turns towards the goal and walks straight to it."""
    def __init__(self, env):
        self.env = env
    def predict_action(self, obs):
        rel = self.env.goal_pos - self.env.agent_pos
        bearing = torch.atan2(rel[:, 1], rel[:, 0]) - self.env.facing_direction
        bearing = torch.atan2(torch.sin(bearing), torch.cos(bearing))
        turn = (bearing / self.env._max_turn_rad).clamp(-1, 1)
        return torch.stack([turn, torch.ones_like(turn)], dim=-1)

class CirclingAgent:
    """
    Walks in circles, 4.5 degrees and 6.5 units a step (radius ~80): revisits nearly every step after the first lap.
    A circle that never takes it farther than REVISIT_LEAVE from a point would not count, it never left
    """
    def __init__(self, env):
        self.env = env
    def predict_action(self, obs):
        n = self.env.agent_pos.shape[0]
        return torch.stack([torch.full((n,), 0.05), torch.full((n,), 0.5)], dim=-1)


def test_metrics_save_revisits(tmp_path):
    cfg = make_cfg("env.room_path=rooms/one_room.json", "env.goal_mode=random", "env.goal_radius=16",
                   "algorithm.max_steps=200")
    env = make_env(cfg, num_envs=8)
    evaluate_model_on_metrics(agent=GoalSeekingAgent(env), env=env, episodes=8, nr_runs=3,
                              json_path=cfg.env.room_path, storage_path=tmp_path, backbone_type="mlp")
    values = {name: np.load(tmp_path / f"{name}_values.npy") for name in ("cr", "spl", "dtw", "npl", "rev", "rev_all")}
    assert all(len(v) == 3 for v in values.values())   # one value per run
    # Straight to the goal: nothing walked twice, the shortest path's length
    assert (values["rev"] < 0.05).all() and (values["rev_all"] < 0.05).all()
    assert (values["cr"] == 100).all() and (values["npl"] < 1.25).all()   # (turning towards it first, then on to its centre)

    # The backfill writes the five path metrics and nothing else
    backfill = tmp_path / "backfill"
    evaluate_path_metrics(agent=GoalSeekingAgent(env), env=env, episodes=8, nr_runs=3,
                          json_path=cfg.env.room_path, storage_path=backfill, backbone_type="mlp")
    assert sorted(p.name for p in backfill.iterdir()) == sorted(f"{name}_values.npy" for name in
                                                                ("dtw", "ndtw", "npl", "rev", "rev_all"))


def test_failed_episodes_count_in_rev_all():
    cfg = make_cfg("env.room_path=rooms/one_room.json", "env.goal_mode=random", "env.goal_radius=16",
                   "algorithm.max_steps=300")
    torch.manual_seed(0)   # spawns: one next to a wall cuts its circles short
    env = make_env(cfg, num_envs=4)
    run = completion_rate_mlp(CirclingAgent(env), env, 4, cfg.env.room_path)
    # Most of it on old ground, vs < 0.05 for GoalSeekingAgent (it may still bump into a goal, so cr isn't checked)
    assert run["rev_all"] > 0.25
    # rev, DTW and NPL only score the episodes that reached the goal
    assert all(np.isnan(run[name]) == (run["cr"] == 0) for name in ("rev", "dtw", "ndtw", "npl"))


def test_rev_counts_only_goal_reaching_episodes():
    # Two batches: a looping success, a straight failure, then a straight success
    fractions = [np.array([0.6, 0.0]), np.array([0.1])]
    success = [np.array([True, False]), np.array([True])]
    assert mean_revisits(fractions, success) == pytest.approx(0.35)
    assert mean_revisits(fractions) == pytest.approx(0.7 / 3)
    assert np.isnan(mean_revisits(fractions, [np.array([False, False]), np.array([False])]))


def test_path_metrics_score_every_success():
    # one_room: start (360, 360), goal (20, 20). A straight success, one with a detour through a corner, one failure
    start, goal = np.array([360.0, 360.0]), np.array([20.0, 20.0])
    straight = line(start, goal)
    detour = np.concatenate([line(start, [360, 30]), line([360, 30], goal)[1:]])
    failed = line(start, [200, 200])
    success = np.array([True, True, False])
    lengths = np.array([np.linalg.norm(np.diff(t, axis=0), axis=1).sum() for t in (straight, detour, failed)])
    run = score_episodes([straight, detour, failed], success, lengths, np.stack([start] * 3), np.stack([goal] * 3),
                         "rooms/one_room.json", success_radius=16.0)
    shortest = np.linalg.norm(goal - start)
    # Both successes count, the detour's 670 as much as the straight 481, the failure in neither
    assert run["npl"] == pytest.approx((1 + (340 + 330) / shortest) / 2, rel=0.02)
    assert run["cr"] == pytest.approx(200 / 3)
    assert run["spl"] == pytest.approx((1 + shortest / lengths[1]) / 3, rel=0.02)


def test_vectorised_dtw_matches_the_loop():
    def loop_dtw(test, reference):
        # The cell-by-cell version dynamic_time_warping had until Nov 22
        A = np.asarray(test, dtype=np.float64)
        B = _resample_polyline(reference, len(A))
        C = np.linalg.norm(A[:, None, :] - B[None, :, :], axis=-1)
        D = np.zeros(C.shape)
        D[0, 0] = C[0, 0]
        for n in range(1, len(A)):
            D[n, 0] = D[n - 1, 0] + C[n, 0]
        for m in range(1, len(B)):
            D[0, m] = D[0, m - 1] + C[0, m]
        for n in range(1, len(A)):
            for m in range(1, len(B)):
                D[n, m] = C[n, m] + min(D[n - 1, m], D[n, m - 1], D[n - 1, m - 1])
        return D[-1, -1]

    rng = np.random.default_rng(3)
    for length in (2, 3, 17, 150):
        walk = np.cumsum(rng.normal(0, 8.0, size=(length, 2)), axis=0)
        reference = rng.uniform(0, 400, size=(5, 2))
        assert dynamic_time_warping(walk, reference) == loop_dtw(walk, reference)
