"""
Checks for the transfer experiment (E6: fixed sensor range, several layouts per run, zero-shot transfer) and the
distance encodings (E5).

    python -m pytest tests/test_transfer_and_encodings.py -q
"""
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import open_dict

import utils  # noqa: F401  -- must come before envs (circular import)
from utils import create_ppo_agent, training_range, transfer_cfg, evaluate_transfer
from models import RayDistanceEncoding
from envs import NavigationEnv, compute_num_rays, compute_proprio_dim
from scripts.train import variant_name, run_names, run_room

ROOM_SET = "rooms/procgen/train_0*.json"


def make_cfg(*overrides):
    with initialize_config_dir(config_dir=str(ROOT_DIR / "configs"), version_base=None):
        cfg = compose(config_name="base", overrides=["wandb.mode=disabled", *overrides])
    with open_dict(cfg):
        cfg.env.proprio_dim = compute_proprio_dim(cfg)
    return cfg

def make_env(cfg, num_envs=8):
    num_rays = compute_num_rays(cfg.env.fov, cfg.env.ray_density)
    return NavigationEnv(cfg, None, num_rays, np.array([cfg.env.ray_encoding, num_rays]), num_envs)


@pytest.fixture(autouse=True)
def run_from_repo_root(monkeypatch):
    monkeypatch.chdir(ROOT_DIR)
    torch.manual_seed(0)


def test_defaults_keep_storage_names():
    """The new knobs only add to a run's folder name when set, so earlier sweeps keep theirs."""
    cfg = make_cfg("env.room_path=rooms/medium_maze.json")
    assert "_range:" not in variant_name(cfg) and "_denc:" not in variant_name(cfg)
    assert run_room(cfg) == "medium_maze"
    cfg = make_cfg("env.room_path=rooms/procgen/train_00.json", f"env.room_set={ROOM_SET}",
                   "env.range_type=fixed", "env.max_range=1000", "observation.distance_encoding.kind=rff")
    assert run_room(cfg) == "set-procgen-train_0N"
    assert "_range:1000" in variant_name(cfg) and "_denc:rff8s4" in variant_name(cfg)
    assert len(run_names(cfg)[1].encode()) <= 255


def test_fixed_range_normalises_by_max_range():
    cfg = make_cfg("env.room_path=rooms/one_room.json", "env.range_type=fixed", "env.max_range=1000")
    env = make_env(cfg, num_envs=1)
    env.agent_pos[:] = torch.tensor([[200.0, 200.0]])
    env.facing_direction[:] = 0.0                       # the centre ray hits the wall at x = 400, 200 units away
    obs = env.observe()
    assert torch.isclose(obs["rays"][0, 3, env.num_rays // 2], torch.tensor(0.2), atol=1e-4)
    assert env.distance_scale == 1000.0


def test_room_set_matches_single_rooms():
    """Every env of a several-layout env sees exactly what a one-room env of its layout sees at the same pose."""
    cfg = make_cfg("env.room_path=rooms/procgen/train_00.json", f"env.room_set={ROOM_SET}", "env.goal_mode=random",
                   "env.range_type=fixed", "env.max_range=1000", "env.colour_mode=per_wall")
    env = make_env(cfg, num_envs=64)
    env.reset()
    assert len(env.room_paths) == 10 and len(set(env.room_idx.tolist())) > 1
    pos, heading = env.agent_pos.clone(), env.facing_direction.clone()
    obs = env.observe()
    for k, path in enumerate(env.room_paths):
        ids = (env.room_idx == k).nonzero(as_tuple=True)[0]
        if not len(ids):
            continue
        single = make_env(make_cfg(f"env.room_path={path}", "env.range_type=fixed", "env.max_range=1000",
                                   "env.colour_mode=per_wall"), num_envs=len(ids))
        single.agent_pos[:], single.facing_direction[:] = pos[ids], heading[ids]
        single.goal_pos[:] = env.goal_pos[ids]
        assert torch.allclose(single.observe()["rays"], obs["rays"][ids])
        # Spawns and goals lie inside the env's own layout, away from its walls
        assert not single.spawn_sampler.too_close_to_wall(pos[ids]).any()
        assert not single.spawn_sampler.too_close_to_wall(env.goal_pos[ids]).any()


def test_room_set_movement_uses_own_walls():
    """A step into a wall of env k's layout is blocked, whatever the other envs' layouts are."""
    cfg = make_cfg("env.room_path=rooms/procgen/train_00.json", f"env.room_set={ROOM_SET}",
                   "env.range_type=fixed", "env.max_range=1000")
    env = make_env(cfg, num_envs=32)
    env.reset()
    env.facing_direction[:] = np.pi            # facing -x, toward the outer wall at x = 0
    env.agent_pos[:, 0] = 20.0
    env.step(torch.tensor([[0.0, 1.0]]).expand(32, 2))
    assert (env.agent_pos[:, 0] > 0.0).all()


def test_training_range_and_transfer_cfg():
    cfg = make_cfg("env.room_path=rooms/C_maze.json")
    env = make_env(cfg, num_envs=1)
    assert np.isclose(training_range(cfg), env.ray_cast.max_range)
    target = transfer_cfg(cfg, "rooms/four_room.json", training_range(cfg), max_steps=1024)
    moved = make_env(target, num_envs=1)
    assert np.isclose(moved.ray_cast.max_range, env.ray_cast.max_range)   # C_maze's sensor in four_room
    assert target.algorithm.max_steps == 1024 and target.env.room_set is None


@pytest.mark.parametrize("kind", ["sinusoid", "rff", "linear"])
def test_distance_encoding_appends_channels(kind):
    enc = RayDistanceEncoding(kind=kind, bands=4)
    rays = torch.rand(5, 7, 37)
    out = enc(rays)
    assert out.shape == (5, 15, 37) and torch.equal(out[:, :7], rays)
    stacked = enc(torch.rand(5, 3, 7, 37))            # frame-stacked (B, F, C, R)
    assert stacked.shape == (5, 3, 15, 37)
    if kind == "sinusoid":
        # The slowest band (wavelength 2) turns half a circle over d in [0, 1]: its cos falls monotonically, so the
        # band codes d without wrapping around
        d = torch.linspace(0, 1, 37).expand(1, 7, 37).clone()
        assert (enc(d)[0, 7 + 4].diff() <= 1e-6).all()


@pytest.mark.parametrize("observation,backbone", [("mlp_observation", "mlp_backbone"),
                                                  ("cnn_observation", "lstm_backbone")])
def test_agent_with_distance_encoding(observation, backbone):
    cfg = make_cfg("env.room_path=rooms/one_room.json", f"observation={observation}", f"backbone={backbone}",
                   "observation.distance_encoding.kind=sinusoid")
    env = make_env(cfg, num_envs=4)
    agent = create_ppo_agent(ray_dim=env.obs_dim, cfg=cfg)
    obs, _ = env.reset()
    feat = agent.embed_obs(obs)
    assert feat.shape == (4, cfg.observation.obs_embed_hidden_sizes[-1])


def test_evaluate_transfer_writes_runs(tmp_path):
    cfg = make_cfg("env.room_path=rooms/one_room.json", "env.goal_mode=random", "algorithm.max_steps=20",
                   "env.completion_rate_eps=3", "env.mean_of_means_runs=2")
    env = make_env(cfg, num_envs=1)
    agent = create_ppo_agent(ray_dim=env.obs_dim, cfg=cfg)
    results = evaluate_transfer(agent, cfg, ["rooms/two_room.json", "rooms/procgen/test_00.json"], tmp_path,
                                recurrent=False, num_rays=env.num_rays, ray_dim=env.obs_dim)
    assert set(results) == {"two_room", "test_00"}
    assert np.load(tmp_path / "test_00" / "cr_values.npy").shape == (2,)
