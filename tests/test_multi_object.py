"""
Checks for several objects fetched in turn (E9: env.objects, env.on_goal=next_object, the target slot, and the
seen / visible bookkeeping behind the seen / unseen latency).

    python -m pytest tests/test_multi_object.py -q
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
from envs import NavigationEnv, compute_num_rays, compute_proprio_dim
from scripts.train import run_names

E9 = ["env.room_path=rooms/medium_maze.json", "env.goal_mode=random", "env.range_type=fixed", "env.max_range=1000",
      "env.colour_mode=off", "env.goal_radius=16", "env.information.reserve_info_slots=true",
      "env.information.goal_event_slot=true", "algorithm.early_stopping.enabled=false", "algorithm.max_steps=4096",
      "env.gamma=0.999", "env.objects.count=4", "env.on_goal=next_object", "env.information.target_slot=true"]


def make_cfg(*overrides):
    with initialize_config_dir(config_dir=str(ROOT_DIR / "configs"), version_base=None):
        cfg = compose(config_name="base", overrides=["wandb.mode=disabled", *overrides])
    with open_dict(cfg):
        cfg.env.proprio_dim = compute_proprio_dim(cfg)
    return cfg

def make_env(cfg, num_envs=8):
    num_rays = compute_num_rays(cfg.env.fov, cfg.env.ray_density)
    return NavigationEnv(cfg, None, num_rays, np.array([cfg.env.ray_encoding, num_rays]), num_envs)

STAND = lambda env: torch.zeros(env.num_envs, 2)   # no turn, no speed


def proprio_size(cfg):
    return make_env(cfg).observation_space["proprio"].shape[0]

def test_objects_off_keeps_the_input_size_and_name():
    plain = make_cfg(*E9[:10])
    off = make_cfg(*E9[:10], "env.objects.count=0", "env.information.target_slot=true")
    assert proprio_size(off) == proprio_size(plain)   # a target slot of 0 objects is empty
    assert run_names(off)[1] == run_names(plain)[1]
    env = make_env(plain)
    assert env.num_objects == 0 and env.object_pos.shape == (8, 0, 2)


def test_placement_keeps_the_separation():
    cfg = make_cfg(*E9)
    env = make_env(cfg, num_envs=64)
    for _ in range(3):
        env.reset()
        gap = torch.cdist(env.object_pos, env.object_pos) + torch.eye(4) * 1e9            # (E, K, K)
        assert (gap >= cfg.env.objects.min_separation).all()
        assert (torch.norm(env.object_pos - env.agent_pos[:, None], dim=-1) >= cfg.env.min_goal_distance).all()
        # The goal is the current target
        assert torch.equal(env.goal_pos, env.object_pos[torch.arange(64), env.target])


def test_target_slot_is_a_one_hot_of_the_target():
    cfg = make_cfg(*E9)
    assert proprio_size(cfg) == proprio_size(make_cfg(*E9[:-1])) + 4
    assert cfg.env.proprio_dim == proprio_size(cfg)   # what sizes the agent and the buffers
    env = make_env(cfg)
    obs, _ = env.reset()
    slot = obs["proprio"][:, -4:]
    assert torch.equal(slot.argmax(dim=-1), env.target) and torch.equal(slot.sum(dim=-1), torch.ones(8))


def test_reaching_the_target_draws_another_and_the_agent_stays():
    env = make_env(make_cfg(*E9))
    env.reset()
    old_target = env.target.clone()
    env.agent_pos[:] = env.goal_pos + torch.tensor([1.0, 0.0])
    pos = env.agent_pos.clone()
    obs, reward, terminated, truncated, info = env.step(STAND(env))
    assert info["goal_event"].all() and not terminated.any()
    assert (env.target != old_target).all()                                 # never the object just reached
    assert torch.equal(env.agent_pos, pos)                                  # no teleport
    assert torch.equal(env.goal_pos, env.object_pos[torch.arange(8), env.target])
    assert torch.allclose(reward, torch.full((8,), 1.0 - 1.0 / 4096))
    assert torch.equal(obs["proprio"][:, -4:].argmax(dim=-1), env.target)
    assert torch.equal(obs["proprio"][:, -5], torch.ones(8))               # goal event slot


def test_touching_another_object_does_nothing():
    env = make_env(make_cfg(*E9))
    env.reset()
    other = (env.target + 1) % 4
    env.agent_pos[:] = env.object_pos[torch.arange(8), other] + torch.tensor([1.0, 0.0])
    target = env.target.clone()
    _, reward, _, _, info = env.step(STAND(env))
    assert not info["goal_event"].any() and torch.equal(env.target, target)
    assert torch.allclose(reward, torch.full((8,), -1.0 / 4096))


def test_rays_show_each_object_in_its_colour():
    env = make_env(make_cfg(*E9), num_envs=1)
    env.reset()
    # Turn to a heading with at least 100 units of free corridor ahead, put a non-target object 30 units along it
    k = int((env.target[0] + 1) % 4)
    for heading in torch.linspace(0, 2 * torch.pi, 17)[:-1]:
        env.facing_direction[0] = heading
        _, distances, _, _ = env.ray_cast.scan(env.agent_pos, env.facing_direction)
        if distances[0, distances.shape[1] // 2] > 100.0:
            break
    ahead = env.agent_pos[0] + 30.0 * torch.stack([torch.cos(env.facing_direction[0]), torch.sin(env.facing_direction[0])])
    env.object_pos[0] = 2 * env.agent_pos[0] - ahead     # every other object straight behind, out of the 180° view
    env.object_pos[0, k] = ahead
    env.object_seen[:] = False
    obs = env.observe()
    rays = obs["rays"][0]                                                    # (7, R)
    hit = rays[1] > 0
    assert hit.any()
    assert torch.allclose(rays[4:, hit].T, env.object_colours[k].expand(int(hit.sum()), 3))
    assert env.object_seen[0, k] and env.object_seen[0].sum() == 1
    assert not env.target_visible[0]


def test_target_seen_follows_what_was_in_view():
    env = make_env(make_cfg(*E9, "env.objects.count=2"), num_envs=2)
    env.reset()
    # Env 0 has seen the other object, env 1 hasn't; both reach their current target
    env.object_seen[:] = False
    env.object_seen[0, 1 - env.target[0]] = True
    env.agent_pos[:] = env.goal_pos + torch.tensor([1.0, 0.0])
    # Look away from everything, so the step itself sees nothing new: straight at the nearest wall
    for i in range(2):
        env.facing_direction[i] = 0.0
    _, _, _, _, info = env.step(STAND(env))
    assert info["goal_event"].all()
    assert bool(info["target_seen"][0])
    assert not bool(info["target_seen"][1]) or bool(env.object_seen[1, env.target[1]])


def test_episode_start_resets_the_bookkeeping():
    env = make_env(make_cfg(*E9))
    env.reset()
    env.object_seen[:] = True
    env.target_seen[:] = True
    done = torch.zeros(8, dtype=torch.bool)
    done[:4] = True
    env.reset(done=done)
    assert not env.target_seen[:4].any() and env.target_seen[4:].all()
    assert env.object_seen[4:].all()


def test_config_errors():
    with pytest.raises(ValueError):
        make_env(make_cfg(*E9, "env.objects.count=1"))                       # next_object needs two objects
    with pytest.raises(ValueError):
        make_env(make_cfg(*E9, "env.on_goal=respawn"))                       # objects stay put: no teleport protocol


def test_storage_names_fit():
    common = E9 + ["backbone=lstm_backbone", "backbone.bptt_window_size=64", "algorithm.minibatch_size=16",
                   "algorithm.lr=3e-4"]
    for told in ([], ["env.information.goal_info=oracle"]):
        name = run_names(make_cfg(*common, *told))[1]
        assert "_obj:4" in name and "_tgt" in name
    lc = ["head.auxiliary_head.enabled=true", "head.auxiliary_head.depth_coeff=0.0",
          "head.auxiliary_head.loop_closure_coeff=0.1", "head.auxiliary_head.loop_closure_grad=backbone",
          "head.auxiliary_head.eta1=80", "head.auxiliary_head.eta2=160"]
    name = run_names(make_cfg(*common, *lc))[1]
    assert len(name.encode()) <= 255
    from scripts.e4_promotion import parse_storage_name
    fields = parse_storage_name(name)
    assert fields["act"] == "continuous" and fields["og"] == "next_object" and fields["aux"] == "0.0-0.1-bb-e80-160"


def test_seen_latency_summary():
    from utils.metrics import seen_latency_summary
    latency = np.array([[4.0, 2.0, 1.0, np.nan], [6.0, 3.0, np.nan, np.nan]])
    seen = np.array([[False, True, True, False], [False, False, False, False]])
    visible = np.array([[False, True, False, False], [True, False, False, False]])
    out = seen_latency_summary(latency, seen, visible)
    assert out["Latency Seen"] == 1.5 and out["Latency Unseen"] == 4.0
    assert out["Seen Latency Ratio"] == 4.0 / 1.5
    assert out["Seen Trial Share"] == 2 / 5 and out["Visible at Draw Share"] == 2 / 5


class Teleporter:
    """Scripted agent that touches its target every 10 steps by moving onto it, and stands still otherwise."""
    def __init__(self, env):
        self.env, self.t = env, 0

    def predict_action(self, obs):
        self.t += 1
        if self.t % 10 == 0:
            base = self.env.unwrapped
            base.agent_pos[:] = base.goal_pos + torch.tensor([1.0, 0.0])
        return torch.zeros(self.env.num_envs, 2)


def test_goal_latencies_record_seen_and_visible():
    from utils.metrics import goal_latencies
    env = make_env(make_cfg(*E9, "algorithm.max_steps=60"), num_envs=4)
    latency, goals, seen, visible = goal_latencies(Teleporter(env), env, recurrent=False, max_goals=8)
    assert (goals >= 5).all()
    assert latency.shape == seen.shape == visible.shape == (4, 8)
    assert not seen[:, 0].any()                                  # nothing is seen before the episode starts
    assert np.isfinite(latency[:, :5]).all()
