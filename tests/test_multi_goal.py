"""
Checks for several goals per episode (E8: env.on_goal respawn / new_goal, the goal event slot, goals per episode in
the eval, goal_latencies and the wiped-memory check).

    python -m pytest tests/test_multi_goal.py -q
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
from utils import create_ppo_agent, create_buffer, create_algorithm, create_environment, transfer_cfg
from utils.metrics import goal_latencies, latency_ratio
from envs import NavigationEnv, FrameStackWrapper, compute_num_rays, compute_proprio_dim
from scripts.train import variant_name, run_names

ROOM_SET = "rooms/procgen/train_0*.json"
MULTI = ["env.room_path=rooms/procgen/train_00.json", f"env.room_set={ROOM_SET}", "env.goal_mode=random",
         "env.range_type=fixed", "env.max_range=1000", "env.colour_mode=off", "env.goal_radius=16",
         "env.information.reserve_info_slots=true", "env.information.goal_event_slot=true",
         "algorithm.early_stopping.enabled=false"]


def make_cfg(*overrides):
    with initialize_config_dir(config_dir=str(ROOT_DIR / "configs"), version_base=None):
        cfg = compose(config_name="base", overrides=["wandb.mode=disabled", *overrides])
    with open_dict(cfg):
        cfg.env.proprio_dim = compute_proprio_dim(cfg)
    return cfg

def make_env(cfg, num_envs=8):
    num_rays = compute_num_rays(cfg.env.fov, cfg.env.ray_density)
    return NavigationEnv(cfg, None, num_rays, np.array([cfg.env.ray_encoding, num_rays]), num_envs)

def put_on_goal(env, ids):
    """Agents of ids one unit from their goal: a zero-speed step then counts as reaching it."""
    env.agent_pos[ids] = env.goal_pos[ids] + torch.tensor([1.0, 0.0])

STAND = lambda env: torch.zeros(env.num_envs, 2)   # no turn, no speed


class HomingAgent:
    """Scripted agent that turns to the goal on the spot, then walks straight at full speed (open rooms only)."""
    def __init__(self, env):
        self.env = env

    def predict_action(self, obs):
        env = self.env.unwrapped
        rel = env.goal_pos - env.agent_pos
        err = torch.remainder(torch.atan2(rel[:, 1], rel[:, 0]) - env.facing_direction + torch.pi, 2 * torch.pi) - torch.pi
        # The step moves along the old heading, then turns: walk only once aligned
        turn = (err / env._max_turn_rad).clamp(-1.0, 1.0)
        speed = (err.abs() < 1e-3).float()
        return torch.stack([turn, speed], dim=-1)


@pytest.fixture(autouse=True)
def run_from_repo_root(monkeypatch):
    monkeypatch.chdir(ROOT_DIR)
    torch.manual_seed(0)


def test_defaults_are_unchanged():
    """on_goal=end without the slot: same input size, names and termination as before."""
    cfg = make_cfg("env.room_path=rooms/one_room.json", "env.goal_mode=random", "env.information.reserve_info_slots=true")
    assert cfg.env.on_goal == "end" and not cfg.env.information.goal_event_slot
    assert "_og:" not in variant_name(cfg) and "_gev" not in variant_name(cfg)
    env = make_env(cfg)
    assert env.observation_space["proprio"].shape[0] == cfg.env.proprio_dim == 2 + 5 + 64 + 64
    env.reset()
    put_on_goal(env, [0, 3])
    obs, reward, terminated, truncated, info = env.step(STAND(env))
    assert terminated.tolist() == info["success"].tolist() == [i in (0, 3) for i in range(8)]
    assert not info["goal_event"].any()
    # The returned observation is the state after the step
    assert torch.equal(obs["rays"], env.observe()["rays"])


@pytest.mark.parametrize("mode", ["respawn", "new_goal"])
def test_goal_starts_a_new_trial(mode):
    cfg = make_cfg(*MULTI, f"env.on_goal={mode}")
    assert f"_og:{mode}_gev" in variant_name(cfg) and len(run_names(cfg)[1].encode()) <= 255
    env = make_env(cfg)
    assert env.observation_space["proprio"].shape[0] == cfg.env.proprio_dim == 2 + 5 + 64 + 64 + 1
    env.reset()
    hit = torch.tensor([i in (1, 4) for i in range(8)])
    put_on_goal(env, hit)
    pos, goal, rooms = env.agent_pos.clone(), env.goal_pos.clone(), env.room_idx.clone()
    obs, reward, terminated, truncated, info = env.step(STAND(env))

    assert not terminated.any() and not truncated.any()
    assert torch.equal(info["success"], hit) and torch.equal(info["goal_event"], hit)
    assert torch.equal(env.room_idx, rooms)                                   # the layout stays
    assert torch.all(reward[hit] > 0.99) and torch.all(reward[~hit] < 0)      # every goal earns the +1
    if mode == "respawn":
        assert torch.equal(env.goal_pos, goal)
        assert torch.all(torch.norm(env.agent_pos[hit] - goal[hit], dim=-1) >= cfg.env.min_goal_distance)
    else:
        assert torch.equal(env.agent_pos[hit], pos[hit])
        assert not torch.equal(env.goal_pos[hit], goal[hit])
        assert torch.all(torch.norm(env.goal_pos[hit] - pos[hit], dim=-1) >= cfg.env.min_goal_distance)
    assert torch.equal(env.goal_pos[~hit], goal[~hit])
    # The observation shows the new trial, with the goal event slot (last) set only there
    fresh = env.observe()
    assert torch.equal(obs["rays"], fresh["rays"]) and torch.equal(obs["proprio"], fresh["proprio"])
    assert torch.equal(obs["proprio"][:, -1], hit.float())
    obs, *_ = env.step(STAND(env))
    assert not obs["proprio"][:, -1].any()


def test_episode_ends_only_at_the_time_limit():
    cfg = make_cfg(*MULTI, "env.on_goal=respawn", "algorithm.max_steps=6")
    env = make_env(cfg, num_envs=4)
    env.reset()
    for step in range(1, 7):
        put_on_goal(env, torch.ones(4, dtype=torch.bool))
        _, _, terminated, truncated, info = env.step(STAND(env))
        assert info["goal_event"].all() and not terminated.any()
        assert truncated.all() == (step == 6)


def test_single_goal_scoring_keeps_the_slot():
    """A checkpoint trained with several goals is scored with on_goal=end (transfer_cfg): same input, slot at 0."""
    cfg = make_cfg(*MULTI, "env.on_goal=respawn")
    target = transfer_cfg(cfg, "rooms/procgen/train_00.json", 1000.0)
    assert target.env.on_goal == "end"
    env = make_env(target, num_envs=4)
    assert env.observation_space["proprio"].shape[0] == cfg.env.proprio_dim   # the size the agent was built with
    env.reset()
    put_on_goal(env, torch.ones(4, dtype=torch.bool))
    obs, _, terminated, _, info = env.step(STAND(env))
    assert terminated.all() and not info["goal_event"].any() and not obs["proprio"][:, -1].any()


def test_bad_combinations_raise():
    with pytest.raises(ValueError):
        make_env(make_cfg("env.room_path=rooms/one_room.json", "env.goal_mode=fixed", "env.on_goal=new_goal"))
    with pytest.raises(ValueError):
        make_env(make_cfg("env.room_path=rooms/one_room.json", "env.on_goal=teleport"))


@pytest.mark.parametrize("on_goal", ["end", "respawn"])
def test_eval_counts_goals(on_goal):
    """The eval score is the success rate with on_goal=end and goals per episode with several goals."""
    overrides = [*MULTI, f"env.on_goal={on_goal}", "algorithm.max_steps=5", "env.num_envs=4", "env.num_eval_envs=3",
                 "env.goal_radius=1e6"]   # the goal is reached on every step
    cfg = make_cfg(*overrides)
    num_rays = compute_num_rays(cfg.env.fov, cfg.env.ray_density)
    ray_dim = np.array([cfg.env.ray_encoding, num_rays])
    agent = create_ppo_agent(ray_dim=ray_dim, cfg=cfg)
    env = create_environment(cfg=cfg, agent=agent, num_rays=num_rays, ray_dim=ray_dim, num_envs=4)
    eval_env = create_environment(cfg=cfg, agent=agent, num_rays=num_rays, ray_dim=ray_dim, num_envs=3)
    buffer = create_buffer(backbone_type="mlp", algorithm_name="ppo", ray_dim=ray_dim,
                           proprio_dim=cfg.env.proprio_dim, device="cpu", cfg=cfg)
    algorithm = create_algorithm(cfg=cfg, algorithm_name="ppo", backbone_type="mlp", buffer=buffer, device="cpu",
                                 env=env, eval_env=eval_env, agent=agent)
    _, length, score = algorithm.evaluate_policy()
    assert score == (1.0 if on_goal == "end" else 5.0)
    assert algorithm.eval_score_name == ("Eval Success Rate" if on_goal == "end" else "Eval Goals per Episode")


def test_several_goals_need_early_stopping_off():
    cfg = make_cfg(*MULTI[:-1], "env.on_goal=respawn")
    num_rays = compute_num_rays(cfg.env.fov, cfg.env.ray_density)
    ray_dim = np.array([cfg.env.ray_encoding, num_rays])
    agent = create_ppo_agent(ray_dim=ray_dim, cfg=cfg)
    env = create_environment(cfg=cfg, agent=agent, num_rays=num_rays, ray_dim=ray_dim, num_envs=4)
    buffer = create_buffer(backbone_type="mlp", algorithm_name="ppo", ray_dim=ray_dim,
                           proprio_dim=cfg.env.proprio_dim, device="cpu", cfg=cfg)
    with pytest.raises(ValueError):
        create_algorithm(cfg=cfg, algorithm_name="ppo", backbone_type="mlp", buffer=buffer, device="cpu",
                         env=env, eval_env=env, agent=agent)


def test_latency_of_a_straight_walk_is_about_one():
    """In an open room the homing agent walks the shortest path at full speed, so every trial has ℓ close to 1."""
    cfg = make_cfg("env.room_path=rooms/one_room.json", "env.goal_mode=random", "env.on_goal=new_goal",
                   "env.goal_radius=16", "env.information.goal_event_slot=true", "algorithm.max_steps=400",
                   "env.colour_mode=off")
    env = make_env(cfg, num_envs=6)
    latency, goals, _, _ = goal_latencies(HomingAgent(env), env, recurrent=False)
    assert latency.shape == (6, 16) and np.all(goals >= 3)
    scored = latency[np.isfinite(latency)]
    assert len(scored) == np.minimum(goals, 16).sum()
    # The goal radius cuts the walk short (< 1), the turn on the spot and whole steps add to it (> 1)
    assert np.all((scored > 0.6) & (scored < 1.4)), scored
    assert 0.7 < latency_ratio(latency) < 1.4


def test_wipe_resets_memory_at_every_goal():
    """wipe_at_goal: the recurrent state gets an episode start after every goal, the frame stack its newest frame."""
    cfg = make_cfg("env.room_path=rooms/one_room.json", "env.goal_mode=random", "env.on_goal=new_goal",
                   "env.goal_radius=16", "env.information.goal_event_slot=true", "algorithm.max_steps=200",
                   "env.colour_mode=off")
    env = make_env(cfg, num_envs=4)
    homing = HomingAgent(env)

    class Recorder:
        """Homing actions, with the episode-start flags a recurrent agent would get."""
        def __init__(self):
            self.starts = []
        def predict_action(self, obs, state, done):
            self.starts.append(done.clone())
            return homing.predict_action(obs), state

    for wipe in (False, True):
        torch.manual_seed(0)
        recorder = Recorder()
        # goal_latencies builds the zero state from the agent's backbone sizes
        recorder.backbone_model = type("Backbone", (), {"num_layers": 1, "hidden_size": 1})()
        _, goals, _, _ = goal_latencies(recorder, env, recurrent=True, wipe_at_goal=wipe)
        starts = torch.stack(recorder.starts).sum().item()
        if wipe:
            # One start per goal, except a goal on the last step: the episode ends before the next action
            assert goals.sum() - env.num_envs <= starts <= goals.sum() and starts > 0
        else:
            assert starts == 0

    stacked = FrameStackWrapper(make_env(cfg, num_envs=4), stack_size=4)
    obs, _ = stacked.reset()
    for _ in range(5):
        obs, *_ = stacked.step(torch.tensor([[0.5, 1.0]] * 4))
    mask = torch.tensor([True, False, True, False])
    before = obs["rays"].clone()
    obs = stacked.forget(mask)
    assert torch.equal(obs["rays"][mask], before[mask, -1:].expand(-1, 4, -1, -1))
    assert torch.equal(obs["rays"][~mask], before[~mask])
