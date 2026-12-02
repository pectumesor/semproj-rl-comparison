"""
Checks which modules the loop closure loss trains under head.auxiliary_head.loop_closure_grad:

    full:     loop head + LSTM + encoder (Mirowski et al. 2017)
    backbone: loop head + LSTM, the encoder gets only the task (and depth) gradient
    probe:    loop head only

and that the actor and critic never get a loop closure gradient.

    python -m pytest tests/test_loop_closure_grad.py -q
"""
import copy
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
from utils import create_ppo_agent, create_buffer, create_algorithm, create_environment
from envs import compute_num_rays, compute_proprio_dim


def make_cfg(*overrides):
    with initialize_config_dir(config_dir=str(ROOT_DIR / "configs"), version_base=None):
        cfg = compose(config_name="base", overrides=["wandb.mode=disabled", *overrides])
    with open_dict(cfg):
        cfg.env.proprio_dim = compute_proprio_dim(cfg)
    return cfg

def make_algorithm(cfg):
    num_rays = compute_num_rays(cfg.env.fov, cfg.env.ray_density)
    ray_dim = np.array([cfg.env.ray_encoding, num_rays])
    agent = create_ppo_agent(ray_dim=ray_dim, cfg=cfg)
    env = create_environment(cfg=cfg, agent=agent, num_rays=num_rays, ray_dim=ray_dim, num_envs=cfg.env.num_envs)
    eval_env = create_environment(cfg=cfg, agent=agent, num_rays=num_rays, ray_dim=ray_dim,
                                  num_envs=cfg.env.num_eval_envs)
    buffer = create_buffer(backbone_type=cfg.backbone.name, algorithm_name=cfg.algorithm.name, ray_dim=ray_dim,
                           proprio_dim=cfg.env.proprio_dim, device="cpu", cfg=cfg)
    return create_algorithm(cfg=cfg, algorithm_name=cfg.algorithm.name, backbone_type=cfg.backbone.name,
                            buffer=buffer, device="cpu", env=env, eval_env=eval_env, agent=agent)

def first_update_grads(algorithm, agent_state, mode, loop_closure_coeff):
    """Gradients of the first minibatch of update(), per module, from the same weights and minibatch order."""
    algorithm.agent.load_state_dict(agent_state)
    algorithm.loop_closure_grad = mode
    algorithm.loop_closure_coeff = loop_closure_coeff
    algorithm.max_grad_norm = 1e9   # no clipping, so gradients compare across modes unscaled

    captured = {}
    def capture_step():
        if not captured:
            for name, module in (("encoder", algorithm.agent.obs_embed_model),
                                 ("backbone", algorithm.agent.backbone_model),
                                 ("loop_head", algorithm.agent.loop_closure_head),
                                 ("actor", algorithm.agent.actor), ("critic", algorithm.agent.critic)):
                captured[name] = torch.cat([p.grad.flatten() if p.grad is not None else torch.zeros(p.numel())
                                            for p in module.parameters()])
    algorithm.optimizer.step = capture_step   # weights stay put: every minibatch sees the same agent

    torch.manual_seed(1)                      # same minibatch order in every mode
    algorithm.update()
    return captured


@pytest.fixture(autouse=True)
def run_from_repo_root(monkeypatch):
    monkeypatch.chdir(ROOT_DIR)  # room paths in the configs are relative to the repo
    torch.manual_seed(0)


@pytest.mark.parametrize("backbone", ["lstm_backbone", "gru_backbone"])
def test_loop_closure_grad_routing(backbone):
    cfg = make_cfg(f"backbone={backbone}", "head.auxiliary_head.enabled=true", "env.room_path=rooms/one_room.json",
                   "env.num_envs=4", "env.num_eval_envs=2", "algorithm.num_steps=16", "algorithm.max_steps=32",
                   "algorithm.minibatch_size=4")
    algorithm = make_algorithm(cfg)

    obs, _ = algorithm.env.reset()
    state = tuple(torch.zeros(algorithm.num_layers, cfg.env.num_envs, algorithm.hidden_size) for _ in range(2))
    done = torch.zeros(cfg.env.num_envs, dtype=torch.bool)
    episode_starts = torch.ones(cfg.env.num_envs, dtype=torch.bool)
    algorithm.collect_rollout(obs, state, done, episode_starts)
    agent_state = copy.deepcopy(algorithm.agent.state_dict())
    rollout = algorithm.buffer.get()
    algorithm.buffer.get = lambda: rollout   # get() empties the buffer, every mode updates on this rollout

    coeff = cfg.head.auxiliary_head.loop_closure_coeff
    no_lc = first_update_grads(algorithm, agent_state, "full", 0.0)   # task + depth only
    grads = {mode: first_update_grads(algorithm, agent_state, mode, coeff) for mode in ("full", "backbone", "probe")}

    close = lambda a, b: torch.allclose(a, b, atol=1e-6)
    # full: the loop closure gradient reaches the LSTM and the encoder
    assert not close(grads["full"]["encoder"], no_lc["encoder"])
    assert not close(grads["full"]["backbone"], no_lc["backbone"])
    # backbone: the same LSTM gradient as full, the encoder only the task + depth gradient
    assert close(grads["backbone"]["backbone"], grads["full"]["backbone"])
    assert close(grads["backbone"]["encoder"], no_lc["encoder"])
    # probe: neither LSTM nor encoder
    assert close(grads["probe"]["backbone"], no_lc["backbone"])
    assert close(grads["probe"]["encoder"], no_lc["encoder"])
    # the head itself trains in every mode, on the same features
    assert grads["full"]["loop_head"].abs().sum() > 0
    assert close(grads["backbone"]["loop_head"], grads["full"]["loop_head"])
    assert close(grads["probe"]["loop_head"], grads["full"]["loop_head"])
    # the actor and critic are sibling heads: no loop closure gradient in any mode
    for mode in grads:
        assert close(grads[mode]["actor"], no_lc["actor"])
        assert close(grads[mode]["critic"], no_lc["critic"])


def test_loop_closure_grad_in_storage_name():
    from scripts.train import run_names
    from scripts.e4_promotion import parse_storage_name, reference_fields

    common = ("backbone=lstm_backbone", "head.auxiliary_head.enabled=true")
    full = run_names(make_cfg(*common))[1]
    routed = run_names(make_cfg(*common, "head.auxiliary_head.loop_closure_grad=backbone"))[1]
    assert "-backbone" not in full and full.replace("_aux:1.0-1.0", "_aux:1.0-1.0-backbone") == routed

    # The matched reference of a routed config is still the aux-off config
    fields = parse_storage_name(routed)
    assert fields["aux"] == "1.0-1.0-backbone"
    reference = run_names(make_cfg("backbone=lstm_backbone"))[1]
    assert reference_fields(fields, base_bptt="16") == parse_storage_name(reference)
