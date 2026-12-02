"""
Zero-shot transfer (E6): score a trained agent in rooms it never trained in, with the sensor it trained with.

The ray range is the one thing a room changes about the observation besides the layout: with range_type=diagonal
a normalised distance of 0.5 is half of *that* room's diagonal. The target rooms therefore run with
range_type=fixed at the training range, so every distance (and the goal distance of the information slots)
means the same world distance as in training. Everything else (goal mode, information slots, colour, FOV,
action space) is the training config.
"""
import copy
import glob
from pathlib import Path

import numpy as np
import torch
from omegaconf import DictConfig, open_dict

from .factory import create_environment
from .geometry import walls_json_to_numpy, compute_starts_and_ends, bounding_box, diagonal_length
from .metrics import initial_recurrent_state, success_weighted_path_length


def training_range(cfg: DictConfig) -> float:
    """World length a normalised distance of 1 stood for in training (see NavigationEnv's range_type)."""
    if cfg.env.range_type == "fixed":
        return float(cfg.env.max_range)
    rooms = sorted(glob.glob(cfg.env.room_set)) if cfg.env.get("room_set", None) else [cfg.env.room_path]
    boxes = np.array([bounding_box(*compute_starts_and_ends(walls_json_to_numpy(room))) for room in rooms])
    box = (boxes[:, 0].min(), boxes[:, 1].max(), boxes[:, 2].min(), boxes[:, 3].max())
    if cfg.env.range_type == "diagonal":
        return diagonal_length(*box)
    if cfg.env.range_type == "horizontal":
        return float(box[1] - box[0])
    raise ValueError(f"Transfer needs a finite training range, got range_type={cfg.env.range_type}")


def transfer_cfg(cfg: DictConfig, target_room: str, sensor_range: float, max_steps: int = None) -> DictConfig:
    """The training config moved to target_room: one layout, the training sensor range, optionally longer episodes."""
    target = copy.deepcopy(cfg)   # unresolved: storage is ${hydra:runtime.cwd}, unset outside a Hydra run
    with open_dict(target):
        target.env.room_path = target_room
        target.env.room_set = None
        target.env.range_type = "fixed"
        target.env.max_range = float(sensor_range)
        # One goal per episode, so CR and SPL mean the same as for single-goal runs (E8 trains with several; its
        # goal event slot stays allocated, at 0)
        target.env.on_goal = "end"
        if max_steps is not None:
            target.algorithm.max_steps = int(max_steps)
    return target


@torch.no_grad()
def episode_outcomes(agent, env, recurrent: bool):
    """
    One batch of env.num_envs parallel episodes from a reset: (success, travelled, starts, goals) per episode.
    The vectorised counterpart of completion_rate_mlp/recurrent's inner loop, one episode per env.
    """
    num_envs, device = env.num_envs, env.device
    obs, info = env.reset()
    state = initial_recurrent_state(agent, num_envs, device) if recurrent else None
    done    = torch.zeros(num_envs, dtype=torch.bool, device=device)
    active  = torch.ones(num_envs, dtype=torch.bool, device=device)
    reached = torch.zeros(num_envs, dtype=torch.bool, device=device)
    starts  = info["agent_pos"].clone()
    goals   = env.unwrapped.goal_pos.clone()
    prev_pos = starts.clone()
    travelled = torch.zeros(num_envs, device=device)
    while active.any():
        if recurrent:
            action, state = agent.predict_action(obs, state, done)
        else:
            action = agent.predict_action(obs)
        obs, _, terminated, truncated, info = env.step(action)
        done = terminated | truncated
        travelled += torch.norm(info["agent_pos"] - prev_pos, dim=-1) * active
        prev_pos = info["agent_pos"].clone()
        reached |= info["success"] & active
        active  &= ~done
    return (reached.cpu().numpy(), travelled.cpu().numpy(), starts.cpu().numpy(), goals.cpu().numpy())


def evaluate_transfer(agent, cfg: DictConfig, target_rooms, storage_path, recurrent: bool, num_rays: int, ray_dim,
                      episodes: int = None, nr_runs: int = None, max_steps: int = None, device: str = "cpu",
                      seed: int = None) -> dict:
    """
    Score agent in every target room and save {cr,spl}_values.npy (one value per run of `episodes` episodes, the
    supervisor's mean-of-means layout) to storage_path/<target room>/. All runs' episodes go in one batch, split
    into runs afterwards. With a seed, torch is reseeded before every target, so agents compared on the same seed
    meet the same starts and goals in a room. Returns {target room: (CR [%], SPL)} over all episodes.
    """
    episodes = int(episodes or cfg.env.completion_rate_eps)
    nr_runs = int(nr_runs or cfg.env.mean_of_means_runs)
    sensor_range = training_range(cfg)
    results = {}
    for target_room in target_rooms:
        target = transfer_cfg(cfg, target_room, sensor_range, max_steps)
        if seed is not None:
            torch.manual_seed(seed)
        env = create_environment(cfg=target, agent=agent, num_rays=num_rays, ray_dim=ray_dim,
                                 num_envs=episodes * nr_runs, device=device)
        success, travelled, starts, goals = episode_outcomes(agent, env, recurrent)
        runs = [slice(i * episodes, (i + 1) * episodes) for i in range(nr_runs)]
        cr = np.array([success[r].mean() * 100 for r in runs])
        spl = np.array([success_weighted_path_length(success[r], travelled[r], starts[r], goals[r], target_room)
                        for r in runs])
        out = Path(storage_path) / Path(target_room).stem
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / "cr_values.npy", cr)
        np.save(out / "spl_values.npy", spl)
        results[Path(target_room).stem] = (float(cr.mean()), float(spl.mean()))
        print(f"[Transfer] {Path(target_room).stem}: CR={cr.mean():.1f}% SPL={spl.mean():.3f} "
              f"(sensor range {sensor_range:.0f}, {target.algorithm.max_steps} steps)")
    return results
