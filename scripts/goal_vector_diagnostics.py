"""
Why does the goal vector (goal_info=oracle) hurt the LSTM in mazes (E6, Nov 22)? Rolls out a finished sweep's
checkpoints in their training room and in transfer targets, and describes how each failed episode ended:

    stuck      the agent moved less than STUCK_RADIUS in the last TAIL steps
    blocked    a wall lies on the straight line from where it ended to the goal
    facing     cos of the goal bearing, averaged over the last TAIL steps (1 = heading straight at the goal)
    detour     path distance / straight-line distance to the goal where it ended (1 = goal in view)
    coverage   share of the room's COVER-sized cells the episode visited (failures and successes)

A policy that learned "follow the vector" and nothing else should fail stuck, blocked and facing the goal, with a
large detour: pressed against the wall between it and the goal. With --ablate, agents told the goal are also rolled
out with the goal slot zeroed, which is what an agent told nothing sees: does any navigation remain without it?

    python scripts/goal_vector_diagnostics.py --sweep e6_transfer --timestamp 20261121_183614 \
        --filter train_00 backbone:lstm --rooms rooms/medium_maze.json rooms/procgen/test_00.json --home --ablate
    python scripts/goal_vector_diagnostics.py --sweep e6_transfer --timestamp 20261121_183614 --summary

Rows go to <root>/<sweep>/goal_diagnostics_<timestamp>/shard_<i>.csv, --summary prints the means per condition.
"""
import sys
import argparse
import csv
import glob
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import torch
from hydra import initialize_config_dir

import utils  # noqa: F401  -- must come before envs (circular import)
from utils import create_environment
from utils.transfer import training_range, transfer_cfg
from utils.metrics import initial_recurrent_state
from utils.geometry import walls_json_to_numpy, compute_starts_and_ends, path_length
from utils.navigation_mesh import generate_reference_trajectory
from envs import compute_num_rays
from scripts.report_to_wandb import load_agent
from scripts.transfer_eval import checkpoints, condition

TAIL = 512            # steps at the end of a failed episode the stuck / facing measures look at
STUCK_RADIUS = 50.0   # world units, half a procgen corridor
COVER = 50.0          # coverage cell side, world units
FIELDS = ["train room", "condition", "seed", "target", "mode", "episodes", "CR", "stuck", "blocked", "facing",
          "detour", "coverage fail", "coverage success", "steps fail"]


@torch.no_grad()
def rollout(agent, env, recurrent: bool):
    """Positions (T + 1, E, 2), headings (T + 1, E), episode lengths (E,), success (E,) and goals (E, 2) of one batch."""
    num_envs, device = env.num_envs, env.device
    obs, info = env.reset()
    state = initial_recurrent_state(agent, num_envs, device) if recurrent else None
    done    = torch.zeros(num_envs, dtype=torch.bool, device=device)
    active  = torch.ones(num_envs, dtype=torch.bool, device=device)
    reached = torch.zeros(num_envs, dtype=torch.bool, device=device)
    length  = torch.zeros(num_envs, dtype=torch.long, device=device)
    goals = env.unwrapped.goal_pos.clone()
    positions, headings = [info["agent_pos"].clone()], [env.unwrapped.facing_direction.clone()]
    while active.any():
        if recurrent:
            action, state = agent.predict_action(obs, state, done)
        else:
            action = agent.predict_action(obs)
        obs, _, terminated, truncated, info = env.step(action)
        done = terminated | truncated
        # A finished env keeps its last position: the env resets it, the record doesn't follow
        pos = torch.where(active[:, None], info["agent_pos"], positions[-1])
        positions.append(pos.clone())
        headings.append(torch.where(active, env.unwrapped.facing_direction, headings[-1]).clone())
        reached |= info["success"] & active
        length  += active.long()
        active  &= ~done
    return (torch.stack(positions).cpu().numpy(), torch.stack(headings).cpu().numpy(), length.cpu().numpy(),
            reached.cpu().numpy(), goals.cpu().numpy())


def crosses_wall(p, q, starts, ends) -> bool:
    """Does the segment p -> q intersect any wall (starts/ends (W, 2))?"""
    d, w = q - p, ends - starts
    denom = d[0] * w[:, 1] - d[1] * w[:, 0]
    ok = np.abs(denom) > 1e-9
    diff = starts - p
    t = np.where(ok, (diff[:, 0] * w[:, 1] - diff[:, 1] * w[:, 0]) / np.where(ok, denom, 1.0), -1.0)
    u = np.where(ok, (diff[:, 0] * d[1] - diff[:, 1] * d[0]) / np.where(ok, denom, 1.0), -1.0)
    return bool(np.any(ok & (t > 1e-6) & (t < 1 - 1e-6) & (u >= 0) & (u <= 1)))


def describe(positions, headings, length, success, goals, room: str) -> dict:
    """The failure measures of the module docstring over one batch of episodes."""
    starts, ends = compute_starts_and_ends(walls_json_to_numpy(room))                  # (W, 2) each
    lo = np.minimum(starts, ends).min(axis=0)
    hi = np.maximum(starts, ends).max(axis=0)
    cells = np.prod(np.ceil((hi - lo) / COVER))
    stuck, blocked, facing, detour, cover_fail, cover_success, steps_fail = [], [], [], [], [], [], []
    for i in range(len(success)):
        path = positions[: length[i] + 1, i]                                         # (T_i + 1, 2)
        visited = len({tuple(c) for c in np.floor((path - lo) / COVER).astype(int)})
        (cover_success if success[i] else cover_fail).append(visited / cells)
        if success[i]:
            continue
        end, tail = path[-1], path[-TAIL:]
        steps_fail.append(length[i])
        stuck.append(np.linalg.norm(tail - end, axis=-1).max() < STUCK_RADIUS)
        blocked.append(crosses_wall(end, goals[i], starts, ends))
        to_goal = goals[i] - tail                                                    # (TAIL, 2)
        bearing = np.arctan2(to_goal[:, 1], to_goal[:, 0]) - headings[: length[i] + 1, i][-TAIL:]
        facing.append(np.cos(bearing).mean())
        straight = np.linalg.norm(goals[i] - end)
        reference = generate_reference_trajectory(room, start=end, end=goals[i], log=False)
        detour.append(path_length(reference) / max(straight, 1e-8))
    mean = lambda v: float(np.mean(v)) if len(v) else float("nan")
    return {"episodes": len(success), "CR": 100 * float(success.mean()), "stuck": mean(stuck),
            "blocked": mean(blocked), "facing": mean(facing), "detour": mean(detour),
            "coverage fail": mean(cover_fail), "coverage success": mean(cover_success),
            "steps fail": mean(steps_fail)}


def summary(out_dir: Path):
    rows = [r for f in sorted(out_dir.glob("shard_*.csv")) for r in csv.DictReader(open(f))]
    groups = {}
    for r in rows:
        target = "held-out" if r["target"].startswith("test_") else r["target"]
        groups.setdefault((r["train room"], r["condition"], target, r["mode"]), []).append(r)
    print(f"{'train room':>20} {'condition':<28} {'target':<12} {'mode':<10} seeds   CR  stuck blocked facing "
          f"detour cov(f) cov(s)")
    for (room, cond, target, mode), rs in sorted(groups.items()):
        value = lambda k: np.nanmean([float(r[k]) for r in rs])
        print(f"{room:>20} {cond:<28} {target:<12} {mode:<10} {len({r['seed'] for r in rs}):>5} {value('CR'):5.1f} "
              f"{value('stuck'):5.2f} {value('blocked'):6.2f} {value('facing'):6.2f} {value('detour'):6.2f} "
              f"{value('coverage fail'):6.3f} {value('coverage success'):6.3f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="/cluster/scratch/eazevedo/semproj")
    parser.add_argument("--sweep", required=True)
    parser.add_argument("--timestamp", required=True)
    parser.add_argument("--rooms", nargs="*", default=[], help="target room JSONs (globs allowed)")
    parser.add_argument("--home", action="store_true", help="also roll out in each run's own training room")
    parser.add_argument("--ablate", action="store_true", help="agents told the goal: also with the goal slot zeroed")
    parser.add_argument("--max-steps", type=int, default=4096)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--filter", nargs="*", default=[], help="only room/storage names containing all of these")
    parser.add_argument("--shard", default="0/1", help="i/n: this job's share of the checkpoints")
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    root = Path(args.root)
    out_dir = root / args.sweep / f"goal_diagnostics_{args.timestamp}"
    if args.summary:
        summary(out_dir)
        return

    targets = sorted({room for pattern in args.rooms for room in (glob.glob(pattern) or [pattern])})
    shard, shards = map(int, args.shard.split("/"))
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"shard_{shard}.csv"
    with initialize_config_dir(config_dir=str(ROOT_DIR / "configs"), version_base=None), open(out, "w") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        runs = [r for r in checkpoints(root, args.sweep, args.timestamp)
                if all(w in f"{r[0]}/{r[1]}" for w in args.filter)][shard::shards]
        print(f"[goal_diagnostics] {len(runs)} checkpoints in shard {shard}/{shards}")
        for room, name, seed, overrides, checkpoint in runs:
            cfg, agent, _ = load_agent(overrides, checkpoint)
            num_rays = compute_num_rays(cfg.env.fov, cfg.env.ray_density)
            recurrent = cfg.backbone.name != "mlp"
            sensor_range = training_range(cfg)
            home = [cfg.env.room_path] if args.home and not cfg.env.get("room_set", None) else []
            modes = ["told", "zeroed"] if args.ablate and cfg.env.information.goal_info != "none" else ["told"]
            for target_room in home + targets:
                for mode in modes:
                    torch.manual_seed(seed)   # same starts and goals for every condition of a seed
                    env = create_environment(cfg=transfer_cfg(cfg, target_room, sensor_range, args.max_steps),
                                             agent=agent, num_rays=num_rays,
                                             ray_dim=np.array([cfg.env.ray_encoding, num_rays]),
                                             num_envs=args.episodes, device="cpu")
                    if mode == "zeroed":   # goal_features() then returns the zeros an agent told nothing sees
                        env.unwrapped.goal_info = "none"
                    row = describe(*rollout(agent, env, recurrent), target_room)
                    row.update({"train room": room, "condition": condition(name), "seed": seed,
                                "target": Path(target_room).stem, "mode": mode})
                    writer.writerow(row)
                    f.flush()
                    print(f"[goal_diagnostics] {room} / {condition(name)} / {seed} -> {Path(target_room).stem} "
                          f"({mode}): CR {row['CR']:.0f}% stuck {row['stuck']:.2f} blocked {row['blocked']:.2f} "
                          f"facing {row['facing']:.2f} detour {row['detour']:.2f}", flush=True)


if __name__ == "__main__":
    main()
