"""
Path metrics (utils/metrics.py, evaluate_path_metrics) for a finished sweep's checkpoints, no new training: the
revisit metrics (revisited_path_fraction), and DTW, nDTW and NPL again on the goal-reaching CR episodes, as train.py
scores them since Nov 22 (before, on the quickest of 256 parallel successes, biased low). Every best.pt is scored
again in its training room with train.py's metric rollouts, and only {dtw,ndtw,npl,rev,rev_all}_values.npy are
written next to its CR and SPL, so evaluate_metrics.py then plots and IQMs them with the rest.

Whether a memory agent walks less of its path twice than a memoryless one, at a similar AUC, needs the agents E1-E4
already trained:

    python scripts/revisit_eval.py --sweep e4_lc_routing --timestamp 20261120152216 --shard 0/8
    python scripts/evaluate_metrics.py storage=<root>/e4_lc_routing timestamp=20261120152216 wandb.group=e4_lc_routing

Results: <root>/<sweep>/eval_metrics/<timestamp>/<room>/<name>/seed_<s>/{dtw,ndtw,npl,rev,rev_all}_values.npy
A seed with revisit values is skipped: those were written by the new code, except E7's first runs (Nov 22) and seeds
backfilled before the DTW change (e4_lc_routing, Nov 22), which need --overwrite.
"""
import sys
import argparse
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import torch
from hydra import initialize_config_dir

import utils  # noqa: F401  -- must come before envs (circular import)
from utils import create_environment, evaluate_path_metrics, transfer_cfg, training_range
from envs import compute_num_rays
from scripts.report_to_wandb import load_agent
from scripts.transfer_eval import checkpoints, storage_timestamp


def done(seed_dir: Path) -> bool:
    """Both revisit files there and readable (a job killed mid-write, e.g. by the quota, leaves a broken one)."""
    try:
        np.load(seed_dir / "rev_values.npy"), np.load(seed_dir / "rev_all_values.npy")
        return True
    except (OSError, ValueError, EOFError):
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="/cluster/scratch/eazevedo/semproj")
    parser.add_argument("--sweep", required=True)
    parser.add_argument("--timestamp", required=True)
    parser.add_argument("--filter", nargs="*", default=[], help="only storage names containing all of these")
    parser.add_argument("--shard", default="0/1", help="i/n: this job's share of the checkpoints")
    parser.add_argument("--overwrite", action="store_true", help="redo seeds that already have revisit values "
                        "(scored before the DTW/NPL change)")
    args = parser.parse_args()
    root = Path(args.root)

    shard, shards = map(int, args.shard.split("/"))
    with initialize_config_dir(config_dir=str(ROOT_DIR / "configs"), version_base=None):
        runs = [r for r in checkpoints(root, args.sweep, args.timestamp) if all(f in r[1] for f in args.filter)]
        runs = runs[shard::shards]
        print(f"[revisit_eval] {len(runs)} checkpoints in shard {shard}/{shards}")
        for room, name, seed, overrides, checkpoint in runs:
            # As the sweep typed it (20261122_091203) for the overrides, without the underscore for the folders
            seed_dir = root / args.sweep / "eval_metrics" / storage_timestamp(args.timestamp) / room / name / f"seed_{seed}"
            if not args.overwrite and done(seed_dir):
                continue
            cfg, agent, _ = load_agent(overrides, checkpoint)
            num_rays = compute_num_rays(cfg.env.fov, cfg.env.ray_density)
            ray_dim = np.array([cfg.env.ray_encoding, num_rays])
            # The env train.py scores its metrics in: the training env, one room with the training sensor for a
            # run on several layouts, start and goal fixed again when the goal is
            final_cfg = transfer_cfg(cfg, cfg.env.room_path, training_range(cfg)) if cfg.env.get("room_set", None) \
                else cfg
            torch.manual_seed(seed)
            env = create_environment(cfg=final_cfg, agent=agent, num_rays=num_rays, ray_dim=ray_dim,
                                     num_envs=cfg.env.num_envs, device="cpu")
            if cfg.env.goal_mode == "fixed":
                env.unwrapped.random_pos_flag = False
            values = evaluate_path_metrics(agent=agent, env=env, episodes=cfg.env.completion_rate_eps,
                                           nr_runs=cfg.env.mean_of_means_runs, json_path=cfg.env.room_path,
                                           storage_path=seed_dir, backbone_type=cfg.backbone.name)
            print(f"[revisit_eval] {room} / {name[-60:]} / seed {seed}: "
                  + " ".join(f"{k}={v.mean() if len(v) else float('nan'):.3f}" for k, v in values.items()))


if __name__ == "__main__":
    main()
