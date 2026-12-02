"""
Zero-shot transfer of a finished sweep's checkpoints (E6, tier 1): every best.pt is scored in rooms it never trained
in, with its training sensor (utils/transfer.py), and the results are tabulated per training room, condition and
target room.

E3 is the sweep to start with: its agents saw random goals, colour off, and the same input size in every condition
(reserve_info_slots), with and without the goal told (goal_info none / oracle / last seen, the goal grid code).
So "does the goal encoding make a policy transfer?" needs no new training.

    python scripts/transfer_eval.py --sweep e3_information --timestamp 20261110205630 \
        --rooms rooms/four_room.json rooms/C_maze.json rooms/medium_maze.json rooms/hard_maze.json \
                "rooms/procgen/test_*.json" --shard 0/8
    python scripts/transfer_eval.py --sweep e3_information --timestamp 20261110205630 --summary

Results: <root>/<sweep>/eval_metrics/<timestamp>/<room>/<name>/seed_<s>/transfer/<target>/{cr,spl}_values.npy
(the layout train.py's env.transfer.rooms writes), the table in <root>/<sweep>/transfer_<timestamp>.csv.
"""
import sys
import argparse
import glob
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

import numpy as np
from hydra import initialize_config_dir

import utils  # noqa: F401  -- must come before envs (circular import)
from utils import evaluate_transfer
from envs import compute_num_rays
from scripts.report_to_wandb import index_overrides, load_agent, parse_name


def storage_timestamp(timestamp: str) -> str:
    """
    Folder name of a sweep's timestamp under models/ and eval_metrics/: Hydra parses the sweeps' NOW (20261121_183613)
    as an int and drops the underscore, while the overrides keep it as typed.
    """
    digits = timestamp.replace("_", "")
    return digits if digits.isdigit() else timestamp


def checkpoints(root: Path, sweep: str, timestamp: str):
    """[(room, storage name, seed, overrides, best.pt)] of every training run of the sweep that saved one."""
    index = index_overrides(root, sweep, timestamp)
    runs = []
    for (room, name, seed), overrides in sorted(index.items()):
        checkpoint = root / sweep / "models" / storage_timestamp(timestamp) / room / name / f"seed_{seed}" / "best.pt"
        if checkpoint.is_file():
            runs.append((room, name, seed, overrides, checkpoint))
    return runs


def load_result(target_dir: Path):
    """(CR values, SPL values) of one target, None if missing or cut short (a job killed mid-write, e.g. by the quota)."""
    try:
        return np.load(target_dir / "cr_values.npy"), np.load(target_dir / "spl_values.npy")
    except (OSError, ValueError, EOFError):
        return None


def condition(name: str) -> str:
    """Short label of what the agent was told and its backbone, from the storage name."""
    fields = parse_name(name)
    told = "+".join(f"{key}={fields[key]}" for key in ("ginfo", "pinfo") if fields.get(key, "none") != "none")
    if fields.get("ggrid", "False") == "True":
        told += ("+" if told else "") + "goal grid"
    encoding = f" | {fields['denc']}" if "denc" in fields else ""   # E5 distance encoding
    return f"{fields.get('backbone', '?')} | {told or 'nothing told'}{encoding}"


def summary(root: Path, sweep: str, timestamp: str):
    """Mean CR / SPL over seeds (± standard error of the seed means) per training room, condition and target."""
    rows = {}
    base = root / sweep / "eval_metrics" / storage_timestamp(timestamp)
    for path in sorted(base.glob("*/*/seed_*/transfer/*/cr_values.npy")):
        target, seed_dir = path.parent.name, path.parents[2]
        room, name = seed_dir.parents[1].name, seed_dir.parent.name
        result = load_result(path.parent)
        if result is None:
            print(f"[transfer_eval] skipping unreadable {path.parent}")
            continue
        rows.setdefault((room, condition(name), target), []).append((result[0].mean(), result[1].mean()))
    lines = ["train room,condition,target,seeds,CR mean,CR se,SPL mean,SPL se"]
    for (room, cond, target), values in sorted(rows.items()):
        v = np.array(values)                                      # (seeds, 2)
        se = v.std(axis=0, ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.zeros(2)
        lines.append(f"{room},{cond},{target},{len(v)},{v[:, 0].mean():.1f},{se[0]:.1f},{v[:, 1].mean():.3f},{se[1]:.3f}")
        print(f"{room:>12} {cond:<48} -> {target:<12} CR {v[:, 0].mean():5.1f} ± {se[0]:4.1f}  "
              f"SPL {v[:, 1].mean():.3f}  ({len(v)} seeds)")
    out = root / sweep / f"transfer_{timestamp}.csv"
    try:
        out.write_text("\n".join(lines) + "\n")
        print(f"[transfer_eval] table in {out}")
    except OSError as error:   # e.g. a full scratch: the table above is still printed
        print(f"[transfer_eval] could not write {out}: {error}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="/cluster/scratch/eazevedo/semproj")
    parser.add_argument("--sweep", required=True)
    parser.add_argument("--timestamp", required=True)
    parser.add_argument("--rooms", nargs="*", default=[], help="target room JSONs (globs allowed)")
    parser.add_argument("--max-steps", type=int, default=4096,
                        help="episode length in the targets (4096 = the long rooms' budget; episodes end at the goal)")
    parser.add_argument("--filter", nargs="*", default=[], help="only storage names containing all of these")
    parser.add_argument("--shard", default="0/1", help="i/n: this job's share of the checkpoints")
    parser.add_argument("--overwrite", action="store_true", help="redo targets that already have results")
    parser.add_argument("--summary", action="store_true", help="only tabulate the results")
    args = parser.parse_args()
    root = Path(args.root)

    if args.summary:
        summary(root, args.sweep, args.timestamp)
        return

    targets = sorted({room for pattern in args.rooms for room in (glob.glob(pattern) or [pattern])})
    shard, shards = map(int, args.shard.split("/"))
    with initialize_config_dir(config_dir=str(ROOT_DIR / "configs"), version_base=None):
        runs = [r for r in checkpoints(root, args.sweep, args.timestamp) if all(f in r[1] for f in args.filter)]
        runs = runs[shard::shards]
        print(f"[transfer_eval] {len(runs)} checkpoints x {len(targets)} targets in shard {shard}/{shards}")
        for room, name, seed, overrides, checkpoint in runs:
            out = (root / args.sweep / "eval_metrics" / storage_timestamp(args.timestamp) / room / name
                   / f"seed_{seed}" / "transfer")
            todo = [t for t in targets if args.overwrite or load_result(out / Path(t).stem) is None]
            if not todo:
                continue
            print(f"[transfer_eval] {room} / {condition(name)} / seed {seed}")
            cfg, agent, _ = load_agent(overrides, checkpoint)
            num_rays = compute_num_rays(cfg.env.fov, cfg.env.ray_density)
            # Seeded per target: every condition of a seed meets the same starts and goals in a room
            evaluate_transfer(agent, cfg, todo, out, recurrent=cfg.backbone.name != "mlp", num_rays=num_rays,
                              ray_dim=np.array([cfg.env.ray_encoding, num_rays]), max_steps=args.max_steps, seed=seed)


if __name__ == "__main__":
    main()
