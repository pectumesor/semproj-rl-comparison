"""
Generates procedural grid mazes for the transfer experiment (E6) as room JSONs: rooms/procgen/{train,test}_<i>.json

    ┌───┬───────────┬───┐
    │ S     │           │      a CELLS_X x CELLS_Y grid of CELL-wide cells, carved into a random spanning tree
    ├───┐   └───┐   │   │      (depth-first search), then LOOP_FRACTION of the remaining inner walls removed,
    │   │       │   │ G │      so there is more than one way around (a "braided" maze, like medium/hard_maze)
    └───┴───────┴───┴───┘

- Every wall is one cell side, so walls only meet at grid points and the navmesh (utils/navigation_mesh.py)
  gets a clean planar graph without T-junctions in the middle of a segment.
- start_pos is the centre of cell (0, 0), goal_pos the centre of the cell farthest from it along the maze; they
  only matter for goal_mode=fixed and the reference path, training uses goal_mode=random.
- No spawn_regions: the sampler draws from the bounding box and rejects points near walls (as for medium_maze).
- Train and test layouts come from disjoint seeds (train 0.., test 1000..), and a test layout that matches a
  training one wall for wall is skipped, so every test layout is unseen.

    python scripts/generate_mazes.py                     # 16 train + 8 test layouts
    python scripts/generate_mazes.py --train 4 --test 8

Harder held-out tiers (Nov 22): the 6 x 4 test mazes sit near ceiling for every condition, so larger mazes of the
same cell size, corridor width and loop fraction test whether a policy keeps navigating as the maze grows (more
junctions, longer paths). Only the footprint changes; 12 x 5 is the hand-made medium/hard_maze footprint.

    python scripts/generate_mazes.py --cells 9x4  --train 0 --test 8 --name test9x4     # 900 x 400
    python scripts/generate_mazes.py --cells 12x5 --train 0 --test 8 --name test12x5    # 1200 x 500

Those braided tiers still sit near ceiling (16-maze MLP 80-99% at 12 x 5). A calibration on two mazes per shape and
five E6 checkpoints (Nov 23) found only the loop-free mazes with 80-wide corridors spread the conditions (30-89%): no
loops means dead ends and a single route, which is what the goal vector's homing policy fails on. The scored tier:

    python scripts/generate_mazes.py --cells 15x6 --loops 0 --cell 80 --train 0 --test 8 --name perfect15x6  # 1200 x 480

Each tier needs its own --name: transfer results are stored per room stem, and the "test_*" glob of the sweeps must
not pick the larger tiers up.

Hard training tier (E8, Nov 23): on the 6 x 4 training mazes a memoryless MLP already reaches 19-25 goals per
2048-step episode with its first goal as fast as the later ones, so memory has nothing to save. E8 trains on 16
layouts of the loop-free tier instead. --train-name keeps them off the default train_* files and off the
"perfect15x6_*" target glob; the held-out perfect15x6_* layouts come from seeds 1000.., these from 0..15:

    python scripts/generate_mazes.py --cells 15x6 --loops 0 --cell 80 --train 16 --test 0 --train-name hard15x6
"""
import argparse
import json
import random
from collections import deque
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]

CELLS_X, CELLS_Y = 6, 4    # 600 x 400 world units, about C_maze's size (800 x 500)
CELL = 100.0               # cell side = corridor width (medium_maze's corridors are 80-120 wide)
LOOP_FRACTION = 0.15       # share of the inner walls left after carving that are removed as well
TEST_SEED_OFFSET = 1000


def edge(x0, y0, x1, y1):
    return {"from": {"x": x0, "y": y0}, "to": {"x": x1, "y": y1}}


def carve(rng: random.Random, cells_x: int = CELLS_X, cells_y: int = CELLS_Y, loops: float = LOOP_FRACTION):
    """Open cell sides of a random spanning tree plus loops: set of frozenset({cell, neighbour})."""
    cells = [(x, y) for x in range(cells_x) for y in range(cells_y)]
    def neighbours(c):
        x, y = c
        return [(x + dx, y + dy) for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))
                if 0 <= x + dx < cells_x and 0 <= y + dy < cells_y]

    # Depth-first search with backtracking: a uniform-ish spanning tree with long corridors
    opened, visited, stack = set(), {(0, 0)}, [(0, 0)]
    while stack:
        options = [n for n in neighbours(stack[-1]) if n not in visited]
        if not options:
            stack.pop()
            continue
        nxt = rng.choice(options)
        opened.add(frozenset((stack[-1], nxt)))
        visited.add(nxt)
        stack.append(nxt)

    inner = sorted({frozenset((c, n)) for c in cells for n in neighbours(c)} - opened, key=sorted)
    opened |= set(rng.sample(inner, round(loops * len(inner))))
    return opened, neighbours


def farthest_cell(opened, neighbours):
    """Cell with the longest maze distance from (0, 0) (breadth-first search over open sides)."""
    dist, queue = {(0, 0): 0}, deque([(0, 0)])
    while queue:
        c = queue.popleft()
        for n in neighbours(c):
            if n not in dist and frozenset((c, n)) in opened:
                dist[n] = dist[c] + 1
                queue.append(n)
    return max(dist, key=dist.get)


def maze(seed: int, cells_x: int = CELLS_X, cells_y: int = CELLS_Y, loops: float = LOOP_FRACTION,
         cell: float = CELL) -> dict:
    rng = random.Random(seed)
    opened, neighbours = carve(rng, cells_x, cells_y, loops)
    edges = []
    for x in range(cells_x):
        for y in range(cells_y):
            x0, y0 = x * cell, y * cell
            # Each cell owns its left and bottom side; the right and top boundary close the grid
            if x == 0 or frozenset(((x - 1, y), (x, y))) not in opened:
                edges.append(edge(x0, y0, x0, y0 + cell))
            if y == 0 or frozenset(((x, y - 1), (x, y))) not in opened:
                edges.append(edge(x0, y0, x0 + cell, y0))
            if x == cells_x - 1:
                edges.append(edge(x0 + cell, y0, x0 + cell, y0 + cell))
            if y == cells_y - 1:
                edges.append(edge(x0, y0 + cell, x0 + cell, y0 + cell))
    gx, gy = farthest_cell(opened, neighbours)
    return {
        "edges": edges,
        "start_pos": {"x": 0.5 * cell, "y": 0.5 * cell},
        "goal_pos": {"x": (gx + 0.5) * cell, "y": (gy + 0.5) * cell},
        "spawn_regions": [],
        "seed": seed,
    }


def signature(room: dict):
    return frozenset((e["from"]["x"], e["from"]["y"], e["to"]["x"], e["to"]["y"]) for e in room["edges"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=int, default=16, help="number of training layouts")
    parser.add_argument("--test", type=int, default=8, help="number of held-out layouts")
    parser.add_argument("--cells", default=f"{CELLS_X}x{CELLS_Y}", help="maze size in cells, WxH")
    parser.add_argument("--loops", type=float, default=LOOP_FRACTION, help="share of inner walls removed after carving")
    parser.add_argument("--cell", type=float, default=CELL, help="cell side = corridor width")
    parser.add_argument("--name", default="test", help="file prefix of the held-out layouts")
    parser.add_argument("--train-name", default="train", help="file prefix of the training layouts")
    args = parser.parse_args()
    cells_x, cells_y = map(int, args.cells.split("x"))
    shape = dict(cells_x=cells_x, cells_y=cells_y, loops=args.loops, cell=args.cell)

    out = ROOT_DIR / "rooms" / "procgen"
    out.mkdir(parents=True, exist_ok=True)
    seen = set()
    for i in range(args.train):
        room = maze(i, **shape)
        seen.add(signature(room))
        with open(out / f"{args.train_name}_{i:02d}.json", "w") as f:
            json.dump(room, f, indent=2)

    seed, written = TEST_SEED_OFFSET, 0
    while written < args.test:
        room = maze(seed, **shape)
        seed += 1
        if signature(room) in seen:   # a duplicate of a training layout would not be held out
            continue
        with open(out / f"{args.name}_{written:02d}.json", "w") as f:
            json.dump(room, f, indent=2)
        written += 1
    print(f"[generate_mazes] {args.train} {args.train_name} + {args.test} {args.name} layouts ({args.cells} cells of {args.cell:.0f}, "
          f"loops {args.loops}) in {out}")
