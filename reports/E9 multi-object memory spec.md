# E9: Several objects fetched in turn ("remember where you saw it") — spec

*Drafted Nov 30 2026, after the E8 medium_maze pilot, the Beta pilot and the loop closure ablation (user, Nov 29: "Draft this spec ... then draft this new spec and start running tests"). Only the pilot runs until the user approves the sweep.*

## 1. Why

E8 arm A is a water-maze test: the goal stays where it is, and the agent is respawned after each find (Morris 1984;
Mirowski et al. 2017's random-goal mazes). The user's proposal to keep the agent in place and draw a new goal after
each find removes the teleport, but it also removes what memory is for:
- a freshly drawn goal was not there when the agent explored that region, so having seen the region says nothing
  about the goal;
- the layout is the same in every episode, so the map fits in the weights.

That is why E8's arm B (new goal, agent stays) is a control.

E9 keeps the agent in place **and** keeps memory useful. K coloured objects sit at random places, drawn per episode
and fixed for the episode. The agent is told which colour to fetch next. After each pickup it is told a new colour
and stays where it is. Objects it passed while searching for earlier targets can be fetched directly if it remembers
where they were. This is the design of Memory Maze (Pasukonis, Lillicrap & Hafner 2022) and of DeepMind Lab's
explore-object-locations levels (Beattie et al. 2016), in our egocentric 2D ray-cast setting.

It fits the paper's three routes (plan §1) rather than a backbone ranking. The recent work ranks memory models
already (RLBenchNet, SRU, Malegaonkar et al. 2026, plan §4 related work):
- **Perceive:** the objects are coloured landmarks, visible to the rays.
- **Remember:** where each object was seen.
- **Be told:** the target's colour (always), and in one arm also its direction and distance, standing in for a sign.

It also answers the two gaps that Arabsheibani et al. (IJGIS 2026) name in their RL wayfinding proxy: no memory and
no landmarks.

## 2. Arms

All arms train in `rooms/medium_maze.json`, fixed for every episode (as E8, user Nov 29). K = 4 objects (red, green,
blue, yellow); walls are black (colour off), so an object's colour is its identity.

| Arm | Told | Backbones | Role |
|---|---|---|---|
| R (remember) | the target's colour (one-hot of K) | MLP, FS16, LSTM-BPTT64, LSTM-BPTT64 + loop closure | memory of where the objects were seen |
| T (be told) | the target's colour + its distance and bearing every step (`goal_info=oracle`) | MLP, LSTM-BPTT64 | the sign: being told substitutes for memory |

- **Loop closure:** coefficient 0.1, thresholds 80 / 160, LSTM-only routing. That was the best E8 setting
  (12.4 goals per episode, one seed, `e8_lc_coeff`). It is an extra arm, not the default, since it's one seed.
- **Exploratory, not in the pilot:** a no-landmarks control, objects that all look alike. The target then can't be
  recognised before it is touched, so remembering what was seen doesn't help, only remembering where was searched.

## 3. Hypotheses (continuing the plan's numbering)

| # | Hypothesis | Test |
|---|---|---|
| H16 | Told only the colour, the LSTM reaches targets it has already seen faster than unseen ones (latency ratio unseen / seen > 1.2). The MLP's ratio stays near 1. Wiping the LSTM's state at each pickup removes the gap. | latency by seen / unseen, wiped-memory eval |
| H17 | Told the target's bearing and distance (arm T), the seen / unseen gap closes for both backbones, and the MLP catches up with the LSTM: being told substitutes for memory. | arm T vs arm R |
| H18 (exploratory) | The LSTM's state encodes *where* the seen objects are, not only *that* they were seen (SRU's when vs where, Yang et al. 2025). A linear probe decodes the positions of objects seen earlier in the episode better than from an untrained LSTM's state. | spatial probe |

## 4. Settings

- **Env:** E8's settings:
  - 4096-step episodes, γ 0.999;
  - goal radius 16, the object's visual radius the same;
  - fixed sensor range 1000, 180° FOV, colour off;
  - reserve_info_slots, the goal event slot, no early stopping.
- **Reward:** +1 for touching the target and −1/4096 per step, as E8. Touching another object does nothing.
  - Malegaonkar et al. 2026 find that sparse rewards with a per-step penalty can freeze memory agents unless an
    exploration bonus is added.
  - A bonus is a reward change, so it's the user's call. It is not in the pilot.
- **Objects:**
  - K = 4, placed in the spawn regions, at least 160 apart (two corridor widths);
  - the agent starts at least `min_goal_distance` (100) from each;
  - after a pickup the next target is drawn uniformly from the other K − 1, so it is never the object just touched.
- **Learning:** the E4-tuned defaults, as E8's medium_maze pilot. Clip head, entropy 0.005, MLP lr 1e-4, LSTM lr
  3e-4, BPTT64 with 16 envs per minibatch.
  - The clip head's speed collapse is a known risk (E8). Its zero-speed share is logged every iteration.
  - The Beta head did not learn in E8 (0.1–0.6 goals per 1024 steps), so it stays out.
- **Seeds:** pilot seed 100; the full sweep 100–104 (stage-2 set).

## 5. Measurements

1. **Goals per episode** (the eval score; E9's AUC compared only within E9).
2. **Latency by seen / unseen**, the primary memory measure. When a target is drawn, the env records whether any ray
   has hit that object earlier in the episode (`info["target_seen"]`), and the latency until it's touched.
   - Per backbone: median latency for seen and unseen targets, their ratio, and the same with the LSTM state wiped
     at every pickup.
   - Unseen trials are the within-run baseline for search.
3. **Shortcut audit.** If targets are usually in view when they are drawn, the task doesn't need memory. Report:
   - the share of trials whose target is in view at draw time;
   - the share of steps with the current target in view.

   Medium_maze has long corridors and the sensor reaches 1000, so measure this before claiming anything.
4. **Spatial probe** (H18, after training): rollouts of the final checkpoint, then a ridge regression from the
   LSTM's state to the position of each object seen so far. Report its error against an untrained LSTM's state and
   against predicting the mean object position.
5. **Health:** zero-speed share, loop closure positive rate and gradient ratio (the loop closure arm).

## 6. Implementation

The defaults reproduce every earlier run. With `env.objects.count: 0`, nothing changes.
- **`env.objects`:** `count` (0 = off), `colours` (K × 3), `min_separation`.
- **`env.on_goal: next_object`:** needs `objects.count >= 2` and `goal_mode: random`. The current target's position
  is `goal_pos`, so the goal radius, `goal_info=oracle` and the goal event slot work unchanged.
- **Rays:** every object is tested the way the goal is now (ray–disk test, in front of the wall), and the nearest
  hit object wins.
  - Channel 1 is 1 for any object, and channels 4–6 show the object's colour.
  - The distance channel keeps the goal's existing behaviour: the wall distance behind the disk, not the disk's.
  - The last-seen goal memory (`goal_info=last_seen_*`) follows the current target only.
- **Information slot `env.information.target_slot`:** a one-hot of the current target's colour, sized
  `objects.count`, appended last. Its own switch, like the goal event slot.
- **`info`:** `target_seen` (the target had been hit by a ray before it was drawn), `target_visible` (the target is
  in view this step) and `object_seen` (E, K).
- **Storage name:** `_obj:K` and `_tgt`.
- **Tests:** `tests/test_multi_object.py`.
  - Reproduces the old env with objects off.
  - Object placement keeps the separation.
  - Touching the target draws a different target and leaves the agent where it is; touching a non-target does
    nothing.
  - The rays show each object's colour.
  - `target_seen` / `object_seen` follow line of sight.
  - The slot sizes and the storage name.
- **Launcher:** `scripts/e9_multi_object.sh`, with `E9_PILOT=1` for the 6 pilot runs.

## 7. Pilot and decision points

- **Pilot:** seed 100, 6 runs: arm R × {MLP, FS16, LSTM-BPTT64, LSTM + LC} and arm T × {MLP, LSTM-BPTT64}.
- **Before any sweep, check:**
  1. **Learnable:** arm R's MLP and arm T's runs reach more than 1 goal per episode by iteration 500. If not, the
     task is too hard at K = 4: try K = 3 or a smaller maze, the user's call.
  2. **Not a shortcut:** the share of trials with the target in view at draw time is under 50%. If it's above, memory
     isn't needed, and a shorter sensor range or a maze with shorter sight lines is the fix.
  3. **Memory signal:** in arm R, the LSTM's unseen / seen latency ratio is above 1.2 and its wiped-memory gain is
     positive. If not, check the clamp collapse first (zero-speed share), then report it as a negative result.
- The full sweep (arms × backbones × seeds 100–104, ~30 runs) only on the user's go-ahead.

**Status (Nov 30).**
- **Implemented:** `envs/navigation_env.py`, `envs/env_utils.py`, `utils/metrics.py`, `scripts/train.py`,
  `configs/env/base_env.yaml`.
- **Tests:** `tests/test_multi_object.py`, 12 tests. With the E8, loop closure, experiment-feature and transfer
  tests, 95 pass locally. On Euler, the 28 E9, E8 and loop closure tests pass.
- **Smoke tests on Euler:** pass for R-MLP, R-FS16, R-LSTM, R-LSTM + LC and T-LSTM.
- **Static shortcut check** (512 envs × 10 resets, untrained):
  - the target is in view at 7% of episode starts at a random heading;
  - it is in view at 12% of them from any of 8 headings at the start spot.

  The medium_maze sight lines don't give the target away.
- **Pilot launched:** launcher 23062173 (`E9_PILOT=1`), timestamp 20261130_103610, storage `e9_multi_object`.
  - **Jobs:** 23062397 T-MLP, 23062398 R-LSTM, 23062399 T-LSTM, 23062400 R-LSTM + LC, 23062401 R-FS16 and
    23062402 R-MLP. Every override was checked in the submission pickles.
  - **The first launcher (23059468) failed:** it was submitted at 2G, and one of its 6 Hydra processes was
    OOM-killed before submitting. The launcher now asks for 8G.
- **First read, T-MLP at iteration 610 (Nov 30, noon).** No goal in any eval so far (all 122 evals at 0). The
  checkpoint diagnostic (`medium_diag.py`, now also for the MLP) shows the clip clamp collapse from the start:
  - **Iterations 100–200:** the raw speed mean is at or below 0 in every state (−1.0 to −1.3). The turn mean is past
    ±1 in 92–96% of them, so the agent spins in place.
  - **Iterations 300–600:** the speed mean comes back above 0 in about half the states (p90 0.8–1.3), but the turn
    stays past ±1 in 100% of them. With a small per-env mean (0.1–0.3), it is turning hard both ways and still
    reaches nothing: 0 goals per 1024 steps for the mean policy, 0.06–0.09 sampled.
  - **`best.pt`** is the first eval's near-untrained constant policy (speed −0.21, turn 0.05), since no later eval
    beat it.

  So decision point 1 already fails for this run, and the cause is the clamp collapse, not the bearing signal or the
  task. The other five pilot runs are still queued behind the memory cap.
- **T-MLP finished, R-LSTM at iteration 370 (Nov 30, 14:50).**
  - **T-MLP:** 0 goals in all 200 evals to iteration 1000, so the seen / unseen latencies are undefined (NaN). The run
    really completed (W&B synced, metrics written).
  - **R-LSTM:** peak 0.04 goals per episode in 74 evals. The checkpoint diag shows the same collapse:
    - **Iteration 200:** the speed mean is at or below 0 in 88% of states and the turn past ±1 in 74%.
    - **Iteration 400:** speed ≤ 0 in 51% and turn past ±1 in 79%, with 0.06 goals per 1024 steps (0.19 sampled).

  So far, every E9 run that has trained is in the clamp collapse, as in E8. The pilot can't test memory until the
  agent learns to move to targets at all.
- **Pilot result (all 6 runs ended Nov 30 – Dec 1).** None learned the task. Peak eval goals per episode over 200
  evals, and the mean of the last 20:

  | Run | Peak | End | Post-training metrics |
  |---|---|---|---|
  | R-MLP | 0.22 (~35) | 0.00 | 0.14 goals |
  | R-FS16 | 0.26 (~715) | 0.14 | none: OOM-killed at 4G in the final completion-rate eval, after training finished |
  | R-LSTM | 0.04 | 0.00 | 0.00 goals |
  | R-LSTM + LC 0.1 | 0.18 (~20) | 0.01 | 0.22 goals |
  | T-MLP (told bearing) | 0.04 | 0.00 | 0.00 goals |
  | T-LSTM (told bearing) | 0.02 | 0.00 | 0.00 goals |

  - **Decision point 1 fails:** no run reaches 1 goal per episode, not even with the target's bearing and distance
    given. The seen / unseen latencies rest on a handful of goals and mean nothing.
  - **The cause is the clamp collapse** (diag on T-MLP and R-LSTM above), not the memory demand. The arm T runs
    fail the same way, and they need no memory at all.
  - Per the spec, K = 3 or a smaller maze is the next step if the task is too hard. But here even the easiest arm
    fails from the action head, so the E8 collapse has to be solved before E9 can say anything.
  - **R-FS16 OOM:** training completed and the checkpoints are saved. Only the final metrics are missing. A rerun
    of `evaluate_metrics.py` at 8G would recover them, if they're ever needed.

## 8. Runs and cost

- **Pilot:** 6 runs.
  - The MLPs take ~2 h.
  - The LSTMs take ~4 h, and ~7 h with loop closure (E8 timings at 4096-step episodes).
  - The pilot is done in ~8 h of wall time at Euler's memory cap.
- **Full sweep:** 30 runs, ~120 CPU-hours.

## 9. Risks

- **Shortcut through long sight lines:** measured in the audit (§5.3).
- **The clip head's speed collapse** (E8): logged, and the loop closure arm is the setting that avoided it once.
- **Sparse reward with a step penalty** (Malegaonkar et al. 2026): if nothing learns, an exploration bonus is the
  literature's fix, but it is a reward change.
- **One fixed maze:** the result is about object memory in a known layout, not about mapping a new one. That's
  stated as the scope.

## 10. Where it goes

- **The paper:** a "remember" experiment that needs no teleport. It sits next to E2/E3T's cue memory as a test of
  spatial memory.
- **The eCAADe angle:** landmarks + memory vs signs, the two gaps of the closest RL wayfinding proxy (Arabsheibani et
  al. 2026).

## References

- Arabsheibani, Winter & Tomko (2026). Deep reinforcement learning for assessing route instruction usability in
  complex indoor spaces. IJGIS 40(6).
- Beattie et al. (2016). DeepMind Lab. [arXiv:1612.03801](https://arxiv.org/abs/1612.03801)
- Malegaonkar, Patil & Christensen (2026). Reward Structure Shapes the Interaction Between Episodic Exploration and
  Neural Memory in RL. [arXiv:2608.05111](https://arxiv.org/abs/2608.05111)
- Mirowski et al. (2017). Learning to Navigate in Complex Environments. [arXiv:1611.03673](https://arxiv.org/abs/1611.03673)
- Morris (1984). Developments of a water-maze procedure for studying spatial learning in the rat. J. Neurosci. Methods 11.
- Pasukonis, Lillicrap & Hafner (2022). Evaluating Long-Term Memory in 3D Mazes. [arXiv:2210.13383](https://arxiv.org/abs/2210.13383)
- Yang et al. (2025). Spatially-Enhanced Recurrent Memory for Long-Range Mapless Navigation (SRU). [arXiv:2506.05997](https://arxiv.org/abs/2506.05997)
