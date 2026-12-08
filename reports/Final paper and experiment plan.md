# Final paper idea and experiment plan

*Status: 2026-10-29; framing (§1, §2, §4 eCAADe and related work, §6, §8) revised Nov 29 after the E1–E3T results and a related-work check. This plan supersedes the experiment list in [Workshop paper experiments RL navigation.md](Workshop%20paper%20experiments%20RL%20navigation.md). It keeps that report's code fixes, staged protocol and venue analysis, and adds the twin-room design, the supervisor's goal-ray idea and the hand-crafted grid code.*

## 1. The idea in one sentence

**A navigation agent can get the information it needs in three ways: it can *perceive* it, *remember* it, or *be told* it. The design choices in the project title (observation space, architecture, auxiliary losses, action space, reward) are mostly choices about which of these routes the agent uses. So whether a choice helps depends on what the other routes already provide.**

Working title: **"Perceive, Remember, or Be Told: When Do RL Wayfinding Agents Need Memory?"** (until Nov 29: "How Design Choices Trade Off in RL Navigation Agents")

This turns the project from "which configuration wins" (a leaderboard, which reviewers dislike and the results don't support) into a conditional, testable claim.

**Reframed Nov 29, after E1–E3T and a related-work check.** The claim is narrowed to what the data supports and to what recent work leaves open.
- **What the recent papers already cover:** which memory architecture is best on tasks built to need memory. POPGym, Memory Gym, MIKASA, RLBenchNet (Smirnov & Gu 2025), SRU (Yang et al. 2025) and Malegaonkar et al. 2026 all do it.
- **What they never vary:** none varies what the agent is *told* against how much memory the task needs. None audits whether a navigation benchmark needs memory at all. None comes from the setting of evaluating buildings.
- **So the paper does not rank memory models.** E2's ranking is a replication of theirs, kept as a sanity check.
- **The paper makes three claims:**
  1. **In standard floorplans memory doesn't help.** In E1 and E3 the LSTM never significantly beats the MLP (Holm, α = 0.01). The MLP's lead comes from fixed goals and faster learning, not from the colour place code first suspected (E1). This plan used to say the colour was the cause; E1 rejected that.
  2. **Memory, being told and the agent's body substitute for each other on one dial.** In E3T at *L* = 64 (replicated on the final seeds 1000–1009 on Dec 8, LSTM − MLP significant in every condition):
     - the MLP is at chance once the cue repeats every 16 steps or less often;
     - the 16-frame stack solves exactly while the last telling still fits in its 16 frames;
     - the LSTM solves every telling interval;
     - between tellings, the MLP and the frame stack can also hold the cue in their heading (pose probe), which is memory carried by the body. Discrete grid benchmarks can't show this.
  3. **For using RL agents to evaluate buildings, the agent's design changes the verdict.** Arabsheibani et al. (IJGIS 2026) already use a memoryless PPO agent as a "competent wayfinder" proxy to rate route instructions, and name the missing memory as a limitation. Our results say when that matters: not in ordinary floorplans, but in layouts with repeated, look-alike spaces (the twin rooms).

## 2. The gaps it fills (framing for the introduction)

1. **Design choices are studied in isolation, in incompatible setups.** Mirowski et al. 2017, Banino et al. 2018, Wijmans et al. 2023 and Habitat PointNav each change one factor in a different environment. Nobody compares them under one controlled egocentric setup.
   - Since Nov 29 this is background, not a headline. Memory benchmarks already compare architectures under controlled conditions, outside navigation.
2. **Memory benchmarks fix what the agent is given.** They vary the memory model and the task, never the information the agent is handed.
   - We cross memory demand (cue-to-decision distance *L* in visually identical twin rooms) with how often the cue is told (every 1, 4, 16 or 64 steps, or never) and with what is told (goal, position).
   - T-maze-style cue tasks themselves are not new (Ni et al. 2023's Passive T-Maze; the Endless T-Maze, arXiv 2601.15086). The crossing with telling is.
   - The closest we found is MEMBOT (arXiv 2509.11225): memory policies under random observation dropout, in robot manipulation.
3. **"Memoryless wins" results are often confounded by shortcuts.** Ni et al. 2023 show many "memory" benchmarks need little memory, and Malegaonkar et al. 2026 note that MiniGrid's 7×7 view makes the cue trivial to see.
   - We audit a floorplan navigation benchmark the same way. Removing the suspected shortcut (world-coordinate wall colour) didn't change the result: the floorplans are reactive even without it.
   - That is a negative result about the rooms, not about the agents.
4. **Goal and position information are usually given as a fixed modality.** We vary *how much* the agent is told (nothing / always / last seen / noisy) and in what format (vector, raw xy, Fourier features, hand-crafted grid code).
   - This includes a cheap, training-free alternative to Banino's learned grid cells.
5. **Application gap: learned wayfinding agents as proxies for evaluating buildings.**
   - **Existing occupant simulators are hand-written, not learned:** cogARCH, SimArch, signage agents (Dubey et al. 2019). cogARCH shows that the agent model changes how well building variants can be told apart.
   - **RL in architecture mostly designs layouts:** SpaceLayoutGym, eCAADe 2025.
   - **The one RL wayfinding proxy we found has none of these dimensions:** Arabsheibani et al. 2026 use a memoryless MLP on a symbolic decision-point graph, with no egocentric perception and no landmarks.
   - **No controlled study tells a practitioner** which agent design choices change the proxy's verdict on a space.

**Contributions as they'd appear in the paper:**
- **The testbed.** A controlled 2D ray-cast navigation testbed with independent dials for perception (colour, field of view), memory demand (*L*), goal information, position information and how often a cue is told. Released with configs.
- **Main result:** memory, being told and the body act as **substitutes**. The telling interval at which each backbone fails is set by its memory: the MLP's heading, the frame stack's 16 frames, the LSTM's state. This comes from E3T, with E2 as the replication of the known memory ranking.
- **Negative result:** standard floorplans don't test memory (E1, E3). A memoryless agent is an adequate proxy there, and not in repeated, look-alike layouts. This tells practitioners when a memoryless wayfinding proxy is enough.
- **Secondary results:**
  - **Loop closure:** with a shared actor-critic trunk it should train the LSTM only: routing its gradient into the shared encoder makes agents stop moving (e4_lc_routing). With a separate critic, full routing no longer collapses, but at coefficient 1.0 it learns much more slowly (E8, Dec 8). At no routing does loop closure make the agent use its memory.
  - **Staged ablation protocol:** a budget-aware protocol (easy → hard rooms with explicit promotion rules), with a check of where cheap easy-room screening agrees with hard-room results (E4).

## 3. Hypotheses (pre-register before running)

| ID | Hypothesis | Tested in |
|---|---|---|
| H1 | MLP's lead over LSTM/GRU shrinks or flips when the global colour place code is removed and goals are randomised | E1 |
| H2 | In twin rooms, each backbone fails once *L* exceeds its horizon: MLP at chance (0.5) for all *L*; frame stack *k* fails for *L* > *k*; LSTM fails once *L* goes well past the BPTT window; GRU lasts longest | E2 |
| H3 | Telling the agent the goal (oracle goal ray) or its position (xy / grid code) closes the MLP–recurrent gap in open layouts but not in dead-end layouts | E3 |
| H4 | "Last seen, frozen" goal and "noisy path-integrated" position bring back the recurrent advantage. "Last seen, updated by odometry" doesn't, because the environment does the remembering. | E3 |
| H5 | The hexagonal grid code is no better than random Fourier features of the same size on training rooms (consistent with Bartlett et al. 2022 after tuning). If it helps anywhere, it's on held-out layouts. | E3 (+ stretch) |
| H6 | Perception, capacity, action and reward choices rank consistently from easy to hard rooms; memory and aux-loss choices don't | E4 |
| H7 | Memory gain grows with a room's perceptual aliasing score and as the field of view narrows | E1a, E1b |
| H8 | In the twin rooms, being told the cue replaces memory only as far as the gap between two tellings fits the agent's memory: the MLP solves only when told every step, FS16 when told at least every 16 steps, the LSTM at every rate. Being told the goal also replaces it; being told the position doesn't (added Nov 11, after E3 found no memory gap) | E3T |
| H9 | Re-encoding the ray distances in another basis (multi-scale sinusoids, Fourier features) keeps the information, so it can change learning speed but not a backbone's memory horizon in the twin rooms. Under PPO with a shared actor-critic trunk the expected speed-up is small or null (proposed Nov 20) | E5 |
| H10 | A grid code of the ray hit points' world coordinates adds information (the agent's position can be decoded from it), so it behaves like being told the position: no gain in the floorplans, no cue memory in the twin rooms, unless a memoryless agent learns to store the cue in its pose (proposed Nov 20) | E5 |
| H11 | A policy trained on many procedural layouts transfers zero-shot to held-out layouts and to the hand-made rooms; one trained on a single layout transfers much less (supervisor, Nov 20) | E6 |
| H12 | Being told the goal (goal vector, or grid codes of agent and goal) narrows the transfer gap, because a told policy needs no layout-specific search. Against it: the goal vector points through walls, so a policy that learned to follow it in one layout can get stuck behind walls in another (supervisor, Nov 20) | E6 |
| H13 | With several goals per episode and the goal fixed, an agent respawned after each find reaches later goals faster than the first (latency ratio > 1) only if it has memory, and only if it can work out where it is: the LSTM's gain is large when told its position and small when told nothing. Wiping its state at each find removes the gain. Position information here complements memory instead of replacing it (proposed Nov 23) | E8 |
| H14 | Dropped Nov 24 with the varying layouts: E8 now trains in one fixed maze. (Was: with a new goal after each find, the LSTM told the goal vector gets faster with goal index because it can route around the walls the vector points through; the MLP doesn't. Proposed Nov 23) | — |
| H15 | Arm B, the control: in one fixed maze told the goal vector, the MLP matches the LSTM on later goals (R ≈ 1 for both, no wiped-memory gain), because the map fits in the weights (proposed Nov 23, made arm B's hypothesis Nov 24) | E8 |
| H16 | Several objects fetched in turn, told only the target's colour: the LSTM reaches targets it has already seen faster than unseen ones (median latency ratio unseen / seen > 1.2), the MLP's ratio stays near 1, and wiping the LSTM's state at each pickup removes the gap (proposed Nov 30) | E9 |
| H17 | Told the target's bearing and distance as well (a sign), the seen / unseen gap closes for both backbones and the MLP catches up with the LSTM: being told substitutes for memory (proposed Nov 30) | E9 |
| H18 | Exploratory: the LSTM's state encodes where the seen objects are, not only that they were seen; a linear probe decodes their positions better than from an untrained LSTM (SRU's when vs where, Yang et al. 2025; proposed Nov 30) | E9 |

Negative outcomes are publishable too (ICBINB-style workshops reward them), as long as each test is clean.

## 4. The experiments

### Metrics and statistics (shared by all experiments)

- **Primary:** success AUC over env steps, **padded to the full budget**, so early-stopped and slow runs are scored on the same horizon.
- **Secondary**, converted so that higher is better and everything lies in [0, 1], which lets IQM average across rooms:
  - success rate;
  - **SPL** = success × shortest / max(actual, shortest) (Anderson et al. 2018), replacing normalised path length;
  - **nDTW** = exp(−DTW / (|R| · d_th)) (Ilharco et al. 2019, "General Evaluation for Instruction Conditioned Navigation"), with d_th the success radius and |R| the number of reference points. It is a published normalisation and needs no random-walk baseline.
  - DTW, nDTW and NPL score every goal-reaching episode of the same CR runs as SPL (one mean per run). Until Nov 22 they scored the first 10 of 256 parallel episodes to reach the goal, so the quickest and straightest ones, which biased them towards the shortest path. Sweeps scored before then were rescored from best.pt (`scripts/revisit_eval.sh`, Nov 22–23): E1, E2 (incl. K4 and LSTM layers), E3, E3T, E4 Stage 2, Stage 3, e4_lc_routing, E5, E6 and E7. That is all 1,040 checkpoints, none failed. E4 Stage 1 and hard_rooms_v2 can't be rescored: their model folders on scratch are empty. Their DTW, nDTW and NPL values, like all values from before Nov 22, are not comparable with the new ones.
- **Evaluation scheme:** keep your supervisor's 10 eval runs × 10 episodes per seed, and report per-seed means and standard errors as asked. In the paper, state that the **statistical unit is the training seed**, not the eval repeat.
- **Aggregation:** IQM with stratified-bootstrap 95% CIs, performance profiles and probability of improvement (rliable). Main-figure claims use Welch's t at α = 0.01 with Holm correction.
- **Recurrent backbone rule (pre-register it):** LSTM is the default recurrent backbone everywhere. GRU always runs in E2, the one task where memory is guaranteed to matter, as a head-to-head check. Elsewhere, GRU runs on a room or condition **only if** LSTM's IQM is below MLP's there, or below the leader in E3, with non-overlapping CIs. Every triggered case is reported, whatever the outcome, as a robustness check. Never report "recurrent = best of LSTM and GRU", because that gives recurrence a second chance only where it lost.
- **Seed sets:** tuning/screening seeds (0–2) never appear in reported results. E1, E1b, E2 and E3 therefore run on the stage-2 set 100–104 (the E0 pilot keeps seed 0). Comparisons that are still undecided after 10 seeds get extra seeds by a sequential rule (AdaStop, arXiv 2306.10882) instead of ad hoc reruns. The reasons are in "Why these seed sets" below.

#### Why these seed sets

There are three disjoint sets, each fixed before any run:

| Set | Seeds | Used for | Reported? |
|---|---|---|---|
| Tuning / screening | 0–2 (E0 pilot: 0) | learning-rate pilot, E4 Stage 1 | No. These choose configs; they never support claims. |
| Confirmation | 100–104 | E1, E1b, E2, E3, E4 Stage 2 | Yes, with CIs |
| Final claims | 1000–1009 | E4 Stage 3 and every main-figure claim that needs α = 0.01 | Yes |

1. **Seed variance alone can change conclusions.** Henderson et al. ("Deep Reinforcement Learning that Matters", AAAI 2018, arXiv 1709.06560) showed that two groups of 5 seeds of the *same* algorithm and hyperparameters can produce significantly different learning curves. A result therefore has to be a distribution over several seeds with uncertainty attached, and the training seed is the statistical unit. Agarwal et al. ("Deep RL at the Edge of the Statistical Precipice", NeurIPS 2021, arXiv 2108.13264) make the same point for few-run studies and motivate IQM with stratified-bootstrap CIs.
2. **Choosing and reporting on the same seeds inflates the winner.** A config picked because it scored highest on some seeds will, on average, score lower on new seeds: part of its lead was luck on those seeds. Patterson et al. ("Empirical Design in Reinforcement Learning", JMLR 2024, arXiv 2304.01315) call this the designer's curse. Their two-stage protocol (sweep, then re-run the selected config on fresh seeds) is "a reasonable place to start", though still slightly overconfident. Eimer, Lindauer & Raileanu ("Hyperparameters in Reinforcement Learning and How To Tune Them", ICML 2023, arXiv 2306.01324) find that RL hyperparameter landscapes depend strongly on the tuning seed, and recommend separate tuning and test seeds, as in AutoML. That is why seeds 0–2, which drive selection (learning-rate pilot, Stage-1 promotion), never appear in reported numbers, and why each later stage draws new seeds. E1, E1b, E2 and E3 are hypothesis tests whose outcome is reported, so they belong in the confirmation set, not the screening set.
3. **Why 3, then 5, then 10 seeds.** Colas, Sigaud & Oudeyer ("A Hitchhiker's Guide to Statistical Comparisons of RL Algorithms", 2019, arXiv 1904.06979) find by power analysis that Welch's t-test at α = 0.01 needs about 5–10 seeds per condition for 80% power on a large effect, and about 20 for a medium one. So:
   - 3 seeds are enough only to *screen*, with a conservative promotion rule (keep everything whose CI overlaps the leader);
   - 5 seeds can confirm large effects such as memory versus no memory in the twin rooms;
   - claims at α = 0.01 use 10 seeds.
   
   If a comparison is still undecided, AdaStop (Mathieu et al., arXiv 2306.10882) adds seeds sequentially while controlling the error rate. Adding seeds by hand until p drops below the threshold is a form of p-hacking.
4. **The numbers themselves are arbitrary; fixing them in advance is what matters.** Any disjoint sets would do. Henderson et al. warn against reporting a "top-N" subset of seeds. Writing the sets into the plan and the sweep scripts before running (the pre-registration commit) rules out picking seeds after seeing results. The spacing (0…, 100…, 1000…) just makes a run's role readable from its folder name and W&B tags.
5. **What the seed controls here.** The RL seed sets network initialisation, spawn and goal sampling, and action sampling. The colour field has its own `env.colour_seed`, fixed across RL seeds, so seed-to-seed variance isn't mixed with a different colour map per seed (see E0).

All experiments share one **base config**: MLP encoder, Perlin colour off (or room-local, depending on E1), goal randomised per episode, padded AUC as the main metric, and the current PPO hyperparameters. Learning rate gets a 3-value pilot per backbone (Andrychowicz et al. tune learning rate in every theme).

### E0: Fixes and pilot (week 1, required)

Without these, later results aren't valid (details and line references in the earlier report):

- [ ] `colour_mode ∈ {global, off, room_local, per_wall}` plus a separate `colour_seed`, fixed across RL seeds
- [ ] Ray cast returns the index of the wall it hits; room JSON supports per-edge `colour`, so twin rooms can share the **same hard-coded colours**
- [ ] Per-episode goal sampling (goal tensor of shape (E, 2)); navmesh reference path for any start/goal pair
- [ ] AUC padded to the full step budget (carry the last value forward)
- [ ] Depth aux: remove the depth channel from the policy input when depth aux is on
- [ ] Separate `success_radius` from `goal_visual_radius`
- [ ] Fixed-size "information slots" in the proprio vector, zeroed when unused:
  - goal: `(d, cos θ, sin θ, seen_flag, age)`
  - position: `xy` / `RFF` / `grid`
- [ ] GRU backbone; spawn regions for medium_maze and hard_maze; delete the stale scripts
- [x] **Pilot:** one run per tier → real hours per run. **Every budget below scales with this.**
  - Run Nov 1 (`scripts/e0_pilot.sh`, W&B group `e0_pilot`, storage timestamp 20261101160538): two_room, four_room and medium_maze × MLP/LSTM × lr {1e-4, 3e-4, 1e-3}, seed 0, colour off, random goal, 1 CPU per job.
  - **Cost is set by iterations, not by the room:** 256 envs × 256 steps per iteration take 5–8 s (MLP) and 7–10 s (LSTM) in every room. A run that uses the full 1000 iterations costs ≈ 2.1 h (MLP) or ≈ 2.8 h (LSTM); early stopping is what makes easy rooms cheap.
  - two_room: every config reached 100% success and stopped early at 135–155 iterations, 15–19 min per run. four_room: same, at 115–220 iterations, 11–26 min.
  - medium_maze: 1.9–2.1 h (MLP) and 2.5–2.6 h (LSTM) for 1000 iterations; LSTM at lr 3e-4 stopped early at 605 iterations (1.7 h).
  - **Learning rate:** LSTM 3e-4 (medium_maze AUC 0.81 and 100% success, vs 0.38 at 1e-3 and 0.03 at 1e-4). MLP 1e-4 (AUC 0.57, vs 0.43 at 3e-4 and 0.21 at 1e-3). Its eval success swings between 0.3 and 0.8, so this pick is weak. Every config scored AUC 0.92–1.0 in two_room and four_room, so those rooms don't separate learning rates. One seed (screening set), not reportable.
  - **Ceiling:** with colour off and a random goal, two_room and four_room saturate (padded AUC ≥ 0.92 for all 12 configs). Tier-1 screening (E4 Stage 1) needs rooms that don't saturate or a shorter budget, otherwise the promotion rule keeps everything.
- [x] **Room probe** (Nov 1–2, `scripts/e0_room_probe.sh`, W&B group `e0_room_probe`): the pilot's best MLP (lr 1e-4) and LSTM (lr 3e-4), seed 0, on the remaining rooms.

  | Room | Episode | MLP AUC | LSTM AUC | Goal in view at start | Median path to goal | Time per run |
  |---|---|---|---|---|---|---|
  | two_room / T_maze / I_maze | 512 | 0.96–0.99 | 0.99–1.00 | 53% (two_room) | 265 | 15–19 min |
  | four_room | 512 | 0.99 | 1.00 | 52% | 328 | 11–26 min |
  | cross_room | 4096 | 1.00 | 1.00 | 51% | 328 | 17–19 min |
  | C_maze | 4096 | 0.93 | 0.96 | 16% | 721 | 26–27 min |
  | medium_maze | 4096 | 0.57 | 0.81 | 12% | 1124 | 1.9–2.6 h |
  | hard_maze | 4096 | 0.18 | 0.00 | 7% | 685 | 2.8–3.2 h |

  "Goal in view" is the share of random start/goal pairs with a free line of sight between them (default `min_goal_distance` = 100); "path" is the navmesh shortest path. Rooms where the goal is visible about half the time saturate: the task is mostly "turn and walk". Raising `min_goal_distance` doesn't change that (two_room still 42% at 300 and can't fit 500), so it is not a fix. C_maze has far, hidden goals and still saturates, likely because its single winding corridor is solved by following a wall.
- [x] **Episode-length probe** (`scripts/e0_episode_length.sh`, group `e0_episode_length`): 8192 instead of 4096 steps made things worse, C_maze AUC 0.91 (MLP) / 0.79 (LSTM) and hard_maze 0.02 / 0.05. All hard-tier rooms keep 4096 steps.
- **Consequence for E4:** every stage now runs on the hard tier (C_maze, medium_maze, hard_maze), see the E4 stage table. The easy rooms stay in E1, where the colour/goal conditions are what change the difficulty.

### E1: Information-leak audit ("perceive") — 90–120 runs

| Factor | Levels |
|---|---|
| Colour | global Perlin (current) / off |
| Goal | fixed (current) / random per episode, only with colour off |
| Backbone | MLP, LSTM (GRU only by the trigger rule) |
| Rooms | two_room, four_room, C_maze, medium_maze |
| Seeds | 5 (seeds 100–104) |

Use a reduced design: global+fixed, off+fixed, off+random = 3 conditions × 2 backbones × 4 rooms × 5 seeds = 120 runs. If the budget is tight, drop medium_maze (90).
**Output:** Figure 2 (left). It was planned as "the MLP win comes from the place code"; the result (below) is "the MLP win doesn't depend on it", which is how Fig. 2 reads since Nov 29. It also sets the base colour mode for everything after.

**E1 result (120/120 runs, Nov 10, seeds 100–104; success AUC IQM [95% CI]).** The place-code explanation doesn't hold: switching the colour off doesn't hurt the MLP anywhere, and the MLP stays ahead of the LSTM in every condition. The aliasing score is near 0 in every room and colour mode (≤ 0.005) and spans too little to explain anything, so E1a can't support H7. No LSTM − MLP difference survives Holm at α = 0.01; the closest is medium_maze with colour on and a fixed goal (Holm p 0.046).

| Room | Condition | MLP | LSTM |
|---|---|---|---|
| two_room, four_room | all three | 0.98–0.99 | 0.98–0.99 |
| C_maze | global, fixed | 0.79 [0.62, 0.86] | 0.57 [0.09, 0.85] |
| C_maze | off, fixed | 0.79 [0.64, 0.93] | 0.68 [0.39, 0.92] |
| C_maze | off, random | 0.96 [0.95, 0.97] | 0.87 [0.72, 0.96] |
| medium_maze | global, fixed | 0.67 [0.43, 0.86] | 0.12 [0.05, 0.19] |
| medium_maze | off, fixed | 0.88 [0.57, 0.94] | 0.15 [0.08, 0.62] |
| medium_maze | off, random | 0.56 [0.47, 0.62] | 0.23 [0.09, 0.55] |

The two small rooms saturate. The MLP's lead in C_maze and medium_maze is in AUC, which also rewards learning speed, and the LSTM learns more slowly in these mazes (E4). So "the MLP win" doesn't depend on the colour place code. In C_maze both backbones end at the same success and the gap is learning speed. In medium_maze it's more than speed: 13 of 15 LSTM seeds end at or below 0.62 success within the budget, against 8 of 15 MLP seeds at or above 0.94, with graded rather than all-or-nothing failures. The gap shrinks from colour-on/fixed to colour-off/random (C_maze −0.24 → −0.10, medium_maze −0.54 → −0.27), but in medium_maze mostly because random goals make the MLP worse, and it never flips. The base colour mode for later experiments stays off. Per-seed tables and tests: `reports/E1 E3 results analysis.md`.

**BPTT windows at equal updates (Nov 2026).** RecurrentPPO's update count fell with the window (128, 32, 8 updates per iteration at windows 16, 64, 256, against 512 for the MLP), so a window comparison also compared training budgets. From now on `algorithm.minibatch_size` is 1024 / window (64, 16, 4), which gives every window 128 updates of 1024 samples (`reports/Recurrent PPO BPTT implementations.md`). E2 uses these pairs. `scripts/e4_lstm_updates.sh` runs a learning-rate pilot on them and an MLP arm at 128 updates of 1024 samples. Stage 2's windows 64 and 256 stay in the paper as a labelled fixed-minibatch arm. The MLP keeps its tuned 512 updates of 256 samples as the reference.

**Pilot result (37 runs, Nov 8; mean AUC, the pilot on screening seeds 0–2 and medium_maze only).** 1e-4 is the worst rate at every window (0.01–0.02). 3e-4 leads at window 16 (0.51, against 0.16 at 1e-3). At windows 64 and 256, 3e-4 and 1e-3 are within one seed of each other: 0.26 vs 0.35 and 0.12 vs 0.10, and window 64's 0.35 at 1e-3 rests on a single seed at 0.90. **Every window keeps the LSTM's 3e-4**, so E1–E3 and E2 run unchanged, and Stage 2's window 16 runs (64 envs × 16 = 1024 samples already) count as that window's equal-update arm. At equal updates the longer windows still trail window 16 here (0.51 / 0.26 / 0.12), and the confirmation runs (windows 64 and 256 at 3e-4, seeds 100–104, both rooms) test that on the Stage 2 seeds. MLP arm, 128 updates of 1024 samples at 2e-4 against the tuned MLP on the same seeds 100–104: hard_maze 0.60 vs 0.27 (better on all 5 seeds), medium_maze 0.42 vs 0.55 (worse on 4 of 5). The MLP's AUC depends on its update scheme in opposite directions per room, so any LSTM vs MLP claim names the MLP's update scheme.

**Confirmation result (`scripts/e4_bptt_confirm.sh`, 20 runs, Nov 9, seeds 100–104, mean AUC; window 16 is Stage 2's own run, already at 1024 samples).** Most of Stage 2's window deficit came from the update count. On medium_maze, equal updates bring window 64 from 0.06 to 0.29 and window 256 from 0.07 to 0.26, level with window 16's 0.28. On hard_maze, window 64 rises from 0.01 to 0.11 and window 256 stays at 0.04, against 0.03 at window 16, and every MLP-encoder LSTM sits near the floor there. So at equal updates no window is clearly better on the Stage 2 seeds. The pilot's ordering (0.51 / 0.26 / 0.12 on seeds 0–2) didn't replicate. The seeds vary a lot (medium window 64: 0.07–0.75), so the fixed-minibatch arm's "longer windows are worse" is reported as an update-count effect.

**Learning rates (E1–E3, Nov 2026).** The sweep scripts left `algorithm.lr` at its default 3e-4, so the MLP would have trained at the rate the E0 pilot rejected. They now use the pilot's rates, the same as E4: MLP 1e-4, LSTM 3e-4. The GRU and the frame stacks had no pilot: the GRU takes the LSTM's and the frame stacks the MLP's.

**E1a: Perceptual aliasing score (no training, about 1 day of scripting).** For each room and colour mode, sample many positions and headings and record the ray observation at each. The aliasing score is the fraction of observation pairs that are nearly identical (within distance ε) but come from positions far apart (more than *D*, e.g. one room width). This measures how much the observation alone leaves the agent unsure where it is. Plot **memory gain (best recurrent − MLP, from E1/E4) against aliasing score** for every room × colour mode. If the points line up, it's the most direct evidence for the thesis, and it costs no training runs.

**E1b: Field of view as a perception dial (about 40 runs).** FOV {90°, 180°, 270°, 360°} × {MLP, LSTM} × C_maze × 5 seeds. LSTM is used because it's the existing, tested backbone. Swap in GRU only if E2 shows it clearly better. Narrowing the view should increase the memory gain. The result is a single crossover plot, and it reuses E4 Theme A's FOV levels.

**E1b result (40/40 runs, Nov 10, C_maze, colour off, random goals; AUC IQM [95% CI]).** Narrowing the view doesn't create a memory gain: at 90° the LSTM falls further than the MLP.

| FOV | MLP | LSTM |
|---|---|---|
| 90° | 0.81 [0.73, 0.89] | 0.47 [0.08, 0.84] |
| 180° | 0.96 [0.95, 0.97] | 0.87 [0.74, 0.96] |
| 270° | 0.92 [0.76, 0.96] | 0.94 [0.89, 0.95] |
| 360° | 0.83 [0.59, 0.95] | 0.46 [0.10, 0.84] |

The LSTM matches the MLP only at 270°, where the CIs overlap. Its intervals at 90° and 360° span most of the range, so a few LSTM seeds failed there. The 180° row reproduces E1's C_maze off/random cell exactly, for both backbones (same config and seeds; training is deterministic on CPU).

### E2: Twin rooms with a cue ("remember") — about 175 runs. Headline experiment.

**Layout:** a start alcove with a **cue patch** (one of two colours, always at the same spot) → a corridor of length *L* → a junction → **two geometrically identical rooms with identical hard-coded wall colours**. The goal is placed in one room at random each episode, and the cue colour says which.
- Entering the wrong room ends the episode (otherwise an MLP just checks both rooms).
- The goal isn't visible from the junction.
- The cue isn't visible past the start either. The alcove sits above a short shaft that bends 90° into the corridor. In the first layout the corridor was straight, and the edge ray of a 180° FOV saw the cue's back wall from the junction, so a memoryless agent could re-read it. `tests/test_experiment_features.py::test_twin_rooms_cue_hidden_past_the_bend` checks this with 360° rays.
- Shaping toward the junction (`env.junction_shaping=1.0`, needed since the pilot, see below): F = γΦ(s′) − Φ(s) with Φ = −d_J / d_J(start), d_J the path distance to the junction along the room's `junction_path`, and Φ = 0 from the first step in the junction on. Both rooms lie past the junction, so it carries nothing about which room is right; being potential-based it leaves the optimal policy and the memoryless 0.5 ceiling unchanged (Ng et al. 1999), and it keeps credit assignment short (Ni et al. 2023). In the straight corridor d_J ignores the lateral offset. Standing still earns (1 − γ)|Φ| ≤ 0.001 per step, below the 1/(2L + 256) step penalty at every L. AUC and learning speed then describe the shaped task, and the paper says so.
- Generate one JSON per *L*; the geometry is otherwise fixed.
- Encoder: the MLP encoder of the shared base config, not E4's CNN (decided Nov 10). E2 varies only the backbone, perception is easy in the grey twin rooms, a CNN run costs about 3×, and CNN + LSTM is untuned (0.62 in Stage 2). The paper lists "memory result not checked on the CNN encoder" as a limitation.

| Factor | Levels |
|---|---|
| *L* (corridor length, in agent steps at nominal speed) | 8, 32, 64, 128, 256 |
| Backbone | MLP, FS4, FS16, LSTM-BPTT16, LSTM-BPTT64, LSTM-BPTT256, GRU (7) |
| Seeds | 5 (seeds 100–104) |

7 × 5 × 5 = **175 runs** (small rooms, so cheap). Optional: K = 4 rooms at *L* ∈ {32, 128} for the 3 best backbones (+30).

**K = 4 rooms (designed and launched Nov 18, `scripts/e2_k4.sh`, launcher job 21368615, group `e2_twin_rooms_k4`, 30 runs).**
- **Layout** (`generate_twin_rooms.py --rooms 4`, `rooms/twin_rooms_K4_L{32,128}.json`): the start, corridor, first junction, `junction_region` and `junction_path` are E2's. Each arm (120 units, so the upper-left room clears the corridor's wall by 50) ends in a cross corridor with an identical baffled room at both ends. The cue walls show red, blue, green or yellow for the upper-left, upper-right, lower-left or lower-right room.
- **What changes for the agent:** a memoryless policy sits at 0.25, the recurrent state has to keep two bits instead of one, and the second choice comes about 12 steps after the first junction. The shaping still ends at the first junction, so it says nothing about the room.
- **Tests:** `test_twin_rooms_k4` checks that the four rooms are identical and equally far from the junction, that the cue is hidden from every reachable point past the bend (360° rays), and that the one-hot telling and wrong-room termination work. L = 8 can't take 4 rooms (the upper-left room would overlap the alcove); the generator raises.
- **Backbones:** E2's three best by solved seeds over L = 8–256: LSTM-BPTT256 (19/25), GRU-BPTT64 (18/25) and LSTM-BPTT64 (14/25, ahead of BPTT16 at 13/25). No memoryless backbone: E2 has them at chance from L = 32 on.
- **Settings and outputs:** seeds 100–104 and E2's settings (2L + 256 steps, γ = 0.999, shaping 1.0, the E2 window/minibatch pairs). The sweep then runs the E2 diagnostics with 1000 episodes, `evaluate_metrics.py` and `seed_stats.py` (every pair per L). E2's K = 2 seeds at the same L are the reference.
- **Reading:** if a backbone solves K = 2 but not K = 4 at the same L, its memory holds one bit but not two over that distance. At L = 128 (K = 2: BPTT256 and GRU 4/5, BPTT64 1/5) this is the case to watch.

**K = 4 result (30/30 runs, Nov 19; launcher 21368615 finished, every run COMPLETED with auc.npy and a plausible run time of 2:20–10:20 h, no errors in the launcher log; E2 diagnostics with 1000 deterministic episodes per seed from `best.pt`, stats `stats/20261118095532.json`).** Cells: solved seeds (success ≥ 0.9) [success range], then AUC IQM [95% CI]; K = 2 is E2 at the same L.

| Backbone | L = 32, K = 4 | AUC | K = 2 | L = 128, K = 4 | AUC | K = 2 |
|---|---|---|---|---|---|---|
| GRU-BPTT64 | 4/5 [0.51–0.99] | 0.57 [0.41, 0.66] | 5/5 | 0/5 [0.23–0.52] | 0.13 [0.07, 0.31] | 4/5 |
| LSTM-BPTT256 | 3/5 [0.26–1.00] | 0.49 [0.22, 0.76] | 5/5 | 0/5 [0.24–0.54] | 0.18 [0.10, 0.25] | 4/5 |
| LSTM-BPTT64 | 0/5 [0.25–0.75] | 0.25 [0.17, 0.44] | 5/5 | 0/5 [0.23–0.26] | 0.19 [0.11, 0.21] | 1/5 |

- **Two bits cost a lot at L = 32 and everything at L = 128.** 7 of 30 seeds solve, against 24 of 30 with two rooms. No pairwise difference survives Welch + Holm at α = 0.01 (closest: GRU vs LSTM-BPTT64 at L = 32, AUC p = 0.016, p_holm = 0.093). The order at L = 32 is the K = 2 order (GRU ≈ BPTT256 > BPTT64).
- **The memory sits in the recurrent state wherever it is used.** Every solved seed fails the swap (other cue's recurrent state: 0.00–0.09) and loses 0.42–0.61 to the junction reset. Solved seeds get both bits right (0.92–1.00 each).
- **The failures are not "one bit but not two".** 18 of the 23 unsolved seeds sit at chance (0.23–0.30). They go to one or two fixed rooms whatever the cue: 17 of the 30 seeds use only one or two rooms (each > 5% of episodes). Their swap equals their success, so the state carries no cue. Only five seeds carry part of it (0.51–0.75: GRU 103 and LSTM-BPTT64 102 and 104 at L = 32, GRU 101 and LSTM-BPTT256 103 at L = 128). GRU 103, for example, never enters an upper room but tells lower-left from the rest. So at L = 128 the backbones that hold one bit with two rooms learn none with four. That is a learning failure (a 25% reward signal for a 4-way choice made L + 12 steps after the cue), not a capacity limit, which this design can't separate.
- **The budget binds for the partial seeds.** Their success was still rising when the 1000 iterations ran out (LSTM-BPTT256 L = 128 seed 103: last-10-eval mean 0.29 → 0.34 → 0.54 over the last three quarters; LSTM-BPTT64 L = 32 seed 102: 0.45 → 0.59). The chance-level seeds were flat for the whole run. Several chance seeds at L = 128 end with eval success near 0 (timeouts); the diagnostics use `best.pt`, so the table shows their best checkpoint.
- **Status:** optional and not pre-registered, so reported as an exploratory extension of E2. For the paper: one sentence and the table in the appendix ("two bits are learned at L = 32 by GRU and LSTM-BPTT256, at L = 128 by neither within the budget"). A longer budget or a shaped second junction would be the follow-up if a reviewer asks; neither is planned.

**Checks that memory is actually used** (cheap, run on saved checkpoints):
1. **Reset at the junction:** zero the hidden state when the agent enters the junction. Success should drop to 0.5.
2. **Linear probe:** decode the cue colour from the hidden state as a function of steps since the cue.
3. **Confusion matrix:** room chosen vs cue shown.
4. **Reset sweep:** the same reset at 0, 25, 50 and 75% of the corridor. Where it stops hurting, the choice is committed.
5. **Mirrored pose** (memoryless and recurrent, not frame stacks): halfway down the corridor, reflect position, heading and last turn about the centre line and keep the recurrent state (Déletang et al. 2021, T-maze push). Success falls below chance if the cue is kept in the body.
6. **Swap:** at the same point, take the recurrent state, the pose, or both from an episode of the other cue; the room follows whichever carries the cue. A swap with an episode of the same cue is the control for the patch itself.

All six are implemented in `scripts/e2_diagnostics.py` (1000 episodes per condition and seed in the sweep), which `scripts/e2_twin_rooms.sh` runs after training (or alone: `bash scripts/e2_twin_rooms.sh <timestamp>`); `table_e2.csv` gets a column per check. The probe alone isn't evidence of memory: once the cue shapes the trajectory, the current observation carries it too. Seed-level tests for every figure come from `scripts/seed_stats.py`.

**Pilot result (L = 32, seeds 100–104, 35 runs, Nov 10; diagnostics on 200 deterministic episodes per seed).** Outcomes are all or nothing per seed, and the gate is reaching the junction, not memory or the baffle search:

| Backbone | Seeds reaching the junction | ...of which solve the cue (success ≥ 0.98) | ...at chance (one fixed room) |
|---|---|---|---|
| MLP | 0 (one seed 34% of episodes) | 0 | 0 |
| FS4 / FS16 | 1 / 1 | 0 / 0 | 1 / 1 |
| LSTM-BPTT16 | 5 | 5 | 0 |
| LSTM-BPTT64 | 2 | 1 | 1 |
| LSTM-BPTT256 | 4 | 3 | 1 |
| GRU | 1 | 1 | 0 |

- Every seed that doesn't reach the junction times out on all 200 episodes, and every seed that reaches it also finds the goal behind the baffle. So the alcove, shaft and corridor are the exploration bottleneck, and success vs backbone currently measures which seeds get out of the start, not memory. The memoryless seeds that get through sit at chance (0.47–0.51), as they should, and no memoryless seed beats it, so there's no sign of a cue leak.
- The reset at the junction comes too late to show where the cue is kept. Of the five LSTM-BPTT16 seeds, two are unaffected by it (success stays 1.00), one falls to chance (0.54) and two fall part way (0.69, 0.72). The choice is often already committed on entering the junction (pose or heading), so the reset has to move earlier, into the corridor right after the cue goes out of view, before it can tell memory from body-as-memory.
- Fix before the full sweep: the junction shaping above, so every backbone reaches the choice. Acceptance test on a new shaped L = 32 pilot: every seed of every backbone reaches the junction, and memoryless seeds land at 0.43–0.57, none above. The unshaped pilot stays as the reference row. Literature and alternatives: `reports/Twin room exploration failure fixes.md` and `reports/Twin room memory fix and tests.md`.
- Checks 4–6 on two of the unshaped pilot's LSTM-BPTT16 checkpoints (200 episodes each): seed 101, which the junction reset didn't affect, and seed 102, which it did. Both give the same answer: a reset anywhere in the corridor drops success to chance (0.54), the mirrored pose leaves it at 1.00, the other cue's recurrent state sends the agent to the wrong room (success 0.00), the other cue's pose doesn't (1.00), and the same-cue swap does no harm (1.00). The cue is carried in the recurrent state, not the body. The junction reset most likely missed it on seed 101 because the turn into the arm is already under way when the agent enters the junction box.

**Shaped pilot result (L = 32, `env.junction_shaping=1.0`, timestamp 20261110_145407, 35/35 runs, Nov 11; diagnostics on 1000 deterministic episodes per seed).** The shaping removes the exploration lottery: every seed of every backbone reaches the junction (0.96–1.00 of episodes).

| Backbone | Success per seed (100–104) | Success AUC per seed | Where the cue is kept |
|---|---|---|---|
| MLP | 0.47, 0.50, 0.40, 0.47, 0.49 | 0.36–0.43 | nowhere: chance, mirror changes nothing |
| FS4 | 0.49, 0.49, 0.50, 0.48, 0.51 | 0.16–0.35 | nowhere: chance |
| FS16 | **0.99**, 0.50, 0.50, **1.00**, 0.64 | 0.46–0.53 | **in the body** on seeds 100 and 103 (see below) |
| LSTM-BPTT16 | 0.98, 0.99, 1.00, 1.00, 0.95 | 0.66–0.92 | recurrent state, 5/5 seeds |
| LSTM-BPTT64 | 1.00, 0.99, 1.00, 1.00, 1.00 | 0.89–0.93 | recurrent state, 5/5 |
| LSTM-BPTT256 | 0.98, 0.99, 0.99, 1.00, 1.00 | 0.75–0.93 | recurrent state, 5/5 |
| GRU | 0.99, 0.96, 1.00, 1.00, 1.00 | 0.92–0.93 | recurrent state, 5/5 |

- All 20 recurrent seeds pass the swap: the other cue's recurrent state sends them to the wrong room (success 0.00–0.04), the other cue's pose doesn't (0.96–1.00), and the same-cue swap does no harm (0.96–1.00). A reset anywhere in the corridor drops most of them to chance. A few seeds lose a little to the mirrored pose (LSTM-BPTT16 seed 104: 0.95 → 0.81, LSTM-BPTT64 seeds 103 and 104: → 0.87 and 0.93), so a small part of the choice sits in the pose there.
- **FS16 leaks the cue through the body.** At L = 32 the cue was last seen 33–34 steps before the junction, twice the 16-frame window. FS16 seed 100 holds it in its lateral offset in the corridor (+11.6 for one cue, −13.4 for the other, sd ≈ 5; the sign alone decodes the cue at 0.99), seed 103 in the size of the offset (+15.7 vs +24.5, sd 1–3). The non-solving seed 101 drives the same line for both cues (+25.9 vs +27.0). The frames show the cue long enough to steer to one side, and keeping to that side is reactive, so the bit survives any corridor length. The mirror test can't run on a frame stack (its older frames would still show the old pose), so this comes from a pose probe on 1000 episodes (scratch script `fs_pose_probe.py`), not from `e2_diagnostics.py`.
- Acceptance test: passed for the MLP and FS4 (MLP seed 102 sits at 0.40 because 17% of its episodes time out, not because of a leak), failed for FS16.
- Decision (Nov 11): the room stays as it is, and FS16's body memory is reported as a finding: a 16-frame window plus the body bridges a gap twice the window. Hardening the corridor (a neck) would only move the bit to another channel, e.g. the last speed and turn in the proprio. `e2_diagnostics.py` now runs a pose probe on every backbone (cue decoded from lateral offset, heading and last action halfway down the corridor; FS16 seed 100: accuracy 1.00, offsets +11.6 / −13.4), so Figure 3's FS rows can say which seeds solve by body memory. The full sweep (L = 8, 64, 128, 256, 140 runs) shares the pilot's timestamp 20261110145407, and the L = 32 diagnostics were rerun with the probe.
- Pose probe at L = 32 (accuracy on held-out episodes): MLP 0.46–0.57 and FS4 0.49–0.59, at chance. FS16 0.87–1.00 on every seed, including the two at chance success (0.87 each), so FS16 always steers by the cue but only seeds 100 and 103 turn it into the room choice. The recurrent agents score 0.59–1.00 too, although the swap shows their choice follows the recurrent state and not the pose. **The probe shows that the body carries the cue, not that the choice uses it.** For the recurrent agents the swap decides. For FS16 the argument is by elimination: the cue is 33 steps old at the junction, twice the stack, so a choice above chance can only come from the body, and the probe says it's the lateral offset.

**Full sweep, interim (Nov 12, same timestamp, 138/140 runs; no hidden failures; diagnostics not run yet).** Final eval success per seed (100–104), from the training curve; AUC ranges in brackets. L = 256 still runs one seed each of LSTM-BPTT256 and FS16.

| Backbone | L = 8 | L = 64 | L = 128 | L = 256 (so far) |
|---|---|---|---|---|
| MLP | 0.68–0.96 [0.50–0.78] | 0.00–0.52 [0.29–0.37] | 0.10–0.32 [0.25–0.36] | 0.04–0.54 [0.07–0.33] |
| FS4 | 0.92–1.00 [0.70–0.89] | 0.00–0.24 [0.23–0.40] | 0.00–0.22 [0.13–0.26] | 0.00–0.04 [0.03–0.20] |
| FS16 | 0.98–1.00 [0.91–0.96] | 0.00–0.58 [0.25–0.42] | 0.10–0.42 [0.21–0.29] | 0.00–0.44 [0.10–0.33] (4 seeds) |
| LSTM-BPTT16 | 0.98–1.00 [0.93–0.96] | 0.40–0.96, 2/5 solved [0.47–0.63] | 0.10–0.46 [0.28–0.45] | 0.00–0.42 [0.13–0.29] |
| LSTM-BPTT64 | 1.00 [0.96–0.98] | 0.48–1.00, 3/5 [0.47–0.80] | 0.44–0.96 [0.42–0.59] | 0.00–0.20 [0.07–0.24] |
| LSTM-BPTT256 | 0.92–1.00 [0.88–0.98] | 0.96–1.00, 5/5 [0.75–0.90] | 0.54–1.00, 4/5 [0.44–0.84] | 0.10–0.56 [0.24–0.42] (4 seeds) |
| GRU (BPTT64) | 1.00 [0.95–0.97] | 0.48–1.00, 4/5 [0.48–0.87] | 0.58–1.00, 4/5 [0.34–0.80] | 0.00–0.54 [0.18–0.39] |

- L = 8 needs no memory to speak of: the MLP solves 3/5 seeds and both frame stacks solve all five. The memory gap opens at L = 32 and the memoryless backbones stay at or below chance from there on.
- Past L = 32 the BPTT window decides: BPTT16 drops to 2/5 solved at L = 64, BPTT256 keeps 5/5 at 64 and 4/5 at 128. GRU at window 64 does better than LSTM at window 64 at L = 128 (4/5 vs 1/5).
- At L = 256 no backbone solves a seed, window 256 included (the cue is about 257 steps old at the junction, just past the window). The diagnostics below show every seed reaches the junction, so this is memory, not exploration.
- E3T's L (pre-registered rule): LSTM-BPTT16 solves 2 of 5 seeds at L = 64, fewer than 4, so **E3T runs at L = 32**. Launched Nov 12 (launcher job 20652606). On the diagnostics' 1000 episodes it's 3 of 5 (0.97, 0.92, 0.94), still fewer than 4, so the decision stands.

**Full sweep diagnostics (Nov 13, all L, 175 seeds, junction fix applied, launcher 20758847, 30 jobs, no hidden failures; 1000 deterministic episodes per seed; "solved" = success ≥ 0.9).** Reset sweep and reset at the junction are over the solved recurrent seeds only.

| Backbone | L = 8 | L = 32 | L = 64 | L = 128 | L = 256 |
|---|---|---|---|---|---|
| MLP | 3/5 (0.64–0.98) | 0/5 | 0/5 | 0/5 | 0/5 |
| FS4 | 5/5 | 0/5 | 0/5 | 0/5 | 0/5 |
| FS16 | 5/5 | 2/5 (body) | 0/5 | 0/5 | 0/5 |
| LSTM-BPTT16 | 5/5 | 5/5 | 3/5 | 0/5 | 0/5 |
| LSTM-BPTT64 | 5/5 | 5/5 | 3/5 (+0.80) | 1/5 (+0.64, 0.74) | 0/5 |
| LSTM-BPTT256 | 5/5 | 5/5 | 5/5 | 4/5 | 0/5 |
| GRU (BPTT64) | 5/5 | 5/5 | 4/5 | 4/5 | 0/5 (0.83, 0.74 partial) |
| Junction reach (min over seeds) | 0.97 | 0.99 | 0.99 | 0.97 | 0.90 |

- **Every seed reaches the junction** (0.90–1.00 of episodes; the lowest are L = 256 LSTM seeds at 0.90–0.92 with 12–22% timeouts). Every failure in the table is a memory failure, not an exploration failure: the unsolved seeds sit at chance (0.38–0.56) and choose one room, or part way (0.64–0.83, eight seeds). Exception: five memoryless seeds at L ≥ 128 drop to 0.17–0.34 because 27–51% of their episodes time out.
- **All 64 solved recurrent seeds pass the swap** (other cue's recurrent state: success 0.00–0.07; other cue's pose: 0.93–1.00; mirror: 0.72–1.00). The partial seeds behave the same way in proportion (L = 128 LSTM-BPTT64 seed 104: success 0.74, hidden_other 0.25), so the room choice follows the recurrent state at every L.
- **Reset sweep:** zeroing the state anywhere from 0 to 75% of the corridor drops the solved seeds to chance (median 0.50 at every L and fraction). A reset on reaching the junction costs much less (median 0.93 / 0.81 / 0.80 / 0.65 at L = 8 / 32 / 64 / 128; range 0.35–1.00): by the junction the choice is mostly already committed in the heading. Figure 3's memory-location panel uses the 50% reset, not the junction reset.
- **Pose probe:** memoryless backbones at chance from L = 32 on (0.45–0.67), FS16 0.87–1.00 only at L = 32 (the body-memory seeds); at L ≥ 64 FS16 is 0.45–0.67 and never solves. So FS16's body memory reaches L = 32 but not L = 64.
- **L = 8 MLP** solves 3/5 by the body (pose probe 0.97–1.00 on those seeds, mirror sends seed 100 to 0.04): at L = 8 the cue is close enough to the junction to steer by.
- The training-curve interim table above and these 1000-episode numbers agree on every solved count except LSTM-BPTT16 at L = 64 (2/5 → 3/5) and BPTT64 at L = 128 (count unchanged, 1/5). Figure 3 and Table 1 use the diagnostics.

**Junction counting bug (found Nov 13, fixed in the diagnostics; E2 rerun done, see the table above).** The `junction_region` box is only as tall as the corridor, so an agent turning early into an arm crosses the corner diagonally (up to 13 units per step) and lands beside the box without being in it. The diagnostics counted the junction by the box alone: L = 8 MLP seed 103 entered a room in 996 episodes, 181 of them never "reached the junction". Two numbers were affected: `reached_junction` (undercounted, so the earlier "every seed reaches the junction" stays true) and `reset_at_junction` (corner-cutting episodes were never reset but counted, which inflates success after the reset). Fix in `scripts/e2_diagnostics.py`: `at_junction()` also counts any point past the corridor's end, and the reset result is over the reset episodes only, with the drop on the same episodes. The swaps, mirror and pose probe act at corridor fraction 0.5 and were never affected. All E2 diagnostics (pilot included) and the layer check's rerun with the fix (launchers 20758847, 20758849); E3T's run after its training, with the fix.
- The same box sets the training shaping's `past_junction` latch, so corner-cutting episodes keep a nonzero Φ past the junction. The shaping still telescopes (terminal Φ = 0), so the optimal policy is unchanged, but these episodes get a shaping penalty in the rooms that the end refunds. Not changed while E3T trains (it would split its seeds); fix the latch the same way before any new twin-room training. Done Nov 17 for E3T at L = 64 (`NavigationEnv.at_junction`).

**Layer check (launched Nov 12, launcher job 20655668, 10 runs).** Every recurrent run so far has 2 stacked layers of 64 units (`backbone.lstm_num_layers: 2`). Mirowski et al. 2017 stack two LSTMs, but the second also gets the velocity, last action and a skip of the observation features, and their gains came mostly from the auxiliary losses. Banino et al. 2018 use one supervised path-integration LSTM feeding a separate policy LSTM, not a deeper RL LSTM. Layers stack per step and don't lengthen the gradient path in time, so the prediction is that depth doesn't move the BPTT-16 failure. `scripts/e2_lstm_layers.sh`: LSTM-BPTT16 with 1 and 3 layers at L = 64, seeds 100–104, the E2 diagnostics on both, own timestamp; E2's 2-layer seeds (2/5 solved) are the reference. The storage name gains `_layers:N` only when it isn't 2, so earlier folders keep their names. Depth also changes the parameter count; report it next to the result. Not a pre-registered hypothesis: an exploratory check, reported as such.

**Layer check result (10/10 runs, Nov 13, timestamp 20261112142837, no hidden failures).** Final eval success per seed (100–104), AUC range in brackets:

| LSTM-BPTT16 at L = 64 | Final success | Solved (≥ 0.9) | AUC |
|---|---|---|---|
| 1 layer | 0.44, 1.00, 0.94, 1.00, 0.54 | 3/5 | 0.43–0.82 |
| 2 layers (E2 reference) | 0.52, 0.96, 0.58, 0.40, 0.92 | 2/5 | 0.47–0.63 |
| 3 layers | 0.64, 0.98, 0.48, 0.54, 0.42 | 1/5 | 0.47–0.81 |

As predicted, depth doesn't fix the window-16 failure: every layer count leaves seeds at chance, and the spread is within what 5 seeds can show. In E2, window 256 at the same 2 layers solves 5/5 here. The 2 layers stay.

Diagnostics (Nov 14, 1000 deterministic episodes per seed, junction fix applied): 1 layer solves 4/5 (0.90–1.00, seed 100 at 0.51), 2 layers 3/5 (E2's diagnostics), 3 layers 2/5 (0.99, 1.00; two partial at 0.66 and 0.71, one at 0.50). Every seed reaches the junction, and every solved seed passes the swap (other cue's recurrent state: 0.00–0.10), so the cue sits in the recurrent state at every depth. The order 1 > 2 > 3 is within 5-seed noise; if anything depth makes the window-16 problem a little worse, not better.

**Output:** Figure 3, success vs *L* (log axis) per backbone, a 0.5 chance line, and vertical marks at 4 and 16 frames. Inset: BPTT window × *L* heatmap. Diagnostics go in a small table.

### E3: Information sources ("be told") — about 180 runs

Goal randomised per episode in all conditions. The input size is the same in every condition (unused slots are zeros).

| Group | Condition | Agent receives |
|---|---|---|
| — | I0 | Nothing extra (= base) |
| Goal | G1 | Oracle goal ray every step: distance and bearing through walls (supervisor's idea; PointGoal-style) |
| Goal | G2a | Goal last seen, **updated by odometry** into the current frame, plus age |
| Goal | G2b | Goal last seen, **frozen** at the moment of sighting, plus age |
| Position | P1 | Raw normalised (x, y) |
| Position | P2 | Random Fourier features of (x, y), same size as P3 |
| Position | P3 | Hand-crafted hexagonal grid code: 3 cosines at 60°, 3–4 modules with spacing ×1.4 each, 16 phases (Solstad et al. 2006) |
| Position | P4 | P3 computed from **noisy path-integrated** position |
| Both | P5 | P3 for the agent + P3 for the goal (Banino-style "vector navigation", hand-made) |

9 conditions × {MLP, LSTM} × {four_room (open), C_maze (dead ends)} × 5 seeds (100–104) = **180 runs**. GRU is added only under the trigger rule (at most ~30 extra runs).

**Output:** Figure 4, a heatmap of conditions × backbones of IQM padded AUC, one panel per layout, plus the "memory gain" row (best recurrent − MLP) for each condition. This is the direct test of "information substitutes for memory".

**Why this is cheap:** grid and Fourier features are a few cosines per step, vectorised in torch. No supervised grid network has to be trained, which avoids the runtime cost of reproducing Banino's.

**E3 result (180/180 runs, Nov 11, no hidden failures; full tables in `reports/E1 E3 results analysis.md`).** E3 as run can't test "information substitutes for memory": with nothing extra, both backbones already reach 0.93–0.99 AUC in four_room and C_maze, so there's no memory gap to close (H3 untestable). four_room saturates in every condition. In C_maze:
- The oracle goal hurts the LSTM (IQM 0.52 [0.13, 0.82] vs 0.94 at I0; seeds 102 and 103 fail), while the MLP with it paths best (SPL 0.61–0.76). Cause unknown; the goal slot is normalised, so it isn't input scale.
- H4 not supported: frozen last-seen goal and noisy grid code are where the LSTM trails most (−0.12, −0.16), none significant.
- H5 holds as a null result: grid code no better than Fourier features of the same size.
- No LSTM − MLP difference survives Holm.
The information question needs a layout where memory matters (the twin rooms are the candidate), not more runs in these two.

### E3T: Told or remembered, in the twin rooms — 105 runs (designed and implemented Nov 11, launched Nov 12 at L = 32)

E3's rooms need no memory, so "information substitutes for memory" moves to the one task where memory is required and verified: the shaped twin rooms of E2, where every recurrent seed keeps the cue in its recurrent state and memoryless agents sit at 0.5. The question becomes "how often does the agent have to be told the cue so that it no longer needs to remember it?"

**Setting:** E2's room and settings (`env.junction_shaping=1.0`, colour off, goal regions, 2L + 256 steps, gamma 0.999) at one corridor length. **L = 64** (the cue is about 65 steps old at the junction, four times FS16's window), **unless** E2 shows LSTM-BPTT16 solving fewer than 4 of 5 seeds at L = 64; then L = 32. `env.information.reserve_info_slots=true` in every condition, so all conditions share one input size (as in E3).

| Condition | Agent receives, in the proprio | Prediction (MLP / FS16 / LSTM) |
|---|---|---|
| I0 | nothing extra | 0.5 / ≤ 0.5 or body memory / ~1 |
| C1 | the cue (one-hot over the rooms) every step: the environment does all the remembering | ~1 / ~1 / ~1 |
| C4 | the cue every 4th step, zeros otherwise | ~0.5–0.6 (only when a telling falls at the decision) / ~1 / ~1 |
| C16 | every 16th step | ~0.5 / ~1 (a telling is always in the window) / ~1 |
| C64 | every 64th step (about once in the corridor) | ~0.5 / ~0.5 / ~1 |
| G1 | the oracle goal (E3's goal slot: distance and bearing through walls) | ~1 / ~1 / ~1 |
| P1 | raw normalised (x, y) | 0.5 / as I0 / ~1. Carries no cue, but makes the lateral offset readable, so it's also the test whether being told the position helps body memory |

E3's G2a/G2b are left out: the goal is behind the baffle and never seen before the choice, so they equal I0 for the decision. P2–P5 add nothing to P1 here, since position carries no cue.

7 conditions × {MLP, FS16, LSTM-BPTT16} × 5 seeds (100–104) = **105 runs**, about 3.5 h each (shaped L = 32 pilot runs took 3.4–3.7 h), so roughly 370 CPU-hours. GRU, FS4 and the other windows stay out: E2 already covers them, and FS16 is the one whose window the tellings cross. The backbones use the E2 learning rates (MLP and FS16 1e-4, LSTM 3e-4).

**Checks and output:** the E2 diagnostics on every seed (the swap and the reset sweep for the LSTM, the pose probe for all), so a C64 success can be attributed to memory and not to the body. Figure: success vs telling interval (1, 4, 16, 64, ∞ = I0) per backbone with a 0.5 chance line and a mark at 16 frames, plus G1 and P1 as separate points. H8 holds if the MLP falls to chance as soon as the interval exceeds 1, FS16 between 16 and 64, and the LSTM stays up throughout.

**Implementation (done Nov 11):**
1. `env.information.cue_info: none | reserved | every` with `cue_interval`: a 4-wide slot (one-hot of the cued room) on every `cue_interval`-th step of the episode, step 0 included, zeros otherwise. `reserved` keeps the slot at zeros, so I0, G1 and P1 have the input size of the C conditions. The cue slot has its own switch rather than following `reserve_info_slots`, so earlier runs keep their input size.
2. Storage suffix `_cue:<N>` (told every N steps, 0 = never), W&B tag `cue_info:`. With the goal slots the storage name reaches about 245 bytes of the 255 a folder name allows, so `run_names` now refuses names over 255 bytes up front (an LSTM + oracle smoke run hit the limit with the longer first spelling).
3. `scripts/e3_twin_rooms.sh` (`E3T_L=64` by default): 12 multiruns, the E2 diagnostics on every config, `seed_stats.py` with LSTM vs MLP per condition, and `paper_figures.py +figure.name=e3t` (success vs telling interval, plus `table_e3t.csv` with the diagnostics per condition).
4. Tests in `tests/test_experiment_features.py` (slot timing and width, storage names and conditions, the figure on fake seeds); smoke runs for MLP, FS16 and LSTM in every kind of condition, and the diagnostics on two of them.

**E3T result (105/105 runs, Nov 14, timestamp 20261112133519, no hidden failures; diagnostics on 1000 deterministic episodes per seed with the junction fix).** Seeds solved (success ≥ 0.9) of 5, success range in brackets, IQM success AUC with 95% CI below.

| Backbone | C1 | C4 | C16 | C64 | I0 | G1 | P1 |
|---|---|---|---|---|---|---|---|
| MLP | 5/5 [0.97–0.99] | 5/5 [0.91–0.99] | 0/5 [0.47–0.78] | 0/5 [0.48–0.66] | 0/5 [0.43–0.49] | 5/5 [1.00] | 0/5 [0.50–0.52] |
| AUC | 0.91 [0.85, 0.94] | 0.72 [0.66, 0.78] | 0.50 [0.44, 0.53] | 0.43 [0.42, 0.46] | 0.34 [0.27, 0.42] | 0.98 [0.97, 0.99] | 0.46 [0.42, 0.48] |
| FS16 | 5/5 [0.99–1.00] | 5/5 [0.99–1.00] | 4/5 (seed 104 never reaches the junction) | 4/5 (seed 101 at 0.50) | 0/5 [0.47–0.68] | 5/5 [0.98–1.00] | 2/5 [0.49–0.99] |
| AUC | 0.92 [0.88, 0.94] | 0.92 [0.87, 0.93] | 0.84 [0.25, 0.92] | 0.69 [0.53, 0.78] | 0.47 [0.44, 0.48] | 0.97 [0.96, 0.98] | 0.49 [0.47, 0.58] |
| LSTM-BPTT16 | 5/5 [0.98–1.00] | 5/5 [0.96–1.00] | 5/5 [0.98–0.99] | 5/5 [0.95–0.99] | 5/5 [0.97–0.99] | 5/5 [0.99–1.00] | 3/5 (0.87; seed 101 times out on every episode) |
| AUC | 0.90 [0.81, 0.95] | 0.90 [0.81, 0.93] | 0.83 [0.79, 0.88] | 0.83 [0.81, 0.87] | 0.78 [0.71, 0.84] | 0.98 [0.97, 0.98] | 0.78 [0.20, 0.90] |

Every seed reaches the junction except FS16 C16 seed 104 (0.00). LSTM vs MLP (AUC, Welch + Holm at α = 0.01): significant at I0 (+0.44) and C16 (+0.34), not at C1 (−0.01).

**H8 holds for the LSTM and the told goal; the MLP beats it at C4 by bridging the gaps with the body; C64 is confounded by when the telling lands (timing check below):**
- **MLP** solves told every 4th step, not only every step (H8 predicted chance at C4). The pose probe at C4 is 0.70–1.00: between tellings it keeps steering to the cued side, so the bit lives in its pose for the 3 blank steps (the same body memory as FS16 in E2). It falls to near chance at C16 (pose probe 0.70–0.94, so it still steers by the cue but loses it before the choice) and C64.
- **FS16** solves C64 on 4/5 seeds (H8 predicted chance), with pose probe 0.74–0.98 on the solvers. The timing check below shows this is not body memory: it reads the step-64 telling after the junction.
- **LSTM** solves every interval, as predicted. The swap shows which ones use memory: at C4, C16 and I0 the other cue's recurrent state sends it to the wrong room (0.00–0.23), so the recurrent state holds the cue between tellings. At C1 four of five seeds ignore the swap (0.96–1.00): told every step, they read the slot and don't remember. **At C64 three of five seeds also ignore it (0.97–0.99)**, so they see a telling after the swap point (corridor 50%). With a deterministic policy the agent can time its walk so a telling lands near the junction; the timing check below confirms it: only seeds 103 and 104 remember.
- **G1** (told the goal): every backbone solves, and the LSTM ignores the swap (0.89–1.00): it doesn't remember the cue when it's told the goal.
- **P1** (told the position): the MLP stays at chance, as predicted. FS16 solves 2/5 vs 0/5 at I0, weak support for "position makes the lateral offset readable". P1 costs the LSTM two seeds (one at 0.87, one times out on every episode), like the oracle goal did in E3's C_maze: an extra input that carries nothing for the task destabilises some LSTM seeds.

**C64 timing check (Nov 15, scratch script `c64_timing.py`, 1000 episodes per seed, three runs on the same episodes: normal, cue slot zeroed from the bend on, zeroed from corridor fraction 0.5 on).** At L = 32 the agents reach the junction 50–79 steps into the episode (median per seed), so the second telling (step 64) lands at the decision. C64 doesn't test memory as designed.

| Backbone, interval | Success | Blinded from the bend | Blinded from 50% | Junction step (median per seed) | Reading |
|---|---|---|---|---|---|
| LSTM, C4 | 0.96–1.00 | 0.89–1.00 | 0.92–1.00 | 61–79 | memory, 5/5 |
| LSTM, C16 | 0.98–1.00 | 0.97–1.00 | 0.98–1.00 | 63–71 | memory, 5/5 |
| LSTM, C64 | 0.95–0.99 | 0.50–0.51 (seeds 100–102), 0.99 / 0.95 (103, 104) | same | 60–73 | memory 2/5, late telling 3/5 |
| MLP, C4 | 0.91–0.99 | 0.42–0.50 | 0.36–0.50 | 54–59 | needs the tellings in the corridor |
| MLP, C16 | 0.47–0.78 | 0.07–0.51 | 0.10–0.50 | 53–60 | chance |
| MLP, C64 | 0.48–0.66 | 0.22–0.50 | 0.46–0.50 | 56–67 | chance |
| FS16, C16 (4 seeds) | 1.00 | 0.45–0.54 | 0.50–0.87 | 49–54 | needs the tellings in the corridor |
| FS16, C64 (4 solvers) | 0.99–1.00 | 0.42–0.50 | 0.42–0.50 | 50–59 | reads the step-64 telling after the junction (no telling after 50% in 98–100% of episodes) |

- The LSTM keeps the cue between tellings at C4 and C16; at C64 seeds 100–102 wait for the late telling (seed 100 reaches the junction at step ~60 and reads step 64 just after it), only 103 and 104 remember.
- The MLP's C4 success needs the tellings in the corridor: steering bridges the 3 blank steps, not the corridor.
- FS16's C64 success is the late telling, not body memory, although its pose still carries the cue at mid-corridor (the probe is correlational).
- Fix: a random telling phase per episode (offset uniform in 0…N−1) and a rerun of the 15 C64 runs, or E3T at L = 64–128 where step 64 falls inside the corridor.

**C64 with a random telling phase (implemented and launched Nov 15, launcher job 21013410, timestamp 20261115173643, 15 runs).** `env.information.cue_phase: start | random` (default `start`, the earlier behaviour): with `random` each episode's first telling falls at a uniform step in 0…cue_interval−1, then every cue_interval steps, so the last telling before the choice is 0–63 steps old. Storage suffix `_ph:rnd` (abbreviated: the LSTM's name is 251 of the 255 bytes a folder allows), W&B tag `cue_phase:`, E3T condition label `C64r`. `scripts/e3t_random_phase.sh`: MLP, FS16 and LSTM-BPTT16, seeds 100–104, E3T's settings, then the E2 diagnostics and `evaluate_metrics.py`; the other E3T conditions under timestamp 20261112133519 are the reference. The training junction latch keeps E3T's version so the 90 reference runs stay comparable. Read it with the timing check binned by the age of the last telling at the junction: a memoryless agent should succeed only when that age fits its window.

**C64r result (15/15 runs, Nov 16, all with auc.npy; diagnostics and timing check with 1000 episodes per seed).** Mean AUC, C64 fixed phase → random phase: MLP 0.44 → 0.39, FS16 0.67 → 0.68, LSTM 0.84 → 0.78. Median age of the last telling at the junction 24–32 steps (10–90%: 5–57).

| Backbone | Solved | Success | Blinded from the bend | Success by age of the last telling (0–3 / 4–15 / 16–31 / 32–63) | Diagnostics |
|---|---|---|---|---|---|
| MLP | 0/5 | 0.47–0.53 | 0.48–0.52 | 0.45–0.68 / 0.47–0.64 / 0.45–0.54 / 0.47–0.52 | pose probe 0.49–0.57 |
| FS16 | 5/5 | 0.95–1.00 | 0.94–1.00 | 0.92–1.00 / 0.99–1.00 / 0.99–1.00 / 0.91–1.00 | pose probe 0.96–1.00 |
| LSTM-BPTT16 | 5/5 | 0.97–0.99 | 0.97–0.99 | 0.95–1.00 / 0.96–0.99 / 0.98–1.00 / 0.97–0.99 | swap hidden_other 0.01–0.02, pose_other 0.97–0.99 |

- The LSTM remembers: success doesn't depend on any telling inside the corridor, and the recurrent-state swap flips the choice on every seed. That settles C64 for the LSTM (2/5 at the fixed phase were waiting for the step-64 telling).
- FS16 solves by body memory: success is the same blinded from the bend and when the last telling is 32–63 steps old, past its 16 frames, and the pose alone decodes the cue at 0.96–1.00. FS16 never found this when never told (I0 0/5) or at the fixed phase (late telling). A plausible reading, not tested: tellings at random points in the corridor reward turning any cue into a lateral offset, which the visual cue at the start then uses.
- The MLP stays at chance; only a telling 0–3 steps old lifts it a little (0.55–0.68 on 4 seeds).
- For H8: at a 64-step gap the LSTM remembers as predicted, the MLP fails as predicted, and FS16 beats its prediction through the body, like the MLP at C4.

**E3T at L = 64 (designed and launched Nov 17, `scripts/e3t_L64.sh`, launcher job 21239573, 60 runs).** At L = 32 FS16's body memory and the fixed telling phase both blur "told" vs "remembered". At L = 64, E2's FS16 never solves (pose probe at chance) and LSTM-BPTT256 solves 5/5, so this length separates the backbones. Conditions: I0 and C4r / C16r / C64r (random phase, as C64r above); backbones: MLP, FS16 and LSTM-BPTT256 (minibatch 4 envs, E2's equal-update setting; BPTT16 solves only 3/5 here); seeds 100–104; E3T's settings at 2L + 256 = 384 steps; then the E2 diagnostics, `evaluate_metrics.py` and `seed_stats.py` (FS16 and LSTM against the MLP per condition). C1, G1 and P1 are left out: at L = 32 they were at the ceiling (C1, G1) or answered (P1). Prediction for H8: the MLP at chance in every condition except possibly C4r; FS16 up at C4r, down from C16r on (a telling up to 15 steps old still sits in its window at C16r, so C16r is the open case); the LSTM up throughout.
- **Junction latch fixed for these runs** (`NavigationEnv.at_junction`, shared with the diagnostics): the training latch now also counts any point past the corridor's end, so corner-cutting episodes get Φ = 0 in the rooms. E2 and the L = 32 E3T runs were trained with the box-only latch; the shaping telescopes either way, so the optimal policy is the same. The I0 runs here therefore aren't identical to E2's L = 64 seeds (also the reserved slots), and the comparison stays within this sweep.
- **Storage names:** the LSTM-BPTT256 + cue name would be 256 bytes. Names over 255 bytes now use `gc:` / `ah:` for `grid_cell:` / `auxiliary_head:`, which `parse_storage_name` maps back. Every earlier folder keeps its name.

**E3T at L = 64 result (60/60 runs, Nov 18; launcher 21239573 COMPLETED after 19:51 h, every run with auc.npy, no hidden failures; E2 diagnostics and the timing check `c64_timing.py` with 1000 deterministic episodes per seed, stats `stats/20261117110027.json`).** Cells: solved seeds (success ≥ 0.9) [success range], then AUC IQM [95% CI].

| Backbone | C4r | C16r | C64r | I0 |
|---|---|---|---|---|
| MLP | 2/5 [0.66–0.91] | 0/5 [0.41–0.71] | 0/5 [0.46–0.50] | 0/5 [0.34–0.50] |
| AUC | 0.55 [0.44, 0.66] | 0.33 [0.25, 0.43] | 0.31 [0.28, 0.36] | 0.26 [0.21, 0.33] |
| FS16 | 5/5 [1.00] | 5/5 [1.00] | 1/5 [0.50–1.00] | 0/5 [0.49–0.51] |
| AUC | 0.79 [0.63, 0.86] | 0.80 [0.78, 0.82] | 0.44 [0.34, 0.52] | 0.41 [0.39, 0.43] |
| LSTM-BPTT256 | 5/5 [0.99–1.00] | 5/5 [0.99–1.00] | 5/5 [1.00] | 5/5 [0.98–1.00] |
| AUC | 0.89 [0.66, 0.93] | 0.81 [0.59, 0.92] | 0.88 [0.74, 0.91] | 0.89 [0.81, 0.92] |

Every seed reaches the junction (0.99–1.00). AUC, Welch + Holm at α = 0.01 per family of four:
- LSTM vs MLP: significant at C16r (+0.44), C64r (+0.54) and I0 (+0.61), not at C4r (+0.28, p_holm 0.013).
- FS16 vs MLP: significant at C16r (+0.46) and I0 (+0.15; both at chance, FS16 just reaches the 50% plateau sooner), not at C4r or C64r.
- LSTM vs FS16: significant at C64r (+0.42) and I0 (+0.47), not at C4r or C16r.

| Backbone, condition | Blinded from the bend | Blinded from 50% | Success by age of the last telling at the junction (0–3 / 4–15 / 16–31 / 32–63) | Other diagnostics | Reading |
|---|---|---|---|---|---|
| MLP, C4r | 0.25–0.50 | 0.22–0.51 | 0.71–0.92 / 0.54–0.88 / – / – | pose probe 0.95–1.00 | needs the tellings in the corridor, steering bridges the 3 blank steps |
| MLP, C16r / C64r | 0.35–0.52 / 0.47–0.50 | same | chance in every bin (one C16r seed at 0.57–0.72) | pose probe 0.46–1.00 / 0.45–0.58 | chance |
| FS16, C4r | 0.38–0.49 | 0.39–0.50 | 1.00 / 1.00 / – / – | pose probe 0.95–1.00 | window |
| FS16, C16r | 0.21–0.38 | 0.22–0.39 | 1.00 / 1.00 / 1.00 / – | pose probe 0.91–1.00 | window (a telling 16–31 steps old still works on ~6% of episodes: the choice is made a few steps before the junction box) |
| FS16, C64r | 0.32–0.51 | 0.43–0.78 | seed 100: 1.00 in every bin; others 0.41–1.00, mostly 0.50–0.73 at 32–63 | pose probe 0.63–0.77 | 1/5 holds a corridor telling for up to 63 steps through the body; the rest partly |
| LSTM, C4r / C16r / C64r / I0 | 0.98–1.00 at C4r–C64r (C4r seed 102: 0.49) | 0.99–1.00 | ≥ 0.98 in every bin | swap hidden_other 0.00–0.17, pose_other 0.99–1.00; reset at the junction drops 0.00–0.31 | memory, 20/20 |

- **H8 holds at L = 64, more cleanly than at L = 32.** The MLP is at chance from C16r on and only partly solves C4r (2/5) by steering between tellings inside the corridor. FS16 solves exactly while the last telling fits its 16 frames (C4r, C16r; blinded from the bend it falls to 0.21–0.49) and fails beyond (C64r 1/5, I0 0/5). The LSTM solves every condition, and the swap at mid-corridor sends it to the wrong room on all 20 seeds (success 0.00–0.17), so the cue is held in the recurrent state; blinding the corridor changes nothing.
- C16r, the open case, goes to the window: FS16 solves it, but only with tellings in the corridor.
- **FS16's L = 32 body memory doesn't reappear.** At L = 32 C64r it solved blinded from the bend (0.94–1.00) by turning the start cue into a lateral offset. At L = 64 no seed solves blinded from the bend. Seed 100 at C64r keeps a corridor telling up to 63 steps old through its pose (1.00 at age 32–63), but it still needs that telling (0.51 blinded from the bend).
- The blinded FS16 runs fall below chance (0.21–0.49): with the slot zeroed it leans to one room more often than the visual start cue would give. That is consistent with the zero slot reading as one of the two cues. Not tested.
- The LSTM's reset at the junction drops 0.00–0.31 (I0 mean 0.14), so part of the choice is already committed by pose on entering the junction, as in E2. The swap at mid-corridor is the clean memory test.
- Run cost per run (with early stopping): MLP 1:41–2:54 h, FS16 1:14–6:18 h, LSTM-BPTT256 2:07–4:24 h.

Launched Nov 12 with `E3T_L=32` (E2: LSTM-BPTT16 solves 2/5 seeds at L = 64), from `~/semproj-rl-comparison` on Euler:
`E3T_L=32 sbatch --job-name=e3t_launcher --time=3-00:00:00 --ntasks=1 --cpus-per-task=1 --mem-per-cpu=4G --output=/cluster/scratch/eazevedo/semproj/e3_twin_rooms/launcher_%j.out scripts/e3_twin_rooms.sh`

**E3T at L = 64 on the final seeds 1000–1009 (120 runs, Dec 7–8, Google Cloud).** The rerun the risks table asked for before claiming the headline (§8). Same configs as the L = 64 sweep above (`E3T_SEEDS="1000 … 1009" gcloud_scripts/e3t_L64.sh`, launcher 13950, timestamp 20261207210430, results in `/projects/active-grace-5160/results/semproj/e3_twin_rooms`, stats `stats/20261207210430.json`; the project disk is deleted on 10 Jan 2027). All 120 runs and 12 diagnostics jobs finished, no hidden failures. Cells: solved seeds (success ≥ 0.9, E2 diagnostics with 1000 deterministic episodes per seed), then AUC IQM [95% CI].

| Backbone | C4r | C16r | C64r | I0 |
|---|---|---|---|---|
| MLP | 5/10, 0.61 [0.50, 0.70] | 0/10 [0.49–0.57], 0.34 [0.30, 0.37] | 0/10 [0.36–0.53], 0.29 [0.23, 0.34] | 0/10 [0.42–0.51], 0.29 [0.25, 0.32] |
| FS16 | 10/10, 0.81 [0.75, 0.86] | 10/10, 0.77 [0.67, 0.83] | 5/10 [0.43–0.99], 0.46 [0.39, 0.52] | 0/10 [0.49–0.51], 0.34 [0.26, 0.38] |
| LSTM-BPTT256 | 10/10, 0.91 [0.84, 0.92] | 10/10, 0.89 [0.88, 0.91] | 9/10, 0.88 [0.71, 0.90] | 10/10, 0.85 [0.83, 0.89] |

- **H8 replicates on the final seeds.** LSTM − MLP AUC is significant in every condition (Welch + Holm, α = 0.01): C4r +0.27 (p_holm 3e-4; it missed at 5 seeds, 0.013), C16r +0.55, C64r +0.51, I0 +0.57. The swap at mid-corridor sends every solved LSTM seed to the wrong room (0.00–0.01), except one C4r seed (1.00), which re-reads the cue every 4 steps and needs no state.
- **Body memory is more common than on seeds 100–104.** The MLP solves C4r in 5/10 seeds (2/5 before), and FS16 solves C64r in 5/10 (1/5 before), so a corridor telling older than 16 frames is held through the pose in half the seeds. The pose probe and the age-binned timing check weren't run on these seeds.
- **LSTM C64r seed 1000 is a behaviour failure, not a memory one:** it reaches the junction in every episode and then times out in nearly all (success 0.00).
- **Not in the stats file:** FS16 vs MLP and LSTM vs FS16. `seed_stats.py +stats.vary=backbone` pairs configs that differ in the backbone alone, and FS16 also differs in frame stacking. They need a separate run.

### E4: Staged ablation of the remaining design choices ("perceive & act") — about 440 runs

This covers the rest of the project title (observation, action, reward, aux, capacity) without the full factorial.

**Themes** (each varied around the base config; the others stay fixed):

| Theme | Levels | # |
|---|---|---|
| A. Observation | encoder {MLP, CNN} × FOV {90°, 180°, 270°} | 6 |
| B. Action space | continuous (current) / discrete 3 actions / discrete 5 actions | 3 |
| C. Reward | time penalty only (current) / + collision penalty / γ 0.99 vs 0.999 | 3 |
| D. Aux losses | none / depth / loop closure / both, on the LSTM with distances masked; from Stage 2 also the unmasked LSTM ± loop closure | 4 (+2) |
| E. Capacity | width {16, 64, 256}; depth aux (masked) at {16, 64} = matched-parameter comparison; from Stage 2 also the masked MLP without aux at {16, 64}; added after Stage 1: hidden layers per module {1, 3} and 2 with a ReLU between modules | 5 (+2) (+3) |

Stage 1 ran 18 distinct configs (the baseline once); Stage 2 runs 23 (see "Stage 1 result"). Memory isn't a theme here: E2 and E3 decide it.

**Theme D is a replication of Mirowski et al. 2017**, which used the same depth and loop-closure auxiliary tasks in 3D DMLab mazes. Say so explicitly: "does Mirowski's aux-loss benefit transfer to 2D ray-cast agents, and only when depth is not already in the input?" That's an easy hook for reviewers. Theme E's matched-parameter points answer your 20.10 question of when an aux loss beats simply adding width.

**Extra protocol rules** (from the earlier report):
- **Probe panel:** 4 fixed configs (e.g. the best and worst encoders, and aux on/off) run on T_maze, C_maze and medium_maze no matter what is eliminated. Compute Kendall τ on these, not only on survivors. Survivors alone restrict the range and inflate τ.
- **Wildcards:** pick them with a reported RNG seed. If a wildcard beats the leader at the next tier, that theme's screening is reported as unreliable.
- **Early kill:** stop a run at 50% of its budget only if it has zero success in every room while the theme leader is above 0.5.
- **Re-baseline:** after Stage 1, each theme's leader becomes the default for the other themes (exceptions in "Stage 1 result").

**Stages** (moved to the hard tier after the E0 room probe: every easier room saturates under the base config):

| Stage | Rooms | Configs | Seeds | Runs | Rule |
|---|---|---|---|---|---|
| 1 Screen | C_maze, medium_maze | 18 (baseline once + 17 levels that differ from it; aux theme also runs depth + loop closure together) | 3 (0–2) | 108 | Keep the theme leader + every config whose IQM CI overlaps it, at most ⌈n/3⌉; + 1 random wildcard per theme; the baseline is always kept |
| 2 Confirm | medium_maze, hard_maze | 23 (11 around the new base, 11 aux / memory, CNN + LSTM, see "Stage 1 result") | 5 (100–104) | 230 | Same rule; check Kendall τ between stage-1 and stage-2 rankings, and reopen a theme if τ < 0.4 (heuristic) |
| 3 Final | medium_maze, hard_maze | best combined + baseline + leave-one-theme-out (~4) | 10 (1000–1009) | ~80 | Welch's t, α = 0.01, Holm correction; IQM + bootstrap CI + probability of improvement (rliable) |

**Stage 1 result (108 runs, seeds 0–2, screening only, AUC IQM [95% CI], wildcard RNG seed 0).** Baseline 0.73 [0.65, 0.75].

| Theme | Leader | Also kept | Wildcard | Dropped |
|---|---|---|---|---|
| Observation | CNN FOV 180°, 0.87 [0.80, 0.92] | CNN FOV 270°, 0.85 | MLP FOV 90°, 0.62 | CNN FOV 90° 0.84, MLP FOV 270° 0.83 (both over the cap, CIs overlap) |
| Action | continuous (baseline) | | discrete 3, 0.56 | discrete 5, 0.65 (over the cap, CI overlaps) |
| Reward | collision penalty 0.01, 0.86 [0.71, 0.90] | | γ 0.99, 0.72 | |
| Capacity | width 256, 0.81 [0.78, 0.83] | | width 16, 0.47 | |
| Aux (vs masked LSTM 0.12 [0.04, 0.17]) | depth + loop closure, 0.18 [0.17, 0.21] | | loop closure, 0.07 | depth, 0.11 |

The masked MLP points (depth + loop closure, width 64: 0.23, width 16: 0.18) had no matched reference in Stage 1, so their "capacity unmatched" ranking mixes the aux effect with the masking and isn't used: both widths stay, with their references, because they answer the aux-vs-width question.

**Depth levels (added after Stage 1).** Every earlier run has 2 hidden layers per module, so an MLP agent has 6 ReLU layers from input to action, and each module ends in a plain linear layer, so consecutive modules join with no nonlinearity. Stage 1's baseline also ran with 1 hidden layer per module (3 ReLU layers) and with 3 hidden layers per module plus a ReLU between modules (`module_output_activation=true`, 11 ReLU layers), on the same rooms and seeds (`scripts/e4_depth_screen.sh`, 12 runs). The 3-layer level changes depth and the junction activation together, so a control runs the usual 2 layers per module with that activation (`scripts/e4_depth_control.sh`, 6 runs, 8 ReLU layers). A level enters Stage 2's capacity theme only if its CI clears the baseline's.

**Depth result (126 runs, seeds 0–2, screening only, against the baseline's 0.73 [0.65, 0.75]).** 1 layer per module: 0.87 [0.79, 0.89], it clears the baseline and leads the capacity theme ahead of width 256; most of the gain is on medium_maze (0.74 vs 0.48). 2 layers with the junction ReLU: 0.77 [0.73, 0.80], overlaps the baseline. 3 layers with the junction ReLU: 0.68 [0.60, 0.72], overlaps the baseline but sits below the 2-layer control with no CI overlap, so the extra depth hurts and the activation doesn't explain it. Only the 1-layer level enters Stage 2, on the CNN base, where it has never run. The wildcards stay those of the 108-run analysis (`promotion/20261102095921_108runs.json`): bootstrap and wildcard draws share one RNG, so adding levels changes the draws of the 126-run analysis, and those aren't used.

Stage 2 base: **CNN encoder, FOV 180°, continuous, collision penalty 0.01, width 64**. Two departures from the re-baseline rule, both for cost. Width 256 stays a level of the capacity theme: on the CNN encoder it costs 1.8× per iteration (30 vs 17 s/it, Nov 4 timing jobs), and the two leaders never ran together, so this level also tests the combination. The aux, memory and BPTT configs stay on Stage 1's MLP encoder and reward: aux on/off are ranked against each other anyway, CNN + LSTM + aux takes twice as long (32 s/it, 13.4 s/it on the MLP encoder), and it keeps them comparable with Stage 1. Stage 1's baseline also stays, as the link between the stages and the MLP side of MLP vs LSTM. Kendall τ between stages can therefore only be computed per level name, not on identical configs, except for the aux, memory and Stage 1 baseline configs. Pass `+promotion.base.encoder=cnn +promotion.base.cpen=0.01` to `e4_promotion.py`.

**CNN + LSTM (added to Stage 2).** Stage 2's aux and memory configs stay on Stage 1's MLP encoder, so without this config the leading encoder and the recurrent backbone never run together, and Stage 3's "best combined" could only pair them untested. It runs at Stage 2's base settings with the LSTM's learning rate 3e-4 and BPTT 16 (`scripts/e4_cnn_lstm.sh`, 10 runs, same seeds, storage and timestamp). `e4_promotion.py` ranks it against the base in a "memory" block. It's a single config, so it tests the pairing but not the levels around it.

**CNN + LSTM + loop closure (added to Stage 2).** The same argument for aux: this config keeps Stage 3 from pairing the CNN + LSTM with loop closure untested, and at 32 s/it it's about 90 hours for 10 runs. Depth aux stays out, as its target is in the input when unmasked and the masked agent can't see the walls. CNN + LSTM is its matched reference (`scripts/e4_cnn_lstm_aux.sh`, 10 runs, same seeds, storage and timestamp), and it brings Stage 2 to 24 configs and 240 runs.

**Matched references (added after Stage 1).** Depth aux needs distances hidden from the policy, and in Stage 1 hiding them alone crippled the LSTM (interim AUC ≈ 0.11 on C_maze and medium_maze, against 0.96 / 0.81 unmasked in the E0 probe). So every aux-on level is ranked against the same config with the aux head off and the same masking, not against the unmasked baseline (`scripts/e4_promotion.py`). From Stage 2 the sweep adds those references: the masked MLP without aux at widths 16 and 64, and the unmasked LSTM with and without loop closure (loop closure needs no hidden target, so this tests it on an agent that can see distances). Keep a reference whenever one of its aux levels survives. Stage 1's capacity aux points ran depth + loop closure (loop_closure_coeff left at its default); from Stage 2 they are depth only, so they don't enter the Stage 1 → 2 Kendall τ.

**BPTT window (Stage 2 on).** The unmasked LSTM also runs at BPTT 64 and 256 next to the default 16, ranked against BPTT 16 (the "bptt" block of `e4_promotion.py`): 16 steps of gradient are short next to 4096-step episodes, and the LSTM scored 0.000 on hard_maze in the E0 probe. The only earlier BPTT sweep (W&B group `lstm_tbptt`, Sep 2026, 5 seeds per window) ran four_room with 512-step episodes, a fixed goal and the global colour place code, so memory wasn't needed there and it doesn't replace this ablation. There every window converged (early stop after 175–310 iterations); 128 and 256 reached a completion rate of 100% vs 92% for 16 and 64 (one seed below 65%) with shorter paths (NPL 1.50 vs 1.64–1.70), but learned slower (mean eval return over training 0.24 at 256 vs 0.60 at 16). E2 runs the same windows (16/64/256) on the twin rooms, where the memory horizon is set by *L*.

**Stage 2 result (240 runs, seeds 100–104, AUC IQM [95% CI], wildcard RNG seed 0).** Baseline (CNN + MLP) 0.84 [0.78, 0.87]. Kendall τ between the stages on medium_maze is 1.0 over the 6 configs that ran unchanged in both, so no theme reopens. Levels are matched by config, because labels are relative to each stage's base.

| Theme | Leader | Also kept | Wildcard | Dropped |
|---|---|---|---|---|
| Observation | baseline (CNN FOV 180°) | CNN FOV 270°, 0.80 | MLP encoder without collision penalty, 0.43 | MLP encoder 0.66, MLP FOV 90° 0.14 |
| Action | discrete 3, 0.94 [0.90, 0.96] | continuous (baseline) | | |
| Reward | collision penalty 0.01 (baseline) | | no penalty, 0.74 | γ 0.99, 0.83 (CI overlaps, over the cap) |
| Capacity | width 64 (baseline) | width 256, 0.81 | 1 layer per module, 0.77 | width 16, 0.41 |
| Memory (vs base) | baseline | | CNN + LSTM, 0.62 [0.44, 0.77] | |
| BPTT (fixed 64 envs per minibatch) | window 16, 0.09 | | window 64, 0.02 | window 256, 0.01 |
| Aux (vs matched reference) | no aux gain: every CI overlaps its reference on the MLP encoder | | | |

**CNN + LSTM + loop closure collapse.** It scored 0.01 [0.00, 0.09] against 0.62 for the same agent without the aux loss. This is a behaviour failure and shouldn't be read as "loop closure hurts memory". 9 of 10 runs stopped moving: mean speed command below 0.06, mean speed action around -2 and so clipped to 0, and already at iteration 100 in the seeds tracked over training (`hard_maze` 101). A stopped agent collects no reward and no loop labels, so the value and loop closure losses both go to about 0 and the policy can't recover. The stopped state is cheap: a collision costs 0.01, which is 41 steps of the 1/4096 time penalty. All 30 loop closure runs at collision penalty 0 sit on the MLP encoder and at most one per config ends with a dead value loss, but encoder and penalty change together there, so this doesn't separate the two. Gradient clipping isn't the cause: on a fresh agent the total norm is 0.30 against the limit of 0.5. The aux gradient is 7–9× the task gradient in the LSTM and encoder, though, so the shared features mostly follow the aux loss. Loop closure coefficient 1.0 was not tuned for this reward scale.

**Collapse test (`scripts/e4_aux_collapse.sh`, 6 runs, medium_maze, seeds 100–102, mean AUC).** Each change alone removes the collapse. Stage 2 at penalty 0.01 and coefficient 1.0 scores 0.15 (0.44 / 0.00 / 0.00). Penalty 0 at coefficient 1.0 scores 0.52 (0.72 / 0.56 / 0.28). Coefficient 0.1 at penalty 0.01 scores 0.60 (0.77 / 0.28 / 0.76), level with CNN + LSTM without aux on the same seeds (0.59). Every run of both arms reaches 0.90–1.00 eval success. So the stopping needs both the collision penalty and an aux loss that dominates the shared features. The paper reports it as that interaction, not as an effect of loop closure. At a coefficient that doesn't swamp the task loss, loop closure neither helps nor hurts the CNN + LSTM here. That's 3 seeds on one room, a diagnostic and not a result.

**Loop closure gradient routing (`scripts/e4_lc_routing.sh`, launched Nov 20, timestamp 20261120152216, 30 runs, medium_maze, CNN + LSTM, penalty 0.01, seeds 100–104).** The supervisor's rule is that loop closure should train the LSTM only. Mirowski et al. 2017 send it into the encoder too, and so did every earlier aux run (`reports/Loop closure auxiliary loss gradients.md`). `head.auxiliary_head.loop_closure_grad` now sets the routing:
- `full`: head + LSTM + encoder, the default and the earlier behaviour.
- `backbone`: head + LSTM, the same LSTM gradient as `full` but none on the encoder.
- `probe`: head only, on the detached LSTM output.

The actor and critic never get a loop closure gradient: they are sibling heads on the LSTM output. Results, as IQM [95% stratified bootstrap CI] over 5 seeds (`evaluate_metrics.py`'s `iqm_stats`). AUC is budget-padded; SPL and `rev` come from the best.pt metric runs (rescored Nov 22–23):

| Arm | AUC | SPL | rev | Notes |
|---|---|---|---|---|
| no aux | 0.70 [0.46, 0.89] | 0.46 [0.44, 0.49] | 0.034 [0.024, 0.058] | seeds 102–104 0.78–0.90; seeds 100/101 slow, 0.45 / 0.46 |
| full, coefficient 1.0 | 0.02 [0.00, 0.30] | 0.07 [0.00, 0.46] | 0.008 [0.000, 0.023] | 4/5 fail: AUC 0, 0, 0.04, 0.03, best.pt CR 0–12%. Seed 100 learned late (success 1.0 by eval 134, AUC 0.44) |
| full, coefficient 0.1 | 0.77 [0.44, 0.81] | 0.52 [0.46, 0.59] | 0.023 [0.003, 0.058] | seed 101 0.28 |
| backbone, coefficient 1.0 | 0.83 [0.75, 0.87] | 0.51 [0.44, 0.56] | 0.042 [0.008, 0.091] | 5/5 solve |
| backbone, coefficient 0.1 | 0.85 [0.68, 0.91] | 0.50 [0.48, 0.55] | 0.005 [0.003, 0.015] | |
| probe | 0.85 [0.79, 0.89] | 0.48 [0.41, 0.52] | 0.022 [0.005, 0.048] | |

What the runs show:
- **The encoder path causes the collapse.** At coefficient 1.0, full routing fails in 4 of 5 seeds, and blocking only the encoder path removes the failure in all 5 seeds, while the LSTM still gets the same aux gradient. So it is the aux loss reshaping the shared CNN features, not aux dominance inside the LSTM. This was the open question of the report.
- **Loop closure doesn't help.** No aux arm beats no aux; every CI overlaps it, on AUC, SPL and `rev`. The memory agents walk little of their path twice whatever the routing (`rev` IQM 0.005–0.042 against 0.034 without aux). Their NPL (3.2–4.2) is high because the agents wander before finding the goal, not because they loop. Full 1.0's low NPL (1.6) and high nDTW come from its few successes, most likely spawns close to the goal (not checked). DTW, nDTW and NPL only score goal-reaching episodes, so compare them at similar CR.
- **The cross-check holds.** Full routing at 0.1 gives 0.77 / 0.28 / 0.76 on seeds 100–102, the same as the collapse test's 0.77 / 0.28 / 0.76. Full routing at 1.0 (4/5 failed) is in line with Stage 2's 9/10 stopped runs.

Caveats:
- **9 runs were killed.** A home `Disk quota exceeded` on Euler at 07:39 on Nov 21 killed every run still going: all 5 of full 1.0, no-aux seeds 100–101, and seed 101 of full 0.1 and backbone 0.1. The final `evaluate_metrics.py` failed the same way. All 9 were rerun from scratch at the same storage and timestamp (`scripts/e4_lc_routing_rerun.sh`, launcher job 21857763, Nov 21). The table uses the reruns' `auc.npy`. The estimate rebuilt earlier from the killed runs' W&B curves held, with every IQM within 0.02 of the estimate, except for full 1.0 seed 100. That run was at 0 success when it was killed, and in the rerun it learned late. The zero-speed fractions (0.89–1.00) were measured on the killed runs.
- **The arms ran on two code versions.** Jobs that started after another session's E5/E6 sync to Euler on Nov 20 ran the newer code, which keeps defaults unchanged.
- **Not pre-registered.** This is an exploratory ablation, reported as such.

**Stage 3 configs (frozen Nov 16, before launch; `scripts/e4_stage3.sh`, seeds 1000–1009, medium_maze + hard_maze, 100 runs).** Only the action theme's leader (discrete 3) differs from Stage 2's base. The encoder (CNN), reward (collision penalty 0.01), capacity (width 64), FOV (180°) and memory (MLP backbone) leaders are the base itself, and no aux level beat its reference. So "leave one theme out" reverts a theme to Stage 1's value, and the capacity, FOV, memory and aux themes have nothing to leave out.

| Config | Encoder | Action | Collision penalty | Role |
|---|---|---|---|---|
| best | CNN | discrete 3 | 0.01 | best combined (= Stage 2's discrete 3 config) |
| −action | CNN | continuous | 0.01 | leave out action (= Stage 2's base) |
| −encoder | MLP | discrete 3 | 0.01 | leave out encoder |
| −reward | CNN | discrete 3 | 0.0 | leave out reward |
| baseline | MLP | continuous | 0.0 | Stage 1's base |

All at FOV 180°, width 64, MLP backbone, lr 1e-4, γ 0.999, 4096-step episodes, colour off, random goal. Test: best against each other config per room, Welch's t at α = 0.01 with Holm correction over the 4 comparisons × 2 rooms; IQM + stratified-bootstrap CI and probability of improvement alongside.

**Stage 3 result (100/100 runs, Nov 17, timestamp 20261116094617, launcher 21066186, no hidden failures).** Success AUC per seed (1000–1009); IQM with 95% bootstrap CI over seeds; difference of means, P(best > other) and Holm-adjusted Welch p of best against each config (8 comparisons; * = below 0.01).

| Config | medium_maze IQM | best − it | P(best >) | Holm p | hard_maze IQM | best − it | P(best >) | Holm p |
|---|---|---|---|---|---|---|---|---|
| best | 0.96 [0.93, 0.98] | | | | 0.90 [0.87, 0.93] | | | |
| −action | 0.88 [0.79, 0.92] | +0.10 | 0.89 | 0.054 | 0.71 [0.59, 0.79] | +0.22 | 0.99 | 0.0085 * |
| −encoder | 0.83 [0.77, 0.87] | +0.13 | 0.96 | 0.0007 * | 0.80 [0.65, 0.85] | +0.17 | 0.90 | 0.13 |
| −reward | 0.89 [0.76, 0.93] | +0.12 | 0.87 | 0.13 | 0.76 [0.43, 0.89] | +0.24 | 0.78 | 0.13 |
| baseline | 0.60 [0.51, 0.68] | +0.36 | 1.00 | < 0.001 * | 0.38 [0.21, 0.52] | +0.54 | 1.00 | < 0.001 * |

- Best combined beats Stage 1's baseline in both rooms (+0.36 and +0.54 AUC), the CNN encoder on medium_maze and discrete actions on hard_maze; 4 of 8 tests pass at α = 0.01.
- Best has the highest mean AUC in every comparison and the tightest seeds (0.83–0.98 in both rooms). The 4 non-significant tests come from seed failures in the leave-one-out configs: −reward has seeds at 0.36 (medium) and 0.12 / 0.10 (hard), −encoder one at 0.09 (hard), −action one at 0.31 (hard). Their IQMs sit closer to best's than their means. Read: the encoder, the collision penalty and discrete actions mostly make training reliable across seeds, and the size of their gain on the typical seed differs by room.
- Final eval success (CR): best 98.4 / 96.1%, baseline 80.2 / 68.2%; SPL 0.56 / 0.40 vs 0.31 / 0.22.
- Reported as tested: no seeds are added to rescue the borderline comparisons, since adding seeds after seeing the p-values breaks α = 0.01.
- H6: best is first and the baseline last in both rooms; the three leave-one-out configs change order between the rooms. C_maze didn't run at the final seeds, so the three-tier τ uses Stage 1 for the easy room.

All stages use 4096-step episodes and gamma 0.999. Stages 1 and 2 share medium_maze, so the Kendall τ between their rankings measures seed stability there plus the change of the second room (C_maze → hard_maze). The "by tier" result (H6) compares rankings across the three rooms C_maze < medium_maze < hard_maze.

**Output:** Figure 2 (right), effect of each theme with confidence intervals by tier, and the τ between tiers (H6). The "how few parameters" and "aux vs width" results come from Theme E.

### E5: Observation encodings ("perceive", how it is seen) — about 90 runs (proposed Nov 20; Stage 0 done Nov 22)

**Status (Nov 20).** The supervisor asked for it (point 4, "Fourier transform on the observation"). Implemented as `observation.distance_encoding` (`kind` none / sinusoid / rff / linear, `bands`, `min_wavelength` 0.05, `max_wavelength` 2.0, `sigma`, `seed`) in `models/embeddings/ray_encoding.py`. It is applied inside the embedding after `masked_channels`, so the env and the buffers keep 7 channels. Storage suffix `_denc:sin8` / `rff8s2` / `lin8`, only when on. The hit-point grid code (H10) isn't implemented yet. Stage 0 was launched with 6 conditions instead of 4 (`scripts/e5_encodings_pilot.sh`, 12 runs; relaunched Nov 21 as launcher job 21858507 after the Nov 20 launch, job 21684983, died on the full scratch): raw, linear lift 8, sinusoid 4 and 8, RFF 8 at σ 2 and 8. The two controls are there because no MLP-encoder run of these exact settings exists at seeds 0–1. Every run is also scored zero-shot on C_maze, hard_maze and the held-out procedural mazes (E6's `env.transfer.rooms`), which is the held-out-floorplan measurement below.

**Stage 0 results (Nov 22, seeds 0–1, screening only).** MLP encoder + MLP backbone on medium_maze (timestamp 20261121_183613). Mean over the 2 seeds, CR in %. Held-out is the mean CR over the 8 held-out procedural mazes. Transfer runs at 4096 steps with the training sensor.

| Encoding | AUC | CR medium_maze | SPL medium_maze | CR held-out mazes | SPL held-out | CR C_maze | CR hard_maze |
|---|---|---|---|---|---|---|---|
| raw | 0.759 ± 0.074 | 96.0 | 0.48 | 94.6 | 0.51 | 99.0 | 56.5 |
| linear lift 8 | 0.519 ± 0.017 | 75.5 | 0.33 | 91.6 | 0.41 | 93.0 | 32.0 |
| sinusoid 4 | **0.873 ± 0.036** | 100.0 | 0.40 | 94.8 | 0.40 | 88.5 | 76.5 |
| sinusoid 8 | 0.769 ± 0.051 | 99.5 | 0.39 | 94.2 | 0.45 | 100.0 | 84.0 |
| RFF 8, σ 2 | 0.778 ± 0.003 | 99.0 | 0.51 | 94.4 | 0.47 | 99.0 | 66.5 |
| RFF 8, σ 8 | 0.742 ± 0.074 | 97.5 | 0.37 | 88.4 | 0.35 | 98.5 | 43.0 |

- **Sinusoid 4 goes to Stage 1 as "best sinusoid".** It is the only encoding above raw at two seeds (+0.11 AUC). Sinusoid 8 and both RFF widths are within raw's seed spread.
- **The gain isn't extra channels.** The learned linear lift to the same 8 channels is the worst arm (0.52), so whatever sinusoid 4 adds comes from the basis.
- **The held-out mazes don't separate the encodings** (88–95% everywhere): they are near ceiling, see E6. hard_maze does. Both sinusoids transfer to it better than raw (77 / 84 vs 57%, seed SE 4–8 points), which H9 didn't predict. Stage 1 trains in hard_maze, so it should score transfer to medium_maze and C_maze to keep this measurement.
- **Sinusoids reach the goal more often, by longer paths.** SPL is 0.39–0.40 against raw's 0.48 in medium_maze, and 0.40–0.45 against 0.51 in the held-out mazes.

Two screening seeds, not a result.

E1 varied *what* the agent perceives (colour place code, FOV). E5 varies *how*: the same rays in another basis, and as a control, the rays' hit points as a world-frame grid code. Literature check: `reports/Observation encodings for RL navigation.md`.

**Why it's open.** Banino et al. 2018 and the spatial-semantic-pointer RL papers (Komer 2020, Bartlett 2022/2023, EDEN 2025) grid-code the agent's *own* position, and the goal's; vision only corrects the self-position code. No RL paper feeds sinusoidal, grid or SSP codes of ray distances or hit points into a policy. The closest precedent, SSP-SLAM (Dumont et al. 2023), builds the allocentric landmark code for mapping, not control. Fourier input features in RL (Yang 2022, Li & Pathak 2021) help mostly through the *critic* in off-policy SAC; Li & Pathak's PPO runs showed no consistent gain. Our PPO agent feeds one trunk output to both heads (`evaluate_actions`, `algorithms/ppo.py`), so a critic-only encoding needs a separate critic trunk.

**Two kinds of encoding, kept apart in every figure:**
- *Information-preserving* (egocentric): each ray's distance (channel 3) re-encoded as K log-spaced sinusoid bands plus the raw value (Gyenes et al. 2026 style: λ_max ≥ 2 × the maximum normalised distance, λ_min about a door width relative to the ray range), or as Gaussian random Fourier features of the same width. Memory length is a property of the observation stream (Ni et al. 2023), so this can't change the task's memory demand; any effect is learnability.
- *Information-adding* (allocentric): a grid code (the E3 P3 code) of each hit point's world coordinates. Together with the distances and fixed ray angles it encodes the agent's position, so it is "being told the position" passed through perception. The Perlin colour is a 3-channel, low-frequency version of the same thing, and it didn't matter in E1.
- *Control:* a learned linear 1×1 lift of the distance to the same 2K channels, which separates "more input channels" from "sinusoidal basis".

| Stage | Question | Conditions | Seeds | Runs |
|---|---|---|---|---|
| 0 Pilot | Which bands to carry forward | medium_maze, MLP encoder + MLP backbone; sinusoids K ∈ {4, 8}, RFF σ ∈ {low, high} | 0–1 (screening) | 8 |
| 1 Learning speed | Does a change of basis speed up learning where perception limits it? | hard_maze, E4 Stage 2 base settings (continuous, collision penalty 0.01, width 64); {raw, linear lift, best sinusoid, hit-point grid code} × {MLP, CNN encoder}, MLP backbone; raw rerun at the same commit | 100–104 | 40 |
| 2 Memory horizon (H9) | Does any encoding move the BPTT-set horizon? | twin rooms L = 64 (LSTM-BPTT16 at 3/5, its transition; FS16 at chance), E2 settings; {raw, best sinusoid, hit-point grid code} × {LSTM-BPTT16, FS16} | 100–104 | 30 |
| 2b External memory (H10) | Does a precise position code let a memoryless agent store the cue in its pose? | same room and encodings, MLP backbone | 100–102 | 9 |

**Measurements:** success AUC IQM with bootstrap CIs (primary), value loss and explained variance (the mechanism the literature points to), success on held-out floorplans from the saved checkpoints (where lidar encodings showed their effects in NavRep), the E2 diagnostics on every twin-room seed, and a linear probe decoding the agent's xy from the encoder features under raw vs hit-point code, which measures the position leak instead of asserting it. Optional: the hit-point code with a random world-frame offset and rotation per episode, and a critic-only arm with a separate critic trunk (5–10 runs).

**Predictions (pre-register before Stage 1):** H9 sinusoids at most a small AUC gain in Stage 1, mostly for the MLP encoder, and an unchanged horizon in Stage 2. H10 hit-point code ≈ raw in Stage 1 (like E3's position slots), unchanged horizon in Stage 2, MLP at chance in 2b unless the probe and pose diagnostics show stored cues. A flat horizon across encodings supports the paper's main claim that the BPTT window, not the input format, sets the memory horizon.

**Implementation:** the distance encodings and the lift go in the ray embeddings (`models/embeddings/simple.py`, `frame_stack.py`), so env and buffers stay unchanged. The hit-point code goes in the env (hit points exist only there), reusing `NavigationEnv.grid_code` on (E, R, 2) and growing `ray_encoding`, so `ray_dim` and the buffers follow. New knobs need defaults that reproduce today's behaviour, a storage suffix in `variant_name` and W&B tags. Cut order if slots run short: Stage 1's hit-point arm first (E3 and E1 already predict it), then Stage 2b.

**Timing:** to make the mid-December figure freeze, launch the Stage 0 pilot by about Nov 26 and Stages 1–2 by early December. Otherwise E5 goes to the semester report.

### E6: Transfer to unseen layouts, told the goal or not — 50 runs + evaluation of E3's checkpoints (supervisor, Nov 20; done Nov 22)

The supervisor's points 2 ("transfer environment test") and 3 ("transfer with and without goal encoding"). It replaces the stretch item "held-out layouts". Every agent so far trained and was scored in one room, so none of the results says whether a policy learned to navigate or learned that room.

**What a room changes about the observation.** With `range_type: diagonal` a normalised distance is a fraction of *that* room's diagonal, so moving an agent to a room of another size rescales every distance and the goal distance of the information slots. Transfer therefore always runs with the training sensor: `range_type: fixed` at `max_range` world units (the training room's diagonal for runs trained with the old setting). Colour stays off, so the Perlin place code (E1) can't carry a room's identity. Starts and goals are random in the targets.

**Implementation.**
- `env.room_set`: a glob of room JSONs, one layout per env, redrawn every episode. Walls are padded to the longest layout with a validity mask in `RayCast.set_walls`, and each layout has its own spawn sampler and goals.
- `env.transfer.rooms` / `max_steps`: train.py scores best.pt zero-shot in each target into `eval_metrics/.../seed_<s>/transfer/<room>/{cr,spl}_values.npy` (`utils/transfer.py`, one batch of 10 × 10 episodes, seeded per target).
- `scripts/transfer_eval.py`: the same for a finished sweep's checkpoints, plus `--summary` for the table.
- `scripts/generate_mazes.py`: 6 × 4-cell braided mazes (600 × 400 units). 16 training layouts (seeds 0–15) and 8 held-out ones (seeds from 1000, duplicates of training layouts skipped) in `rooms/procgen/`.
- Tests: `tests/test_transfer_and_encodings.py`. Every env of a several-layout env sees exactly what a one-room env of its layout sees.

| Tier | Question | Conditions | Seeds | Runs |
|---|---|---|---|---|
| 1 Zero-shot from one room | Does a policy trained in one hand-made room work elsewhere, told the goal or not? | E3's checkpoints (four_room, C_maze; all 9 information conditions × MLP / LSTM), scored on four_room, C_maze, medium_maze, hard_maze, cross_room and the 8 held-out mazes | 100–104 | 0 new (180 checkpoints, `scripts/e6_transfer_eval.sh`, 12 shards, jobs 21858511–22, summary 21858524 (Nov 21 relaunch)) |
| 2 Layout diversity × goal told | Does training on many layouts transfer, and does telling the goal change that? | trained on 16 mazes {nothing, goal vector (oracle), grid codes of agent + goal} or on 1 maze {nothing, goal vector}, × {MLP, LSTM} | 100–104 | 50 (`scripts/e6_transfer.sh`, launcher job 21858508 (Nov 21 relaunch)) |

Tier 2 settings are as E3 (random goals, colour off, `reserve_info_slots`, goal radius 16, γ 0.999, learning rates 1e-4 / 3e-4). Episodes are 2048 steps in training and 4096 in the targets. The fixed range is 1000 units, larger than every maze's diagonal (721) and about C_maze's (943).

**Measurements:** CR and SPL per target, with the training room or set as the in-distribution reference. Transfer gap = in-distribution CR − held-out CR, by condition. The hand-made rooms are out of distribution in size and corridor width, and the held-out mazes are in distribution.

**First look (Nov 20, one seed, timing check only).** C_maze LSTM seed 100: told nothing scores 100 / 100 / 97% CR on C_maze / four_room / held-out maze 0; with the goal vector, 90 / 99 / 78%. So a random-goal agent that wasn't told the goal already searches in a way that carries over, and the goal-vector agent loses more in the new maze, as H12's counter-argument predicts. One seed, not a result.

**Relaunch (Nov 21).** Scratch hit its 2.70 TB hard quota on Nov 20–21 (other projects' data, semproj itself is 19 GB): the E5, E6 and E7 launchers died before submitting, and 5 tier-1 shards and the summary failed, leaving 5 empty result files. `scripts/transfer_eval.py` now redoes unreadable results and skips finished ones. Everything was relaunched on Nov 21 on the uv venv `~/venvs/semproj` (miniforge3 removed; every `scripts/*.sh` switched, pinned by `requirements.txt`), after a 2-iteration submitit test of MLP and LSTM on the maze set with the distance encoding and transfer scoring: E5 21858507, E6 21858508, E7 21858510, tier-1 shards 21858511–22 and summary 21858524.

**Results (Nov 22, seeds 100–104).** Both tiers are complete: tier 2 has 50 of 50 runs (timestamp 20261121_183614), tier 1 has 180 checkpoints × 13 targets (`e3_information/transfer_20261110205630.csv`). CR is in %, the mean over 5 seeds. Held-out is the mean over the 8 held-out mazes. The seed SE is 0.2–5 points on a held-out maze (8–13 for the one-maze LSTM told the goal vector) and 3–15 points in medium_maze and hard_maze.

*Tier 2, trained on the mazes.* "Grid codes" means the agent and goal grid codes (`pinfo=grid`, `goal_grid`).

| Trained on | Backbone | Told | AUC | CR train | CR held-out | SPL held-out | four_room | C_maze | medium_maze | hard_maze |
|---|---|---|---|---|---|---|---|---|---|---|
| 16 mazes | MLP | nothing | 0.939 | 97.0 | 98.4 | 0.48 | 97.6 | 100.0 | 69.4 | 62.4 |
| 16 mazes | MLP | goal vector | 0.922 | 97.6 | 96.6 | 0.57 | 99.8 | 99.8 | 61.0 | 55.6 |
| 16 mazes | MLP | grid codes | 0.944 | 97.0 | 96.3 | 0.48 | 97.4 | 99.0 | 64.0 | 60.2 |
| 16 mazes | LSTM | nothing | 0.917 | 96.8 | 98.3 | 0.44 | 99.4 | 94.8 | 79.2 | 56.0 |
| 16 mazes | LSTM | goal vector | 0.811 | 98.6 | 96.2 | 0.52 | 100.0 | 96.0 | 58.6 | 43.2 |
| 16 mazes | LSTM | grid codes | 0.907 | 99.0 | 99.1 | 0.44 | 99.8 | 97.8 | 74.6 | 63.6 |
| 1 maze | MLP | nothing | 0.949 | 99.2 | 96.6 | 0.50 | 100.0 | 100.0 | 56.0 | 40.6 |
| 1 maze | MLP | goal vector | 0.968 | 100.0 | 94.8 | 0.55 | 100.0 | 98.4 | 60.0 | 60.6 |
| 1 maze | LSTM | nothing | 0.959 | 98.4 | 99.0 | 0.44 | 99.6 | 99.8 | 78.0 | 54.6 |
| 1 maze | LSTM | goal vector | 0.667 ± 0.131 | 89.2 | 82.4 | 0.47 | 96.8 | 80.8 | 45.4 | 46.6 |

*Tier 1, trained in one hand-made room (E3's checkpoints).* CR in the held-out mazes:

| Trained in | Backbone | nothing | goal vector | last seen, updated | last seen, frozen | xy | grid | noisy grid | RFF | grid + goal grid |
|---|---|---|---|---|---|---|---|---|---|---|
| C_maze | MLP | 95.9 | 91.3 | 97.1 | 96.0 | 92.0 | 90.7 | 97.8 | 91.1 | 90.6 |
| C_maze | LSTM | 96.9 | 69.8 | 95.9 | 86.0 | 87.3 | 97.1 | 88.2 | 85.5 | 90.5 |
| four_room | MLP | 68.7 | 49.9 | 64.0 | 78.2 | 64.1 | 67.6 | 80.1 | 70.8 | 72.8 |
| four_room | LSTM | 77.4 | 53.6 | 59.1 | 77.0 | 82.4 | 66.0 | 97.1 | 60.5 | 65.0 |

**Reading.**
- **H11 fails in its stated form.** One maze is enough to transfer to the held-out mazes: 96.6 / 99.0% for MLP / LSTM told nothing. The held-out mazes come from the same generator at the same size, so they are close to in-distribution and near ceiling. Layout diversity helps only the MLP, and only in the larger hand-made mazes: medium_maze 69 vs 56%, hard_maze 62 vs 41% (SE up to 14). The LSTM told nothing gains nothing from 16 layouts (79 / 56 vs 78 / 55%).
- **The training room matters more than anything the agent is told.** From C_maze, agents reach 86–98% in the held-out mazes (70% for the LSTM told the goal vector). From four_room, they reach 50–97%, mostly 60–80%. four_room is open and its goal is often in view, so it teaches little maze search. Both rooms reach 80–100% in their own room. hard_maze is near the floor from four_room (15–31%, 58% for the noisy-grid LSTM) and at 21–60% from C_maze.
- **The goal vector buys path length and costs transfer (H12's counter-argument).**
  - It has the highest SPL in every tier-2 row (0.47–0.57 in the held-out mazes, against 0.44–0.50), so when it succeeds it takes the direct path.
  - In medium_maze and hard_maze it lowers CR in 6 of 8 tier-2 comparisons. The exception is the one-maze MLP: 60 / 61% against 56 / 41%.
  - In tier 1 it is the worst condition in 3 of 4 rows, 5–27 points below told nothing in the held-out mazes. In the fourth row (C_maze MLP) it is within a point of the grid codes. It is also worst in medium_maze, for example C_maze LSTM 43 vs 67%.
  - A policy that learned to follow a vector that points through walls gets stuck behind walls in a new layout. The LSTM is hit hardest. On one maze it learns slowly (AUC 0.667 ± 0.131) and transfers worst (82% in the held-out mazes). 16 layouts repair the held-out mazes (96%) but not the hand-made ones (59 / 43% against 79 / 56% told nothing).
- **Telling the position doesn't help transfer.** The grid codes of agent and goal are within 8 points of told nothing in tier 2, in both directions. In tier 1, xy, grid and RFF are mostly at or below told nothing, in line with E3's in-room result. The largest gain is +5 points, for xy with the four_room LSTM.
- **The outlier is the noisy grid.** It is the best condition in 3 of 4 tier-1 rows. four_room LSTM reaches 97.1 vs 77.4% (per-maze SE ≤ 3) and hard_maze 58 vs 29%. Unexplained. One reading is that the noise keeps the policy from memorising the training room's coordinates. It needs its own check before it goes in the paper.

**Why the goal vector hurts (Nov 23, no new training).** `scripts/goal_vector_diagnostics.py` (`.sh` for the jobs) rolls out every goal-told checkpoint of E6 tier 2 and E3 in its training room, medium_maze, hard_maze and 4 held-out mazes, 100 episodes each at 4096 steps. It runs each agent twice: told, and with the goal slot zeroed, which is the input an agent told nothing sees. Each failed episode is described by:
- stuck: it moved less than 50 units in its last 512 steps;
- blocked: a wall lies between where it ended and the goal;
- facing: the mean cosine of the goal bearing over the last 512 steps;
- coverage: the share of 50-unit cells it visited.

Tables are in `<sweep>/goal_diagnostics_<timestamp>/` and in W&B (group `report_nov19`, section E6).
- **The failure is homing.** Goal-told agents fail after less search, and most of them end pressed against a wall, facing the goal.
  - Blocked is 0.8–1.0 for every agent in the mazes, told or not, so it doesn't separate the conditions.
  - The consistent signal is coverage. In medium_maze, failed episodes of goal-told agents visit 5–18% of the maze, against 12–46% for the same backbone and room told nothing (in every one of the 8 pairs).
  - Stuck and facing separate the LSTMs and everything trained in four_room or C_maze. Goal-told agents in medium_maze have stuck 0.28–0.86 and facing 0.11–0.50, against stuck 0.01–0.37 and facing 0.01–0.16 told nothing. The exception is E6's MLP told the goal vector: stuck 0.07 / 0.23 and facing 0.02 / 0.09, so it fails by short search, not pressed against a wall.
  - The one-maze LSTM told the goal vector, in medium_maze, has stuck 0.52 and facing 0.25. Its failed episodes cover 15% of the maze against 46% for the LSTM told nothing. In its own training maze, every failure (12%) ends stuck with facing 0.55.
  - So the vector gives a shortcut (turn toward the goal, walk) that works wherever the straight line is mostly open, and the policy stops searching where it isn't.
- **From the open four_room, the vector misleads.** Zeroing the goal slot at test time raises held-out CR from 51 to 82% for the MLP (every seed, +19 to +46 points) and from 54.5 to 66.5% for the LSTM (3 of 5 seeds gain 13–31 points). The agent's own search is better than its homing. This is the H12 counter-argument in its plain form.
- **In mazes, the LSTM's loss is a training failure of some seeds, not of the condition.**
  - One maze, LSTM told the goal vector: seeds 100 and 102 learn (AUC 0.94 / 0.96) and transfer like the LSTM told nothing (99–100% held-out). Seeds 101, 103 and 104 stall (AUC 0.47 / 0.29 / 0.67) and transfer worst (87 / 50 / 79%). Seed 103 reaches 48% in its own maze.
  - Every seed of the LSTM told nothing reaches AUC 0.92–0.98.
  - E3's C_maze LSTM told the goal vector shows the same: AUC 0.08–0.82, and its two weakest seeds (0.08 / 0.21) transfer worst (51 / 56%). Here even the good seeds stay below told nothing (85–86 vs 97%).
  - The MLP told the goal vector doesn't stall (one-maze AUC 0.968). So the mean of 82% in the tier-2 table mixes healthy and stalled seeds.
- **Even the healthy seeds lean on the vector where the detours are long.** In medium_maze, zeroing the slot raises seeds 100 / 102 from 67 / 74% to 88 / 88%. In the held-out mazes it changes them by 1–2 points. They learned to search, but the vector overrides the search once the goal is close in a straight line and far by path.
- **Not explained yet: why some LSTM seeds stall.**
  - The likely candidate is the easy local optimum above, met early, when the entropy is still high enough to find it and the LSTM's learning rate (3e-4, against 1e-4 for the MLP) is high enough to lock it in. The learning rate is a confound of every MLP / LSTM comparison here.
  - **Check (Nov 23, `scripts/e6_goal_lr.sh`, launcher job 22028255, timestamp 20261123_175830, storage name `lr:0.0001`):** the one-maze LSTM told the goal vector at lr 1e-4, seeds 100–104, scored like the 3e-4 runs (timestamp 20261121_183614).
    - No seed stalls any more: AUC 0.60 / 0.82 / 0.73 / 0.85 / 0.86 (mean 0.77), against 0.94 / 0.47 / 0.96 / 0.29 / 0.67 (0.67) at 3e-4. Held-out CR is 90–94% for every seed, against 47–100%.
    - But none learns as well as the healthy 3e-4 seeds, and the transfer cost stays. Mean CR at 1e-4 / 3e-4 told / 3e-4 told nothing: held-out 91.2 / 82.4 / 99.0, medium_maze 51.4 / 45.4 / 78.0, hard_maze 50.8 / 46.6 / 54.6, loop-free tier 42.0 / 41.1 / 69.5. The MLP told the goal vector (also lr 1e-4): 94.8, 60.0, 60.6, 57.7.
    - **Reading:** the lr explains the stalls (the seed-to-seed spread), not the cost. At an lr where it trains reliably, the LSTM told the goal vector still transfers 8 points worse on the held-out mazes and 27–28 points worse in medium_maze and on the loop-free tier (4 in hard_maze) than the LSTM told nothing. The claim stays "the goal vector costs transfer", with the stalls as a second, lr-dependent effect.
    - Not matched yet: the LSTM told nothing ran at 3e-4 only. Its five seeds are all healthy (AUC 0.92–0.98), so a 1e-4 run would at best learn as well, not better, but the lr is still a confound of the LSTM numbers above. A 5-run `ginfo=none` check at 1e-4 would close it.
  - A one-seed smoke test on Nov 22 (zeroing raised one held-out maze from 62 to 100%) was not representative.

**Harder held-out tier (Nov 23).** The 6 × 4 held-out mazes sit near ceiling, so they can't measure H11.
- **Calibration** (seed 100, two mazes per shape, five E6 checkpoints, `generate_mazes.py --cells/--loops/--cell`):
  - The braided 12 × 5 mazes and the narrow braided 15 × 6 mazes stay at 70–100% for most checkpoints.
  - Only the loop-free mazes with 80-unit corridors (15 × 6 cells, 1200 × 480) spread the conditions: 89% for the 16-maze MLP, 64% for the 16-maze LSTM, 30–48% for the one-maze LSTMs and the goal-told ones.
  - Removing the loops costs the goal-told agents about 27 points and the others almost nothing. Dead ends are where homing fails.
  - A 1024-step budget lowers everyone by up to about 20 points without changing the order, so the budget stays 4096.
- **The tier:** 8 such mazes from fresh seeds (1000–1007, not the calibration layouts), `rooms/procgen/perfect15x6_*.json`.
- **Scoring:** all E6 tier-2 and E3 checkpoints (`e6_transfer_eval.sh <sweep> <timestamp> <shards> '"rooms/procgen/perfect15x6_*.json"'`), jobs 22022393–22022429, summaries 22022406 / 22022430. Finished Nov 23.
- **Results** (CR %, mean over the 8 mazes per seed, then mean ± s.e. over seeds 100–104, 4096 steps):

  | Trained in | Backbone | Told nothing | Goal vector | Grid code of position |
  |---|---|---|---|---|
  | 16 mazes | MLP | 71.9 ± 8.9 | 52.2 ± 4.1 | 61.0 ± 6.6 |
  | 16 mazes | LSTM | 75.5 ± 5.5 | 52.5 ± 5.2 | 72.4 ± 5.3 |
  | one maze | MLP | 60.9 ± 3.9 | 57.7 ± 3.4 | |
  | one maze | LSTM | 69.5 ± 9.1 | 41.1 ± 10.0 (lr 1e-4: 42.0 ± 3.9) | |
  | C_maze (E3) | MLP | 49.0 ± 5.7 | 58.8 ± 4.1 | 43.3 ± 8.1 |
  | C_maze (E3) | LSTM | 43.1 ± 7.7 | 20.7 ± 2.1 | 38.7 ± 3.1 |
  | four_room (E3) | MLP | 32.0 ± 8.7 | 11.8 ± 0.4 | 21.1 ± 3.2 |
  | four_room (E3) | LSTM | 36.2 ± 8.2 | 15.0 ± 0.7 | 23.8 ± 8.5 |

  - **H11:** training on mazes matters more than how many. Told nothing, 16 mazes beat one maze by 11 points (MLP) and 6 (LSTM), each within about one combined s.e., while every maze-trained agent beats every C_maze- or four_room-trained one by 12–44 points.
  - **H12 is rejected on this tier.** The goal vector costs 20–23 points with 16 training mazes (both backbones), 28 for the one-maze LSTM and 20–21 for the four_room agents, which fall to 12–15% (the homing failure at its plainest). The two exceptions are small: the one-maze MLP (−3) and the C_maze MLP (+10).
  - **Memory:** told nothing, the LSTM is 4–9 points ahead of the MLP from the procedural mazes and four_room and 6 behind from C_maze, all inside the seed spread. Told the goal vector, the LSTM is the same as the MLP with 16 mazes and far behind from one maze or C_maze (−17, −38).
  - The grid code of the position sits between told nothing and the goal vector. Of E3's other position codes, the noisy position from four_room stands out for the LSTM (64.1 ± 1.6, the best four_room-trained agent), which needs a look before it is read as anything.

### E7: Distance in the input and depth aux, on sighted agents — 30 runs (Nov 20; launched Nov 21, launcher job 21858510)

**Why.** E4 never asked "with or without distance" cleanly. Depth aux needs the distance channel hidden, and with colour off a masked agent is blind: every ray only reports "wall". So hiding distance compared blind with sighted (masked LSTM 0.12 against 0.96 / 0.81 unmasked), and the depth head had nothing to predict depth from. Depth aux never beat its matched reference: Stage 1 masked LSTM depth + loop closure 0.18 vs 0.12, depth alone 0.11; Stage 2 masked LSTM depth + loop closure 0.08 vs 0.06, masked MLP depth 0.12 vs 0.12; all near the floor.

**Design.** The walls carry a room-local Perlin texture (`colour_mode: room_local`, period 200, so no global place code). Without distances the agent still sees the texture, and its scale across the rays changes with distance. That is the setting of Mirowski et al. 2017, whose depth aux predicts depth from RGB. The conditions are sighted (distances in), masked (distances hidden), and masked + depth aux (coefficient 1.0, no loop closure). Each runs with an MLP or LSTM backbone on medium_maze at E4 Stage 2's aux-theme settings (MLP encoder, continuous, no collision penalty, random goals, γ 0.999, 4096 steps), seeds 100–104. `scripts/e7_distance_depth.sh`, launcher job 21685736. E4 Stage 2's colour-off masked runs (same settings and seeds) are the blind reference.

**Reading.** Sighted − masked = what the distance channel adds when the agent can still see. Masked + depth − masked = the depth aux at a target the policy can't read, the clean replication of Mirowski's depth result in 2D. Not tested: a depth target outside the field of view (rear rays) for an agent that keeps its distances, which needs extra rays in the env.

### E8: Several goals per episode ("remember", in one hard maze) — 40 runs (proposed and implemented Nov 23; moved to one fixed hard maze Nov 24, single-maze pilot running)

The full spec is `reports/E8 multi-goal episodes spec.md`. It was written in a separate session with the user on Nov 23 and rewritten there on Nov 24. Per that session, the user presents at the end of January 2027, so E8 is planned for December and isn't bound by the Dec 10–16 figure freeze below. The workshop timeline itself is unchanged.

**Why.** Every task so far ends the episode at the goal, so nothing seen before the goal helps after it. That caps what memory can be worth at one search. It fits what we found:
- E3 and E6 have no memory gap: told nothing, MLP and LSTM reach 0.93–0.99 AUC and 96–99% held-out CR.
- E2 shows memory only in a hand-built one-bit cue task.
- E6's diagnostics show the goal vector teaching a homing shortcut.

E8 keeps E6 tier 2's settings and changes three things.
- Reaching the goal no longer ends the episode. The episode runs a fixed 4096 steps (8192 if the pilot finds fewer than 4 goals in 90% of episodes). This is the protocol of Mirowski et al. 2017 and Banino et al. 2018.
- Since Nov 24 it trains in **one fixed maze, `rooms/procgen/hard15x6_00.json`**, the same layout in every episode of every run (`env.room_path` only, no `env.room_set`). It is loop-free, 15 × 6 cells with 80-unit corridors (1200 × 480, 112 walls), with dead ends and a single route between any two points (generator seed 0, the shape of the held-out `perfect15x6_*` tier). Start-goal paths are about 3× longer than in E6's `train_*` (mean 1133 vs 364 units, p90 2137 vs 629, over the 16 hard15x6 layouts).
  - Why one maze: on E6's 6 × 4 braided mazes memory had nothing to do, and on 16 hard layouts redrawn every episode every run collapsed (pilots below). The user: "dont vary the environment on every episode then, that makes the problem too hard to solve" and "use one of the hard generated mazes. But once you pick one, keep it fixed".
  - Why this one: it was the old arm C's maze, so it wasn't chosen for being easy. An untrained agent reaches a goal in 3–4% of 4096-step episodes here, against 5% in hard_maze, where E4 learns.
  - What it gives up: the map can now be learned into the weights by any backbone, so what only memory can carry is this episode's goal. E6 tier 2 is no longer the reference at identical settings; the nearest single-goal reference is E6's checkpoints scored on `perfect15x6_*` (E6 "Harder held-out tier").
  - Transfer targets (single goal, 4096 steps), 25 rooms: the other 15 `hard15x6_*`, `perfect15x6_*`, medium_maze and hard_maze. The 15 other hard15x6 layouts show how much of what the agent learned is specific to its maze.

| Arm | After a find | What memory can carry | Told | Backbones | Runs |
|---|---|---|---|---|---|
| A (main) | goal stays, agent respawns (random position and heading) | where the goal is | nothing / own position (P3 grid code) | MLP, FS16, LSTM-BPTT256 | 30 |
| B (control, the old arm C) | agent stays, new goal | nothing a fixed-layout policy lacks: the map fits in the weights | goal vector | MLP, LSTM-BPTT64 at lr 1e-4 | 10 |

- Dropped Nov 24: the old 16-layout arm B (new goals in 16 layouts, told nothing or the goal vector) and its hypothesis H14, which need the layout to change between episodes. H13 is unchanged; H15 now belongs to arm B.
- Optional: arm A × LSTM-BPTT64 as a second window, if slots allow (+10 runs).

**Measures.**
- Normalised latency per goal index: steps × `max_speed` / navmesh path length.
- Mirowski's latency ratio R = ℓ₁ / mean(ℓ₂…), with the share of episodes reaching each goal next to it.
- The causal check: the same checkpoint with its memory wiped at each find (LSTM state zeroed, frame stack cleared).
- Single-goal CR / SPL / transfer and the goal-vector descriptors, so E8 sits next to E6.
- The collapse check from the 16-layout pilot (`e8_multi_goal/rollout_diag.py` on Euler): mean speed and turn command, share of stuck 64-step windows and coverage, at iterations 100 / 300 / 500 / 1000.
- Seeds 100–104, aux losses off, early stopping off (the eval score becomes goals per episode, so E8's AUC is compared only within E8).
- The single-maze pilot (6 runs on seed 100) counts toward the sweep.

**Implementation.** New key `env.on_goal: end | respawn | new_goal`, default `end`. When it isn't `end`, a goal event moves the agent or the goal without `terminated`, a one-step goal-event bit goes into the proprio, and `goal_latencies` goes into `utils/metrics.py`. The file list and tests are in the spec.
- Code (Nov 23, E8 session), all defaults reproducing the old behaviour:
  - `env.on_goal` and `env.information.goal_event_slot` (`configs/env/base_env.yaml`, `envs/navigation_env.py`, `envs/env_utils.py`);
  - `FrameStackWrapper.forget`;
  - goal counting in `evaluate_policy` ("Eval Goals per Episode");
  - `goal_latencies` / `latency_ratio` / `evaluate_goal_latencies` in `utils/metrics.py`;
  - `transfer_cfg` scoring one goal per episode;
  - storage suffixes `_og:<mode>` / `_gev`.
- Tests and launcher: `tests/test_multi_goal.py` (11 tests) and `scripts/e8_multi_goal.sh`.
- **lr:** arm B's goal-vector LSTM runs at 1e-4. `e6_goal_lr` (E6 section) showed that at 1e-4 the one-maze LSTM told the goal vector no longer stalls (AUC 0.60–0.86, held-out 90–94% on every seed, against AUC 0.29–0.96 at 3e-4), though it learns more slowly than the healthy 3e-4 seeds and its transfer cost stays. The user confirmed 1e-4 on Nov 24 ("use 1e-4 learning rate"); it is the default of `E8_GOAL_LSTM_LR` in `scripts/e8_multi_goal.sh`. Arm A's LSTM-BPTT256 stays at 3e-4.
- **Bug fixed in the sweep script (E8 session, Nov 24):** the MLP runs were OOM-killed at the default 2G in the final single-goal scoring ("Evaluating completion rate"). Every E8 run now requests 4G.

**Single-maze pilot, the only E8 run for now (Nov 24).** Launcher 22224181 (`E8_PILOT=1`, `--time=96:00:00`), timestamp 20261124_140957 (folder `multirun/20261124_140957/`), training jobs 22224401–22224406, seed 100, 6 runs in `hard15x6_00`:
- arm A × {nothing, position} × {MLP, LSTM-BPTT256 at 3e-4};
- arm B × goal vector × {MLP, LSTM-BPTT64 at 1e-4}.

The MLP results come within about 4 h, the two arm-A LSTMs in about 12 h (72 h timeout). No full sweep until the pilot reports and the user says go; the sweep then continues on this timestamp (`E8_TIMESTAMP=20261124_140957`).

**Go / no-go after the pilot.**
1. **It learns at all.** The arm-A MLP must clearly beat the untrained agent (0.04 goals per 4096-step episode in this maze) and not show the circling collapse of the 16-layout pilot (turn command at ±1, stuck in > 90% of 64-step windows). If it collapses again in one maze, run one single-goal control first (`env.on_goal=end`, MLP, same maze), which separates the multi-goal protocol from the maze, before any reward change. Reward changes (shaping, curriculum) are the user's call; the user ruled out a stuck penalty on Nov 23.
2. **Episode length:** at least 4 goals in 90% of episodes, else 8192 steps.
3. **Arm A:** the LSTM told the position should show R > 1.2 and a wiped-memory gain. If it doesn't, check the recurrent rollout and the goal-event bit before running the sweep. If the LSTM is flat even told the position, E8 has a design problem, and more seeds won't fix it.
4. **Arm B:** R ≈ 1 for both backbones is the expected control result.

**Earlier pilots (both cancelled or superseded, not part of the sweep).**
- **Easy-tier pilot (Nov 23):** launcher job 22051509, timestamp 20261123133806, seed 100, 6 runs on E6's 16 `train_*` mazes with 2048-step episodes. The two arm-A LSTM-BPTT256 runs were cancelled after about 4 h; the other 4 finished:

  | Arm | Told | Backbone | Goals / episode (memory wiped) | ≥ 4 goals | Latency goal 1 | Later goals | Single-goal CR |
  |---|---|---|---|---|---|---|---|
  | A respawn | nothing | MLP | 25.4 (25.4) | 88% | 1.50 | 1.51 | 94% |
  | A respawn | position | MLP | 19.0 (19.0) | 89% | 1.57 | 1.65 | 98% |
  | B new goal | goal vector | MLP | 22.2 (22.2) | 92% | 1.66 | 1.73 | 100% |
  | B new goal | goal vector | LSTM-BPTT64 | 34.6 (34.1) | 100% | 1.63 | 1.56 | 100% |

  The memoryless MLP finds its first goal as fast as the later ones, and wiping the LSTM's memory costs it half a goal in 35. These mazes leave memory nothing to save; the user called them too simple to show a difference.
- **16-layout hard pilot (Nov 24):** launcher 22180704, timestamp 20261124085559, the same 6 runs on `hard15x6_00..15` redrawn every episode, 4096 steps, plus arm B's goal-vector LSTM at 1e-4 (job 22181882). Every run collapsed to about 0 goals: eval goals per episode over the last evals 0.00–0.10 (MLP), 0.00 and 0.04–0.08 (arm-A LSTMs), 0.00 (arm-B LSTMs). Training return fell to −0.244, the discounted time penalty with no goal at all, with value loss about 0. All runs were cancelled after about 5 h at the user's request.
  - Rollouts of the arm-A MLP told nothing (64 episodes of 4096 steps): at iteration 1000 it circles in place, at full speed (0.92) with the turn command pinned at ±1, stuck in 97% of 64-step windows, 0.11 goals per episode. The easy-tier MLP reaches 2.36 goals per episode zero-shot in the same mazes and covers 48% of them, so a working policy exists; training never found it.
  - Cold start (untrained agent, share of 4096-step episodes with at least one goal): hard_maze 5%, medium_maze 9%, `train_*` 13–20%, `hard15x6_00` 3–4%, `hard15x6_*` 6–7%. One hard15x6 layout gives training about hard_maze's start, so layout diversity was the remaining difference.
- **Separate clone.** E8 runs from `/cluster/scratch/eazevedo/semproj/e8_multi_goal/code`: Euler's HEAD 04ced13 with the local tree rsynced over it, md5-checked. `hydra.runtime.cwd` of the runs is the clone. The shared `~/semproj-rl-comparison` isn't synced. Never re-sync with `--delete` without excluding `multirun/` and `outputs/`; scratch purges files after about two weeks without access.

**Corrections to the spec (plan session, Nov 23), all carried into it.**
- **The LSTM's window: BPTT256 in arm A, not only BPTT64.** A trial runs about 90 steps at full speed (mean path 1133 units at 13 per step) and several hundred with search, so arm A's memory has to span it. In E2 (K = 2, L = 128), LSTM-BPTT64 solved 1/5 seeds and BPTT256 4/5. So arm A runs LSTM-BPTT256 (4 envs per minibatch, E2's pairing of 1024 samples per minibatch, 128 updates per iteration), with BPTT64 as an optional second window. Arm B needs less, so BPTT64 with 16 envs per minibatch.
- **Keep the goal-event slot in the single-goal scoring.** It is sized by its own key, `env.information.goal_event_slot` (true for every E8 run), so `on_goal=end` scoring keeps the input size the checkpoint was trained with, with the slot at 0.
- **The memory-wipe comparison is paired.** The same checkpoint runs on the same episodes, with and without the wipe, so use a paired test over seeds (paired t or Wilcoxon signed-rank, Holm across arms), not Welch's t. Welch stays for LSTM vs MLP.
- **A loop-free training set would overwrite E6's training mazes.** Fixed Nov 24: `generate_mazes.py --train-name hard15x6` (E8 session), so E6's `train_*` are untouched.

**Cost (one maze, Nov 24).** 40 runs (30 A + 10 B, the pilot's 6 included), about 280–420 slot-hours. No run stops early. Ray casting scales with the wall count, so one hard15x6 layout costs the same per iteration as 16:
- the 10 arm-A LSTM-BPTT256 runs: 12–28 h each (90–100 s/it in a 10-iteration probe, 40–45 s/it in the 16-layout pilot; `timeout_min=4320`, since one config's speed varies up to 2× between nodes);
- 15 MLP runs (A 10, B 5): about 3.7 h (13 s/it);
- 15 FS16 / LSTM-BPTT64 runs (A 10, B 5): about 6 h (22 s/it);
- final scoring (latency with and without the wipe, single-goal CR / SPL, 25 transfer targets): about 10–35 min per run.

On 16 slots the BPTT256 runs set the wall-clock time. Implementation and tests are done. `utils/metrics.py` was rescored by the loop-closure session on Nov 21–22, so check with it before editing.

**Loop closure with full routing on the separate critic (10 runs, Dec 7–8, Google Cloud).** Since the separate critic (`backbone.separate_critic`, Dec 2) fixed the LSTM collapse, this asks whether e4_lc_routing's rule ("loop closure trains the LSTM only") was a shared-trunk effect. With the critic separate, `loop_closure_grad=full` trains the actor's encoder and LSTM only, so it is Mirowski et al. 2017's routing minus their shared value features. Arm A in medium_maze (respawn, told nothing), LSTM-BPTT64, separate critic, discrete 3 actions, thresholds 80 / 160, seeds 100–104 (`E8_SEP_ARMS="lstm_sep_lcfull_disc lstm_sep_lcfull1_disc" gcloud_scripts/e8_separate_critic.sh`, launcher 13951, timestamp 20261207210430). The other rows are the same settings from Euler's `e8_separate_critic` (Dec 2–4). Per seed 100–104, from the W&B summaries; goals per episode from the final latency scoring.

| Arm | AUC | Goals per episode | Wiped at each goal | Latency ratio |
|---|---|---|---|---|
| no aux | 15.2 / 17.8 / 15.6 / 19.8 / 14.9 | 25.2 / 27.3 / 24.4 / 27.4 / 25.6 | 25.9 / 25.7 / 24.9 / 27.6 / 25.8 | 0.7–0.9 |
| loop closure 0.1, backbone | 17.4 / 19.7 / 18.3 / 19.9 / 16.6 | 25.7 / 28.4 / 30.6 / 25.7 / 22.8 | 23.9 / 27.6 / 30.0 / 24.9 / 22.1 | 0.7–0.9 |
| loop closure 0.1, full | 17.0 / 20.7 / 21.9 / 19.6 / 19.1 | 26.6 / 29.8 / 28.3 / 27.0 / 28.4 | 24.4 / 29.9 / 27.7 / 26.4 / 27.5 | 0.7–0.9 |
| loop closure 1.0, full | 7.0 / 6.6 / 1.5 / 7.9 / 5.2 | 19.4 / 15.4 / 12.1 / 25.3 / 21.7 | 18.5 / 16.0 / 6.3 / 24.4 / 13.8 | 0.7–0.9 |

- **The separate critic removes the full-routing collapse.** At coefficient 1.0 every seed learns (12–25 goals), where the shared trunk failed 4 of 5 seeds in e4_lc_routing (AUC ≈ 0, agents stopped moving). It still learns much more slowly (AUC 1.5–7.9). So the collapse needed the shared critic, and the encoder path alone only slows learning. e4_lc_routing also had a CNN encoder and a collision penalty, so this is not a matched replication.
- **Full routing at 0.1 has the highest mean AUC** (19.7, against 18.4 backbone and 16.7 no aux). Not tested for significance; the seed ranges overlap.
- **Memory is still unused.** Wiping the state at each goal costs at most ~2 goals in every arm at 0.1, and later goals are never reached faster (latency ratio < 1). The exception is two seeds at full 1.0, where wiping roughly halves the goals (102: 12.1 → 6.3, 104: 21.7 → 13.8). That is exploratory, on two seeds.

### E9: Several objects fetched in turn ("remember where you saw it") — 6-run pilot (proposed and implemented Nov 30)

The full spec is `reports/E9 multi-object memory spec.md`. E9 keeps the agent in place after each find (no
teleport) and keeps memory useful. Four coloured objects are placed per episode in medium_maze, and the agent is told
which colour to fetch next. After each pickup another object becomes the target. Objects passed while searching for
earlier targets can then be fetched directly. This is the Memory Maze design (Pasukonis et al. 2022), mapped onto
the three routes:
- **Perceive:** the objects as landmarks.
- **Remember:** where each was seen.
- **Be told:** the colour, and in arm T also the target's bearing.

The primary measure is the latency to targets seen before they were drawn against unseen ones, with the memory wiped
at each pickup as the causal check (H16–H18). Pilot launched Nov 30 (launcher 23062173, timestamp 20261130_103610, seed 100, 6 runs). No sweep
until the user approves.

**Pilot rerun with E8's fix (Dec 7–8, Google Cloud, launcher 13952, timestamp 20261207210430, seed 100).** The Nov 30 pilot collapsed at the action clamp in every arm. The rerun uses discrete 3 actions everywhere and a separate critic for the LSTMs (the separate critic exists for recurrent backbones only). Goals per 4096-step episode from the final latency scoring (wiped in brackets), seen / unseen latency ratio (H16 predicts > 1.2 for memory):

| Arm | Backbone | Goals per episode | Seen / unseen ratio |
|---|---|---|---|
| T (told the target's bearing) | LSTM-BPTT64 | 31.6 (27.3) | 1.02 |
| T | MLP | 0.29 | — (too few goals) |
| R (told the colour only) | LSTM-BPTT64 + loop closure 0.1 | 5.8 (6.3) | 0.91 (wiped 1.01) |
| R | LSTM-BPTT64 | 1.1 (1.2) | — (too few goals) |
| R | MLP | 0.32 | — |
| R | FS16 | OOM-killed at iteration 995 (4.18 GB of 4G), second time | — |

- **The task is learnable now:** told the bearing, the LSTM fetches 31.6 objects per episode, against under 1 for every arm on Nov 30.
- **The MLP doesn't learn even when told the bearing** (one seed). Its critic is still shared, since the separate critic is recurrent-only.
- **No sign of memory yet:** the only colour-only arm with enough goals has a seen / unseen ratio of 0.91, so H16 isn't supported in the pilot. That's one seed, below decision point 1 for most arms.
- **FS16 runs now request 8G** in `scripts/e9_multi_object.sh` (Dec 8); the other arms stay at 4G.

### Stretch (only if slots are idle)
- **One converted hospital floor plan** with the final config as a demo figure (for eCAADe).

### Architecture-side twin paper (eCAADe 2027, abstract ~mid-January, estimate)

Reuse Figures 2 and 4 and add **trajectory statistics** that matter for occupant simulation. These need no human data and are computed from evaluation rollouts you already save:
- path ratio vs the navmesh/A* shortest path (= 1/SPL on successes);
- distance-to-wall histogram (wall hugging vs corridor centring);
- revisit rate and dead-end entries. Revisits are implemented (Nov 21) as the revisited path fraction: the share of the walked distance on ground the agent left (> 40 units) and came back to (< 20), the loop closure label's definition with η₁/η₂ fixed for every arm. It is saved for the goal-reaching CR episodes (`rev`) and for all CR episodes (`rev_all`), so a policy that loops until it times out is counted. (`rev` first used the quickest successes that DTW used, and read 0 for every agent; fixed Nov 22.) New runs save it, and `scripts/revisit_eval.sh` backfills finished sweeps from best.pt. It is an exploratory secondary metric next to AUC (memory should lower it at equal success), not pre-registered. Dead-end entries are not implemented;
- occupancy heatmaps per design choice;
- DTW to the funnel path (already implemented).

The story for architects is that a learned wayfinding agent's verdict on a space depends on how the agent is built, not only on the space. Design choices change *how* agents move, not only whether they arrive: a memoryless agent and a recurrent agent with the same success rate can produce very different circulation heatmaps, and that matters for using them in Arxitect.

**The case for using learned agents as proxies already exists.** Arabsheibani et al. (IJGIS 2026) use PPO agents as "competent wayfinder" proxies to rate route instructions on 742 floorplans and real shopping malls. Their agent is memoryless and sees a symbolic decision-point graph. They name the missing memory and landmarks as limitations.

**The mapping for designers** (Nov 29):
- **Perceive = landmarks and distinctive surfaces.** E1 asks whether a distinctive wall colour works as one; it made no difference.
- **Remember = a cognitive map.** In look-alike spaces, the twin rooms (E2), only memory agents choose correctly.
- **Be told = signage.** E3T asks how often a sign must repeat for an agent with a given memory.

The practical message: a memoryless proxy is adequate in ordinary floorplans (E1, E3), but it misjudges layouts with repeated, visually identical spaces, where both memory and signage spacing decide the outcome.

**Evidence so far for "different movement at similar success"** (rescored Nov 23): in the twin rooms, the memory agents' revisit fraction `rev` is about 0, against 0.02–0.08 for the MLP. In medium_maze the LSTM revisits more than the MLP (`rev` 0.15 vs 0.07, E1), so memory doesn't always mean tidier paths.

**Claim limits:** there is no comparison with human data. We can say which agent choices change the verdict, not that any agent predicts people. Check CumInCAD before claiming "first".

### Cut (and say so in the paper's "limitations")

VLA/LLM baseline, SAC, transformer/SSM backbones, learned grid cells (Banino), curriculum, multi-goal routes. Each is either expensive, off-thesis, or not yet implemented.

### Related work to position against

- **Navigation RL:** Mirowski 2017 (aux losses), Banino 2018 (grid cells), Wijmans 2020/2023 (PointGoal, emergent maps), EDEN (arXiv 2506.03046, grid cells + PPO).
- **Memory benchmarks:** Ni et al. 2023 (memory length vs credit-assignment length, Passive T-maze), Memory Gym, POPGym, MiniGrid-Memory.
- **Recent memory-architecture comparisons** (checked Nov 29). Each ranks memory models on memory tasks, and none varies what the agent is told against memory demand:
  - **RLBenchNet** (Smirnov & Gu 2025, arXiv 2505.15040): PPO with MLP, frame stack, LSTM, GRU, Transformer-XL, GTrXL and Mamba(-2) on MuJoCo, Atari, masked control and MiniGrid. Not navigation.
  - **SRU** (Yang et al. 2025, ETH RSL, arXiv 2506.05997): a legged robot doing mapless navigation. LSTM, GRU, S4 and Mamba remember *when* things happened but not *where*. The goal is always given.
  - **Malegaonkar et al. 2026** (arXiv 2608.05111): GRU, LSTM, RetNet, GatedDeltaNet and Mamba-2 in grid POMDPs. Exploration bonuses interact with memory, depending on the reward's structure.
  - **Endless T-Maze** (arXiv 2601.15086): overwriting memory rather than keeping it.
  - **MEMBOT** (arXiv 2509.11225): memory policies under random observation dropout, in robot manipulation. The closest to our telling interval.
- **Grid codes as features:** Solstad 2006, Bartlett et al. 2022/2023, GridPE (arXiv 2406.07049), Schaeffer et al. 2022.
- **Empirical RL methodology:** Andrychowicz 2021, Obando-Ceron & Castro "Revisiting Rainbow" (small environments give valid insight), Agarwal 2021, Patterson 2024, Jordan et al. 2024 (hypothesis-driven testing over leaderboards).
- **Architecture/occupant simulation:** cogARCH and SimArch (heuristic wayfinding), SpaceLayoutGym (Kakooee & Dillenburger, ETH; RL that designs layouts rather than simulating occupants, worth contacting), TravelAgent (arXiv 2412.18985, LLM agents).
- **Closest RL wayfinding work:** Arabsheibani, Winter & Tomko (IJGIS 2026, 40(6):1735–1766, doi 10.1080/13658816.2025.2572790), University of Melbourne:
  - **Setup:** PPO agents as "competent wayfinder" proxies that rate how usable route instructions are, trained in TextWorld on 742 synthetic floorplans plus shopping malls.
  - **Agent:** an MLP of 2 × 64, observing symbolic flags of the legal turns at each decision point. It has no egocentric perception, no landmarks and no memory.
  - **Their limitation (iv):** leaving out a memory module "understates" what humans achieve, and "adding recurrence should raise success under uncertainty". Landmark cues are listed as future work.
  - **Fit with us:** their instructions are a form of being told, and they find a coarser 4-sector grammar works better under uncertainty. We supply the egocentric perception, memory and landmark dimensions they leave out. Cite them as the motivation for the application angle.
- **Positioning (Nov 29):** "when does an egocentric RL wayfinding agent need memory, and when can perception, being told or its own body stand in for it". Don't present the work as a memory-architecture comparison; the papers above already do that. Avoid claiming "first" unless a CumInCAD search confirms it.

## 5. Budget

Hours per run are **measured** in the E0 pilot (see E0): a full 1000-iteration run costs ≈ 2.1 h (MLP) or ≈ 2.8 h (LSTM) in any room, and a room the agent solves stops early after 0.2–0.5 h. The column below is the **worst case**, every run going to 1000 iterations (≈ 2.45 h on average for a mix of MLP and recurrent runs); solved easy rooms make the real cost lower. Twin rooms aren't measured yet; per-iteration cost doesn't depend on the room, so the same cap applies.

| Block | Runs | Slot-hours (worst case) |
|---|---|---|
| E0 pilot + learning-rate pilot + room and episode-length probes | 32 (done) | 34 (measured) |
| E1 audit (+ E1a aliasing script, + E1b FOV × backbone) | 130–160 | ~320–390 |
| E2 twin rooms | 175 (+30) | ~500 |
| E3 information sources (+ triggered GRU runs) | 180–210 | ~440–515 |
| E4 staged ablation (Stage 1 measured 390 with the depth levels; Stage 2 ~1,200 for 230 runs at MLP 2.6 h, LSTM + aux 6 h, CNN 7 h, CNN + LSTM 9 h, CNN + width 256 12.5 h per run; Stage 3 ~600 if the final config uses the CNN) | ~440 | ~2,200 |
| **Total** | **~960–1,050** | **~3,500–3,650 ≈ 9.1–9.5 days on 16 Euler slots (less with early stopping)** |

If the pilot comes in slower, cut in this order: E4 Stage 3 to medium_maze only → E3 without P2 and P5 → E1 without medium_maze. **Never cut seeds below 5 for anything in a main figure.**

## 6. Paper layout (4 pages + appendix)

| | Content |
|---|---|
| Fig. 1 | Testbed: ray-cast agent, room tiers, twin-room task, the three routes (perceive / remember / be told), mapped to landmarks / cognitive map / signage for the wayfinding reader |
| Fig. 2 | **Floorplans don't need memory:** E1 place-code audit (`fig2_left`) next to E3's information × backbone heatmap in four_room and C_maze. The aliasing inset is dropped, since H7 is not supported |
| Fig. 3 | E2: success vs *L* per backbone, with BPTT inset. This is the replication of the known memory ranking, the base for Fig. 4 |
| Fig. 4 | **Headline (Nov 29), E3T at *L* = 64:** success vs how often the cue is told (1, 4, 16, 64, never) per backbone, with a chance line. The pose probe shows where the body holds the cue (`+figure.name=e3t`) |
| Table 1 | Memory diagnostics (reset at junction, probe accuracy) |
| Appendix | Full configs, per-room numbers, capacity curve, protocol rules, compute; E4 theme effects by tier with τ (was Fig. 2 right), e4_lc_routing, E5–E7 |

Fig. 2 as a combined E1 + E3 panel and the appendix move are layout decisions only; `paper_figures.py` still draws them as separate files.

`scripts/paper_figures.py` draws every data figure from the saved seed folders (`+figure.name=e1|e1b|e2|e3|e3t|e4`), as .pdf, .png and a .csv of the plotted numbers under `<storage>/figures/<timestamp>/`. The E1–E3 sweep scripts call it at the end; for E4, run `scripts/e4_promotion.py` first. Fig. 2's panels are separate files (`fig2_left`, `fig2_right`) because they come from different sweeps. Fig. 1 is a hand-made diagram. Two choices made there: the memory gain is always LSTM − MLP, not "best recurrent", to follow the GRU trigger rule, and Fig. 3's lines show the LSTM and GRU at BPTT 64 (the window they share) while the side heatmap shows every LSTM window.

**Draft abstract (rewritten Nov 29 from the E1–E3T results; the Oct 29 version stated hypotheses that E1 and E3 did not support).**

Reinforcement learning agents are starting to be used as proxies for human wayfinders, to judge how usable a building or its route instructions are. Such proxies are usually memoryless, and memory-architecture benchmarks don't say when that matters, because they fix what the agent is given.

In a controlled 2D ray-cast testbed, we vary the information an agent needs along three routes: it can perceive it, remember it, or be told it.
- **Floorplans:** in standard floorplans, recurrent agents never significantly beat memoryless ones. Removing a suspected visual shortcut does not change this, so these layouts do not test memory.
- **Twin rooms:** in visually identical twin rooms, where a cue must be carried to a decision point, memory becomes necessary.
- **Telling:** repeating the cue every *k* steps replaces exactly as much memory as the agent has. A memoryless agent fails once the cue repeats every 16 steps or less often. A 16-frame stack succeeds while the last telling still falls within its 16 frames. An LSTM succeeds at every interval.
- **The body:** between tellings, memoryless agents can carry the cue in their own heading, a form of memory that grid benchmarks cannot show.

These results tell practitioners when a memoryless wayfinding proxy suffices and when its verdict on a space will be wrong. We release the testbed and its configs.

*(Rewrite after E6–E8 and any final-seed runs.)*

*(The abstract states the hypothesised results. Rewrite it after the data is in.)*

## 7. Timeline

| Week | Dates | Work | Exit criterion |
|---|---|---|---|
| 1 | Oct 29 – Nov 4 | E0 fixes, pilot timings, **pre-registration commit** (hypotheses, metrics, promotion rules, seed sets) | Pilot hours known |
| 2 | Nov 5 – 11 | Launch E1 + E4 Stage 1; build twin-room JSONs and cue; E2 pilot at *L* = 32 | LSTM beats 0.5 at *L* = 32, or fix the task design |
| 3 | Nov 12 – 18 | E2 full sweep; E4 Stage 1 analysis → Stage 2 | E1 result known (decides framing of Fig. 2) |
| 4 | Nov 19 – 25 | E3 sweep; E2 diagnostics | — |
| 5 | Nov 26 – Dec 2 | E4 Stage 3 (long jobs); **ICLR 2027 workshop list out Nov 29** → pick a target | Target workshop chosen |
| 6 | Dec 3 – 9 | Fill gaps, extra seeds where CIs overlap, stretch if idle | All figure data in hand |
| 7 | Dec 10 – 16 | rliable analysis, figures frozen | Figures 1–4 done |
| 8–9 | Dec 17 – Jan 10 | Semester report + 4-page workshop version; supervisor review | Draft complete |
| — | ~mid-Jan / ~Feb 1 2027 | eCAADe abstract (estimate) / ICLR workshop deadline (confirmed suggested date) | Submitted |

AAAI-27 workshops (Nov 20) are skipped: the main results won't exist by then. Backups if the ICLR workshops don't fit: CVPR 2027 embodied-AI workshops (papers ~Mar–Apr, estimate) and RLC 2027 (~early March, estimate) for an extended full paper. Prefer non-archival workshops so RLC and eCAADe stay open.

## 8. Risks and fallbacks

| Risk | Fallback framing |
|---|---|
| E1: MLP still wins with colour off | Fine. It means the floorplans are reactive even without the leak. E2 and E3 carry the paper, and Fig. 2 becomes "standard floorplans don't test memory". |
| E2: LSTM/GRU fail even at small *L* | Check recurrent PPO details (stored hidden states, masking, burn-in). If they still fail, that's a finding about recurrent PPO optimisation in continuous control, and reporting it is valid. |
| E3: the grid code doesn't beat xy / Fourier features | Expected under H5 and consistent with Bartlett et al. 2022. It's a clean negative result that supports a cheap baseline over learned grid cells. |
| Stage-1 rankings don't transfer (τ < 0.4) | Report it. It answers "is easy-room screening valid?", which is itself a methodological contribution. |
| Compute overrun | Cut order in §5. |
| Reviewers read it as another memory-architecture benchmark (RLBenchNet, SRU, Malegaonkar et al. 2026, POPGym) | Lead with E3T (telling × memory) and the floorplan negative result, and present E2 as a replication. Don't rank backbones in the abstract or the figures' titles (Nov 29). |
| A paper found later already crosses telling with memory demand | Then the contribution rests on the floorplan audit, the body-memory confound and the wayfinding-proxy angle. Search again before submission. |
| The headline rests on screening/E1–E3 seeds (100–104), not final seeds | Done Dec 8: E3T at *L* = 64 on seeds 1000–1009 replicates H8, with LSTM − MLP significant in all four conditions (E3T section). Still open on the final seeds: the FS16 comparisons and the pose probe. |

## Key references

- Mirowski et al. 2017, Learning to Navigate in Complex Environments — arXiv 1611.03673
- Banino et al. 2018, Vector-based navigation using grid-like representations — Nature 557
- Wijmans et al. 2023, Emergence of Maps in the Memories of Blind Navigation Agents — arXiv 2301.13261
- Wijmans et al. 2020, DD-PPO — arXiv 1911.00357
- Ni et al. 2023, When Do Transformers Shine in RL? — arXiv 2307.03864
- Pleines et al. 2023, Memory Gym — arXiv 2309.17207
- Morad et al. 2023, POPGym — arXiv 2303.01859
- Solstad, Moser & Einevoll 2006, From grid cells to place cells — Hippocampus 16, doi 10.1002/hipo.20244
- Bartlett, Stewart & Orchard 2022/2023, grid-cell and SSP representations for RL — ICCM
- Schaeffer, Khona & Fiete 2022, No Free Lunch from Deep Learning in Neuroscience — NeurIPS
- Andrychowicz et al. 2021, What Matters in On-Policy RL? — arXiv 2006.05990
- Agarwal et al. 2021, rliable — arXiv 2108.13264
- Patterson et al. 2024, Empirical Design in RL — arXiv 2304.01315
- Anderson et al. 2018, On Evaluation of Embodied Navigation Agents (SPL) — arXiv 1807.06757
