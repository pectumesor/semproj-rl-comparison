# E8: Several goals per episode ("remember", in a hard maze) — spec

*Status (rewritten Nov 24): E8 trains in **one fixed maze, `rooms/procgen/hard15x6_00.json`**, the same layout in every
episode and every run. Two earlier pilots led here (§7): on E6's 6 × 4 braided mazes memory had nothing to do, and on
16 hard layouts redrawn every episode every run collapsed to about 0 goals. The single-maze pilot (6 runs, timestamp
20261124_140957) is the only E8 run until it reports. Arm B (layout memory across layouts) and H14 are dropped,
and the old arm C is now arm B. The code: `env.on_goal`, `env.information.goal_event_slot`, goals per episode in
`evaluate_policy`, `utils/metrics.goal_latencies` / `evaluate_goal_latencies`, `FrameStackWrapper.forget`,
`scripts/e8_multi_goal.sh`. Checked by `tests/test_multi_goal.py` and by smoke trainings of every E8 backbone. The
plan session added E8 to `reports/Final paper and experiment plan.md` on Nov 23 with four corrections, carried into
this spec. Presentation at the end of January 2027.*

*Update Nov 25: the pilot reported (§7). The arm-A MLPs learned (9–10 goals per episode). Every LSTM and the arm-B MLP
learned nothing, because the clipped Gaussian's mean action sat at the clamp. An action-head screen
(`scripts/e8_action_heads.sh`, 30 runs) runs before the sweep.*

*Update Nov 26: the screen was cancelled after 9 runs. No head rescued the LSTM, which collapses to a constant hard
turn by iteration 100. A 4-run LSTM probe (learning rate, entropy bonus; `scripts/e8_lstm_probe.sh`) replaces it (§7).*

*Update Nov 27: the probe collapsed too (lr 1e-4, with and without the entropy bonus). The diagnosis, a near-constant
LSTM input whose cell saturates within ~30 steps, the literature and the options for the supervisor are in
`reports/E8 LSTM training failure.md`. No E8 run until that is decided.*

*Update Nov 27: a 4-run fix probe (orthogonal init / observation skip / LayerNorm-LSTM / all three;
`scripts/e8_lstm_fix_probe.sh`, timestamp 20261127_112139) is running. The new settings are described in the report's
§4.*

*Update Nov 27, afternoon: at iteration 100 the fix probe and its clip-head copy (8 runs) still collapse to circling
or standing still, 0.00–0.06 goals. LayerNorm removes the cell saturation and hidden states differ across envs again,
but the policy mean still saturates at the action bound. Details and the remaining MLP-control confound are in the
report's §4.*

*Update Nov 29: the LSTM never learned a hard maze before either (hard_maze AUC 0.00 in E0, 0.03–0.11 in E4), and
hard15x6_00 has 112 walls against hard_maze's 68. The E8 pilot is rerun in rooms/medium_maze.json, where the LSTM
learned in E0, with arm A's LSTM at BPTT64 (`E8_PILOT=1 E8_MAZE=rooms/medium_maze.json E8_A_LSTM=64`, timestamp
20261129_104259). Report §4.*

## 1. Why

Every task so far ends the episode at the goal, and the reset redraws the start, the goal and (with `env.room_set`)
the layout. Nothing the agent saw before the goal helps after it, so clearing the hidden state on `done` is
correct. It also caps what memory can be worth at one search. The results so far fit that:

- **E3:** with nothing extra, MLP and LSTM both reach 0.93–0.99 AUC in four_room and C_maze. There is no memory gap
  to close, so H3 couldn't be tested.
- **E6 tier 2:** told nothing, both backbones reach 96–99% CR in the procedural mazes. The LSTM gains nothing from
  16 layouts over one.
- **E2:** memory is required and used only in the twin rooms, a hand-built one-bit cue task. A reviewer can call it
  a toy.
- **E6 goal-vector diagnostics (Nov 23):** told the goal vector, agents learn a homing shortcut. They cover 5–18% of
  medium_maze before failing, against 12–46% told nothing, and end pressed against a wall facing the goal. That is
  the greedy shortcut seen from the other side: the vector makes a reactive policy good enough that nothing pushes
  the agent to keep track of the layout.

E8 changes one thing about the episode: **reaching the goal no longer ends it**. The episode runs for a fixed number
of steps, and each goal reached is followed by a new trial in the same layout. That is the classic memory-navigation
protocol (Mirowski et al. 2017; Banino et al. 2018): the first find is a search, and later finds can reuse what the
agent saw. E8 asks the "remember" question in a realistic layout, about a kind of memory E2 doesn't cover: **where
the goal is** (arm A).

The layout is one fixed hard maze, so the map itself can be learned into the weights by any backbone. What only
memory can carry is the episode's own information: where this episode's goal turned out to be. That keeps the
memory demand known by construction, which is what the paper's conditional claim needs. What makes it rigorous is
the causal check (§5): the same trained LSTM with its memory wiped at each goal.

## 2. Arms

Both arms train and are scored in `hard15x6_00`, with a random goal every episode.

| Arm | After a goal is reached | What memory can carry to the next trial | Told |
|---|---|---|---|
| A (main) | The goal stays; the agent respawns at a random point with a random heading | Where the goal is | nothing / own position (grid code) |
| B (control) | The agent stays; a new goal is drawn | Nothing a fixed-layout policy lacks: the map fits in the weights | goal vector |

**Arm A, and why it includes position told.** After a respawn, the agent can use a remembered goal only if it can
work out where it now is. With colour off, the corridors look alike, so localising from the rays alone may be hard,
even in a layout the weights know. Telling the agent its position (the hand-crafted grid code of E3 P3) removes that
problem without telling it anything about the goal. Then a recurrent agent can store "the goal is at these
coordinates" and a memoryless one still can't. Here position information should **complement** memory, the opposite
of the substitution H3 and H8 predict for the goal and the cue. That puts the experiment directly on the paper's
thesis.

**Arm B (control).** Told the goal vector, the agent knows the target, and in one fixed layout the route can be
learned into the weights (E6: the one-maze MLP told the goal vector reaches AUC 0.968). The gap between goal 1 and
later goals should then vanish for both backbones. A recurrent advantage that appears here as well would be
something other than memory of the goal, such as a better trained policy, and would have to be subtracted from arm A.

**Dropped (Nov 24): layout memory across layouts.** The earlier arm B (new goals in 16 layouts, told nothing or the
goal vector) and its hypothesis H14 need the layout to change between episodes. With 16 hard layouts no backbone
learned at all (§7), and the user chose one fixed layout.

## 3. Hypotheses (continuing the plan's numbering)

| ID | Hypothesis |
|---|---|
| H13 | Arm A: the LSTM's later finds are faster than its first (latency ratio R > 1); MLP and FS16 stay at R ≈ 1. Wiping the LSTM's state at each goal brings it back to R ≈ 1. The gain is large when told the position and small told nothing (localisation after a respawn is the bottleneck). |
| H14 | Dropped with the varying layouts (§2). |
| H15 | Arm B: in one fixed layout told the goal vector, the MLP matches the LSTM on later goals (R ≈ 1 for both, no wiped-memory gain). |

The risks for each are in §9. A null H13 told nothing with a positive H13 told the position is a clean result
("memory needs a way to localise"), not a failure.

## 4. Settings

E6 tier 2's settings except the maze and the episode length:

- **Maze: `rooms/procgen/hard15x6_00.json`, fixed for all of E8.** 15 × 6 cells of 80 with no loops (1200 × 480,
  112 walls, dead ends and a single route between any two points). `env.room_path` only, no `env.room_set`, so
  every episode of every run uses this layout.
  - Made by `python scripts/generate_mazes.py --cells 15x6 --loops 0 --cell 80 --train 16 --test 0 --train-name
    hard15x6` (generator seed 0). `--train-name` keeps E6's `train_*` untouched.
  - Why this one: it was arm C's maze before the user fixed one layout, so it wasn't chosen for being easy. An
    untrained agent (sampled actions) reaches a goal in 3% of 4096-step episodes here, 5% in hard_maze, where E4
    learns (Stage 3 baseline AUC 0.38, best 0.90), and 6–7% across the 16 layouts.
  - Start-goal paths: mean 1133 units, p90 2137 over the 16 layouts (200 sampled pairs), about 3× the 6 × 4 mazes.
  - Transfer targets (single goal, 4096 steps): the other 15 `hard15x6_*` (generator seeds 1–15), `perfect15x6_*`
    (seeds 1000–1007, the same shape) and the hand-made medium_maze and hard_maze, 25 rooms.
  - Single-goal reference: no E6 run trained in this maze. E6's checkpoints scored zero-shot on `perfect15x6_*` are
    the nearest (the plan's E6 "Harder held-out tier" table, CR over 5 seeds): told nothing, 16-maze MLP 72% / LSTM
    76% and one-maze MLP 61% / LSTM 70%; told the goal vector, 52 / 53% (16 mazes) and 58 / 41% (one maze).
- Sensor and goal: `env.range_type=fixed`, `env.max_range=1000`, `env.colour_mode=off`, `env.goal_mode=random`,
  `env.goal_radius=16`, `env.information.reserve_info_slots=true`, `env.gamma=0.999`.
- Episode length: 4096 steps, the hard-tier length of E0 and E4 (paths are 3× longer than at 2048 on the easy tier,
  where agents reached 19–35 goals). The pilot checks that a trained agent reaches at least 4 goals in 90% of
  episodes. If it doesn't, use 8192.
- Respawn (arm A) and new goal (arm B): at least `env.min_goal_distance` (100) from the goal or the agent, the same
  rejection sampling as `_reset_goals`.
- Backbones:
  - MLP at lr 1e-4.
  - FS16 (`observation.frame_stack.size=16`, MLP lr). It remembers too little to carry anything across a search, so
    it is the short-memory reference.
  - LSTM at lr 3e-4, with a longer window than E6's default BPTT16, the one setting that differs from the
    reference:
    - **Arm A: BPTT256 with 4 envs per minibatch**, E2's pairing (1024 / window, so 128 updates of 1024 samples per
      iteration as for every E2 window). A trial runs about 90 steps at full speed (mean path 1133 units at 13 per
      step, p90 about 165) and several hundred with search, so the goal has to be held for hundreds of steps. In E2 at
      K = 2, L = 128, BPTT64 solved 1/5 seeds and BPTT256 4/5.
    - BPTT64 as a second arm-A window only if slots allow (+10 runs).
    - **Arm B: BPTT64 with 16 envs per minibatch.** The route around the next wall is needed over a shorter span
      than a goal held across a whole search.
- **Learning rate decision, settled (Nov 24):** `scripts/e6_goal_lr.sh` (timestamp 20261123_175830) ran the one-maze
  LSTM told the goal vector at 1e-4. It no longer stalls: AUC 0.60–0.86 (mean 0.77), held-out 90–94% on every seed,
  against AUC 0.29–0.96 at 3e-4. It learns more slowly than the healthy 3e-4 seeds, and its transfer cost stays
  (held-out 91 vs 99% told nothing, medium_maze 51 vs 78%, perfect15x6 42 vs 70%). By this section's rule, arm B's LSTM
  runs at 1e-4, the default of `E8_GOAL_LSTM_LR`. The user confirmed 1e-4 on Nov 24 ("use 1e-4 learning rate").
- Seeds 100–104. Aux losses off.
- No early stopping (§6).

## 5. Measurements

Per episode, the env records each goal event: its step and the agent's position just before it.

- **Normalised latency of goal k:** ℓ_k = t_k · `max_speed` / d_k. Here t_k is the number of steps since the previous
  event (or since the episode or trial start), and d_k is the navmesh shortest path
  (`utils/navigation_mesh.generate_reference_trajectory`) from where trial k started to its goal. A straight walk at
  full speed gives ℓ_k = 1. Normalising matters because starts and goals vary in distance.
- **Latency ratio:** R = ℓ_1 / mean(ℓ_2, …), per episode with at least 2 goals. Per seed, report the geometric mean
  over episodes. This is Mirowski's "Latency 1 : > 1".
- **Curves by goal index:** ℓ_k for k = 1 … 5 per backbone and condition. Next to each, the share of episodes that
  reach goal k, because later goals are censored by the time limit.
- **Causal check, wiping memory at each goal:** the same checkpoint with the LSTM state zeroed (FS16: stack cleared)
  at every goal event. Memory gain = ℓ_k(wiped) − ℓ_k(normal) for k ≥ 2. This plays the role of E2's
  reset-at-junction diagnostic.
- **Goals per episode:** the learning signal and the AUC (§6).
- **Single-goal scores**, so E8 sits next to E6:
  - CR, SPL and nDTW in the training maze.
  - Transfer to the 25 target rooms of §4 with the existing pipeline.
  - These are scored with `env.on_goal=end`, i.e. the agent trained on several goals and scored on one. This tells
    us whether multi-goal training changes the first search itself.
- **Episode descriptors** from `scripts/goal_vector_diagnostics.py` (stuck, facing, coverage), split by goal index for
  arm B.
- **Collapse check** (`e8_multi_goal/rollout_diag.py` on Euler, from the Nov 24 diagnosis): mean speed and turn
  command, share of 64-step windows with under 20 units of displacement, and cell coverage, for the checkpoints at
  iterations 100 / 300 / 500 / 1000.
- **Episodes:** 100 latency episodes per seed and condition, normal and wiped.
- **Statistics:** as the plan. The training seed is the unit, with IQM and stratified-bootstrap 95% CIs.
  - LSTM vs MLP (different runs): Welch's t with Holm.
  - LSTM vs the same LSTM wiped (same checkpoint, same episodes): paired over seeds, so a paired t (or Wilcoxon
    signed-rank) with Holm.

## 6. Implementation

The default of every new key must reproduce today's behaviour exactly.

**Env (`envs/navigation_env.py`, `configs/env/base_env.yaml`).**
- New key `env.on_goal: end | respawn | new_goal`, default `end`.
- In `step()`, when `on_goal != end`, success no longer sets `terminated`. Wrong-region failures still do; E8 doesn't
  use goal regions. A new `_goal_event(mask)` then runs on the successful envs:
  - `respawn`: resample `agent_pos` (at least `min_goal_distance` from the goal) and `facing_direction`, zero
    `last_speed` and `last_turning`, and set `integrated_pos` to the new position so a noisy grid restarts from the
    truth. The goal and layout stay.
  - `new_goal`: `_reset_goals(mask)`, with the minimum distance measured from the agent's current position, which
    already happens there. Also reset the goal information (`goal_seen`, `goal_age`, `last_seen_goal`,
    `frozen_goal`), since the last sighting belongs to the old goal. The position and layout stay.
- After a goal event, `step()` has to rescan and rebuild `obs` for the moved envs, and update `prev_dist`, so the
  returned observation shows the new trial. Today `obs` is built before the success check.
- `info["success"]` keeps meaning "reached a goal this step". A new `info["goal_event"]` is `success` when
  `on_goal != end`.
- **Goal-event bit:** one proprio slot that is 1 in the observation that starts a new trial and 0 otherwise.
  Mirowski fed the previous reward to the LSTM for the same reason. Without it, the agent has to infer from a jump in
  the rays that a respawn happened.
  - Size it by its own key, `env.information.goal_event_slot` (default false), not by `on_goal` and not under
    `reserve_info_slots`. Every earlier run then keeps its input size. Every E8 run sets it to true, so the
    single-goal scoring with `on_goal=end` keeps the slot the checkpoint was trained with, always at 0.
  - It goes in `information_dims` / `compute_proprio_dim` (`envs/env_utils.py:273`), the proprio size at
    `envs/navigation_env.py:224` and `get_observations`.
- Per-env event log for the latency evaluation: `trial_start_pos` (E, 2) and `trial_start_step` (E,), set at reset
  and at every goal event.

**Training (`algorithms/ppo.py`).**
- Rollouts need no change. Because `done = terminated | truncated` excludes goal events, the hidden state, the frame
  stack and GAE carry across trials, and the +1 is an ordinary reward.
- Check that the truncation bootstrap (`ppo.py:155`, and the recurrent rollout around `ppo.py:693`) still bootstraps
  only at the time limit.
- `evaluate_policy` (`ppo.py:400`) scores success as "reached any goal" and stops counting at the first termination.
  With several goals, every episode reaches the time limit and success saturates at 1.
  - When `on_goal != end`, count goal events per episode instead. Return them as the eval score, logged as
    "Eval Goals per Episode".
  - Early stopping must be off (`algorithm.early_stopping.enabled=false`): its 0.95 threshold assumes a rate in
    [0, 1]. Every run then uses the full budget, which also avoids the padding question.
  - `log_eval_auc` integrates the raw goals-per-episode curve. Its values are not in [0, 1], so E8's AUC is compared
    only within E8.

**Metrics (`utils/metrics.py`).**
- New `goal_latencies(agent, env, episodes, json_path, wipe_at_goal=False)`, with recurrent and MLP / frame-stack
  paths mirroring `completion_rate_recurrent` / `_mlp`.
- It returns an (episodes, K_max) array of ℓ_k, NaN where goal k wasn't reached, saved as `lat_values.npy` and
  `lat_wiped_values.npy` next to the other metric arrays.
- With `wipe_at_goal`, zero the recurrent state (`initial_recurrent_state`) or clear the stack wherever
  `info["goal_event"]` is set.
- This file was edited heavily on Nov 21–22 by the loop-closure session (DTW / revisit rescoring, md5 pinned on
  Euler), so check with it before editing.

**Entry point (`scripts/train.py`).**
- Add `_ongoal:respawn` / `_ongoal:new` to `variant_name` when not `end`.
- Build the CR / SPL / transfer env with `env.on_goal=end`, and run `goal_latencies` (normal and wiped) after it.

**Tests (`tests/test_multi_goal.py`).**
- `on_goal=end` gives bit-identical observations, rewards and dones to the current env for a fixed seed.
- `respawn` keeps goal and layout, moves the agent at least `min_goal_distance` from the goal, and sets neither
  `terminated` nor `truncated`.
- `new_goal` keeps layout and position and moves the goal.
- Episodes end only at `max_steps`.
- The goal-event bit is set exactly in the observation after an event, and the returned observation is the
  post-event one.
- With `goal_event_slot=true` and `on_goal=end`, the proprio has the same size as in training and the slot stays at 0.
  A checkpoint trained with several goals loads and scores in the single-goal env.
- `evaluate_policy` counts goals.
- `goal_latencies` gives ℓ = 1 for a scripted agent that walks the navmesh path.

**Other.**
- Smoke tests with MLP, FS16 and LSTM in both modes.
- Sweep script `scripts/e8_multi_goal.sh`, modelled on `scripts/e6_transfer.sh` (its settings block and `run()`
  carry over).

## 7. Pilot and decision points

**Single-maze pilot, the only E8 run for now (launched Nov 24).** Seed 100, 6 runs in `hard15x6_00`:
- arm A × {nothing, position} × {MLP, LSTM-BPTT256 at 3e-4};
- arm B × goal vector × {MLP, LSTM-BPTT64 at 1e-4}.

Launcher 22224181 (`E8_PILOT=1`, `--time=96:00:00`), timestamp 20261124_140957 (folder `multirun/20261124_140957/`),
training jobs 22224401–22224406, all running within a minute. 4G per run. The MLP results come within about 4 h. The
two arm-A LSTMs ran at 40–45 s/it in the 16-layout pilot, so about 12 h (72 h timeout). For the full sweep, pass
`E8_TIMESTAMP=20261124_140957`, but only after the go / no-go below and the user's go-ahead.

**Go / no-go after the pilot:**
1. **It learns at all.** The arm-A MLP must clearly beat the untrained agent (0.04 goals per 4096-step episode here)
   and not show the circling collapse of §7's 16-layout pilot (turn command at ±1, stuck in > 90% of 64-step
   windows). If it collapses again in one maze, run one single-goal control first (`env.on_goal=end`, MLP, this
   maze), which separates the multi-goal protocol from the maze. Any reward change (shaping, curriculum) is the
   user's call; the user ruled out a stuck penalty on Nov 23.
2. **Episode length:** at least 4 goals in 90% of episodes, else 8192 steps.
3. **Arm A:** the LSTM told the position should show R > 1.2 and a wiped-memory gain. If it doesn't, check the
   recurrent rollout and the goal-event bit before running the sweep. If the LSTM is flat even told the position,
   E8 has a design problem, and running more seeds won't fix it.
4. **Arm B:** R ≈ 1 for both backbones is the expected control result.

**Pilot result (Nov 25): steps 1–2 pass for the arm-A MLPs, steps 3–4 fail, because every LSTM and the arm-B MLP
learned nothing.** Seed 100, best.pt, 100 episodes of 4096 steps; ℓ the median per trial:

| Arm | Told | Backbone | Goals / episode (wiped) | ≥ 4 goals | ℓ goal 1 | ℓ goals 2–5 |
|---|---|---|---|---|---|---|
| A respawn | nothing | MLP | 10.33 (10.33) | 95% | 6 | 6–7 |
| A respawn | position | MLP | 9.19 (9.19) | | 4.1 | 2.8–3.7 |
| A respawn | nothing | LSTM-BPTT256 | 0.01 (0.01) | 0% | | |
| A respawn | position | LSTM-BPTT256 | 0.16 (0.19) | | | |
| B new goal | goal vector | MLP | 0.00 (0.00) | 0% | | |
| B new goal | goal vector | LSTM-BPTT64 | 0.06 (0.07) | | | |

- The arm-A MLPs move at full speed, cover 93–95% of the maze and are never stuck. The one told nothing transfers
  zero-shot to 84–100% single-goal success in 22 of the 25 unseen mazes (medium_maze 69%, hard_maze 87%). A loop-free
  maze can be solved by a reactive wall follower, so the first goal never needs memory.
- **Why the others learned nothing: the action sits at the clamp, not a memory failure.** Every flat run's
  deterministic action (32 envs × 1024 steps, iterations 100 / 300 / 1000) has speed ≤ 0 on 84–100% of steps and
  |turn| = 1.00, and its speed std grew to 1.3–2.4. The actor is a Gaussian with an unbounded mean that the env
  clamps to [−1, 1] × [0, 1] (`head.action_bound: clip`, the default of CleanRL / SB3 / rsl_rl). Once the mean is
  past a bound, most samples become the same action, the advantage has no signal, and the entropy bonus only widens
  the std. The two MLPs happened to find goals around iteration 300, before that set in. The clip head also starts
  with its speed mean near 0, the lower bound, so about half of its first samples stand still; tanh and Beta start
  at speed 0.5.
- KL early stopping (`target_kl` 0.04, break at 1.5×) never fired in any pilot run (median KL per update
  0.002–0.007), so the updates were small, not unstable.
- Three runs (A position MLP, A position LSTM, B LSTM) were OOM-killed at 4G in the final single-goal scoring. Their
  latencies above come from `rescore_latency.py` on Euler (best.pt, the same `evaluate_goal_latencies`). See the
  bug note below.

**Action-head screen (Nov 25, user: "Discrete 3 and heads"; `scripts/e8_action_heads.sh`).** Before measuring memory
with E8, check that a bounded policy learns where the clipped one went flat. Arm A told its position, `hard15x6_00`,
the pilot's settings otherwise, no transfer targets, 8G per run. Heads via the new `head.action_bound`:
- `clip` (the pilot's head, reference);
- `bound_loss` (rl_games' penalty on the mean beyond the bounds, coefficient 0.01);
- `tanh` (squashed Gaussian, `TanhGaussianPolicyHead`);
- `beta` (`BetaPolicyHead`; Chou et al. 2017, Hsu et al. 2020);
- discrete 3 (E4 Stage 3's action winner). It always drives at full speed, so it also changes the action space.

Each with MLP and LSTM-BPTT256, screening seeds 0–2, 30 runs. Reading: a head passes if its LSTM learns (clearly
above 0.04 goals per episode, mean speed not at the clamp). E8's sweep then uses the passing head with the best
seeds, and the paper reports the screen as a design choice, not a fix.

**Screen result (Nov 26, cancelled at the user's word after 9 of 30 runs; timestamp 20261125_093539).** `clip_mlp`
never ran: the 4G launcher OOM-killed its Hydra process when all 10 started together (the script's header now asks
for 8G). Goals per 4096-step episode, best.pt, seeds 0 / 1 / 2:

| Head | LSTM-BPTT256 (lr 3e-4) | MLP (lr 1e-4) |
|---|---|---|
| tanh | 0.92 / 0.05 / 0.11 | — |
| bound_loss | 0.79 / 0.04 / 0.01 (eval, cancelled at iteration ~560–610) | — |
| beta | — | 1.02 / 10.38 / 6.61 |
| discrete 3 | — | 12.01 / 0.77 / 2.65 |

- Bounding doesn't rescue the LSTM, and the MLP is a seed lottery too: the pilot's 9–10 goals were one seed (100).
- **The LSTM collapses to a constant action by iteration 100**, a different failure from the pilot's stand-still
  (`turn_diag.py`, 32 envs × 512 steps, deterministic). Untrained, LSTM and MLP turn gently with every head (|turn|
  0.01–0.14). At iteration 100 the tanh LSTM turns at 0.94, always the same way (it circles), and its features barely
  vary over time (std 0.024, MLP 0.374): the action no longer depends on what it sees. By iteration 1000 it zig-zags
  at the turn limit (78% sign flips) with its pre-squash std at 1.7–2.7, while every MLP's std shrank to ~0.005.
- Untested difference: the LSTMs train at 3× the MLPs' learning rate, which is what moves the head's bias fastest.
- The tanh head's entropy is the pre-squash Gaussian's (inherited from `GuassianPolicyHead.entropy`), so the bonus
  keeps rewarding a wider std after tanh has saturated the action.
- The Beta MLP's backbone features grow to |h| ≈ 500 by iteration 1000 (0.07 at init; no normalisation on the ReLU
  MLP), and its Beta std to 0.00–0.01: frozen at whatever it reached.

**LSTM probe (Nov 26, user: "run the probe and cancel all other runs for now"; `scripts/e8_lstm_probe.sh`).** Do the
MLPs' learning rate and no entropy bonus stop the early collapse? tanh / clip × `entropy_coeff` 0.005 / 0, all at lr
1e-4, LSTM-BPTT256, seed 0, the screen's settings otherwise. Each run is cut by the SLURM timeout after ~390 of its
1000 iterations, so the LR schedule matches the screen's. Reading: |turn|, its sign and the feature variation at
iterations 100 and 300 (`turn_diag.py`), and goals per episode in the eval curve, against the screen's tanh LSTM
seed 0 (lr 3e-4: |turn| 0.94 at iteration 100, 0.59 goals per 1024 steps at 300).

**Bug found, not fixed:** `utils/metrics.dynamic_time_warping` builds `A[:, None, :] - B[None, :, :]`, a
(4097, 4097, 2) float64 array plus copies, about 1 GB at its peak for a multi-goal episode, since a success there
runs the full 4096 steps. DTW against the first goal's path also has no meaning when an episode holds several goals.
`metrics.py` is shared with the other sessions, so E8's sweeps request 8G instead. A cleaner fix is
`scipy.spatial.distance.cdist`, or skipping DTW when `env.on_goal` isn't `end`.

**History of the design.**

*Easy-tier pilot (Nov 23, 6 × 4 braided `train_*`, 16 layouts, 2048-step episodes, timestamp 20261123133806; seed
100, 4 of 6 runs, the two LSTM-BPTT256 cancelled after about 4 h).* Latency ℓ is the median over 100 episodes in the
training mazes:

| Arm | Told | Backbone | Goals / episode (wiped) | ≥ 4 goals | ℓ goal 1 | ℓ later goals | CR single goal | SPL |
|---|---|---|---|---|---|---|---|---|
| A respawn | nothing | MLP | 25.4 (25.4) | 88% | 1.50 | 1.51 | 94% | 0.58 |
| A respawn | position | MLP | 19.0 (19.0) | 89% | 1.57 | 1.65 | 98% | 0.55 |
| B new goal | goal vector | MLP | 22.2 (22.2) | 92% | 1.66 | 1.73 | 100% | 0.57 |
| B new goal | goal vector | LSTM-BPTT64 | 34.6 (34.1) | 100% | 1.63 | 1.56 | 100% | 0.59 |

The memoryless MLP found its first goal as fast as the later ones, and wiping the LSTM's memory cost half a goal in
35. Nothing was left for memory to save; the user called the mazes too simple to show a difference.

*16-layout hard pilot (Nov 24, `hard15x6_*` redrawn every episode, 4096 steps, timestamp 20261124085559, launcher
22180704; seed 100, plus B's goal-vector LSTM at 1e-4, job 22181882).* Every run collapsed. Eval goals per episode
over the last evals: MLP 0.00–0.10, the arm-A LSTMs 0.00 and 0.04–0.08, the arm-B LSTMs 0.00. Training return fell to
−0.244, the discounted time penalty with no goal at all, with value loss about 0. All runs were cancelled after
about 5 h (user's call: "stop any runs still running since they will fail anyway").
- Rollouts of the arm-A MLP told nothing (`rollout_diag.py`, 64 episodes of 4096 steps, deterministic):

| Policy | Goals / episode | Speed | \|turn\| | Stuck (64-step windows) | Coverage |
|---|---|---|---|---|---|
| Untrained, sampled actions | 0.00 | 0.30 | 0.63 | 34% | 9% |
| Iteration 100 | 0.02 | 0.21 | 0.32 | 93% | 3% |
| Iteration 500 | 0.08 | 0.86 | 1.00 | 88% | 6% |
| Iteration 1000 | 0.11 | 0.92 | 1.00 | 97% | 4% |
| Easy-tier MLP (iteration 1000), in the hard mazes | 2.36 | 1.00 | 0.15 | 2% | 48% |

- The trained policy circles in place: full speed with the turn command pinned at the bound. A policy that works
  exists (the easy-tier MLP reaches 2.4 goals per episode zero-shot and covers half the maze), but training never
  found it.
- Cold start (untrained agent, sampled actions, 128 episodes of 4096 steps, share of episodes with at least one
  goal; with respawn): hard_maze 5%, medium_maze 9%, `train_*` 13–20%, `hard15x6_00` 3–4%, `hard15x6_*` 6–7%. The
  goal rate a single hard15x6 layout gives training at the start is close to hard_maze's, where E4 learns. Layout
  diversity was the remaining difference, and the user chose one fixed layout ("dont vary the environment on every
  episode then, that makes the problem too hard to solve"; "use one of the hard generated mazes. But once you pick
  one, keep it fixed").
- Bug found in the sweep script and fixed: the MLP runs (jobs 22180778, 22180783) were OOM-killed at the default 2G in
  the final single-goal scoring ("Evaluating completion rate"). Every E8 run now requests 4G.

**Euler infrastructure (both pilots).**
- E8 runs from its own clone, `/cluster/scratch/eazevedo/semproj/e8_multi_goal/code`: Euler's HEAD 04ced13 with the
  local tree rsynced over it, md5-checked. The shared `~/semproj-rl-comparison` isn't synced, because the other
  sessions' queued jobs import it when they start. SLURM WorkDir, `import utils` and `hydra.runtime.cwd` are all the
  clone.
- Tests passed there first: `test_multi_goal`, `test_revisit_metrics`, the submitit import order, and a 2-iteration
  room-set LSTM run with transfer.
- Re-syncing the clone: never use `--delete` without excluding `multirun/` and `outputs/`. Scratch purges files
  after about two weeks without access.

## 8. Runs and cost

| Block | Conditions | Runs |
|---|---|---|
| A | {nothing, position} × {MLP, FS16, LSTM-BPTT256} | 30 |
| B | goal vector × {MLP, LSTM-BPTT64} | 10 |
| **Total** (the pilot's 6 included) | | **40** |
| Optional | A × LSTM-BPTT64, if slots allow | +10 |

- **Training:** no run stops early, so each uses the full 1000 iterations. Timing on the hard15x6 mazes (112 walls;
  ray casting scales with the wall count, so one layout costs the same as 16):
  - MLP: 13 s/it, about 3.7 h.
  - FS16 and LSTM-BPTT64: 22 s/it, about 6 h.
  - LSTM-BPTT256: 90–100 s/it in a 10-iteration probe, 40–45 s/it in the 16-layout pilot at iteration about 370, so
    12–28 h. `timeout_min=4320` (72 h), because the speed of one config varies up to 2× between Euler nodes.
  - Final scoring (latency with and without the wipe, single-goal CR / SPL, 25 transfer targets): about 10–35 min per
    run.
  - In total about 280–420 slot-hours: 10 × 12–28 h for the arm-A LSTMs plus 15 × 4 h (MLP: A 10, B 5) and
    15 × 6 h (FS16 in A 10, LSTM-BPTT64 in B 5). On 16 slots, the 10 BPTT256 runs set the wall clock.
- **Latency evaluation:** 2 × 100 episodes of 4096 steps per seed, part of the final scoring above.

## 9. Risks

| Risk | Reading / fallback |
|---|---|
| Told nothing, arm A shows no recurrent gain | Expected if localisation is the bottleneck (H13). Told the position decides. |
| Told the position, arm A shows no gain either, even at BPTT256 | Check the recurrent rollout and the goal-event bit. If it persists, report it as a limit of recurrent PPO over long horizons and keep E2 as the memory result. |
| Value non-stationarity: the return now counts future goals | Standard in this protocol (Mirowski, Banino). γ = 0.999 gives a horizon of about 1000 steps, shorter than the episode. |
| The LSTM's learning rate is a confound | Settled by `e6_goal_lr`: arm B's LSTM at 1e-4 (§4). |
| Teleporting breaks loop-closure labels | Aux losses are off in E8. If they're turned on later, `LoopLabeler` must treat a respawn like a reset. |
| No backbone learns, as with 16 layouts | Go / no-go 1 (§7): single-goal control in the same maze, then the user decides on shaping or a curriculum. |
| One layout lets the weights memorise the maze, so arm A may test localisation more than memory | That is what told-the-position separates (H13). Transfer to the 15 other hard15x6 layouts shows how much is layout-specific. |

## 10. Where it goes

- **Paper:** a panel next to Fig. 3 (E2): ℓ_k by goal index per backbone, with the wiped LSTM dashed, one panel per
  arm. Plus a Table 1 row for the wiped-memory gain.
- **Narrative:** E2 shows memory of a cue in a hand-built room. E8 shows memory of a goal in a hard maze, and when it
  pays off: only if the agent can localise (arm A told the position vs told nothing), and not when the goal vector
  and a learned map already give the route (arm B). It also connects "be told" to "remember": the position
  complements memory.

## References

- Mirowski et al. 2017, Learning to Navigate in Complex Environments (arXiv 1611.03673): goal fixed within an
  episode, agent respawned after each find, previous reward as an LSTM input, the "Latency 1 : > 1" measure.
- Banino et al. 2018, Vector-based navigation using grid-like representations (Nature 557): the same respawn
  protocol, with grid codes for agent and goal.
- Duan et al. 2016, RL²: Fast Reinforcement Learning via Slow Reinforcement Learning (arXiv 1611.02779): recurrent
  state kept across trials of one task.
- Wijmans et al. 2023, Emergence of Maps in the Memories of Blind Navigation Agents (ICLR 2023): recurrent agents
  build map-like memories without being asked to, shown with decoding probes on the recurrent state.
