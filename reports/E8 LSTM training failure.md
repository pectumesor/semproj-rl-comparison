# E8: why the LSTM doesn't learn, and how to proceed

*Nov 27 2026. For the supervisor meeting. Runs: E8 single-maze pilot (timestamp 20261124_140957), action-head screen
(20261125_093539, cancelled after 9 of 30 runs), LSTM probe (20261126_120403). Diagnostics on Euler in
`/cluster/scratch/eazevedo/semproj/e8_multi_goal/` (`screen_diag.py`, `turn_diag.py`, `probe_diag.py`,
`gate_diag.py`, `cell_time_diag.py`). Spec: `reports/E8 multi-goal episodes spec.md` §7.*

## Summary

- **In E8's fixed hard maze (`hard15x6_00`, 4096-step episodes, the goal stays and the agent respawns after each
  find), no LSTM run has learned.** That's 11 runs over 4 action heads, 2 learning rates and 2 entropy settings.
  The best LSTM run reaches 0.92 goals per episode. The MLP reaches 1–12, depending on the seed.
- **The failure is not memory.** The LSTM collapses to one constant action within its first 100 PPO iterations, before
  memory could matter: circling at full turn, spinning in place, or standing still. It then never recovers.
- **Mechanism, measured:**
  1. The LSTM's input becomes nearly constant: 10–20× larger than at init, with only 1–4% of that varying over time.
  2. The LSTM sums this constant drive into its cell state, and within 8–32 steps 30–75% of the cell units sit where
     tanh(c) is flat.
  3. The output is then the same in every environment (spread 0.000–0.001 across 32 envs), so the action no longer
     depends on what the agent sees. The gradient through the saturated units is close to zero.
  4. The MLP has no cell to accumulate in and no saturating nonlinearity, so the same constant offset doesn't hurt it.
- **Ruled out:**
  - the starting behaviour (untrained, LSTM and MLP behave the same). The *scale* of the initial weights is not ruled
    out, see option 7;
  - the action head (clip, bound loss, tanh, beta: no change);
  - the learning rate (3e-4 and 1e-4 both collapse);
  - the entropy bonus (0.005 and 0 both collapse);
  - episode length (saturation is complete after ~30 steps).
- **This matches the PPO representation-collapse literature** (Moalla et al. 2024) and the plasticity-loss work that
  finds layer normalisation is the most reliable fix (Lyle et al. 2023; Juliani & Ash 2024). Recurrent-RL papers
  that make LSTMs competitive also give the policy a direct path from the current observation and train separate
  actor and critic networks (Ni et al. 2022).
- **Proposal:** a 4-run, 300-iteration probe before any E8 sweep. It tests SB3 / CleanRL weight initialisation (the
  repo uses PyTorch's defaults everywhere), an observation skip connection and input LayerNorm, each alone, then all
  three together. Cost: about 4.5 h of four Euler slots, plus about a day of code and tests.
- **Probe result (Nov 27, iteration 100, 8 runs with the tanh and clip heads): no fix stops the collapse.**
  - LayerNorm removes the cell saturation, and hidden states differ across envs again.
  - The policy still settles on circling or standing still, 0.00–0.06 goals.
  - The saturation sits in the policy mean at the action bound, not in the LSTM.
  - So the remaining suspects are the weak early reward signal and the PPO settings, not the architecture.
  - Details in §4, "Fix probe result".
- **Final results (Nov 29), details at the end of §4:**
  - Resetting at the goal instead of respawning doesn't help: the plain LSTM still spins in place, so the
    multi-goal protocol is not the cause.
  - Under the same tanh head without the entropy bonus, the MLP also only reaches 0.12 goals per episode (1–12 in
    the screen), so the head and the entropy bonus matter as much as the backbone.
  - The LayerNorm-LSTM with the clip head learned in 1 seed of 3: 1.66, 0.00 and 0.13 goals per episode.
  - Next probe: the LayerNorm-LSTM with the MLP's working settings (beta or discrete head, entropy 0.005).

## 1. What was run

| Runs | Backbone | Heads | lr | Entropy | Seeds | Goals per 4096-step episode |
|---|---|---|---|---|---|---|
| Pilot (Nov 24) | LSTM-BPTT256 | clip | 3e-4 | 0.005 | 100 | 0.01 (told nothing), 0.16 (told position) |
| Pilot | MLP | clip | 1e-4 | 0.005 | 100 | 10.33 (told nothing), 9.19 (told position) |
| Screen (Nov 25) | LSTM-BPTT256 | tanh | 3e-4 | 0.005 | 0 / 1 / 2 | 0.92 / 0.05 / 0.11 |
| Screen | LSTM-BPTT256 | bound loss | 3e-4 | 0.005 | 0 / 1 / 2 | 0.79 / 0.04 / 0.01 (eval, cancelled at ~600 of 1000 iterations) |
| Screen | MLP | beta | 1e-4 | 0.005 | 0 / 1 / 2 | 1.02 / 10.38 / 6.61 |
| Screen | MLP | discrete 3 | 1e-4 | 0.005 | 0 / 1 / 2 | 12.01 / 0.77 / 2.65 |
| Probe (Nov 26) | LSTM-BPTT256 | tanh, clip | 1e-4 | 0.005, 0 | 0 | 0.00–0.06 for all four (eval, ~380 iterations) |

Everything is arm A told its position (grid code), `hard15x6_00`, γ 0.999, goal radius 16, colour off, no early
stopping. The MLP is not reliable either: its 9–10 goals in the pilot came from a single seed.

## 2. What goes wrong

**The LSTM collapses to a constant action early.** The deterministic action was measured over 32 envs × 512 steps:

| Run | Iteration | \|turn\| | Mean turn per env | Sign flips | Speed | Feature variation over time |
|---|---|---|---|---|---|---|
| LSTM, untrained (any head) | 0 | 0.01–0.14 | same | 0% | — | 0.002 |
| MLP, untrained | 0 | 0.07–0.14 | same | 0% | — | 0.001 |
| MLP (beta), learned | 100 | 0.06 | 0.02 | 10% | 0.65 | 0.374 |
| LSTM tanh, lr 3e-4 | 100 | 0.94 | 0.94 (circles) | 0% | 0.58 | 0.024 |
| LSTM clip, lr 1e-4 | 100 | 1.00 | 1.00 (circles) | 0% | 0.77 | 0.021 |
| LSTM clip, lr 1e-4, no entropy | 100–300 | 1.00 | 1.00 | 0% | 0.00 (spins in place) | 0.03 |
| LSTM tanh, lr 1e-4 | 300 | 0.03 | 0.03 | 0% | 0.00 (stands still) | 0.019 |

Untrained, the two backbones behave the same. By iteration 100 the MLP's features follow the observation, while the
LSTM's barely change over time: its action has become a constant. Which constant it lands on (circle, spin, stand)
depends on the head and seed, so this is not an action-head problem. The pilot's clip LSTMs, which stood still at the
clamp, were the same failure.

**Inside the LSTM, the input turns constant and the cell saturates.** `gate_diag.py` measured the last layer of the
2-layer LSTM, with "saturated" meaning |pre-activation| > 4 for sigmoid gates, and > 2.5 for the tanh gate g and the
cell:

| Run | Iteration | LSTM input \|x\| | Input variation over time | Cell saturated | g saturated |
|---|---|---|---|---|---|
| any, untrained | 0 | 0.07 | 0.010 | 0% | 0% |
| clip, lr 1e-4, no entropy | 100 | 0.64 | 0.011 | 47% | 0% |
| clip, lr 1e-4, no entropy | 300 | 1.13 | 0.028 | 74% | 32% |
| tanh, lr 1e-4 | 300 | 1.63 | 0.053 | 72% | 50% |
| tanh, lr 3e-4 (screen) | 1000 | 0.45 (max 32) | 0.386 | 25% | 32% |

**The cell saturates within tens of steps, not over the episode.** `cell_time_diag.py` followed the last layer's cell
from the episode start, at iteration 300:

| Run | Steps 0–8 | Steps 8–32 | Steps 32–2048 | Spread of h across envs |
|---|---|---|---|---|
| clip, no entropy | \|c\| 1.6, 29% saturated | \|c\| 5.7, 75% | \|c\| 8.9–9.8, 75% | 0.000 |
| tanh, entropy 0.005 | \|c\| 2.0, 36% | \|c\| 4.4, 73% | \|c\| 4.9, 73% | 0.001 |
| tanh, no entropy | \|c\| 0.9, 6% | \|c\| 2.2, 32% | \|c\| 2.5, 31% | 0.19–0.27 |

**The chain:**
1. Early in training, the cheapest gradient direction is a shared offset in the embedding, because the
   advantage-weighted gradient averaged over states points the same way everywhere.
2. The LSTM's forget gates sum that offset into the cell at every step, so the cell runs into tanh's flat region
   within ~30 steps.
3. The output h = o · tanh(c) is then the same in every state and every environment, so the action is constant.
4. The gradient through tanh(c) is about 1 − tanh² ≈ 0, so the observation-dependent signal that would undo the
   collapse can't get back in.
5. The entropy bonus then widens the action std (to 1.2–2.7, against ~0.005 for the MLPs), and at the turn limit the
   circling becomes zig-zagging.

The MLP has no state to accumulate the offset in and no saturating unit, so it keeps learning. Its ReLU features grow
to |h| ≈ 500 by iteration 1000, which is harmless for it but would saturate an LSTM.

The same LSTM code learns elsewhere in the project: medium_maze at 100% success with lr 3e-4 (E0), and E6's
one-maze goal-vector runs with no stalled seed at lr 1e-4. What E8 adds is a learning signal that is weak early on:
the first goal in a 15 × 6 maze is rare under a random policy (the MLP's seeds already range 1–12 goals). Then the
collapse wins before the observation pathway has learned anything. This last point is a reading of the evidence,
not a measurement.

## 3. What the literature says

**Representation collapse is a known PPO failure.** Moalla et al. (2024) show that PPO's features lose rank under
non-stationary targets, and that the trust region stops protecting the policy once the representation has degraded.
The actor's performance then collapses whatever the critic does. Their fix is an auxiliary loss on the feature
dynamics (Proximal Feature Optimization). Our input-independent features are an extreme case of this.

**Plasticity loss and normalisation.**
- Lyle et al. (2023) find layer normalisation to be the most effective architectural intervention for keeping a
  network trainable.
- Juliani & Ash (2024) study plasticity loss in on-policy RL (PPO) specifically. LayerNorm fixes the training-
  performance loss, though not always generalisation.
- Ba et al. (2016) introduced layer normalisation for exactly this case, stabilising hidden-state dynamics in
  recurrent networks. Its LSTM variant normalises the gate pre-activations and the cell, which is where our
  saturation sits.

**How recurrent RL baselines are built.**
- Ni et al. (2022) make recurrent model-free RL competitive across POMDP benchmarks. Their implementation trains
  separate recurrent encoders for actor and critic, because a shared encoder destabilised the gradients (the two
  losses have very different gradient scales). It also feeds the current observation's embedding to the policy and
  value MLPs alongside the RNN output. Ni et al. (2023) list removing those shortcuts as a deviation from that
  baseline.
- Our agent shares one LSTM between actor and critic and has no shortcut. The only route from the observation to the
  action passes through the saturating cell.
- Ni et al. (2023) also separate memory length from credit-assignment length, and find that better memory
  architectures don't fix long-horizon credit assignment. That fits E8: the bottleneck is credit for reaching the
  first goal, not memory.

**Recurrent PPO details.** Pleines et al. (2022) list hidden-state handling at sequence starts as a correctness
detail, but find that refreshing stale hidden states does not noticeably help. R2D2 (Kapturowski et al. 2019) uses
burn-in against stale states in replay. Stale states are not our problem: the collapse is visible in fresh
deterministic rollouts.

**Memory architectures under sparse reward.**
- Malegaonkar et al. (2026) report that sparse reward with a small penalty freezes every memory architecture they
  test, and that an exploration bonus (E3B / NovelD) fixes it.
- RLBenchNet (2025) finds LSTM/GRU fail tasks that Mamba-2 and GTrXL learn.
- SRU (Yang et al. 2025) finds recurrent policies poor at spatial memory, with LSTMs stuck in dead ends.

**Dense extra signal.**
- Auxiliary losses (Mirowski et al. 2017, depth and loop closure; Jaderberg et al. 2017, UNREAL) give the
  representation gradient that doesn't depend on reward. The repo already has depth and loop-closure heads (E4).
- Kickstarting (Schmitt et al. 2018) trains a student with an annealed distillation loss toward a teacher's policy,
  while the student keeps maximising its own reward. Here the teacher could be the MLP that already finds 10 goals.

## 4. Options

Ranked by how directly each one attacks the measured mechanism, then by cost. Each can be checked with the probe
design: seed 0, ~300 iterations, reading the turn, feature variation and cell saturation at iterations 100 and 300.

| # | Change | Why it should help | Cost | Effect on the E8 comparison |
|---|---|---|---|---|
| 1 | **Observation skip connection:** the heads get [LSTM output, observation embedding] | A reactive path that doesn't pass through the cell, so the observation gradient survives saturation. Ni et al. 2022's baseline has it | Small code change in the recurrent agent and factory, one config flag | The LSTM agent can do everything the MLP does, plus memory. "Memory helps" is then read from the wipe-at-goal control (same net, memory wiped at each goal), which is cleaner |
| 2 | **LayerNorm-LSTM** (Ba et al. 2016), or LayerNorm on the LSTM input | Removes the growing constant drive and keeps the cell out of saturation. The best-supported plasticity fix (Lyle 2023, Juliani & Ash 2024) | Custom LSTM cell, slower than cuDNN on CPU too. Input-only LN is one line | Architecture change. Reported as part of the LSTM baseline |
| 3 | **Separate actor and critic LSTMs** (Ni et al. 2022) | Removes the gradient-scale clash on the shared encoder | Roughly doubles the recurrent compute | Same |
| 4 | **Auxiliary depth or loop-closure loss** (Mirowski 2017; existing E4 heads) | Dense, reward-independent gradient into the representation | Config only, but depth needs channel 3 masked for a valid comparison (validity pitfall 5) | Changes what the agent is trained on, so it needs its own arm |
| 5 | **Kickstart from the MLP** (Schmitt et al. 2018) | Dense supervision from step 0, annealed away | New loss term plus a teacher checkpoint | The student starts from the MLP's behaviour, so memory gains must exceed a kickstarted-without-memory control |
| 6 | **Exploration bonus** (E3B / NovelD; Malegaonkar 2026) | Makes the first goal less rare for every backbone, which also fixes the MLP seed lottery | Reward change: your call | Changes the task for all arms |
| 7 | **SB3 / CleanRL initialisation:** orthogonal weights, gain √2 in hidden layers, 0.01 on the policy output, 1 on the value output, zero biases; orthogonal LSTM weights with zero biases (CleanRL's recurrent PPO) | Every layer here uses PyTorch's default init, which shrinks activations layer by layer: the untrained embedding gives \|x\| 0.07, varying by only 0.010 over time. Gain √2 keeps the observation-dependent part of the features at order 1 from the first update, so it is not swamped by the shared offset that starts the collapse. Andrychowicz et al. (2021) rank the 0.01 policy-output init among the choices that matter most in on-policy RL | One init function in the factory, no new parameters | None: standard practice, applies to every backbone. The MLP arms would need rerunning for a like-for-like comparison |

**Recommendation:** a 4-run probe with tanh head, lr 1e-4 and no entropy bonus (the least-collapsed probe setting).
Three arms each add one fix, and the fourth adds all three:
- (a) SB3 / CleanRL init (option 7), the cheapest;
- (b) observation skip connection (option 1);
- (c) input LayerNorm (option 2);
- (d) all three.

All four run at once, ~4.5 h.
- If one fix stops the collapse, rerun the screen's 3 seeds with it, then the E8 pilot.
- If none does, the failure is the weak early signal rather than the architecture. Options 4–6 are then the next
  step, and they need a decision on the reward or the training protocol.

**Fix probe, running (Nov 27, user: "run the 4-run probe with the init, skip and LayerNorm fixes";
`scripts/e8_lstm_fix_probe.sh`, timestamp 20261127_112139).**

New settings:
- `weight_init: default | orthogonal` (`configs/base.yaml`; `models/network_utils.orthogonal_init_`);
- `backbone.obs_skip` (`RecurrentAgent.forward` concatenates the embedding; `utils.factory.head_input_dim`);
- `backbone.layer_norm: none | input | cell` (`models/backbones/lstm_backbone.LayerNormLSTM`; the GRU takes `none` /
  `input`).

Run names get `_fx:` plus `o` / `s` / `c` / `i`, which keeps the longest E8 name at 251 bytes. Runs without a fix keep
their old names.

The LayerNorm arm uses `cell`, not input-only LayerNorm. The measured LSTM input was already |x| ≈ 0.5–1.6, so
normalising it changes little. The saturation is in the cell, and only the LayerNorm-LSTM normalises that.

Checks:
- **Module checks on Euler pass:** shapes, `done` resets, old checkpoints load, and the init gains are exactly
  √2 / 0.01 / 1.
- **Init scale:** with orthogonal init the untrained embedding varies 10× more across observations (0.232 against
  0.022).
- **Constant input with forget gates near 1:** the plain LSTM ends 92% saturated, the LayerNorm-LSTM 3%.
- **Smoke trainings pass:** each fix and all three, LSTM and GRU, MLP, CNN, the discrete head, and aux heads with the
  skip.
- **Speed:** the LayerNorm-LSTM is 14% slower per minibatch.

**Clip-head copy, running (Nov 27, user: "Also launch probe runs using the gaussian policy head, and relying on the
environment clamping (like most libraries do)"; `scripts/e8_lstm_fix_probe_clip.sh`, timestamp 20261127_114759).**
- **Runs:** the same four arms with `head.action_bound=clip`, the unbounded Gaussian clamped by the env, as SB3,
  CleanRL and rsl_rl do. Reference: the first probe's clip run at lr 1e-4 without entropy, which spun in place from
  iteration 100.
- **Memory:** 2G per job. The first probe's runs peaked at 0.84 GB, so all eight probe jobs run at once.

**Fix probe result at iteration 100 (Nov 27; `fix_probe_diag.py`, 32 envs × 1024 steps per checkpoint).**
The resolved configs were checked: lr 1e-4, entropy 0, the right head and the right fixes in every run.

| Arm | Head | \|turn\| | Turn flips | Speed (share at 0) | Cell saturated | h across envs | Goals / 1024 steps |
|---|---|---|---|---|---|---|---|
| reference (no fix) | tanh | — | — | — | 30% | 0.000–0.001 | 0.00–0.06 |
| orth | tanh | 0.95 (0.99 at it. 200) | 0% | 0.90 (0%) | 9% (26% at it. 200) | 0.173 | 0.00 |
| skip | tanh | 0.37 | 37% | 0.03 (22%; 91% at it. 200) | 27% (49%) | 0.141 | 0.06 |
| ln | tanh | 0.94 | 0% | 0.66 (0%) | 1% | 0.164 | 0.00 |
| all | tanh | 0.69 | 1% | 0.29 (0%) | 3% | 0.132 | 0.06 |
| orth | clip | 1.00 | 0% | 1.00 (0%) | 30% | 0.080 | 0.00 |
| skip | clip | 0.55 (per-env mean 0.01) | 89% | 0.10 (85%) | 3% | 0.067 | 0.00 |
| ln | clip | 0.76 | 0% | 0.97 (0%) | 1% | 0.001 | 0.00 |
| all | clip | 0.41 | 11% | 0.00 (100%) | 3% | 0.223 | 0.06 |

The eval curves agree: 0.00–0.16 successes per eval through iterations 140–220 in all eight runs.

- **No fix stops the collapse.** Every arm settles on one behaviour by iteration 100, the same three as before:
  - circling at full turn (orth, ln);
  - standing still or zig-zagging in place (skip, all with the clip head);
  - a slow fixed arc (all with the tanh head).
- **The fixes do repair what they target, yet the behaviour still collapses:**
  - LayerNorm keeps the cell unsaturated (1–3% against 30%).
  - Hidden states now differ across envs (0.07–0.22 against 0.000–0.001); only ln with the clip head is still identical.
  - Cell saturation and identical hidden states are therefore a consequence of the collapse, not its cause.
- **Where the collapse sits:** with distinct hidden states and no turn flips, the agent still turns at ±1 in every
  env. It is the policy *mean* that saturates: past the env clamp for the clip head, at the flat end of tanh for the
  tanh head. There the action stops responding to the gradient, so nothing pulls it back. This is the same failure as
  the earlier flat MLP runs (memory note "action clamp collapse").
- **The updates are not too large:** mean KL per update is 0.002–0.006 and the KL break never triggers.
- **Training reward got worse in 6 of 8 runs as they collapsed** (−0.05…−0.10 at iteration 5 → −0.19…−0.24 at
  iteration 100–200; the two orth runs started at −0.40 and rose to −0.21). PPO is not climbing towards a better
  local optimum here.
- **Reading, a hypothesis:**
  - with γ = 0.999 and a goal found in under 2% of episodes, the advantages carry almost no signal;
  - normalised, they push the mean in a random direction until it reaches the saturated region, which absorbs it;
  - the MLP survives this in some seeds (the 1–12-goal lottery).
- **Per this section's decision rule, the failure is the weak early signal rather than the LSTM architecture**, and
  options 4–6 are the next step.
- **One confound remains:** the probes run at lr 1e-4 without the entropy bonus, while the MLP successes ran at the
  screen's settings. A 1-run MLP control under the probe's exact settings would show whether *these PPO settings*
  collapse the MLP too, i.e. whether the LSTM is special at all. It costs one Euler slot for ~4 h and needs your
  go-ahead.
- The runs continue to their timeout; the check at iteration 300 is pending.
- **Update 16:05: the LayerNorm-LSTM with the clip head (`ln_clip`, job 22676309) started to learn at iteration
  ~250.**
  - Eval goals per episode, iterations 240–280: 0.06, 0.04, 0.18, 0.76, 0.70, 1.02, 1.44, 1.56, 1.04.
  - Training reward over the same stretch: −0.22 → −0.07.
  - This is the best E8 LSTM so far (the previous best was 0.92) and inside the MLP's 1–12 range. It is a steady
    climb over nine evals, not a single eval spike.
  - It had circled at iteration 100 with identical hidden states, so it recovered from the collapse rather than
    avoiding it.
  - The other seven runs stay at 0.00–0.20.
  - One seed only, and the run ends at its SLURM timeout (~17:50, ~390 iterations). `train.py` cannot resume from a
    checkpoint.
  - **Iteration 300 (`fix_probe_diag.py`, 32 envs × 1024 steps):**
    - `ln_clip` is the only arm whose policy came out of the collapse.
      - The features vary twice as much over time as at iteration 100–200 (0.27 against 0.13).
      - Its hidden state now differs across envs (0.226, from 0.001 at iteration 100 and 0.010 at 200).
      - Turn flips rise to 9% from 0%, and the cell stays unsaturated (2%).
      - It finds 0.44 goals per 1024 steps, and 34% of the envs find at least one.
    - The other seven are still collapsed, and the plain-LSTM arms are getting worse:
      - orth circles at full turn with both heads; its cell saturation keeps rising (tanh 9 → 35%, clip 30 → 59%).
      - skip_clip zig-zags in place (97% turn flips, mean turn 0.00).
      - all_clip stands still (speed 0 in every step).
      - ln with the tanh head circles at 0.91, unsaturated.
    - LayerNorm keeps the cell from saturating in all four of its runs, but only with the clip head did the policy
      escape.
  - **3-seed rerun, submitted (user: "Yes, launch 3 seeds"; `scripts/e8_lstm_ln_clip_seeds.sh`, launcher job
    22715533, storage `e8_lstm_ln_clip`):**
    - the probe's `ln_clip` overrides, checked against its resolved `overrides.yaml`;
    - seeds 0–2, the full 1000 iterations (1200-min timeout, ~15 h at 0.9 min per iteration), 8G for the final
      scoring;
    - it queues behind the MLP control and the goal-end test under the memory cap, so the third seed may start a
      few hours after the first two.

**MLP control, submitted (Nov 27, user: "Yes, launch it"; `scripts/e8_mlp_control.sh`, launcher job 22703334,
storage `e8_mlp_control`).**
- **Run:** one MLP with the probe's exact settings: tanh head, lr 1e-4, no entropy bonus, default init, seed 0, 8G
  for the final scoring. The screen's MLPs already ran at lr 1e-4, so this control isolates the entropy bonus and
  the head, not the learning rate.
- **Reading:** if it collapses as well, the PPO settings are to blame and not the LSTM; if it learns, the LSTM is.
- **Timing:** it waits until the tanh probe's jobs free the group memory cap at about 17:20.
- **First try lost to an Euler node fault (Nov 27, 21:12):**
  - The MLP control (job 22728547) and the goal-end LSTM (22728548) ran on eu-g3-084. Both ended in `NODE_FAIL`
    after 3 h 51 min.
  - Both had slowed down well before that: the MLP from 9 s to ~84 s per iteration, the goal-end LSTM from 37 s to
    ~280 s.
  - The MLP got to iteration 164 and the goal-end LSTM to 50.
- **Partial result: under the probe's settings the MLP drifts the same way.**
  - At iteration 100 it drives a fixed one-sided arc: \|turn\| 0.71, signed 0.68, 0.5% turn flips, speed 0.45.
  - It finds 0.03 goals per 1024 steps, and its eval goals per episode stay at 0.00–0.05 through iteration 164.
  - The LSTM "all" arm with the tanh head looks the same.
  - So under tanh, lr 1e-4 and no entropy bonus the drift to a fixed action is not specific to the LSTM. The MLPs
    that learned in the screen had the entropy bonus 0.005 and the beta or discrete head.
  - This is one seed at 164 of 1000 iterations, so the MLP may still recover later, as `ln_clip` did.
- **Resubmitted (Nov 27, 23:08) as direct jobs (`LAUNCH=direct`, no launcher):**
  - jobs 22758313 (MLP) and 22758316 (goal-end LSTM), 3G each and 6 h each, the most that fits beside the three
    `ln_clip` seeds;
  - at 7–12 s per iteration the MLP should finish its 1000 iterations in ~3 h;
  - the final scoring may then run out of memory at 3G, but its checkpoints and eval curves come first.

**Does the respawn protocol saturate the recurrent state? (Nov 27, user's question.)** The E1–E4 LSTMs learned,
slower than the MLP, in episodes that end at the goal. E8 instead respawns the agent and resets only after 4096
steps.
- **The direct version is ruled out:** the state does not fill up over the long episode.
  - The cell saturates within 8–32 steps of a reset, long before 4096 steps matter.
  - The LayerNorm arm keeps the cell unsaturated and still collapses.
- **The protocol is still the main suspect for the weak signal:**
  - the reward is −1/4096 per step and +1 per goal, 8× sparser per step than at 512 steps;
  - almost every BPTT window starts mid-episode;
  - the goals the MLP finds are spread over long episodes.
- **The clean test, submitted (user: "Yes, launch it"; `scripts/e8_lstm_goal_end.sh`, launcher job 22704678,
  storage `e8_lstm_goal_end`):**
  - one LSTM run with the reference probe run's exact overrides (timestamp 20261126_120403: tanh, lr 1e-4, no
    entropy bonus, default init, BPTT256, seed 0), except `env.on_goal=end`;
  - the episode resets at the goal, the 4096-step cap stays, and the goal-event slot stays in the input (always 0);
  - if it learns, the multi-goal protocol is the cause, not the LSTM.
  - It also waits for the memory cap. Both queued runs together need 16G, which fits once the tanh probe ends.
  - Lost to the node fault at iteration 50 (0.00–0.01 eval goals so far) and resubmitted as job 22758316; see the
    MLP control above.
- **`ln_clip` 3-seed rerun, at 23:05:**
  - seed 0 is at iteration 338: it learned again, from iteration ~225 (eval goals per 25 iterations 0.06, 1.10,
    1.10, 0.54, 0.15), and has dropped back since;
  - seeds 1 and 2 are at iterations 180 and 138, still at 0.00.

**Final results of the controls and the `ln_clip` seeds (Nov 29).**

| Run | Iterations | Eval goals per episode, last 100 iterations | Final scoring (goals / episode) | Behaviour |
|---|---|---|---|---|
| `ln_clip` seed 0 | 1000 | 0.18–0.48 (peak 1.10 at ~260) | **1.66** | learned at ~250, then unstable |
| `ln_clip` seed 1 | 1000 | 0.00 | 0.00 | never left the collapse |
| `ln_clip` seed 2 | 1000 | 0.12–0.20 | 0.13 | slow climb from ~350 |
| MLP control (tanh, entropy 0) | 1000 | 0.11–0.18 | 0.12 | fixed arc at it. 100, little learning after |
| goal-end LSTM (`on_goal=end`) | 450 (timeout) | success rate 0.02–0.04 | — | spins in place from it. 100 |
| reference: screen MLPs (beta / disc3, entropy 0.005) | 1000 | — | 1.02–12.01 | — |

- **The respawn protocol is not the cause.**
  - With the episode ending and resetting at the goal, the plain LSTM collapses the same way: it spins at
    \|turn\| 0.93 by iteration 100 and 0.99 at 300–400, with speed 0.01 and 0% turn flips.
  - It stays at a 0.00 success rate until iteration 225 and 0.02–0.04 after.
  - Its training reward falls (−0.06 → −0.25) just as in the respawn runs.
- **The probe's PPO settings also cripple the MLP:**
  - the MLP with the tanh head and no entropy bonus ends at 0.12 goals per episode;
  - the screen's MLPs reached 1–12 with the entropy bonus and the beta or discrete head;
  - so the head and the entropy bonus matter at least as much as the backbone. The LSTM is still worse under the
    same settings: 0.00–0.06 with the tanh head.
- **The LayerNorm-LSTM with the clip head is the first LSTM to learn in E8, but in 1 seed of 3.**
  - Seed 0 scores 1.66 goals per episode, inside the MLP's range.
  - Seeds 1 and 2 stay near zero. The mean (0.60) is below every screen MLP but one.
  - Seed 0's eval curve dropped from 1.10 to 0.13–0.48 after its peak while its training reward kept rising (to
    +0.12), so the gain is unstable.
- **Not yet combined:** the LayerNorm-LSTM with the settings under which the MLP learns (beta or discrete head,
  entropy 0.005). The screen's beta and discrete LSTMs were cancelled before they ran. This is the obvious next
  probe, about 6 runs (2 heads × 3 seeds, ~14 h each).
- **Bug fixed** in the direct mode of `scripts/e8_mlp_control.sh` / `scripts/e8_lstm_goal_end.sh`: stdout to a file
  is block-buffered, so the timeout kill lost all of the goal-end run's `[PPO]` lines. Direct mode now sets
  `PYTHONUNBUFFERED=1`. The goal-end curve above comes from W&B (run `pscioeoy`) and its checkpoints.

**Why the LSTM learned in E0–E4 but not in E8 (Nov 29, user: "LSTM was learning before on the other mazes.
Whats happening now?").** The earlier results (plan doc) show the LSTM never learned in a hard maze, and E8's maze is
harder still.

| Room | Walls (extent 1200 × ~500) | Goal in view | MLP | LSTM | Source |
|---|---|---|---|---|---|
| four_room, two_room, T/I maze | 14 (smaller rooms) | 52–53% | 0.96–0.99 | 0.99–1.00 | E0 room probe, AUC |
| C_maze | 20 | 16% | 0.93 | 0.96 | E0 room probe, AUC |
| medium_maze | 24 | 12% | 0.57 | 0.81 | E0; in E1, 13 of 15 LSTM seeds end at ≤ 0.62 success |
| hard_maze | 68 | 7% | 0.18 | **0.00** | E0 room probe; E0 8192-step probe 0.05; E4 confirmation 0.03–0.11 ("near the floor") |
| hard15x6_00 (E8) | **112** | — | 1–12 goals / episode | 0.00–0.06 (one `ln_clip` seed 1.66) | this report |

- **The LSTM learned where an untrained agent reaches the goal often**, so the reward arrives within the first
  iterations: rooms with the goal in view half the time, C_maze and medium_maze.
- **In hard_maze it already sat at the floor in E0 and E4.** That was read as "slower than the MLP" because the MLP
  was weak there too (0.18).
- **E8's maze has 112 walls in the same footprint as hard_maze's 68**, and the E8 runs add three things E4 found to
  hurt the LSTM:
  - BPTT 256 (hard_maze 0.04 against window 64's 0.11);
  - the probes' lr 1e-4 (the LSTM's worst rate at every window in the E4 pilot, 0.01–0.02);
  - the tanh head without the entropy bonus, which also brings the MLP down to 0.12.
- **So E8 is not a new failure.** It is the known hard-maze failure, now with a measured mechanism:
  1. The goal is almost never found, so the advantages carry no signal.
  2. The policy mean drifts to the action bound.
  3. The LSTM, which learns more slowly, loses that race more often than the MLP.
- **What would make E8 work:**
  - run it in a maze where the LSTM is known to learn (medium_maze or C_maze, fixed for all of E8);
  - use the LSTM's E4-tuned settings: lr 3e-4, BPTT 16–64, the clip head with entropy 0.005, and optionally the
    LayerNorm cell.
  - Memory can only show an effect once the reactive baseline learns at all.

**medium_maze pilot, running (Nov 29, user: "Yes, pilot medium_maze").**
- **Launcher:** `scripts/e8_multi_goal.sh` with two new options, `E8_MAZE` (the training maze) and `E8_A_LSTM=64`
  (arm A's LSTM at BPTT64). Run as `E8_PILOT=1 E8_MAZE=rooms/medium_maze.json E8_A_LSTM=64`: launcher job 22949531,
  timestamp 20261129_104259, storage `e8_multi_goal`.
- **Runs:** the original E8 pilot's 6 configs at seed 100:
  - arm A (respawn) × {told nothing, told its position} × {MLP, LSTM-BPTT64};
  - arm B (new goal, told the goal vector) × {MLP, LSTM-BPTT64}.
- **Settings:** the E4-tuned defaults, i.e. the clip head, entropy 0.005, the MLP at lr 1e-4, arm A's LSTM at 3e-4
  and arm B's at 1e-4 (user-confirmed, Nov 24). The rest is unchanged: 4096-step episodes, γ 0.999, goal radius 16,
  colour off, sensor range 1000.
- **Transfer targets:** every hard15x6 and perfect15x6 maze plus hard_maze.
- **Checks:** the arm A and arm B LSTM configs pass the smoke test in medium_maze.
- **First read (Nov 29, 11:10).** Overrides checked in every run's `overrides.yaml`. Eval goals per episode, means
  per 25 iterations:

  | Run | Job | Iteration | Eval goals per episode |
  |---|---|---|---|
  | A, told nothing, MLP | 22949582 | 241 | 0.00 0.06 0.08 0.10 0.20 0.33 0.32 0.18 0.23 0.61 |
  | A, told nothing, LSTM-BPTT64 | 22949579 | 111 | 0.00 0.06 0.12 0.10 **0.79** |
  | A, told position, MLP | 22949577 | 219 | 0.00 0.00 0.02 0.13 0.29 0.89 1.60 1.66 **2.20** |
  | A, told position, LSTM-BPTT64 | 22949580 | 104 | 0.00 0.04 0.08 0.13 |
  | B, goal vector, MLP | 22949578 | 214 | 0.00 0.24 0.30 0.18 0.18 0.32 0.42 0.61 0.71 |
  | B, goal vector, LSTM-BPTT64 | 22949581 | 119 | 0.00 0.20 0.15 0.11 0.09 |

  - **No run collapsed: all six find goals by iteration 100, and the LSTMs too.** In hard15x6_00 every plain LSTM
    stayed at 0.00–0.06.
  - **The LSTM told nothing is ahead of its MLP at equal iterations:** 0.79 against ~0.20 at iteration ~100–125.
  - **Told its position, the MLP leads:** it reaches 2.20 by iteration ~220.
  - Too early to rank anything: one seed, a quarter of the budget, and the LSTMs run at half the MLPs' speed.
- **Second read (Nov 29, 12:48).** The MLPs have finished 1000 iterations; the LSTMs are at ~500–565. Eval goals
  per episode, means per 25 iterations:

  | Run | Iteration | Peak (iteration) | Latest bins |
  |---|---|---|---|
  | A, told nothing, MLP | 1000 | 8.06 (~900) | 5.60 8.06 6.13 6.29 6.46 7.59 |
  | A, told nothing, LSTM-BPTT64 | 524 | **10.84 (~375)** | 10.54 10.84 2.57 0.21 0.11 0.16 0.13 0.11 |
  | A, told position, MLP | 997 | 8.64 (~725) | 5.19 4.84 5.68 6.34 6.60 7.08 7.95 |
  | A, told position, LSTM-BPTT64 | 504 | 3.74 (~475) | 0.14 0.66 2.26 2.48 2.83 3.74 3.24 |
  | B, goal vector, MLP | 1000 | 1.00 (~500) | 0.58 0.80 0.74 0.81 0.79 |
  | B, goal vector, LSTM-BPTT64 | 565 | 0.20 (~50) | 0.00–0.05 since iteration ~250 |

  - **The LSTM told nothing learned the maze best of all six:** 9–11 goals per episode from iteration ~200 to ~375,
    above either MLP's best (8.06, 8.64). Then it **collapsed within 25 iterations**, to 0.1–0.2, and has stayed
    there for 150 iterations.
  - **The collapse shows in eval first.** Eval fell 10.84 → 0.12 between iterations 375 and 390, while the
    stochastic training reward only drifted down (1.6 per iteration at 360, 1.3 at 390, 0.9 at 420). The policy
    std stayed at ~1.0, so exploration noise was still doing much of the work.
  - **Checkpoint diagnostic: the speed mean drifted below the clamp.** `medium_diag.py` (in the e8_multi_goal
    scratch folder, run on the login node): 32 envs × 1024 steps per checkpoint, the raw (pre-clamp) mean of the
    clip head, and goals of the mean policy and of the sampled one. The env clamps turn to [−1, 1] and speed to
    [0, 1].

    | Checkpoint | Goals/1024, mean (sampled) | Raw turn: \|mean\|, share > 1 | Raw speed: mean, share ≤ 0, p10 | Std [turn, speed] |
    |---|---|---|---|---|
    | iter_100 | 0.31 (0.59) | 1.16, 54% | 0.53, 36%, −0.16 | 0.83, 1.16 |
    | iter_200 | 1.97 (1.50) | 1.20, 65% | 2.31, 0%, 2.15 | 0.77, 1.33 |
    | iter_300 | 2.38 (1.88) | 1.27, 69% | 2.83, 0%, 2.61 | 0.56, 1.44 |
    | best.pt (~375) | **2.97** (1.66) | 1.67, 87% | 2.21, 2%, 1.01 | 0.43, 1.59 |
    | iter_400 | 0.25 (0.97) | 1.86, **99%** | 1.46, **48%**, −0.82 | 0.40, 1.53 |
    | iter_500 | 0.22 (0.31) | 0.96, 51% | −0.11, **66%**, −2.34 | 0.38, 1.54 |

    - **While it worked,** the speed mean sat at 2–3, far above the clamp at 1, so the agent always ran at full
      speed. The turn was bang-bang: past ±1 in 69–87% of steps. 2.97 goals per 1024 steps is ~12 per 4096-step
      episode, matching the eval peak.
    - **The collapse:** between best.pt and iteration 400, the speed mean's spread across states widened (p10 from
      1.01 to −0.82). In 48% of steps the mean policy now stands still, and by iteration 500 in 66%. The turn went
      past ±1 in 99% of steps at iteration 400.
    - **Why nothing pulls it back:** outside [0, 1] the clamp makes every raw speed act the same, so the
      environment gives no gradient on the mean there. Only samples that land inside the range carry signal. With a
      speed std of ~1.5, the sampled policy still moves often enough to collect some reward (0.97 goals at 400). That
      is why training reward fell slowly while eval crashed.
    - **Mechanism:** the same one as the hard15x6_00 collapses (the policy mean past the action bound), here after
      the run had learned the task. The entropy bonus kept widening the speed std (1.16 → 1.59), while the turn's
      std shrank (0.83 → 0.38).
  - **The LSTM told its position is still climbing** (3.2–3.7 at iteration 500); the MLP was at ~5 at the same point.
  - **Arm B's LSTM is dead** since iteration ~250, as in hard15x6_00. Arm B's MLP plateaus at ~0.8: a new goal
    position after every goal is much harder than respawning at a fixed one.
  - **Checkpoint selection hides the collapse.** `train.py` loads `best.pt` for the final metrics, so the told-nothing
    LSTM will be scored at its peak. The eval curves are the honest record; the AUC reflects the collapse.
- **Final read (Nov 29, all six at 1000 iterations; launcher 22949531 completed with evaluate_metrics and the transfer
  table `transfer_20261129_104259.csv`).** Eval goals per episode, last four 25-iteration bins:

  | Run | Peak | Last bins | |
  |---|---|---|---|
  | A, told nothing, MLP | 8.06 | 5.60 8.06 6.13 6.29 6.46 7.59 | learned |
  | A, told nothing, LSTM-BPTT64 | 10.84 (~375) | 0.14 0.12 0.14 0.16 0.16 | collapsed at ~390, never recovered |
  | A, told position, MLP | 8.64 | 6.34 6.60 7.08 7.63 | learned |
  | A, told position, LSTM-BPTT64 | **11.07 (1000)** | 9.81 10.16 9.94 10.11 10.15 11.07 | **best run, still climbing** |
  | B, goal vector, MLP | 1.00 | 0.80 0.74 0.81 0.79 | plateau |
  | B, goal vector, LSTM-BPTT64 | 0.20 | 0.04 0.05 0.04 0.05 | never learned |

  - **In arm A, the LSTM ends above the MLP when told its position** (11.07 against 7.63) and was above it when told
    nothing until it collapsed (10.84 against the MLP's later best of 8.06). One seed, so only a direction.
  - The told-position LSTM shows no sign of the clamp collapse by iteration 1000; I have not run the checkpoint
    diagnostic on it.
- **Beta-head pilot, running (Nov 29, user: "Yes, pilot Beta").** `scripts/e8_lstm_beta_pilot.sh`: the told-nothing
  LSTM-BPTT64 config exactly (overrides checked against the clip run's `overrides.yaml`; the head, the policy and the
  KL code are identical in the scratch clone), with `head.action_bound=beta`. The Beta's support is the action box,
  so its mean can't leave [0, 1] × [−1, 1]. Seed 100, storage `e8_lstm_beta`, launcher job 23002779. It passes the
  smoke test in medium_maze. The clip run took 4 h with its scoring.
  - **What to compare:** whether it reaches the clip run's ~10 goals per episode, and whether it stays there past
    iteration 390. If it learns more slowly but holds, the head choice trades speed for stability; it would then need
    the same change in the other arms before it could become the E8 default.
- **Loop closure coefficient ablation, running (Nov 29, user: "make do an ablation loop closure coeficients").**
  `scripts/e8_lc_coeff.sh`, launcher 23008354, storage `e8_lc_coeff`. It runs the told-nothing LSTM-BPTT64 clip
  config of the pilot plus the loop closure head, seed 100:
  - **Coefficients:** 0.01 / 0.03 / 0.1 / 0.3 / 1.0 (array 23008398_0–4) at thresholds 80 / 160, plus 0.1 at E4's
    20 / 40 (23008397);
  - **Routing:** `loop_closure_grad=backbone`, depth off;
  - **Reference:** the pilot run at coefficient 0.

  Why these settings is in `reports/Loop closure auxiliary loss gradients.md` ("Update Nov 29"). Two code changes
  came first:
  - **Respawn reset:** the label history now restarts at every respawn (`algorithms/ppo.py`, `collect_rollout`).
    Tested in `tests/test_loop_closure_respawn.py`.
  - **Bug fixed, storage name over the folder limit:** with loop closure on, an E8 LSTM's storage name was 270
    bytes, over the 255-byte limit (`scripts/train.py`, `run_names`). Such a run would fail at its first write.
    Names over the limit now also shorten `frame_stack` to `fs` and the routing `-backbone` to `-bb`, and the new
    threshold suffix is `-e80-160`. Names under the limit are unchanged.
  - **Bug fixed, name parsers:** `scripts/e4_promotion.py` didn't know the keys `range`, `og`, `denc` and `fx`, so
    the field before them swallowed them. `scripts/report_to_wandb.py` didn't know `og` and `fx`. Both now also map
    `fs` back to `frame_stack`.

- **Results of the Beta pilot and the loop closure ablation (Nov 30, all at 1000 iterations, seed 100, told
  nothing, medium_maze).** The eval curves are means per 25 iterations. The zero-speed share is the share of sampled
  speed commands at or below 0 after the clamp, from W&B. The gradient ratio is the loop closure / task gradient
  norm on the LSTM over the last 20 iterations.

  | Run | Peak | Last 4 bins | Zero-speed share, first / last 20 it | LC positive rate, first / last | LC / task gradient, late |
  |---|---|---|---|---|---|
  | clip, no aux (pilot) | 10.84 (~375) | 0.14 0.12 0.14 0.16 | — | — | — |
  | Beta, no aux | 0.78 (~775) | 0.41 0.26 0.14 0.15 | — | — | — |
  | clip + LC 0.01, 80 / 160 | 0.16 | 0.08 0.04 0.10 0.11 | 0.43 / 0.68 | 0.42 / 0.10 | 0.03 |
  | clip + LC 0.03, 80 / 160 | 0.01 | 0.00 0.00 0.00 0.00 | 0.45 / **0.99** | 0.43 / 0.00 | — |
  | **clip + LC 0.1, 80 / 160** | **12.61 (~900)** | **12.61 11.75 11.29 12.39** | 0.45 / **0.02** | 0.42 / 0.34 | 0.27 |
  | clip + LC 0.3, 80 / 160 | 2.34 (~550) | 1.62 1.18 1.48 1.38 | 0.47 / 0.22 | 0.41 / 0.41 | 0.88 |
  | clip + LC 1.0, 80 / 160 | 2.53 (~300) | 0.18 0.20 0.20 0.26 | 0.38 / 0.11 | 0.43 / 0.46 | 2.6 |
  | clip + LC 0.1, 20 / 40 | 2.20 (~450) | 0.60 0.51 0.78 0.96 | 0.42 / 0.21 | 0.71 / 0.42 | 0.14 |

  - **LC 0.1 at 80 / 160 is the best E8 run so far.** It started late (~350), reached 10.4 by ~525 and held 11–12.6
    to the end. Its agent still moves (zero-speed share 0.02), the only run here without the clamp collapse. That is
    above both arm A MLPs (7.6) and level with the told-position LSTM (11.07).
  - **The failures are the clip collapse, not loop closure.** At 0.03 the agent stopped completely (99% of speed
    samples at 0). At 0.01, 68% were. That's the stopping state of the pilot run, which had no aux at all.
  - **The dose-response is not monotonic** (0.03 dead, 0.1 best, 0.3 weak). With one seed, the run-to-run lottery
    of the clip head dominates, so this does not show that 0.1 is the right coefficient. It shows 0.1 can work, and
    that 1.0 is too strong: there, the loop closure gradient on the LSTM is 2.6× the task's late in training.
  - **The thresholds matter for the label.** 80 / 160 halves the early positive rate (0.42 against 0.71 at
    20 / 40). At coefficient 0.1, 80 / 160 ended at 12.4 and 20 / 40 at 0.96. That is one seed each.
  - **Beta never saturates, but it doesn't learn the task.** The checkpoint diagnostic (`medium_diag.py`, all 10
    checkpoints) puts the mean turn under 0.95 and the mean speed above 0.05 in every state, so the clamp collapse
    is gone. But:
    - the speed mean sits at 0.3–0.5, half speed, where the clip run drove at full speed;
    - the speed's Beta stays wide (α + β = 4–8), while the turn's sharpens (α + β from 12 to 46–55);
    - goals per 1024 steps stay at 0.1–0.6, against 2–3 for the clip run before its collapse.

    `best.pt` (eval 1.03 per 1024 steps) is a constant policy: speed 0.52 and turn 0.03 in every state, the same
    in all 32 envs. The entropy bonus pulls a Beta toward uniform (its maximum is α = β = 1), so it works against
    committing to full speed at the bound. That is a hypothesis, not tested.

- **Seeds 101–104 of loop closure 0.1 at 80 / 160, running (Nov 30, user: "launch 4 more seeds of LC 0.1 at
  80/160").**
  - **Launch:** launcher 23062125, `scripts/e8_lc_coeff.sh` with the new `E8_LC_SEEDS` / `E8_LC_COEFFS` /
    `E8_LC_TIMESTAMP` / `E8_LC_ETA20` options, on the ablation's timestamp 20261129_225643.
  - **Jobs:** 23062364_0–3 (seeds 101–104).
  - **Sweep folder:** `A_nothing_lstm64_lc_eta80_seeds101-102-103-104`, so the first sweep's job configs aren't
    overwritten.
  - **Reference, running (Nov 30, user: "Yes, launch it"):** the same config with the aux head off, seeds
    101–104. Launcher 23063450 (`E8_LC_REFERENCE=1`), jobs 23063674_0–3, sweep folder
    `A_nothing_lstm64_noaux_seeds101-102-103-104`. Its storage name matches the pilot's told-nothing LSTM, so
    seed 100 of the reference is the pilot run.
  - **Interim read, Nov 30 14:50 (iterations ~600–630 of 1000).** Seed 100 had reached 10.4 goals per episode by
    ~525. The new seeds have not:

    | Seed | Peak eval | Mean of all evals | Last evals |
    |---|---|---|---|
    | 101 | 0.18 | 0.03 | 0 since ~275 |
    | 102 | 0.32 | 0.01 | 0 since ~100 |
    | 103 | 2.50 (~425) | 0.45 | falling, 0.2–0.5 |
    | 104 | 0.12 | 0.00 | 0 throughout |

    So far, seed 100's 12.4 looks like a lucky seed rather than an effect of loop closure 0.1. The reference seeds
    haven't started yet.
  - **Checkpoint diag on seeds 101–104 (Nov 30, user: "Yes, run the diag").** `medium_diag.py` on iterations
    200 / 400 / 600 and `best.pt`, deterministic policy, 32 envs × 1024 steps. The table gives the share of states
    whose raw mean is past the clamp:

    | Seed | Speed ≤ 0, it. 200 / 400 / 600 | \|Turn\| > 1, it. 200 / 400 / 600 | Goals / 1024 steps at 600, mean / sampled | Behaviour at 600 |
    |---|---|---|---|---|
    | 101 | 33% / 97% / 63% | 57% / 61% / 100% | 0.00 / 0.19 | stopped, then turning hard in place |
    | 102 | 100% / 98% / 100% | 17% / 62% / 64% | 0.00 / 0.00 | standing still |
    | 103 | 40% / 44% / 47% | 86% / 95% / 96% | 0.22 / 0.75 | still drives (speed mean 0.9), turn at the clamp |
    | 104 | 100% / 100% / 100% | 100% / 71% / 100% | 0.00 / 0.00 | spinning one way (per-env turn mean 2.1) from it. 200 |

    **All four seeds show the clip clamp collapse, so loop closure 0.1 did not prevent it.** Three stopped moving.
    Seed 103 still drives but has its turn saturated, and its eval fell from 2.5 to 0.2–0.5. Seed 100 was the only
    run of five that escaped it. That matches the earlier result that no head or architecture fix (bound loss, tanh,
    Beta, orth / skip / LayerNorm) stops the collapse.
  - **Final result, loop closure 0.1 vs no loop closure, seeds 100–104 (all finished Nov 30 – Dec 1).** Peak is the
    best single eval; "end" is the mean of the last 20 evals (iterations 905–1000); the metrics column is the
    post-training goals-per-episode eval, normal / LSTM state wiped at every goal.

    | Seed | LC 0.1: peak | LC 0.1: end | LC 0.1: metrics | No LC: peak | No LC: end | No LC: metrics |
    |---|---|---|---|---|---|---|
    | 100 | 12.61 (~900) | ~12 | — | 10.84 (~375) | ~0.14 | — |
    | 101 | 0.18 | 0.06 | 0.08 / 0.08 | 1.14 (~630) | 0.15 | 0.76 / 0.91 |
    | 102 | 0.32 | 0.01 | 0.23 / 0.23 | 0.10 | 0.00 | 0.03 / 0.03 |
    | 103 | 2.50 (~425) | 0.19 | 1.22 / 1.04 | 0.10 | 0.00 | 0.02 / 0.02 |
    | 104 | 0.12 | 0.00 | 0.04 / 0.04 | 9.58 (~975) | 5.71 | 7.17 / 7.23 |

    - **One of five seeds learns in each arm.** With loop closure, seed 100 (from ~350, held to the end). Without it,
      seed 100 (then collapsed at ~390) and seed 104 (from ~825, 7.3 per 25-iteration bin at the end, still rising).
    - **Loop closure 0.1 shows no effect on whether the LSTM learns.** The outcome is decided by when, and whether,
      a seed escapes the clamp collapse, and that's a seed lottery in both arms. The earlier "LC 0.1 is the best E8
      run" was seed 100's luck.
    - **Memory:** where the LSTM learned (no LC, seed 104), wiping its state at every goal doesn't lower the score
      (7.17 against 7.23).

## 5. Questions for the supervisor

1. Is an architecture change to the LSTM (skip connection, LayerNorm) acceptable as "the LSTM baseline"? Most
   recurrent-RL baselines include both, but it means E1–E4's LSTM results used a plainer network than E8 would.
   Rerunning a few E1/E4 LSTM configs with the fix would keep the paper consistent.
2. Is a reward change (exploration bonus) or kickstarting from the MLP acceptable? Both change what "learning from
   scratch" means.
3. The MLP itself is a seed lottery in this maze (1–12 goals). Should E8 use an easier fixed maze, so that memory and
   not exploration is what separates the arms?
4. E8 was a late addition. Should it stay in the workshop paper, or move to the semester report as a negative result
   with this diagnosis, given the end-of-January presentation?

## Smaller findings

- **The tanh head's entropy bonus rewards a wider std even after tanh has saturated the action.** Its entropy is the
  pre-squash Gaussian's (`models/heads/policy_head.py`, inherited from `GuassianPolicyHead.entropy`). Not fixed. It
  matters only if the tanh head is kept with a nonzero entropy coefficient.
- **The screen's `clip_mlp` run was never submitted:** the 4G launcher OOM-killed one of its 10 Hydra processes. The
  header of `scripts/e8_action_heads.sh` now asks for 8G.
- **The learning rates differed between the backbones** in the pilot and the screen (LSTM 3e-4, MLP 1e-4). The probe
  removed that difference and the collapse stayed, so it is not the cause.

## References

- Andrychowicz et al. (2021). What Matters in On-Policy Reinforcement Learning? A Large-Scale Empirical Study. ICLR. [arXiv:2006.05990](https://arxiv.org/abs/2006.05990)
- Huang et al. (2022). The 37 Implementation Details of Proximal Policy Optimization. ICLR Blog Track. [link](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/) (orthogonal init; the LSTM variant's init)
- Ba, Kiros, Hinton (2016). Layer Normalization. [arXiv:1607.06450](https://arxiv.org/abs/1607.06450)
- Jaderberg et al. (2017). Reinforcement Learning with Unsupervised Auxiliary Tasks (UNREAL). [arXiv:1611.05397](https://arxiv.org/abs/1611.05397)
- Juliani, Ash (2024). A Study of Plasticity Loss in On-Policy Deep Reinforcement Learning. NeurIPS. [arXiv:2405.19153](https://arxiv.org/abs/2405.19153)
- Kapturowski et al. (2019). Recurrent Experience Replay in Distributed Reinforcement Learning (R2D2). ICLR. [OpenReview](https://openreview.net/forum?id=r1lyTjAqYX)
- Lyle et al. (2023). Understanding Plasticity in Neural Networks. ICML. [arXiv:2303.01486](https://arxiv.org/abs/2303.01486)
- Malegaonkar et al. (2026). [arXiv:2608.05111](https://arxiv.org/abs/2608.05111) (sparse reward with a small penalty freezes memory architectures; exploration bonuses fix it)
- Mirowski et al. (2017). Learning to Navigate in Complex Environments. ICLR. [arXiv:1611.03673](https://arxiv.org/abs/1611.03673)
- Moalla, Miele, Pyatko, Pascanu, Gulcehre (2024). No Representation, No Trust: Connecting Representation, Collapse, and Trust Issues in PPO. NeurIPS. [arXiv:2405.00662](https://arxiv.org/abs/2405.00662)
- Ni, Eysenbach, Salakhutdinov (2022). Recurrent Model-Free RL Can Be a Strong Baseline for Many POMDPs. ICML. [arXiv:2110.05038](https://arxiv.org/abs/2110.05038)
- Ni, Ma, Eysenbach, Bacon (2023). When Do Transformers Shine in RL? Decoupling Memory from Credit Assignment. NeurIPS. [arXiv:2307.03864](https://arxiv.org/abs/2307.03864)
- Pleines, Pallasch, Zimmer, Preuss (2022). Generalization, Mayhems and Limits in Recurrent Proximal Policy Optimization. [arXiv:2205.11104](https://arxiv.org/abs/2205.11104)
- RLBenchNet (2025). [arXiv:2505.15040](https://arxiv.org/abs/2505.15040)
- Schmitt et al. (2018). Kickstarting Deep Reinforcement Learning. [arXiv:1803.03835](https://arxiv.org/abs/1803.03835)
- Yang et al. (2025). Spatially-enhanced recurrent units (SRU). [arXiv:2506.05997](https://arxiv.org/abs/2506.05997)
