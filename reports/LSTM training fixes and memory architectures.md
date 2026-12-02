# Getting the LSTM to train in E8, and which memory architectures to add

*Dec 1 2026. Literature check after the E8 / E9 failures. Builds on `reports/E8 LSTM training failure.md` (its §3
already covers representation collapse, plasticity loss, LayerNorm, Ni et al.'s recurrent baselines, stale hidden
states, sparse-reward memory benchmarks, aux losses and kickstarting), so this note only adds what that one doesn't
have and ranks what to try next.*

## 1. What we know, in one paragraph

In medium_maze about 1 seed in 5 of the LSTM learns, with or without loop closure (aux 0.1: 12.4 / 0.08 / 0.23 /
1.22 / 0.04 goals per episode; no aux: 0.14 / 0.76 / 0.03 / 0.02 / 7.17). In the hard maze none does. Every failed
run that was checked has the same end state: the **policy mean has drifted past the env's action clamp** (speed ≤ 0,
or turn at ±1). Out there every action has the same effect, so the advantage carries no signal back to the mean.
Already ruled out as fixes:
- tanh, bound-loss and Beta heads (Beta avoids the clamp, but learns a half-speed constant policy);
- lr 1e-4 vs 3e-4, entropy 0 vs 0.005;
- orthogonal init, an observation skip and LayerNorm (LayerNorm removes the cell saturation; 1 of 3 seeds learned);
- the multi-goal protocol (the LSTM also collapses with `on_goal=end`).

Not yet tried: the **discrete action head** on the LSTM in E8, the **GRU**, **observation / value normalisation**,
**separate actor and critic networks**, a **clipped-action-aware gradient**, and anything that strengthens the early
signal (**shaping, curriculum, exploration bonus, kickstarting**).

## 2. Fixes for the collapse, from the literature

### 2.1 The action head and the clamp

- **Clipped Action Policy Gradient (CAPG; Fujita & Maeda, ICML 2018).** For a Gaussian whose samples the env
  clips, CAPG replaces the log-density of a clipped sample by the log of the whole tail mass beyond the bound. The
  estimator stays unbiased and has lower variance than the usual one, which ignores the bounds. Our clip head uses
  the usual one (`GuassianPolicyHead.log_prob_action` scores the unclipped sample). Samples beyond the bound then
  push the mean with gradients that carry no information about the outcome, which matches the random drift we see.
  - Caveat: once the mean is far past the bound, every sample is clipped and CAPG's gradient on the mean is near 0
    too. So it should slow the drift, not undo a finished collapse.
  - Cost: a few lines in `log_prob_action` (Normal CDF for samples at the bounds). PPO and TRPO code:
    [pfnet-research/capg](https://github.com/pfnet-research/capg).
- **Beta policy (Chou et al., ICML 2017).** It is bias-free under bounds and converges faster than the Gaussian
  with TRPO / ACER on MuJoCo. Ours learned a half-speed constant policy. A likely cause is ours, not the paper's: the
  entropy bonus pulls a Beta toward uniform (α = β = 1), against committing to full speed at the bound. The cheap
  check is the Beta head with entropy 0.
- **Discrete actions.** A categorical head has no clamp at all. In E4 it was the most reliable choice (Stage 3:
  discrete 3 beats continuous by +0.22 AUC on hard_maze, Holm p 0.0085, and has the tightest seeds). In the E8
  screen, the discrete MLP reached 12.0 / 0.8 / 2.7 goals per episode. **The LSTM never ran with it in E8**: those
  runs were cancelled.

### 2.2 Normalisation and the actor-critic split

- **Observation normalisation.** Andrychowicz et al. (ICLR 2021, 250k agents) call it crucial on every environment
  but one, and recommend always using it. **Value normalisation** had large effects in both directions, so they
  advise testing it. The repo has neither: only per-minibatch advantage normalisation, which they found matters
  little. Our rays are bounded in [0, 1], so observation normalisation should matter less here than on MuJoCo. But
  the returns are tiny: −1/4096 per step at γ 0.999, plus +1 per goal. That makes value normalisation the more
  plausible of the two.
- **Separate actor and critic networks** (Ni et al. 2022, already in the failure report). Our agent shares one LSTM
  between the actor and the critic, so the value loss can drag the shared state around while the policy has no
  signal. This is still untested.

### 2.3 The weak early signal

This is the root cause the failure report settled on. The goal is rare under a random policy, so the advantages are
mostly noise, and noise is what walks the mean out to the clamp.

- **Potential-based shaping with the geodesic distance to the goal.** This is the standard reward of embodied
  PointGoal navigation, the setting where LSTMs train at scale: the change in geodesic distance to the goal, a small
  per-step cost and a terminal success bonus (Wijmans et al. 2020, DD-PPO; reused in Wijmans et al. 2023). Being
  potential-based, it leaves the optimal policy unchanged (Ng et al. 1999), as E2's junction shaping does. The
  policy never sees the reward, so nothing leaks into its input. The navmesh path to the goal already exists
  (`utils/navigation_mesh`).
  - What it changes for E8: learning speed and AUC then describe the shaped task, as in E2. The latency ratio and the
    memory-wipe check are measured after training, so they are unaffected.
  - **A reward change is the user's call.** A stuck penalty was ruled out on Nov 23; this is a different kind of
    change.
- **Curriculum on goal distance**: spawn near the goal first, then farther. It needs no reward change, only the
  spawn sampler. Reverse curricula like this are standard for sparse-reward goal reaching.
- **Exploration bonus.** RND (Burda et al., ICLR 2019) is simple and works with PPO through a second value head. Its
  known drawbacks are the initialisation of the random network and a bonus that fades as the predictor adapts.
  Malegaonkar et al. (2026, already cited) fix frozen memory agents under sparse reward with E3B / NovelD.
- **Kickstarting** (Schmitt et al. 2018): a distillation loss toward a teacher, weighted down over training, while
  the student also learns from its own reward. In DMLab-30 the student matched a from-scratch agent in about 10×
  fewer steps, and it can surpass the teacher. Here the teacher would be the MLP that finds 8–12 goals. For a fair
  memory comparison it needs a kickstarted MLP control.

### 2.4 Plasticity and collapse in PPO

These are covered in the failure report: Moalla et al. 2024 (PFO), Lyle et al. 2023 and Juliani & Ash 2024
(LayerNorm). Two additions:
- **Dohare et al. 2023** report policy collapse in long PPO runs with Adam. Follow-up work (weight clipping, 2024)
  traces it to a growing KL between successive policies. Our KL stays at 0.002–0.006 per update, so this doesn't
  look like our failure.
- **Lyle et al. 2023** find that plasticity loss can happen without saturated units. That fits our result:
  LayerNorm removed the saturation, and the collapse stayed.

## 3. Memory architectures worth adding

Ordered by evidence for our setting and by cost in this repo (CPU, PyTorch, recurrent PPO with BPTT windows).

| # | Architecture | Evidence | Fit and cost here |
|---|---|---|---|
| 1 | **GRU** (already implemented) | POPGym (Morad et al., ICLR 2023; 13 memory models, 15 tasks): the GRU is the best general-purpose model. Memory Gym (Pleines et al., JMLR 2025): the GRU beats Transformer-XL by large margins on all endless tasks, and E8's long respawn episodes are close to that setting. In our E2 the GRU-BPTT64 equals LSTM-BPTT256 (4/5 solved at L = 128) | No new code. Its state is a convex mix, bounded in [−1, 1], with no unbounded cell to accumulate an offset, so the saturation path of the LSTM doesn't exist. It doesn't remove the clamp problem in the head. **First to try** |
| 2 | **Fast and Forgetful Memory (FFM)** (Morad et al., NeurIPS 2023) | Built for RL with priors from computational psychology. A drop-in replacement for RNNs in recurrent RL algorithms, with training reported as about two orders of magnitude faster | PyTorch code at proroklab/ffm. Fits the `backbone` interface (state in, state out). Medium cost |
| 3 | **SSMs: S5, LRU, Mamba / Mamba-2** | S5 with a parallel state reset (Lu et al., NeurIPS 2023) beats the GRU on POPGym's Repeat Hard and the LSTM on meta-RL episodes up to 6400 steps, and runs faster. RLBenchNet (2025 preprint, PPO): Mamba-2 is one of only three models that solve the hardest memory tasks, with 8× less memory than TrXL. LSTM and GRU are robust at moderate memory demand | The state reset at `done` inside a scan needs care (S5's contribution). Mamba's fast kernels are CUDA only, and we train on CPU. Medium to high cost. Relevant if E8 / E9 need horizons past BPTT256 (E2: nothing holds the cue at L = 256) |
| 4 | **GTrXL / Transformer-XL** (Parisotto et al., ICML 2020; CleanRL's TrXL-PPO from Memory Gym) | Gating and reordered LayerNorm make transformers trainable with RL. GTrXL matches or beats an LSTM baseline, also on reactive tasks. TrXL is better at finite memory tasks, but worse than the GRU on endless ones (Memory Gym). Ni et al. 2023: transformers help memory length, not credit assignment | Attention over a window of hundreds of steps per env is expensive on CPU. It also doesn't address our credit-assignment problem. Later, as the "memory length" arm |
| 5 | **Neural Map** (Parisotto & Salakhutdinov, ICLR 2018) | A 2D memory image of the environment, written only at the agent's current location. It beats LSTM and memory-network policies on 2D and 3D mazes and generalises to unseen mazes | **The closest match to the paper's thesis.** It needs the agent's position (arm A "told position") and turns "be told where you are" into "remember what was where". That is exactly the complementarity H13 predicts. High cost (new backbone and a world-frame grid), so it suits a follow-up or E9 |
| 6 | **minGRU / minLSTM** (Feng et al. 2024) | Gates without hidden-state dependence, so they train in parallel. RL evidence is offline only (D4RL, about level with Decision Mamba) | Cheap to write, but there is no online-RL evidence. Not before 1–3 |

The order of the evidence matters for the paper. The recent benchmarks agree that **architecture choice pays off only
once the agent trains at all**. RLBenchNet and Memory Gym both run tuned PPO baselines in which every model learns
the easy tasks. So §2 comes before §3: a new backbone on top of the clamp collapse would most likely collapse the
same way.

## 4. Proposed next probe

Setting: medium_maze, arm A told nothing (the cleanest E8 case), seeds 100–104 (seeds 101–104 are where the plain and
loop-closure LSTMs failed), 1000 iterations, E8 settings otherwise. Each arm changes one thing against the existing
no-aux reference (1/5 seeds learned):

| Arm | Change | New code | Runs |
|---|---|---|---|
| a | LSTM-BPTT64 with the **discrete 3 head** | none (`env.action_type=discrete`, as in E4 Stage 3) | 5 |
| b | **GRU-BPTT64**, clip head | none | 5 |
| c | LSTM-BPTT64, clip head with **CAPG** log-prob | small (`log_prob_action`) | 5 |
| d | LSTM-BPTT64, clip head with **value normalisation** (running return std) | small (in `ppo.py`) | 5 |
| ref | MLP on the same seeds, clip head | none | 5 (4 new) |

- That is 24 new runs, about 4 h each for the LSTM / GRU at BPTT64, so about 100 slot-hours; 16 slots finish it in
  about 8 h.
- **Read it by seeds learned** (eval goals per episode above 2 by iteration 1000) **and by the clamp diagnostic**
  (`medium_diag.py`: share of states past the clamp at iterations 200 / 400 / 600).
- **If one arm reaches 4–5 of 5 seeds**, it becomes E8's backbone setting, and the MLP and FS16 arms get the same
  head for a like-for-like comparison.
- **If none does,** the weak early signal is confirmed as the bottleneck, and the next decision is shaping or a
  distance curriculum (§2.3). Both are the user's call.
- After that, add FFM and one SSM (S5 or LRU) as new backbones on the winning settings, then Neural Map as the
  "be told + remember" arm.

**Launched Dec 1** (user: "Add also runs using sepparate policy and value networks"):
- **Script:** `scripts/e8_lstm_training_probe.sh`, launcher job 23225153, storage `e8_lstm_probe`, run from the E8
  clone. 30 runs: 6 arms × seeds 100–104.
- **Arms:** the four above, plus **e. separate actor and critic** (`backbone.separate_critic=true`), plus the MLP on
  all 5 seeds. Its seed 100 should reproduce the pilot's run (training is deterministic on CPU).
- **New settings, all off by default, so every earlier run is unchanged:**
  - `backbone.separate_critic`: the critic gets its own encoder and recurrent backbone (`RecurrentAgent.
    actor_critic_forward`). Both states travel packed in one (hidden, cell) pair of width 2H (`state_size`), so the
    buffers, `RecurrentPPO`, the metrics and the rollouts only see a wider state.
  - `head.action_bound=capg`: `ClippedActionGaussianPolicyHead`.
  - `algorithm.value_norm`: `models.network_utils.ValueNormalizer`. The critic predicts normalised returns, and
    `RecurrentPPO.update` normalises the targets to match.
  - Run names get `_fx:a` (separate critic), `_fx:v` (value normalisation) and `-capg`.
- **Checks:**
  - **Smoke trainings pass:** each option alone, all of them combined with the E8 settings, the separate critic
    with GRU and with loop closure, and plain LSTM / MLP / discrete.
  - **Unit checks pass, locally and on Euler:**
    - the value loss doesn't reach the actor's encoder or LSTM, and the policy loss doesn't reach the critic's;
    - the actor half of the packed state evolves as the actor LSTM alone would;
    - checkpoints round-trip;
    - the normaliser matches the moments of all the data it has seen;
    - CAPG gives the tail masses at both bounds, and stays finite with the mean far past them.

## References

- Andrychowicz et al. 2021, What Matters in On-Policy RL? A Large-Scale Empirical Study, ICLR. https://arxiv.org/abs/2006.05990
- Burda et al. 2019, Exploration by Random Network Distillation, ICLR. https://arxiv.org/abs/1810.12894
- Chou, Maturana & Scherer 2017, Improving Stochastic Policy Gradients in Continuous Control with Deep RL using the Beta Distribution, ICML. https://proceedings.mlr.press/v70/chou17a.html
- Dohare, Lan & Mahmood 2023, Overcoming Policy Collapse in Deep RL, EWRL.
- Feng et al. 2024, Were RNNs All We Needed? https://arxiv.org/abs/2410.01201
- Fujita & Maeda 2018, Clipped Action Policy Gradient, ICML. https://proceedings.mlr.press/v80/fujita18a.html
- Huang et al. 2022, The 37 Implementation Details of PPO, ICLR Blog Track (5 LSTM details). https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details
- Lu et al. 2023, Structured State Space Models for In-Context RL, NeurIPS. https://arxiv.org/abs/2303.03982
- Lyle et al. 2023, Understanding Plasticity in Neural Networks, ICML. https://arxiv.org/abs/2303.01486
- Moalla et al. 2024, No Representation, No Trust: Connecting Representation, Collapse, and Trust Issues in PPO, NeurIPS. https://arxiv.org/abs/2405.00662
- Morad et al. 2023, POPGym: Benchmarking Partially Observable RL, ICLR. https://arxiv.org/abs/2303.01859
- Morad et al. 2023, Reinforcement Learning with Fast and Forgetful Memory, NeurIPS. https://arxiv.org/abs/2310.04128
- Ng, Harada & Russell 1999, Policy invariance under reward transformations, ICML.
- Parisotto & Salakhutdinov 2018, Neural Map: Structured Memory for Deep RL, ICLR. https://arxiv.org/abs/1702.08360
- Parisotto et al. 2020, Stabilizing Transformers for RL (GTrXL), ICML. https://proceedings.mlr.press/v119/parisotto20a.html
- Pleines et al. 2025, Memory Gym: Towards Endless Tasks to Benchmark Memory Capabilities of Agents, JMLR 26. https://jmlr.org/papers/v26/24-0043.html
- RLBenchNet 2025, The Right Network for the Right RL Task (preprint). https://arxiv.org/abs/2505.15040
- Schmitt et al. 2018, Kickstarting Deep RL. https://arxiv.org/abs/1803.03835
- Wijmans et al. 2020, DD-PPO: Learning Near-Perfect PointGoal Navigators from 2.5 Billion Frames, ICLR. https://arxiv.org/abs/1911.00357
- Wijmans et al. 2023, Emergence of Maps in the Memories of Blind Navigation Agents, ICLR. https://arxiv.org/abs/2301.13261
