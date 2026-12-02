# Loop-closure gradients swamp the shared memory

Mirowski et al. hang the loop-closure head L on the top (policy) LSTM and add its gradient, scaled by β_l, to the A3C gradient on the shared conv-net and LSTMs. They stop gradients only for a post-hoc position decoder. **The user's current wiring is therefore the faithful replication**: L reads the LSTM output, and its gradient flows through the LSTM into the observation encoder. The paper never states the encoder path for L explicitly, but it is the natural reading of how it describes the gradients. The supervisor's rule has two parts. The "not the actor and critic heads" part already holds by construction, because those MLPs are siblings of the loop head and receive no aux gradient. The substantive part is cutting the path into the encoder, and that has **no exact precedent** in the papers checked. It is a defensible, cleanly framed ablation, not a correction. The collapse itself is best explained as an interaction. At coefficient 1.0 the loop-closure gradient is **7–9× the task gradient** in the shared LSTM and encoder. Meanwhile the actor can cut collision cost by turning down a single speed bias, and a speed mean clipped at 0 is an absorbing state. Cutting the encoder path does not touch the LSTM ratio. The one documented fix is **coefficient 0.1, which removed the collapse (AUC 0.60 vs 0.59 without aux)**. Routing should come in as a new knob whose default reproduces today's runs, tested in a small ablation.

## Mirowski wires L into the top LSTM and lets its gradient run downward

In Nav A3C, L is "a single-layer output from the hidden representation h_t of the last hidden layer of the model, followed by a sigmoid". The appendix specifies a 128-unit MLP with a 2-way softmax, which is the same binary cross-entropy family as the user's one-logit BCE ([arXiv 1611.03673v3, p.4 and Supp. p.1](https://arxiv.org/pdf/1611.03673v3)). Figure 2d puts L and depth D2 on the second, policy LSTM and depth D1 on the conv encoder. Policy and value are separate linear layers off that same top layer ([arXiv 1611.03673v3, pp.2–3](https://arxiv.org/pdf/1611.03673v3)). On gradients, the paper says the agent "is trained by applying a weighted sum of the gradients coming from A3C, the gradients from depth prediction … and the gradients from the loop closure (scaled by β_l)". It also states that the conv-net and LSTMs "are shared among multiple tasks" while g_d and g_l are task-specific ([arXiv 1611.03673v3, p.3 and Supp. p.1](https://arxiv.org/pdf/1611.03673v3)). **The only stop-gradient in the paper is explicit and belongs to a probe**: "we do not backpropagate the gradients from the position decoder through the rest of the network" ([arXiv 1611.03673v3, p.7](https://arxiv.org/pdf/1611.03673v3)). The authors mark the one module that does not backpropagate and say nothing similar for D or L. Together with the fact that LSTM 2 receives f_t directly, this implies the L gradient reaches LSTM 2, LSTM 1 and the encoder. No DeepMind code was released to confirm it. The appendix's "flag-based system to subordinate gradient updates to the A3C reinforcement learning procedure" goes unexplained.

DeepMind's own follow-up code points the same way. StreetLearn defaults to `heading_stop_gradient=False` for its heading auxiliary on the goal LSTM, and the paper calls that auxiliary "an intuitive way to provide additional gradients for training the convnet". Stop-gradients are on by default only for the XY decoders, which are probes ([locale_pathway.py](https://github.com/deepmind/streetlearn/blob/ccf1d60b9c45154894d45a897748aee85d7eb69b/streetlearn/python/agents/locale_pathway.py#L34-L158); [arXiv 1804.00168v3, Sec. 4.1](https://arxiv.org/pdf/1804.00168v3)). The three open-source Nav A3C reimplementations found implement no loop-closure head at all. All three backpropagate their depth losses end-to-end into the LSTMs and encoder ([GA3C-DeepNavigation NetworkVP.py](https://github.com/tgangwani/GA3C-DeepNavigation/blob/HEAD/NetworkVP.py#L184); [nav_a3c network.py](https://github.com/zeus7777777/nav_a3c/blob/HEAD/network.py#L121-L127); [pytorch-nav-a3c train.py](https://github.com/agiantwhale/pytorch-nav-a3c/blob/HEAD/train.py#L83-L107)).

The label is l_t = 1 when p_t is within η1 of an earlier position and some intermediate position was more than η2 away. Positions come from integrated velocity, with **η1 = 1 maze square and η2 = 2 squares** ([arXiv 1611.03673v3, p.4 and Supp. p.2](https://arxiv.org/pdf/1611.03673v3)). β_l was sampled from **{1, 3.33, 10}**. The user's 1.0 is the bottom of that grid, but A3C losses summed over an unroll are not on the same scale as a PPO minibatch mean. Mirowski's record for L is also weak. Adding L to D1D2 raises AUC by about 1–5% on all five mazes, yet D1D2L stays below D2 alone everywhere (Random Goal 1: 64.2 vs 71.1), and these are best-5-of-64 means with no error bars ([arXiv 1611.03673v3, Tables 1–2](https://arxiv.org/pdf/1611.03673v3)). DeepMind later dropped L because it "performed poorly in the original paper and uses privileged map information" ([arXiv 1804.00168v3, Supp. B.1](https://arxiv.org/pdf/1804.00168v3)).

## Other papers pick a read-out point, and stop gradients only for probes and targets

Across the navigation and representation-learning literature, an aux loss meant to *train* the representation goes into the shared encoder and recurrent core jointly. Papers decide which modules an aux task shapes by **where the head attaches**, not by detaching. Stop-gradients show up in three places only: diagnostic probes (Guo 2018, Gregor 2019, Wijmans 2023), self-prediction targets that would otherwise collapse (SPR, PBL, DreamerV3), and blocking an *interfering* gradient from a shared module (actor out of the encoder in SAC-AE, CURL and DrQ; value out of the policy features in single-network PPG).

| Paper | Aux task | Head reads | Aux gradient reaches | Stop-gradient, and why | Aux weight |
|---|---|---|---|---|---|
| Mirowski 2017 ([arXiv](https://arxiv.org/pdf/1611.03673v3)) | Loop closure L; depth D1/D2 | L, D2: top LSTM; D1: conv | Shared conv + LSTMs (implied) | Only the position-decoder probe | β_l ∈ {1, 3.33, 10} |
| UNREAL ([arXiv](https://arxiv.org/abs/1611.05397)) | Pixel/feature control | LSTM → deconv | CNN + LSTM | None | λ_PC ~ logU[0.01, 0.1] |
| UNREAL | Reward prediction | 3 stacked CNN codes, bypassing LSTM | CNN only | None; bypass by design | λ_RP = 1 |
| Lample & Chaplot 2017 ([arXiv](https://arxiv.org/abs/1609.05521)) | Game features | CNN output | CNN | None (burn-in steps masked) | joint sum |
| Banino 2018 ([thesis](https://discovery.ucl.ac.uk/id/eprint/10099587/1/Banino_10096744_thesis.pdf)) | Place/HD-cell prediction | Separate grid LSTM | Grid net only | Total isolation, "no gradient sharing" | separate RMSProp |
| Ye et al. 2020 ([arXiv](https://arxiv.org/abs/2007.04561)) | CPC\|A, ID, TD | Belief GRU (+ CNN) | CNN + GRU(s) | None; one GRU per task against interference | β = 0.1–0.4 |
| Gregor 2019 ([ar5iv](https://ar5iv.arxiv.org/html/1906.09237)) | Generative model | Belief LSTM | Recurrent core | Only diagnostic decoders | GECO-adapted |
| Wijmans 2023 ([arXiv](https://arxiv.org/abs/2301.13261)) | Probes | Frozen (h, c) | Probe only | Yes, "no gradients … from probe to agent" | n/a |
| SAC-AE 2019 ([code](https://github.com/denisyarats/pytorch_sac_ae/blob/master/sac_ae.py)) | Reconstruction | Conv encoder | Encoder (+ critic) | Actor detached: its gradients "hurt" | — |
| CURL / DrQ ([code](https://github.com/MishaLaskin/curl/blob/master/curl_sac.py)) | Contrastive | Conv encoder | Encoder | Actor detached; EMA key encoder | — |
| SPR 2021 ([ar5iv](https://ar5iv.arxiv.org/html/2007.05929)) | Latent prediction | Encoder + transition | Encoder, transition | EMA target, against collapse | λ = 2 |
| PBL 2020 ([ar5iv](https://ar5iv.arxiv.org/html/2004.14646)) | Forward / reverse prediction | Belief RNN / latent f | Forward: RNNs only; reverse: f only | Targets stop-grad, against collapse | 1, 1; scale tuned 1e-2 to 1e2 |
| PPG 2020 ([arXiv](https://arxiv.org/abs/2009.04416)) | Value distillation | Policy features | All params, aux phase only | Value detached in policy phase, against interference | separate Adam |

Coefficients in this literature sit mostly at 0.01–0.5, chosen so the losses are "in the same order of magnitude at initialization" ([Ye et al. 2020, App. A.8](https://arxiv.org/abs/2007.04561)). Kartal et al. found that λ = 1 made "the agent put … too much emphasis on learning the auxiliary task", and it did worse than 0.5 ([arXiv 1907.10827](https://ar5iv.arxiv.org/html/1907.10827)). Du et al. document aux tasks that help early and hurt later, and gate the aux gradient on its cosine with the main gradient ([arXiv 1812.02224](https://ar5iv.labs.arxiv.org/html/1812.02224)).

## The supervisor's cut lacks precedent but frames a clean memory ablation

No paper checked routes an aux loss into the agent's own LSTM while stop-gradienting it from the encoder, and none ablates that against end-to-end routing. Three designs come close, each in a different way. **PBL's forward loss** trains the belief RNNs but not the latent encoder, though there the encoder is the prediction *target*, not the input path ([Guo et al. 2020](https://ar5iv.arxiv.org/html/2004.14646)). **Banino 2018** isolates a supervised spatial-memory LSTM completely from the RL agent, with a separate network and optimiser. **Ye et al.** give each aux task a private GRU because "distinct learning signals interfere with each other when using a single belief module" ([arXiv 2007.04561](https://arxiv.org/abs/2007.04561)). That last finding supports the supervisor's underlying worry, but Ye et al. still let aux gradients reach the shared CNN. The reverse cut, an aux loss that trains only the encoder, has strong precedent: UNREAL reward prediction, Lample's game features, SAC-AE, CURL.

The cut still carries a real scientific argument that fits "Perceive, Remember, or Be Told". If L updates only the LSTM, it becomes a **pure memory intervention**: any change in performance must come through the recurrent state, not through the encoder learning place-recognition features. That is the same attribution logic the probe literature uses to keep its measurements uncontaminated. The cost is that the encoder can no longer learn landmark features loop closure would want. With a ray encoder those features may already come from RL alone. The paper should therefore label it "a deliberate deviation from Mirowski et al., in which L shapes memory only" and report it next to the faithful full-routing arm. A third arm makes the design complete: a **detached probe**, with the loop head on `hidden.detach()`, gives the Wijmans/Guo-style control. It separates "the LSTM already encodes revisits" from "the aux loss shapes it to".

## The code matches Mirowski; the coupling runs through shared optimiser state

`RecurrentPPO.update` builds `loss = task_coeff*task_loss + depth_coeff*depth_loss + loop_closure_coeff*loop_closure_loss`. It calls one `loss.backward()`, then a global `clip_grad_norm_(self.agent.parameters(), 0.5)`, then one Adam step over all agent parameters (`algorithms/ppo.py:787-799`, optimiser at `ppo.py:117`). `compute_aux_loss` (`ppo.py:600-621`) feeds the loop head from `hidden`, the LSTM output returned by `evaluate_actions` (`models/agents/recurrent_agent.py:83-98`). The LSTM input is the encoder output (`recurrent_agent.py:27-32`), so the L gradient reaches the loop head, `backbone_model` and `obs_embed_model`, exactly as in Mirowski's wiring. The depth head reads the encoder through a second `embed_obs` call (`ppo.py:607`), which is Mirowski's D1. The actor and critic MLPs are sibling heads on `hidden` and get **no direct aux gradient**. So "it updates everything" is only partly literal. The GRU uses the same path. The MLP-backbone agent has no loop head (`models/agents/ppo_agents.py:24`). In the collapsed CNN+LSTM configs depth is off (`depth_coeff=0.0` in `scripts/e4_cnn_lstm_aux.sh:79` and `scripts/e4_aux_collapse.sh:83`), so **the entire aux gradient on the encoder there is loop closure**. The depth loss is still computed and multiplied by zero, which costs an extra encoder forward but is otherwise harmless.

The actor and critic still feel the aux loss through four indirect channels, and **none of them is measured past initialisation**. First, the global clip rescales every gradient, actor and critic included, whenever the summed norm passes 0.5. The norm was 0.30 on a fresh agent and has not been checked later. Second, Adam's second moments on the shared LSTM and encoder are set mostly by an aux gradient 7–9× the task gradient, which shrinks the task's effective step there by about that factor. Third, aux-driven drift of the shared features moves the policy distribution, so it spends the KL budget: the guard stops the epoch at 1.5 × target_kl = 0.06 (`ppo.py:774-779`). Fourth, the inputs of the actor and critic shift under them.

The labeler `LoopLabeler` (`envs/env_utils.py:284-320`) matches Mirowski's definition but uses ground-truth `agent_pos` rather than integrated velocity. That is equivalent in a noiseless simulator, and Mirowski's follow-up concedes the label is privileged anyway. Labels are taken before `env.step`, so they align with obs_t (`ppo.py:635-640`), and trajectories reset at episode start. **No label bug was found.** The thresholds are the real departure. With η1 = 20 and η2 = 40 world units (`configs/head/auxiliary_head/base.yaml`) on cells of about 100 units, they are about 5× tighter than one and two squares. That 5× assumes a DMLab square is about 100 units, which is unverified. The positive rate has never been measured.

## Standing still is a bias the actor can learn while the features drown

The evidence comes from `reports/Final paper and experiment plan.md`, E4 section. CNN+LSTM+L scored **AUC 0.01 [0.00, 0.09] vs 0.62** without aux. **9 of 10 runs stopped moving**: the speed action mean sat around −2, clipped to 0, by about iteration 100. A collision costs 0.01, the same as **41 steps** of the 1/4096 time penalty. The 7–9× gradient ratio was measured in the LSTM and encoder. In the 3-seed medium_maze collapse test, the baseline arm (penalty 0.01, coefficient 1.0) scored 0.15. **Penalty 0** at coefficient 1.0 scored 0.52, and **coefficient 0.1** at penalty 0.01 scored **0.60 against 0.59** for no aux, with every run in both arms reaching 0.90–1.00 eval success. The collapse therefore needs both ingredients, and at a non-dominating coefficient L is neutral. That matches Mirowski's own weak L results.

What follows is inference. The mechanism reads as a race between two learning rates. On the shared LSTM and encoder, the aux loss sets the direction and Adam's normalisation, so navigation features form slowly (PCGrad's "dominating gradients", [arXiv 2001.06782](https://ar5iv.labs.arxiv.org/html/2001.06782)). The actor head is not shared, so Adam gives it a full-size step on pure PPO gradient. The cheapest improvement available to it, one that needs no good features, is a state-independent drop of the speed mean, which cuts collisions. Once that mean passes 0, the clipped Gaussian becomes an absorbing state. Every sample at or below 0 produces the same transition, so only the tail P(u > 0) carries speed information. At mean −2 that tail is about 2.3% at σ = 1 and about 3×10⁻⁵ at σ = 0.5. The actual σ was not logged. Fujita & Maeda note that a clipped Gaussian "can easily learn to choose end-values of the action bounds with a high probability" ([arXiv 1802.07564](https://arxiv.org/abs/1802.07564)). The loop then locks. A stationary agent never moves η2 away, so all its labels are 0 and BCE is trivially minimised. With no reward, the value loss also goes to about 0, and nothing pushes back toward movement. The clipping and KL channels may add to this later in training, but no measurement supports them yet.

This account makes a testable prediction about the supervisor's fix. In the collapsed config, LSTM-only routing removes the aux gradient from the encoder entirely but leaves the **7–9× ratio in the LSTM unchanged**, and the LSTM is what the actor and critic read. If LSTM dominance drives the collapse, LSTM-only routing at coefficient 1.0 will still collapse. If encoder drift drives it, routing will rescue it. Either outcome is informative. Routing also cannot remove the clipped-Gaussian attractor, which is a separate cause of standing still, independent of any aux loss.

## Fix the coefficient first, then add routing as a knob

The changes below are proposals; none has been made. Every E4 result so far used full routing, so routing must enter as a new knob whose default reproduces those runs, for example `head.auxiliary_head.loop_closure_grad: full | backbone | probe` with default `full`. It must also be appended to `variant_name` in `scripts/train.py` (the aux suffix is built at lines 50–51), so existing run names stay valid and new ones stay distinct.

| Priority | Change | Why | Cost |
|---|---|---|---|
| 1 | Log per-loss gradient norms (task, L) on encoder, LSTM, actor and critic separately, plus task–L cosine on the LSTM. Also log the pre-clip total norm (`clip_grad_norm_` returns it), KL early-stop count, L positive rate and F1, fraction of speed samples ≤ 0, and policy σ | Turns channels (a)–(c) and the attractor from inference into evidence; the positive rate is unknown today | Small, no behaviour change |
| 2 | Use loop_closure_coeff 0.1 (or calibrate to an aux/task ratio of about 1 on the LSTM) for all further L runs | The only fix shown to work: 0.60 vs 0.59 no-aux | Config only |
| 3 | Add the `loop_closure_grad` knob. `backbone`: `task_loss.backward(retain_graph=True)`, then `aux_loss.backward(inputs=list(backbone.parameters()) + list(loop_head.parameters()))`; or a second LSTM pass on `obs_feat.detach()` from the same initial state and done masks. `probe`: loop head on `hidden.detach()` | Implements the supervisor's rule exactly. The restricted backward gives the LSTM the same aux gradient as `full`, so the arms differ only in the encoder path. Never detach the encoder output on the main pass, which would kill the RL gradient too | Moderate; add a unit test asserting zero aux gradient on the encoder and an LSTM gradient equal to `full` |
| 4 | Clip task and aux gradients separately (needs per-loss `autograd.grad`), or at least report the pre-clip norm per arm | Routing changes the total norm, so clipping engagement would otherwise confound the routing comparison | Moderate |
| 5 | Make the depth-head scope explicit: either move it to the LSTM output (D2), or state that the rule covers loop closure only | D1 reads the encoder by construction and contradicts "backbone only" | Small |
| 6 | Behind a knob: squash speed (sigmoid/tanh or Beta), add a v_min > 0, or use the CAPG log-CDF term for clipped samples | Removes the absorbing zero-speed state that routing cannot touch ([Chou et al.](https://proceedings.mlr.press/v70/chou17a.html); [Fujita & Maeda](https://arxiv.org/abs/1802.07564)) | Changes every agent; keep it off for E0–E3 comparability unless the collapse recurs |
| 7 | Label hygiene: clamped `pos_weight`, masking L on steps where the agent has not moved η2, and optionally η1/η2 closer to the paper's one and two cells | Rare or absent positives make "predict 0" the easy optimum; the thresholds are about 5× tighter than Mirowski's | Small, but it changes the task, so report it separately |

The ablation should be run on medium_maze at collision penalty 0.01, which reproduces the collapse, with the CNN+LSTM and seeds 100–104. That reuses the existing 100–102 runs for the full arms and the no-aux reference. The probe arm needs only one coefficient: its loss reaches only the probe head's own parameters, and Adam is nearly invariant to a constant loss scale. Global clipping is the one coupling left.

| Arm | Routing | Coefficient | Question it answers |
|---|---|---|---|
| R0 | no aux | — | Reference (0.59 on seeds 100–102) |
| F1.0 | full (today) | 1.0 | Faithful Mirowski; known to collapse (0.15) |
| F0.1 | full | 0.1 | Faithful at a non-dominating weight (0.60) |
| B1.0 | LSTM + loop head only | 1.0 | Does cutting the encoder path rescue a dominating L? |
| B0.1 | LSTM + loop head only | 0.1 | Does L-as-pure-memory help or hurt at a sane weight? |
| P | detached probe | 1.0 | Does the LSTM encode revisits without being shaped? |

The primary metric is AUC with seed-level CIs. The mechanism metrics from priority 1 come alongside it: stopped-run count, speed-action mean, LSTM and encoder gradient ratios, L F1 and positive rate, and KL early stops. The predictions should be pre-registered. If B1.0 collapses like F1.0, LSTM dominance is the cause and the coefficient, not the routing, is the lever. If B1.0 recovers, encoder drift is the cause and the supervisor's cut is the fix. Any gap between B0.1 and F0.1 measures how much of L's effect goes through perception rather than memory.

## Conclusion

The disagreement with the supervisor dissolves once it is split in two. The actor and critic are already untouched by any direct aux gradient. The encoder cut is a departure from Mirowski that the paper can own as an ablation isolating memory. The collapse, though, is driven by magnitude, not by routing: a loss 7–9× the task gradient on the very LSTM the policy reads, combined with an action parameterisation in which "stop" is an absorbing state. The coefficient is the lever with evidence behind it today. The routing ablation adds a sharper result than the original replication could give, because it shows *where* loop closure's effect, if it has one, actually lives.

One open risk deserves attention before the paper's E4 claims are finalised. The zero-speed attractor is not specific to auxiliary losses. Any perturbation that slows feature learning while collisions stay cheap to avoid, such as masking or a harder room, could produce the same freeze. Logging the fraction of clipped speed samples across all E-experiments would show whether other low-AUC cells are this same failure in disguise.

## Update Nov 29: implementation re-checked against the paper, positive rate measured

Re-read against arXiv 1611.03673v3 (Section 2.2, Appendix B.2). The wiring still matches the paper:
- **Label:** close to an earlier position, with a far position in between; `cummax` enforces the order.
- **Head:** 128-unit MLP on the top LSTM's h_t. The sigmoid BCE is equivalent to the paper's 2-way softmax.
- **Gradient:** `full` routing is the paper's "weighted sum of the gradients".
- **Positions:** ground truth instead of integrated velocity.
- **Coefficient:** β_l = 1 is the bottom of the paper's {1, 3.33, 10}.

The paper never says whether the label history resets when the agent respawns after a goal, though its mazes do
respawn.

**Positive rate, from the `e4_lc_routing` W&B history (medium_maze, CNN + LSTM, 30 runs).** "Loop Closure Positive
Rate" is logged per iteration since that sweep.

| Phase | Positive rate |
|---|---|
| First 20 logged iterations, every arm | **0.54–0.77** (0.26–0.38 in a few full 1.0 runs) |
| Last 20, runs that learned | 0.03–0.11 (0.32–0.38 in two of them) |
| Last 20, collapsed full 1.0 runs | 0.000–0.005 |

So positives are not rare early on, the opposite of the guess in priority 7. η2 = 40 is three steps at full speed.
An untrained agent that wanders near its spawn leaves 40 units and comes back within 20 almost all the time, so
early labels mostly mark dithering. Mirowski's η2 of 2 squares exists to rule out exactly those trivial loops.

**Gradient ratio, same history, first 20 iterations.** On the LSTM, loop closure / task gradient norm is:
- coefficient 1.0: 0.17–0.26 against 0.03–0.05, so ~5×;
- coefficient 0.1: 0.013–0.039 against 0.026–0.083, so ~0.5–1×.

The paper's task losses run on unclipped rewards of 1–10 per event (goal 10). Here the goal pays 1, and the
advantages are normalised. That makes the same β_l relatively much stronger here, though the paper gives no loss
magnitudes to put a number on it.

**Adjustments and ablation (Nov 29).**
- **Respawn reset:** at a respawn after a goal (`env.on_goal=respawn`), the label history now restarts like an
  episode start (`algorithms/ppo.py`, `collect_rollout`; `tests/test_loop_closure_respawn.py`). new_goal keeps the
  agent where it is, so its path goes on.
- **Thresholds:** they stay 20 / 40 by default, so E4 reproduces. E8 runs at one and two corridor widths of
  medium_maze (80 / 160); the storage name's aux value then gains `-e80-160`.
- **The ablation:** `scripts/e8_lc_coeff.sh` (storage `e8_lc_coeff`), E8's told-nothing LSTM in medium_maze,
  backbone routing.
  - Coefficients 0.01 / 0.03 / 0.1 / 0.3 / 1.0 at 80 / 160, plus 0.1 at 20 / 40, which separates thresholds from
    coefficient.
  - Read alongside each run: eval goals per episode, "Loop Closure Positive Rate", and the loop / task gradient
    norms on the LSTM.

**Ablation result (Nov 30, seed 100; table and discussion in `reports/E8 LSTM training failure.md`, section 4).**
- **Best run:** coefficient 0.1 at 80 / 160 is the best E8 run so far: 12.4 eval goals per episode at iteration
  1000, still moving. In the reference run without loop closure, the clip head collapsed at ~390.
- **Thresholds:** 80 / 160 brings the early positive rate from 0.71 to 0.42.
- **Coefficient 1.0:** the loop closure gradient on the LSTM ends 2.6× the task's, and the run peaks at 2.5, then
  falls to 0.2.
- **Failed runs:** the ones at 0.01 and 0.03 stopped moving (68% and 99% of speed samples at 0). That is the clip
  head's collapse, not a loop closure effect.

One seed per cell, and the curve is not monotonic in the coefficient, so the next step is seeds: 0 against 0.1 at
80 / 160, seeds 101–104.

