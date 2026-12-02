# Auxiliary-loss-induced collapse in PPO + LSTM navigation, and remedies

Case being explained (user's own diagnostics, taken as given and not re-derived): CNN+LSTM+loop-closure (LC) aux scored AUC 0.01 vs 0.62 without aux. 9/10 runs stopped moving by about iteration 100, with the speed-action mean at about -2, clipped to 0. Collision penalty 0.01 equals 41 steps of the 1/4096 time penalty. The aux gradient is 7-9x the task gradient in the LSTM and encoder. Global grad-norm is 0.30 against a clip of 0.5 on a fresh agent. Aux coefficient 0.1, or collision penalty 0, each removed the collapse (3 seeds).

Notation: "Documented" means stated in a source I fetched in this session. "Inference" means my reasoning connecting sources to the case. Items marked "(prior knowledge, not re-fetched)" are standard references I did not open in this session; the writer should treat them as lower confidence.

## Q1. Which papers document aux losses hurting RL performance or causing representation interference?

### Takeaway
Several papers document this directly. Aux losses that help early can hurt later (Du et al. 2018). Too large an aux weight makes the agent "put too much emphasis on learning the auxiliary task" (Kartal et al. 2019, lambda=1 worse than 0.5). Sharing parameters between objectives causes interference (Cobbe et al. PPG 2021; Raileanu & Fergus 2021; Andrychowicz et al. 2021). Joint pixel-reconstruction + RL was "severe[ly]" unstable (Yarats et al. SAC-AE). In the canonical navigation paper that introduced the loop-closure aux, the depth+LC variant scored slightly below depth-only in all 5 mazes (Mirowski et al. 2017). None of these documents the exact "stop moving" collapse. That link is inference.

### Cited Findings
- **Du et al. 2018 (gradient similarity).** A constant aux weight lambda can fail when the aux task "helps initially but hurts later." Their rule is to "minimize the auxiliary loss as long as its gradient has non-negative cosine similarity with the main gradient." The weighted variant scales aux by the cosine; the unweighted variant drops aux when cos < 0 or below a threshold. — [Du et al., arXiv 1812.02224](https://ar5iv.labs.arxiv.org/html/1812.02224); [NeurIPS'18 workshop poster](https://www.gatsby.ucl.ac.uk/~balaji/CL-NeurIPS2018-adapt-poster.pdf)
- Du et al. numbers, rotated-MNIST distractor aux (error %):
  - At 90 deg: single-task 2.17±0.19, naive multi-task 2.41±0.22, cosine method 2.26±0.08.
  - At 135 deg: 2.11±0.12, 2.50±0.19 and 2.37±0.12 respectively.
  - So naive aux addition hurts, and cosine weighting mitigates the damage without fully recovering single-task performance. — [Du et al.](https://ar5iv.labs.arxiv.org/html/1812.02224)
- Du et al. gridworld RL with a distillation aux: the baseline PG reaches slightly above 1 point after 10k steps, distillation alone ends at 0, naive sum saturates at about 1, and the cosine variants reach about 3 points. In Atari Breakout with a sub-optimal teacher, naive RL+KL "plateau[s] well below pure RL", and the cosine method switches the KL off and continues with pure RL. Stated caveats: mini-batch cosine estimates are noisy (they use thresholds and moving averages), and the method guarantees only non-divergence of the main task, not faster convergence. — [Du et al.](https://ar5iv.labs.arxiv.org/html/1812.02224)
- **Kartal, Hernandez-Leal & Taylor 2019 (Terminal Prediction).**
  - Setup: L = L_A3C + lambda_TP * L_TP with lambda_TP = 0.5, chosen "to enable the agent to mainly focus on optimizing the policy".
  - Sensitivity study (Pong and Breakout, 3 seeds): "the learning performance gets worse when lambda_TP=1 as the agent puts too much emphasis on learning the auxiliary task." lambda=0.25 gave higher variance.
  - They also cite Du et al.: "using some auxiliary tasks can result in worse performance for the main task."
  - No numeric scores are reported; results are figures only. — [Kartal et al., arXiv 1907.10827](https://ar5iv.arxiv.org/html/1907.10827)
- **Mirowski et al. 2017 (Learning to Navigate in Complex Environments).** This paper introduced the loop-closure aux. LC is a Bernoulli (BCE) loss on the LSTM hidden state, with weight beta_l sampled from {1, 3.33, 10}. Table 1, Nav A3C+D2 vs Nav A3C+D1D2L (AUC / score):

  | Maze | D2 | D1D2L |
  |---|---|---|
  | I-Maze | 203.5 / 268 | 199.9 / 258 |
  | Static 1 | 104.3 / 119 | 102.3 / 116 |
  | Static 2 | 157.6 / 200 | 156.1 / 192 |
  | Random Goal 1 | 71.1 / 96 | 64.2 / 81 |
  | Random Goal 2 | 82.1 / 103 | 78.5 / 91 |

  So adding D1+LC was never better than D2 alone, although the comparison mixes D1 and LC. The LC detector itself reached F1 0.83. — [Mirowski et al., arXiv 1611.03673](https://ar5iv.arxiv.org/html/1611.03673)
- **Cobbe, Hilton, Klimov & Schulman 2021 (PPG).**
  - Interference: "Interference between policy and value function optimization can negatively impact performance when parameters are shared." Also: any joint method "must assign a relative weight to each" objective.
  - Shared vs separate: on Procgen, sharing is still "critical" for plain PPO.
  - PPG's fix: disjoint policy/value nets in the policy phase, then an auxiliary phase that distills value features into the policy net under a behavioral-cloning KL with beta_clone = 1. Settings are E_aux = 6 and N_pi = 32. — [Cobbe et al., arXiv 2009.04416](https://ar5iv.labs.arxiv.org/html/2009.04416); [PMLR](https://proceedings.mlr.press/v139/cobbe21a.html)
- **Raileanu & Fergus 2021 (IDAAC).** "more information is needed to accurately estimate the value function than to learn the optimal policy", so "the use of a shared representation for the policy and value function can lead to overfitting." The abstract gives no numbers beyond a Procgen SOTA claim. — [arXiv 2102.10330](https://arxiv.org/abs/2102.10330)
- **Andrychowicz et al. 2021 (What Matters in On-Policy RL).** Recommends "Use a wide value MLP (no layers shared with the policy)". Separate networks were better on 4/5 environments. — [arXiv 2006.05990](https://ar5iv.labs.arxiv.org/html/2006.05990)
- **Yarats et al. (SAC-AE).** Joint pixel-reconstruction training with RL was found "ineffective due to severe instability in training, especially with larger beta values." Also: "blocking the actor's gradients from propagating to the encoder improves results considerably." — [arXiv 1910.01741](https://ar5iv.labs.arxiv.org/html/1910.01741)
- **Yu et al. 2020 (PCGrad).** Names a "tragic triad": conflicting gradients, dominating gradients, and high curvature. Conflict is harmful when it coincides with high curvature and "a large difference in gradient magnitudes." — [arXiv 2001.06782](https://ar5iv.labs.arxiv.org/html/2001.06782)
- **Lyle et al.**
  - "On the Effect of Auxiliary Tasks on Representation Dynamics" (AISTATS 2021) analyses how aux tasks shape representations under TD learning via the transition operator's spectrum. — [PMLR](https://proceedings.mlr.press/v130/lyle21a.html)
  - "Understanding and Preventing Capacity Loss in RL" (ICLR 2022): networks progressively lose the ability to fit new targets, worst in sparse-reward tasks. The InFeR fix regresses some outputs onto their initial values. — [ICLR page](https://iclr.cc/virtual/2022/spotlight/6598)
  - Neither paper is about aux-dominance collapse specifically.
- **Lin, Baweja, Kantor & Held 2019 (Adaptive Auxiliary Task Weighting, NeurIPS).** Online learning of aux weights based on whether the aux gradient reduces the main loss over time; reports "significant speedup" over heuristic weighting. — [NeurIPS](https://papers.nips.cc/paper/2019/hash/0e900ad84f63618452210ab8baae0218-Abstract.html)

### Inferences
- **(a) Why a dominant aux gradient pushes PPO into "do nothing".**
  1. The aux gradient is 7-9x the task gradient on the encoder/LSTM, so the aux loss decides the direction of the shared representation (PCGrad's "dominating gradients").
  2. Adam's per-parameter second-moment normalisation is then set mostly by the aux gradient. That shrinks the effective step of the PPO signal on shared weights by roughly the same factor.
  3. The policy head is not shared, so it still receives undiluted PPO gradient. The cheapest improvement available to the head, without good features, is to reduce collision cost.
  4. Collision cost is 0.01 per hit, equal to 41 time-penalty steps, so slowing down is a reliable local gain. Progress toward the goal needs features the representation is not providing.
  5. Once speed reaches 0 (see Q3), no further signal flows. This matches both ablations: coefficient 0.1 restores feature quality, and penalty 0 removes the incentive to slow down.
- **On global-norm clipping.** The fresh-agent global norm (0.30) is below the clip (0.5), so clipping is probably not the main culprit at initialisation. If the aux gradient grows later and clipping engages, it rescales all gradients jointly. That shrinks the PPO share further without changing the ratio.
- The Mirowski D2 vs D1D2L table is weak documented evidence that LC adds little or slightly hurts even in its original setting. It was used with a separate depth aux and A3C, not PPO.

### Gaps
- I found no paper that documents an aux loss causing a PPO navigation agent to stop moving specifically.
- Lin et al. 2019 numbers were not retrieved; I saw only the abstract.
- Raileanu & Fergus 2021 per-game numbers were not retrieved.
- Du et al.'s Atari figures have no numeric scores in the text.

## Q2. Navigation agents freezing / standing still / spinning under collision or step penalties, and the fixes used

### Takeaway
Freezing or "staying still" under penalty-dominated rewards is documented in robot and social navigation papers. The standard fixes are:
- Make goal or progress reward strictly exceed the per-step cost when moving toward the goal.
- Keep the collision penalty moderate.
- Use a living/time penalty so standing still is not free.
- Train without the penalty first, then fine-tune with it.

Habitat PointNav's standard reward (progress plus slack, no collision term, wall sliding in v1) avoids the issue by design. I found no Habitat issue thread reporting "agent stops moving".

### Cited Findings
- **Sun et al. 2024 (Imagined Potential Games), reward-design appendix.**
  - "We find if 0 < r_g < |r_e|, the agent will choose not to move towards the goal and get stuck", where r_g is goal-reaching reward and r_e is energy cost.
  - A desired-velocity term fixes it but causes "abnormal behaviors". They instead require that moving toward the goal yields r_g > energy cost, and set a survival reward floor of 0.01.
  - On collision penalty scale: "If the penalty is too high, it might encourage the agent to avoid an enlarged region of the obstacles", so the agent avoids the hallway entirely. If it is too small, the agent "chooses to make collisions to avoid the accumulated negative rewards." — [arXiv 2411.03669](https://arxiv.org/pdf/2411.03669)
- **Living penalty.** A surface-vehicle collision-avoidance DRL paper added a constant per-step "living penalty" because an agent that stops at a safe spot would otherwise get zero reward. This comes from the search summary; I did not open the full text. — [arXiv 1912.08578](https://arxiv.org/pdf/1912.08578)
- **PRIMAL (multi-agent pathfinding).** Idling is penalised slightly more than moving, to encourage exploration. Collision is -2.0, and no-move is -0.5 off-goal vs 0.0 on-goal. This also comes from the search summary. — [arXiv 1809.03531](https://arxiv.org/pdf/1809.03531)
- **Penalty curriculum.** Train with the original reward without the penalty, then fine-tune with the penalised reward. This comes from a search-result snippet of an object-disturbance navigation paper; I did not verify it in full text. — [arXiv 2112.12612](https://www.arxiv.org/pdf/2112.12612)
- **Habitat.**
  - The v1 PointNav setting let the agent "slide" along walls on collision.
  - The standard PointGoal reward is progress (change in geodesic distance) minus a slack cost, plus a success bonus, with no collision term.
  - These come from the search summary of the DD-PPO paper and the Habitat realistic-challenge follow-up. — [DD-PPO, arXiv 1911.00357](https://ar5iv.labs.arxiv.org/html/1911.00357); [Habitat realistic PointNav, arXiv 2103.08022](https://arxiv.org/pdf/2103.08022v2.pdf)
- **Terminate on collision.** Depth-based sim-to-real robot navigation used a negative collision reward and episode termination on collision. — [arXiv 2004.14684](https://arxiv.org/pdf/2004.14684)

### Inferences
- In the user's reward, zero speed avoids collisions but still pays the 1/4096 time penalty. The agent stalls anyway, which means the local landscape around a poor-feature policy favours fewer collisions over progress.
- A progress reward (potential-based distance shaping) would make every stationary step cost relative to moving. A minimum-speed floor (see Q3) removes the absorbing state.
- The documented "penalty curriculum" is equivalent to the user's "penalty 0 removes collapse" finding plus a later fine-tune.

### Gaps
- No Habitat or DMLab issue-tracker report of "agent stops moving" was found.
- No published Doom examples were found.

## Q3. The clipped-Gaussian-at-boundary pathology (speed clipped to [0, max], mean drifting below 0)

### Takeaway
Chou et al. 2017 and Fujita & Maeda 2018 document the bias/variance problem of Gaussian policies with clipped bounded actions. Neither describes an "absorbing zero-speed" collapse, but the mechanism follows from their analysis.

Documented fixes:
- Beta policy (Chou et al.).
- The CAPG estimator, which replaces the log-density by log-CDF for out-of-bound samples (Fujita & Maeda).
- tanh squashing, small last-layer init, softplus std with an offset, and initial std of about 0.5 (Andrychowicz et al.).

### Cited Findings
- **Chou, Maturana & Scherer 2017 (ICML).** Physical action bounds introduce "a bias when the standard Gaussian distribution is used as the stochastic policy." The proposed Beta policy is "bias-free" and gives "significantly faster convergence and higher scores" with TRPO and ACER. — [PMLR v70](https://proceedings.mlr.press/v70/chou17a.html)
- **Fujita & Maeda 2018 (ICML), CAPG.**
  - In the PDF, the environment sees only clip(u, alpha, beta), so Q(s, u) = Q(s, clip(u)) and every out-of-bound sample on one side produces the same outcome.
  - CAPG replaces ∇log pi(u|s) with ∇log Pi(alpha|s) for u ≤ alpha, where Pi is the CDF, and with ∇log(1 - Pi(beta|s)) for u ≥ beta. This is unbiased and lower-variance.
  - Gains are larger with "a larger initial variance and a more distant initial mean", and with small batches.
  - "A clipped Gaussian policy can easily learn to choose end-values of the action bounds with a high probability by moving its mean toward the corresponding end." This is exactly the zero-speed attractor in the user's case.
  - Code applies CAPG to PPO and TRPO. — [arXiv 1802.07564](https://arxiv.org/abs/1802.07564); [code](https://github.com/pfnet-research/capg)
- **Proximal Policy Optimization with Continuous Bounded Action Space via the Beta Distribution** (arXiv 2111.02202) also notes that infinite-support distributions on bounded spaces "possibly introduce bias". — [arXiv 2111.02202](https://arxiv.org/pdf/2111.02202)
- **Andrychowicz et al. 2021.**
  - tanh squashing slightly beat clipping (+about 30% on HalfCheetah), probably via smaller initial actions.
  - "Initialize the last policy layer with 100x smaller weights" (+66% on Humanoid).
  - "Use softplus to transform network output into action standard deviation and add a (negative) offset to its input".
  - Initial std of about 0.5 was best on most environments.
  - No evidence that an entropy bonus helps, except on HalfCheetah. — [arXiv 2006.05990](https://ar5iv.labs.arxiv.org/html/2006.05990)

### Inferences
- **No gradient signal once the mean is around -2.** With mean around -2 on a [0, max] action, nearly all samples clip to 0, and they all yield identical transitions (Fujita & Maeda's Q(s,u) = Q(s, clip u)). The PPO advantage among those samples therefore carries no speed-specific information. Only the tail mass P(u > 0) = 1 - Phi(2/sigma) produces informative transitions:
  - about 2.3% at sigma = 1;
  - about 3e-5 at sigma = 0.5.
- **Even CAPG cannot escape on its own.** It reduces variance, but zero-speed is still a genuine attractor if moving looks worse locally. The escape has to come from the parameterisation or the reward.
- **Recommended fixes for the user's case** (inference, grounded in the sources above):
  - (i) Squash speed via sigmoid/tanh into [0, max], or use a Beta, so the mean cannot drift beyond the bound and the gradient never vanishes.
  - (ii) Or map speed to [v_min, max] with v_min > 0, a minimum-speed action.
  - (iii) Or compute the log-prob of clipped samples with CAPG's log-CDF term.
  - (iv) Floor log-std (minimum std) and/or use an entropy bonus. This is weakly supported: Andrychowicz et al. found entropy mostly unhelpful in MuJoCo, but that was without a collapse.
  - (v) Log the fraction of speed samples ≤ 0 as an early-warning metric.

### Gaps
- No paper explicitly names "mean drifts past the bound and the agent freezes" as a documented failure. That framing is inference from CAPG/Chou.

## Q4. Loop-closure / rare-positive aux labels: handling class imbalance, and why standing still makes LC trivially solvable

### Takeaway
The original LC task filters "trivial" loop closures. A position counts as a revisit only if the agent went at least eta2 = 2 squares away in between. A stationary agent therefore gets all-zero labels, and BCE is trivially minimised by predicting 0. That is documented in the label definition; the self-reinforcement is inference.

Mirowski et al. do not discuss imbalance. UNREAL handled rare positives in reward prediction by rebalanced replay sampling. Terminal Prediction avoided imbalance by recasting the target as regression. pos_weight and focal loss are standard tools, but I found no RL-aux paper using them for LC.

### Cited Findings
- **Mirowski et al. LC label.** l_t = 1 when p_t is close (eta1 = 1 square) to an earlier p_t', subject to "an extra condition on an intermediary position" being far from p_t (eta2 = 2 squares). The stated purpose is to avoid "trivial loop closures on consecutive points". Labels come from integrated velocity. The paper does not discuss class imbalance. — [Mirowski et al.](https://ar5iv.arxiv.org/html/1611.03673)
- **UNREAL.** The reward-prediction loss is "optimised from rebalanced replay data", sampling reward-biased sequences "to remove the perceptual sparsity of rewards". — [Jaderberg et al., arXiv 1611.05397](https://ar5iv.labs.arxiv.org/html/1611.05397)
- **Kartal et al.** UNREAL's reward prediction "requires class balancing of observed rewards". Terminal Prediction is instead formulated "as a regression problem rather than classification", which provides balanced signal automatically. — [Kartal et al.](https://arxiv.org/pdf/1907.10827)
- **PyTorch BCEWithLogitsLoss `pos_weight`.** Its recommended value is n_negative/n_positive. (Prior knowledge, not re-fetched.) — [PyTorch docs](https://pytorch.org/docs/stable/generated/torch.nn.BCEWithLogitsLoss.html)
- **Focal loss.** Lin et al. 2017 down-weights easy negatives via (1 - p_t)^gamma, with gamma = 2 and alpha = 0.25 as defaults. (Prior knowledge, not re-fetched.) — [arXiv 1708.02002](https://arxiv.org/abs/1708.02002)

### Inferences
- **(b) Self-reinforcement loop.**
  1. Collapse to zero speed means no revisits, so all LC labels are 0.
  2. A constant "0" prediction drives BCE toward 0. The LC loss then rewards a representation that is constant or uninformative, which is the easiest optimum for the dominant gradient.
  3. Nothing in the aux objective pushes back toward movement.
  4. Before full collapse, slower motion already means fewer positives, so the aux gradient increasingly favours "nothing happens" features. That pulls the shared LSTM away from navigation-relevant state.
- **Fixes, in rough order of expected impact:**
  - (1) Lower or anneal the coefficient. Documented to remove the collapse in the user's 3 seeds.
  - (2) pos_weight = n_neg/n_pos computed per batch, clamped (e.g. ≤ 50) so the loss does not explode when positives vanish. Or focal loss.
  - (3) Mask the LC loss on steps where the agent has not moved at least eta2 since the episode start or last label, so a stationary agent gets no "easy" aux signal.
  - (4) Balanced sampling of positive and negative timesteps in the aux minibatch, as in UNREAL.
  - (5) Normalise the LC loss by the positive rate, or report the LC loss separately for positives and negatives to detect the degenerate solution.

### Gaps
- No RL paper using pos_weight or focal loss specifically for a loop-closure aux was found.

## Q5. Remedies and recommended defaults for aux coefficients; how practitioners measure per-loss gradient norms

### Takeaway
Documented remedies fall into a few groups:
- **Stop-gradient or detached encoders.** ATC detached matched end-to-end RL in all 6 DMControl tasks and in DMLab, and was as good on 5/8 Atari games. SAC-AE blocks actor gradients into the encoder.
- **Phase separation.** PPG.
- **Gradient-based weighting.**
  - Du et al. cosine gating.
  - PCGrad projection when cos < 0.
  - GradNorm equalising gradient norms on the last shared layer.
  - Lin et al. online weight adaptation.
- **Modest fixed coefficients**, e.g. lambda_TP = 0.5 rather than 1 (Kartal et al.).

No universal default coefficient is documented. The consistent principle is that the aux gradient on shared parameters should not exceed the RL gradient, which is measured by per-loss gradient norms or cosines.

### Cited Findings
- **ATC (Stooke et al. 2021), encoder trained only by the unsupervised loss, RL gradients detached.**
  - DMControl: "essentially equal or better scores versus end-to-end RL in all six environments."
  - DMLab: "equal or better performance than end-to-end RL." In Lasertag, RL-only "remains at zero average score."
  - Atari: "as well as end-to-end RL in five games", but "performance suffered in Breakout and Space Invaders."
  - As an aux loss combined with RL, "6 of 8 games benefit significantly." — [arXiv 2009.08319](https://ar5iv.labs.arxiv.org/html/2009.08319)
- **SAC-AE.** Blocking actor gradients into the encoder "improves results considerably". "only the critic optimizer is allowed to update these weights". A separate encoder target rate is used (tau_enc = 0.05 vs tau_Q = 0.01). — [arXiv 1910.01741](https://ar5iv.labs.arxiv.org/html/1910.01741)
- **PPG.** Separate policy and value nets; aux distillation in a separate phase under a BC-KL constraint (beta_clone = 1, E_aux = 6, N_pi = 32). — [Cobbe et al.](https://ar5iv.labs.arxiv.org/html/2009.04416)
- **Du et al.** Cosine weighting, or gating at cos ≥ 0 or a threshold, with moving averages to tame noise. — [Du et al.](https://ar5iv.labs.arxiv.org/html/1812.02224)
- **PCGrad.** Project each task gradient onto the normal plane of any conflicting (cos < 0) gradient. Usable with Adam or SGD by passing the modified gradient to the optimizer. — [Yu et al.](https://ar5iv.labs.arxiv.org/html/2001.06782)
- **GradNorm (Chen et al. 2018).** Tunes loss weights "by directly tuning the gradients to equalize task training rates" with one asymmetry hyperparameter alpha. Matches or beats exhaustive grid search. — [PMLR v80](https://proceedings.mlr.press/v80/chen18a.html)
- **Lin et al. 2019.** Online aux weighting by whether the aux gradient reduces the main loss over time. — [NeurIPS](https://papers.nips.cc/paper/2019/hash/0e900ad84f63618452210ab8baae0218-Abstract.html)
- **Coefficient values seen in sources:**
  - Kartal et al. lambda_TP = 0.5; 1.0 was worse. — [Kartal et al.](https://ar5iv.arxiv.org/html/1907.10827)
  - Mirowski et al. beta_l in {1, 3.33, 10} with A3C, whose loss scale differs from PPO's. — [Mirowski et al.](https://ar5iv.arxiv.org/html/1611.03673)

### Inferences
- **Coefficient defaults are not transferable across codebases.** PPO's clipped surrogate has small magnitude, typically about 0.01-0.1, while a BCE starts near ln 2 ≈ 0.69. A coefficient of 1 can therefore make aux dominate even when it is "small" in raw terms. The user's measured ratio of 7-9x at coefficient 1 implies a coefficient of about 0.1 brings the ratio to about 1x. That matches the fix that worked.
- **Practical recipe** (inference, consistent with GradNorm, PCGrad and Du et al.):
  - (1) Each logging step, compute ||∇_shared L_ppo|| and ||∇_shared L_aux|| separately on encoder and LSTM parameters, e.g. via `torch.autograd.grad` on each loss with `retain_graph=True`. Also compute their cosine.
  - (2) Choose or anneal the coefficient so the ratio is ≤ about 1 early in training.
  - (3) Optionally gate aux when cos < 0 (Du et al.), or apply PCGrad.
  - (4) If aux must stay strong, detach it from the encoder, or train aux in a separate PPG-style phase with a BC-KL anchor. That keeps it from steering the policy features during the policy phase.
  - (5) Monitor the fraction of clipped speed samples, the LC positive rate, and mean speed as collapse alarms.
- **Ranking for this case** (inference): coefficient 0.1 or annealing plus a speed-parameterisation fix (sigmoid, Beta, or v_min). These address both halves of the failure and are cheapest. Stop-gradient into the CNN with aux on the LSTM only, or PPG-style phases, are the more principled options if LC must stay strong. PCGrad/GradNorm add complexity and are under-tested with recurrent PPO.

### Gaps
- No source gives a recommended aux-to-PPO coefficient specifically for PPO, or a documented per-loss gradient-norm monitoring protocol for RL. The recipe above is practitioner inference.
- No evidence was found on PCGrad or GradNorm applied to aux losses in recurrent PPO navigation.
