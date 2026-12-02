# How deep RL papers route auxiliary-loss gradients (encoder vs recurrent core vs actor/critic), with a view to a loop-closure aux loss

Context for the reader: the user's agent is PPO with an MLP or CNN ray encoder, then a 2-layer LSTM(64), then separate MLP actor (Gaussian) and value heads. It uses one Adam over all parameters and a global `clip_grad_norm_(…, 0.5)`. The aux loss is depth MSE read from the encoder output plus loop-closure BCE read from the LSTM output, each with coefficient 1.0. The supervisor's claim is that the loop-closure loss should update only the LSTM, not the encoder and not the actor/critic heads.

Method note: primary PDFs were converted with `pdftotext` and grepped. Code facts come from the raw GitHub files of the official repos. Quotes are short and paraphrases are marked. Line numbers for code are approximate (counted by the fetch tool).

## Q1. UNREAL (Jaderberg et al. 2017): where do the aux heads attach, and does gradient reach the conv encoder and LSTM?

### Takeaway
UNREAL routes every aux gradient into the shared trunk; nothing is stop-gradiented. Pixel control and feature control read the **LSTM output** (via a deconv head) and train both the CNN and the LSTM. Reward prediction deliberately **bypasses the LSTM**: it reads a stack of 3 CNN encodings, so its gradient shapes only the conv encoder. Value replay reuses the whole agent network. The design uses *where the head attaches* to choose which modules an aux task shapes, rather than using detach.

### Cited Findings
- Fig. 1 caption and Sec. 1: "both the auxiliary control and auxiliary prediction tasks share the convolutional neural network and LSTM that the base agent uses to act". The jointly learned representation is credited with faster learning. — [Jaderberg et al. 2017, arXiv:1611.05397](https://arxiv.org/abs/1611.05397)
- Sec. 3.1: for pixel control, "the base policy π shares both the convolutional visual stream and the LSTM with the auxiliary policies". Q_aux is produced by a deconv network. — [UNREAL](https://arxiv.org/abs/1611.05397)
- App. B: Q_aux "is produced from the LSTM outputs by a deconvolutional network". The LSTM output goes through a linear+ReLU layer to a 32×7×7 map, then dueling deconv layers give N_act×20×20. Feature control is "similar", also decoded from the LSTM outputs. — [UNREAL](https://arxiv.org/abs/1611.05397)
- Sec. 3.2, reward prediction: "Rather than simply 'hanging' the auxiliary predictions off the LSTM", the authors use a feedforward net over a stack of CNN-encoded states. The aim is to simplify the temporal side of the task. The features are "shared with the primary LSTM (via shared weights in the convolutional encoder)". The reward predictor "is not used for anything other than shaping the features of the agent", which lets the authors skew its data distribution without biasing the policy or value. — [UNREAL](https://arxiv.org/abs/1611.05397)
- App. B: three observations go through "three instances of the agent's CNN", then FC-128 and a 3-class softmax. Weights: λ_RP = 1 and λ_VR = 1. λ_PC is sampled log-uniformly in [0.01, 0.1] on Labyrinth and [0.0001, 0.01] on Atari. Aux updates run every 20 environment steps from a 2k-frame replay buffer. Optimisation is shared RMSProp over 32 asynchronous threads. — [UNREAL](https://arxiv.org/abs/1611.05397)
- Reported effect: mean human-normalised score on Labyrinth rises from 54% (A3C) to 87%, with a mean 10× learning speedup. Atari averages 880% expert human. — [UNREAL abstract/Sec. 1](https://arxiv.org/abs/1611.05397)

### Inferences
- UNREAL is a precedent for **choosing the read-out point** to pick which modules an aux task trains. Reward prediction reads the encoder and so trains only the encoder, which is the analogue of the user's depth-MSE head. Pixel control reads the LSTM and trains LSTM plus encoder, which is the analogue of the user's loop-closure head as currently implemented. UNREAL does **not** isolate the LSTM from the encoder for any task.
- The actor/critic heads in UNREAL are linear projections of the LSTM. No aux loss passes through them, because the aux heads are siblings of the actor/critic heads. The same holds structurally in the user's agent.

### Gaps
- The DeepMind UNREAL code was not released, so the absence of `stop_gradient` is inferred from the paper text, not verified in code.

## Q2. Navigation and embodied aux-task papers: what does each aux head read, and is the gradient stopped anywhere?

### Takeaway
Most navigation aux-task papers (Lample & Chaplot, Ye et al. 2020/2021, Gregor et al. 2019, CPC|A in the RL setting) **backprop the aux loss into the shared encoder and the recurrent core jointly, with no stop-gradient**. Gradient isolation in this line of work shows up in three places:
- Banino et al. 2018 keep the grid network, its vision module and the RL agent fully separate ("no gradient sharing").
- Diagnostic probes and decoders (Guo 2018, Gregor 2019, Wijmans 2023) never send gradient into the agent.
- Ye et al. 2020/2021 give each aux task its **own belief GRU** to avoid interference, which is architectural isolation rather than detach.

### Cited Findings
**Lample & Chaplot 2017 (DOOM, game-feature prediction)**
- The CNN output is split into two streams: one goes to the LSTM (DRQN), the other to FC-512 and FC-k game-feature logits. The aux head reads the **encoder output, not the LSTM**. The total cost is the DRQN cost plus cross-entropy, trained jointly. "the LSTM only takes as input the CNN output, and is never directly provided with the game features" (Sec. 3.1, Fig. 2). — [Lample & Chaplot 2017, arXiv:1609.05521](https://arxiv.org/abs/1609.05521)
- Sec. 3.1: adding game features "dramatically improved the performance". Alternatives such as a separate network or feeding features into the LSTM did no better than baseline, "suggesting that sharing the convolutional layers is decisive". — [Lample & Chaplot](https://arxiv.org/abs/1609.05521)
- The one gradient-masking rule in the paper is temporal: errors from the first h=4 "burn-in" states of a sequence "are not backpropagated through the network", because their hidden state is inaccurate. — [Lample & Chaplot, Sec. 3.2](https://arxiv.org/abs/1609.05521)

**Banino et al. 2018 (grid cells)**
- Banino's thesis, whose Ch. 2 Methods reproduces the Nature paper's agent, states: "there was no gradient sharing between the actor-critic learners, the vision module and the grid network". The vision module and the grid network are each trained by their own single learner thread on mini-batches from a shared replay buffer. — [Banino PhD thesis, UCL, Sec. 2.2 Methods (p. ~60–61)](https://discovery.ucl.ac.uk/id/eprint/10099587/1/Banino_10096744_thesis.pdf)
- The actor-critic learner has its own CNN, with the same architecture as the vision module's: "The weights of the two network were not shared." The policy LSTM receives the CNN embedding, reward, previous action, the current "grid code" (linear-layer activations of the grid network) and the goal grid code. — [Banino thesis, Sec. 2.2](https://discovery.ucl.ac.uk/id/eprint/10099587/1/Banino_10096744_thesis.pdf)
- Supp. Table 2 lists a separate optimizer for the grid network: RMSProp of the "supervised learner" with learning rate 0.001. The actor-critic learner uses shared RMSProp with learning rate in [1e-6, 2e-4]. — [Banino et al. 2018 Supplementary Information](https://www.its.caltech.edu/~jkenny/nb250c/papers/Banino-2018-supp.pdf); paper: [Nature 557:429](https://www.nature.com/articles/s41586-018-0102-6)
- Inside the grid network, the visual input (vision-module place/HD predictions) is masked to 0 with probability 95%, so the grid LSTM mostly path-integrates from velocity. — [Banino thesis, Sec. 2.2](https://discovery.ucl.ac.uk/id/eprint/10099587/1/Banino_10096744_thesis.pdf)

**Ye, Batra, Das, Wijmans 2020 ("Auxiliary Tasks Speed Up Learning PointGoal Navigation")**
- Architecture (Sec. 3): a ResNet18 visual encoder, a "belief module" (single-layer GRU) and a fully connected policy head that outputs the action distribution and value. "our auxiliary tasks operate on belief module output". — [Ye et al. 2020, arXiv:2007.04561](https://arxiv.org/abs/2007.04561)
- Aux modules use subsets of (x_t, φ_t, h_t, a_t), i.e. CNN embeddings φ and beliefs h (Sec. 4). Inverse dynamics decodes the action from φ_t, φ_{t+1} and the final belief h_T. Temporal distance decodes from embeddings and h_T. CPC|A contrasts future φ's using a secondary GRU initialised from the belief (Fig. 3). — [Ye et al. 2020](https://arxiv.org/abs/2007.04561)
- Eq. 1: "we optimize the parameters of the visual encoder, belief module, and policy head, altogether θm … to jointly minimize the auxiliary loss and the primary PointNav objective". L_total = L_RL(θm) + β_Aux·L_Aux(θm, θa). **No stop-gradient**: aux gradient reaches the encoder and the GRU. — [Ye et al. 2020, Sec. 4](https://arxiv.org/abs/2007.04561)
- Weights (App. A.8): β = 0.1 for ID and CPC|A and 0.4 for TD, "determined such that the loss terms were in the same order of magnitude at initialization". Entropy α = 0.01, attention entropy μ = 0.01. — [Ye et al. 2020](https://arxiv.org/abs/2007.04561)
- Interference finding (Sec. 4.1/5): adding many tasks to one belief gives diminishing returns, with "distinct learning signals interfere with each other when using a single belief module". The fix is a shared CNN with **separate recurrent belief modules per aux task**, fused by attention for the policy, so "auxiliary tasks can optimize their respective beliefs for orthogonal objectives without interference". — [Ye et al. 2020](https://arxiv.org/abs/2007.04561)
- Effect: CPC|A-16 raises SPL at 40M frames from 0.55 to 0.66 (+22%). The best agent reaches 0.55 SPL 5.5× faster than DD-PPO and gains +0.16 SPL at 40M frames. — [Ye et al. 2020, abstract/Sec. 1](https://arxiv.org/abs/2007.04561)

**Ye et al. 2021 ("Auxiliary Tasks and Exploration Enable ObjectGoal Navigation")**
- Uses the same split-belief architecture: independent GRUs per aux task, fused by attention conditioned on the observation embedding, feeding a linear actor-critic head (Sec. 2.1). It uses 6 aux tasks: CPC|A k = 4 and 16, PBL k = 8, ADP, GID and Coverage Prediction. ADP/GID read (h_t, φ_{t+k}), i.e. the belief plus the CNN output. CP reads h_t plus voxel step count. — [Ye et al. 2021, arXiv:2104.04112](https://arxiv.org/abs/2104.04112)
- Effect: 24.5% success and 8.1% SPL on MP3D ObjectNav, a 37% and 8% relative improvement over the previous state of the art. The authors argue aux tasks reduce overfitting by lowering effective RNN dimensionality. — [Ye et al. 2021, abstract](https://arxiv.org/abs/2104.04112)

**Guo et al. 2018 ("Neural Predictive Belief Representations", CPC|A)**
- The belief GRU b_t is trained by CPC|Action, CPC or frame prediction on offline data from a random policy (no RL loss). For evaluation, an MLP decodes position/orientation from b_t, and "we do not back-propagate the gradient from this MLP … to the rest of the architecture". — [Guo et al. 2018, arXiv:1811.06407](https://arxiv.org/abs/1811.06407)

**Gregor et al. 2019 ("Shaping Belief States with Generative Environment Models", SimCore)**
- App. D: "The policy loss and model loss are computed in the same networks, both passing gradients into the main recurrent core." So the predictive aux loss trains the belief LSTM jointly with RL. — [Gregor et al. 2019 (ar5iv)](https://ar5iv.arxiv.org/html/1906.09237)
- Stop-gradient appears only for diagnostic decoders: map/position decoders are trained "without passing gradients into belief state formation". — [Gregor et al. 2019](https://ar5iv.arxiv.org/html/1906.09237)
- Effect: the model loss "improves performance for both LSTM and RMA agents" (Sec. 4.2). Longer overshoot improved map decoding but "did not translate into improved RL performance". Sec. 5 notes that joint training with the agent makes forming or decoding the belief harder. — [Gregor et al. 2019](https://ar5iv.arxiv.org/html/1906.09237)

**Wijmans et al. 2023 ("Emergence of Maps in the Memories of Blind Navigation Agents")**
- The collision probe is "a linear classifier that uses the (frozen) internal representation (h_{t+1}, c_{t+1})" (Sec. 4). — [Wijmans et al. 2023, arXiv:2301.13261](https://arxiv.org/abs/2301.13261)
- The probe agent "has no influence on the agent, i.e. no gradients (or rewards) follow from probe to agent". Fig. 3A labels the link "Stop Gradient". For the occupancy-map decoder, "no gradients are propagated from the decoder to the agent's internal representation". — [Wijmans et al. 2023, Sec. 5–6](https://arxiv.org/abs/2301.13261)

### Inferences
- Within navigation, a loss that **trains** the representation is almost always applied jointly to encoder and recurrent core: UNREAL PC, Ye 2020/2021, Gregor 2019. Stop-gradient is used for **measurement**, so that probes and decoders do not contaminate what they measure: Guo 2018, Gregor 2019, Wijmans 2023.
- Banino 2018 is the clearest navigation precedent for isolating a memory module trained by a supervised spatial loss. The isolation there is total, though: a separate network and optimizer with no gradient either way. The RL agent consumes its outputs as extra inputs. This is stricter than "aux loss updates only the agent's LSTM".
- Ye et al. split the recurrent core per aux task to reduce interference. That supports the supervisor's underlying worry, that aux and RL signals can conflict inside shared parameters. But Ye et al. still let aux gradients reach the shared CNN.

### Gaps
- Ye et al. 2021 aux loss coefficients (App. A.14) were not checked.
- Whether Gregor et al.'s model loss also reaches the frame encoder is not stated in the text read.
- The habitat-pointnav-aux code (joel99) was not inspected, so "no detach" for Ye 2020 rests on Eq. 1 and the absence of any detach/stop-gradient wording in the paper (grep of the full text found none).

## Q3. Representation-learning RL that uses stop-gradient (SAC-AE, CURL, DrQ, SPR, PBL, DreamerV3, PPG): what is blocked, and why?

### Takeaway
The stop-gradients in this literature fall into three groups:
1. **Actor gradients are kept out of the shared encoder** (SAC-AE, CURL, DrQ). The encoder is trained by critic + aux, because actor gradients through it hurt performance.
2. **Self-predictive targets are stop-gradiented or EMA'd to prevent collapse** (SPR, PBL, DreamerV3's KL balancing).
3. **Value/aux gradients are kept from interfering with the policy's shared features during the policy update** (PPG).

None of them blocks an aux loss from the encoder while letting it into a recurrent core.

### Cited Findings
**SAC-AE (Yarats et al. 2019)**
- `sac_ae.py` ≈L338–341: `self.actor(obs, detach_encoder=True)` and `self.critic(obs, pi, detach_encoder=True)`, with the comment "detach encoder, so we don't update it with the actor loss". `update_critic` calls `self.critic(obs, action)` without a detach, so the critic loss trains the encoder. `update_decoder` runs `h = self.critic.encoder(obs)`, so the reconstruction loss trains the encoder. There are separate Adam optimizers for the encoder, decoder, actor and critic. — [pytorch_sac_ae/sac_ae.py](https://github.com/denisyarats/pytorch_sac_ae/blob/master/sac_ae.py)
- `encoder.py`: `h = self.forward_conv(obs); if detach: h = h.detach(); h_fc = self.fc(h)`. The detach sits **after the conv stack, before fc/LayerNorm**, so the actor still trains its own fc/LN. `copy_conv_weights_from` ties only the conv layers (`trg.weight = src.weight`). — [pytorch_sac_ae/encoder.py](https://github.com/denisyarats/pytorch_sac_ae/blob/master/encoder.py)
- Paper, Sec. 4.4: "updating the convolutional encoder with the actor's gradients hurts the agent's performance". The encoder learns task-dependent features "from the critic's gradient alone". The authors attribute instability to the stochastic β-VAE and "the non-stationary gradient from the actor". Sec. 4.5: "We also prevent the actor's gradients from updating the convolutional encoder". — [Yarats et al. 2019, arXiv:1910.01741](https://ar5iv.arxiv.org/html/1910.01741)

**DrQ and CURL (same codebase lineage)**
- DrQ `update_actor_and_alpha` passes `detach_encoder=True` to both actor and critic, with the comment "detach conv filters, so we don't update them with the actor loss". `Encoder.forward` does `h = h.detach()`. — [drq/drq.py](https://github.com/denisyarats/drq/blob/master/drq.py)
- CURL: the actor loss uses `detach_encoder=True` with the same comment. The contrastive loss updates `critic.encoder` through a separate `encoder_optimizer`. The keys come from an EMA momentum encoder that receives no gradient. The critic loss also trains the encoder (`detach_encoder` defaults to False). — [curl/curl_sac.py](https://github.com/MishaLaskin/curl/blob/master/curl_sac.py)

**SPR (Schwarzer et al. 2021)**
- "The SPR loss affects f_o, g_o, q and h" (online encoder, projection, predictor, transition model). "The Q-learning loss affects f_o and the Q-learning head". So the encoder is shared by the RL and aux losses. Targets come from an EMA target encoder that "is not updated via gradient descent". Removing the stop-gradient performs much worse, which the authors attribute to representational collapse: median 0.415 drops to 0.278 with augmentation. λ = 2. — [Schwarzer et al., arXiv:2007.05929](https://ar5iv.arxiv.org/html/2007.05929)

**PBL (Guo et al. 2020, "Bootstrap Latent-Predictive Representations")**
- The forward loss (belief → future latent f(O_{t+k})) trains the RNNs and the predictor, **not** the latent encoder f. The reverse loss (latent → belief) trains f and g′, **not** the RNNs. "we do not pass gradients into the targets of the predictions". Both RL and representation learning "train the same RNN". Forward and reverse weights are 1 each. The representation-loss scale relative to RL was tuned over 10^-2 to 10^2. — [Guo et al. 2020, arXiv:2004.14646](https://ar5iv.arxiv.org/html/2004.14646)

**DreamerV3 (Hafner et al. 2023)**
- KL balancing via stop-gradient: the dynamics loss is KL[sg(q) ‖ p] and trains the prior/sequence model. The representation loss is KL[q ‖ sg(p)] and trains the encoder. "The two losses differ in the stop-gradient operator sg(·) and their loss scale". β_pred = 1, β_dyn = 1, β_rep = 0.1, with free bits at 1 nat. The actor's advantage term is wrapped in sg(·). Actor and critic learn "purely from abstract trajectories of representations predicted by the world model". — [Hafner et al., arXiv:2301.04104](https://arxiv.org/abs/2301.04104)

**PPG (Cobbe et al. 2020)**
- Motivation (Sec. 1): with shared parameters "there is a risk that the optimization of one objective will interfere with the optimization of the other". Sharing also forces the same sample reuse on both objectives. Finding 1: "Interference between policy and value function optimization can negatively impact performance when parameters are shared". — [Cobbe et al., arXiv:2009.04416](https://arxiv.org/abs/2009.04416)
- Sec. 3.6, single-network PPG: "During the policy phase, we detach the value function gradient at the last layer shared between the policy and value heads, preventing the value function gradient from influencing shared parameters. During the auxiliary phase, we take the value function gradient with respect to all parameters". This performs "almost as well" as the two-network default. Sec. 3.x: frequent aux phases are conjectured to interfere with policy optimisation. — [PPG paper](https://arxiv.org/abs/2009.04416)
- Code (`ppg.py`): `arch` ∈ {shared, detach, dual}, default `"dual"`. With `detach_value_head=True`, `x_out[k] = x_out[k].detach()` before the value heads. The aux phase builds its own `th.optim.Adam(model.parameters(), lr=aux_lr)`, separate from the PPO optimizer, and minimises KL-to-old-policy plus aux value plus true value loss. `aux_vf_head` reads the non-detached policy features `pi_x`. — [openai/phasic-policy-gradient ppg.py](https://github.com/openai/phasic-policy-gradient/blob/master/phasic_policy_gradient/ppg.py)

### Inferences
- The design reasons given for blocking gradients are: (a) the actor's gradient is non-stationary or noisy and destabilises a shared encoder (SAC-AE, DrQ, CURL); (b) bootstrapped self-prediction collapses without stop-gradient targets (SPR, PBL, DreamerV3); (c) one objective's gradient interferes with another's in shared weights, so the two are separated in time or by detach (PPG, and architecturally Ye 2020). Reason (c) is the closest analogue to the supervisor's motivation.
- In this group, the **encoder** is the module that aux losses are meant to train (SAC-AE decoder, CURL, SPR, DreamerV3 representation loss). The stop-gradient protects the encoder from the **actor**, not from the aux loss. That is the opposite of the supervisor's proposal for the encoder.

### Gaps
- The DreamerV3 text read does not state whether actor/critic gradients reach the RSSM in the default config. The paper's ablation of "stopping … reward and value prediction gradients" implies that reward/value heads shape the representation by default. This was not verified in the dreamerv3 code.
- Lin et al. 2019 (adaptive aux weighting) and Du et al. 2018 (gradient-similarity gating) were not fetched. Ye et al. 2020 only cites Lin et al. as using "gradient similarity to adaptively weight auxiliary losses".

## Q4. Is there precedent for "aux loss updates the recurrent core but not the encoder" (or the reverse)? Comparison table

### Takeaway
There is **no exact precedent** among the papers checked for "aux loss into the agent's LSTM only, with the encoder stop-gradiented from it". The closest precedents are:
- PBL's forward loss: belief RNN updated, target encoder stop-gradiented, but only on the target branch.
- Banino 2018: a supervised spatial-memory LSTM fully isolated from the RL agent.
- Ye 2020/2021: a private recurrent module per aux task.

There is strong precedent for the **reverse**, an aux loss that reaches only the encoder: UNREAL reward prediction, Lample game features, SAC-AE, CURL, SPR. In the user's architecture the actor and critic MLPs are siblings of the aux head, so the loop-closure BCE **already cannot update them**. The only substantive part of the supervisor's proposal is cutting the path into the encoder.

### Comparison table

| Paper | Aux task | Aux head reads | Params receiving aux gradient | Stop-gradient? (why) | Aux weight | Reported effect |
|---|---|---|---|---|---|---|
| UNREAL (Jaderberg 2017) | Pixel control, feature control | LSTM output → deconv | CNN + LSTM + aux head | No | λ_PC ~ logU[0.01, 0.1] (Lab) | Lab 54%→87% human, ~10× faster |
| UNREAL | Reward prediction | 3 stacked CNN encodings (bypasses LSTM) | CNN + RP head | No; LSTM bypassed by design to simplify temporal structure | λ_RP = 1 | (part of above) |
| UNREAL | Value replay | full agent net | CNN + LSTM + value head | No | λ_VR = 1 | (part of above) |
| Lample & Chaplot 2017 | Game-feature detection (enemy visible etc.) | CNN output (parallel to LSTM) | CNN + feature head | No (only burn-in states masked) | joint sum (weight not stated in text read) | "dramatically improved" |
| Banino 2018 | Place/HD-cell prediction (path integration) | separate grid LSTM + separate vision CNN | grid net + vision module only | Total isolation: "no gradient sharing" with actor-critic | separate RMSProp, lr 1e-3 | grid agent beats baselines; lesions hurt |
| Ye et al. 2020 | CPC\|A-k, inverse dynamics, temporal distance | belief GRU h (+ CNN φ) | CNN + belief GRU(s) + aux modules | No detach; separate GRU per task to avoid interference | β = 0.1 (ID, CPC\|A), 0.4 (TD) | 5.5× faster, +0.16 SPL @40M |
| Ye et al. 2021 | CPC\|A, PBL, ADP, GID, coverage | per-task belief GRU h_t (+ φ) | CNN + per-task GRU + aux modules | No detach stated; split beliefs | not checked | ObjectNav 24.5% succ, 8.1% SPL |
| Guo 2018 (NPBR) | CPC\|A / CPC / frame prediction | belief GRU | CNN + GRU (no RL at all) | Eval MLP probe detached | n/a | belief decodes position and objects |
| Gregor 2019 (SimCore) | Generative future-frame model | belief LSTM (SimCore init) | main recurrent core (and model) | Only diagnostic decoders detached | GECO-adapted | improves LSTM and RMA agents |
| Wijmans 2023 | (probes, not aux) | frozen (h, c) | probe only | Yes: "no gradients … from probe to agent" | n/a | probe SPL 85% vs agent 62.9% |
| SAC-AE 2019 | Pixel reconstruction | conv encoder | encoder (+ decoder); critic also trains it | Actor detached from conv: actor gradients "hurt" | λ_latent (not checked) | not checked |
| CURL / DrQ | Contrastive / augmentation | conv encoder | encoder via critic + contrastive | Actor detached; EMA key encoder | — | — |
| SPR 2021 | Multi-step latent prediction | encoder + transition model | encoder, transition, projections | Target branch EMA/stop-grad (collapse) | λ = 2 | Atari100k median 0.415 |
| PBL 2020 | Forward (belief→latent), reverse (latent→belief) | belief RNN / latent encoder f | forward: RNNs only; reverse: f only | Targets stop-grad (collapse) | 1 and 1; scale vs RL tuned 1e-2 to 1e2 | — |
| DreamerV3 | World model (recon, reward, KL) | encoder + RSSM | world model; actor/critic trained on its latents | sg in KL balancing; actor advantage sg | β_pred 1, β_dyn 1, β_rep 0.1 | — |
| PPG 2020 | Value distillation + aux value | policy-net features | all params in aux phase only | Single-net variant detaches value grad in policy phase (interference) | separate aux Adam | "significantly improves sample efficiency" |

(Sources for each row are in Q1–Q3 above.)

### Cited Findings
- PBL: the forward prediction trains the RNNs and the predictor but not the latent encoder f, which is the target. The reverse prediction trains f but not the RNNs. — [Guo et al. 2020](https://ar5iv.arxiv.org/html/2004.14646)
- Banino: "no gradient sharing between the actor-critic learners, the vision module and the grid network". — [Banino thesis](https://discovery.ucl.ac.uk/id/eprint/10099587/1/Banino_10096744_thesis.pdf)
- Ye 2020: separate belief modules per aux task are used so tasks optimise "without interference". — [Ye et al. 2020](https://arxiv.org/abs/2007.04561)
- Encoder-only aux precedents: UNREAL RP bypasses the LSTM by design ([UNREAL](https://arxiv.org/abs/1611.05397)). Lample's game features read the CNN output ([Lample & Chaplot](https://arxiv.org/abs/1609.05521)). SAC-AE and CURL train the encoder with aux + critic ([sac_ae.py](https://github.com/denisyarats/pytorch_sac_ae/blob/master/sac_ae.py), [curl_sac.py](https://github.com/MishaLaskin/curl/blob/master/curl_sac.py)).

### Inferences
- **On "not the actor/critic heads"**: with separate actor and value MLPs on top of the LSTM, the BCE loss from an aux head on the LSTM output has no path into those heads. This matches UNREAL, Ye et al. and Gregor et al., where aux heads are siblings of the policy head. No change is needed for that part. It matters only if the actor/critic share a trunk layer with the aux head, or if the aux head were placed on top of actor/critic features.
- **On "not the encoder"**: this goes against the majority practice in navigation aux-task papers, where aux losses are valued precisely for shaping the encoder (UNREAL, Lample "sharing the convolutional layers is decisive", Ye et al.). Precedents for isolating it are: (a) Banino's full isolation; (b) PPG/SAC-AE-style "protect a shared module from an interfering gradient"; (c) PBL's partial stop-gradient. None evaluates this exact cut. So it is a defensible **ablation arm**, not an established default.
- A scientific argument for the cut fits the paper's "Perceive, Remember, or Be Told" framing: it makes the loop-closure signal a pure memory intervention. Any gain must then come from the LSTM's state, not from the encoder learning place-recognition features. This attribution argument is the same one the probe literature uses (Wijmans, Gregor) to keep measurements clean. The cost is that the encoder cannot learn the landmark features that loop closure needs. With a ray encoder, those features may or may not already be present from RL + depth MSE.
- Suggested design (inference): run three arms on one seed set. (i) Full gradient, the current default. (ii) Loop-closure → LSTM only, with the encoder detached for the aux pass. (iii) Aux head on a fully detached LSTM output, i.e. a probe, as the "no shaping" control. Arm (iii) is the Wijmans/Guo-style control and separates "LSTM already encodes loop closure" from "aux loss shapes it".

### Gaps
- No paper was found that ablates "aux into the RNN only" against "aux into RNN + encoder" in an RL navigation agent. The search was not exhaustive (e.g. RMA, MERLIN and Recurrent Independent Mechanisms were not checked).
- MuZero-style gradient *scaling* (rather than full stop) at module boundaries could be a middle ground, but it was not verified in this session.

## Q5. How to implement the routing in PyTorch, and known pitfalls

### Takeaway
Three implementation patterns appear in the codebases checked:
1. **Detach at the boundary and do a second forward**: SAC-AE/DrQ/CURL `encoder(obs, detach=True)`, PPG `x.detach()` before the value head.
2. **Separate optimizers per loss/module**: SAC-AE, CURL, PPG aux phase, Banino.
3. **Restrict backward targets** with `loss.backward(inputs=[...])` or `torch.autograd.grad`. This is documented in PyTorch but not seen in the papers checked.

For the user's agent, pattern 1 is the simplest faithful version. Run the LSTM a second time on `enc_out.detach()`, from the same stored initial hidden states, and feed the loop-closure head from it. The main pitfalls are global grad-norm clipping coupling the losses and Adam state behaviour on zero vs None grads.

### Cited Findings
- SAC-AE detaches the conv output inside `Encoder.forward(obs, detach)` and calls the encoder again for each loss (`update_critic`, `update_actor_and_alpha`, `update_decoder`), each with its own optimizer step. — [sac_ae.py](https://github.com/denisyarats/pytorch_sac_ae/blob/master/sac_ae.py), [encoder.py](https://github.com/denisyarats/pytorch_sac_ae/blob/master/encoder.py)
- PPG single-network variant: `if self.detach_value_head: x_out[k] = x_out[k].detach()`. The aux phase has a separate Adam. — [ppg.py](https://github.com/openai/phasic-policy-gradient/blob/master/phasic_policy_gradient/ppg.py)
- `torch.autograd.backward(…, inputs=…)`: gradients accumulate only into the listed tensors' `.grad` and all others are ignored. For non-leaf inputs, the grad_fn may still run. — [PyTorch docs, torch.autograd.backward](https://pytorch.org/docs/stable/generated/torch.autograd.backward)
- `Optimizer.zero_grad(set_to_none=True)` is the default. "torch.optim optimizers have a different behavior if the gradient is 0 or None": a zero grad still takes a step, while a None grad skips the parameter. — [PyTorch docs, Optimizer.zero_grad](https://docs.pytorch.org/docs/2.15/generated/torch.optim.Optimizer.zero_grad.html)
- Ye et al. scale aux losses so that they are "in the same order of magnitude at initialization" (β = 0.1–0.4). PBL tunes the representation-loss scale over four orders of magnitude. UNREAL uses λ_PC ≪ 1. — [Ye 2020](https://arxiv.org/abs/2007.04561), [PBL](https://ar5iv.arxiv.org/html/2004.14646), [UNREAL](https://arxiv.org/abs/1611.05397)

### Inferences
- **Recipe A (detach + second LSTM pass)**, recommended. Compute `z = enc(obs)`. The RL path is `h = lstm(z, h0)`, then the actor/critic. The loop-closure path is `h_aux = lstm(z.detach(), h0)`, then `lc_head`. Depth MSE stays on `z` as now. Sum the losses and do one backward. This costs one extra LSTM forward/backward per minibatch, which is cheap for LSTM(64). It is exact: the LSTM weights get RL + LC gradient, and the encoder gets RL + depth gradient only. Use the same `h0` and done-masks as the RL pass. PyTorch `nn.LSTM` with packed or masked sequences is deterministic, so the two passes match numerically, apart from cuDNN nondeterminism.
- **Recipe B (gradient hook)**: register a hook on `z` that zeroes the part of the gradient coming from LC. This is not possible in a single pass, because autograd sums the RL and LC contributions to `z.grad` before any hook sees them. That is why Recipe A or C is needed.
- **Recipe C (restricted backward)**: `lc_loss.backward(inputs=list(lstm.parameters()) + list(lc_head.parameters()), retain_graph=True)`, then `(rl_loss + depth_loss).backward()`. Both accumulate into `.grad`. This saves the second LSTM pass but needs `retain_graph=True`. It is easy to break if someone later adds a parameter to the LC path. The `torch.autograd.grad` variant needs manual `.grad +=`.
- **Separate optimizer** (Banino/SAC-AE style) is not needed for this cut. With one Adam over all parameters, the LSTM's Adam moments mix RL and LC gradients. That is also true today, and it is exactly what "LC updates the LSTM" means.
- **Pitfall: global grad-norm clipping.** `clip_grad_norm_(all_params, 0.5)` runs on the **summed** gradient. If depth-MSE or LC-BCE gradients with coefficient 1.0 dominate the global norm, the PPO gradient on every parameter, the actor and critic heads included, is scaled down. That couples the losses even where no gradient is shared. Detaching the encoder from LC changes the norm, so a measured effect could partly come from the clipping change. Log the per-loss gradient norms (e.g. `torch.autograd.grad` norms per loss on shared params) in each arm, or clip RL and aux groups separately.
- **Pitfall: zero vs None grads.** If a parameter gets an explicit zero gradient (e.g. a masked-out loss multiplied by 0) instead of None, Adam still steps it using momentum and its second-moment estimate decays. Detaching (Recipe A) keeps encoder grads non-None, because RL and depth reach the encoder. That is fine. A frozen module needs `requires_grad_(False)` or None grads, not zeroed losses.
- **Pitfall: coefficient scale.** With coefficient 1.0, BCE magnitude (~0.69 at init) is comparable to or larger than PPO surrogate terms. The literature mostly uses 0.01–0.4 (UNREAL PC, Ye) or tunes the coefficient. With Adam, only the *relative* weight on shared parameters matters, so the LC coefficient sets the RL-vs-LC trade-off inside the LSTM.
- **Pitfall: mixing data distributions.** UNREAL notes that an aux head can be trained on skewed data (rebalanced positives) without biasing the policy, because only features are shared. If the loop-closure BCE is heavily imbalanced, positive re-weighting is legitimate and does not bias PPO.

### Gaps
- No public navigation codebase using `backward(inputs=...)` for aux routing was found. Recipes B and C are from PyTorch semantics, not from paper code.
- Interactions between `clip_grad_norm_` and aux losses were not found discussed in the papers checked. That pitfall is an inference from how the function works, not a cited finding.
