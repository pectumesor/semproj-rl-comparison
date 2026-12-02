# Loop-closure and depth auxiliary heads in Nav A3C (Mirowski et al., ICLR 2017): attachment, gradient routing, labels, loss weights, reimplementations

Primary source: arXiv 1611.03673 **v3** (13 Jan 2017, the latest arXiv version; its header still says "Under review as a conference paper at ICLR 2017"). All quotes below are from the v3 PDF, extracted locally with `pdftotext`. The OpenReview forum (id `SJMGPrcle`) could not be read: both the web page and the public API returned a bot-verification challenge, which I did not try to get around.

Legend: **[paper]** = stated in the paper; **[reimpl]** = a choice in third-party code; **[inference]** = my own reasoning, not stated anywhere.

---

## Q1. Which output does the loop-closure head L read, and what is its architecture?

### Takeaway
The L head reads the hidden state h_t of the **last (top) LSTM, the policy LSTM ("LSTM 2")**, not LSTM 1 and not the conv features. It is a single-hidden-layer MLP with 128 units. Section 2.2 describes its output as a sigmoid with a Bernoulli loss, while Appendix B.2 describes a 2-way softmax. The two are equivalent binary cross-entropy formulations. D1 reads the conv/FC features f_t; D2 reads the same top-LSTM h_t as L.

### Cited Findings
- **[paper] Attachment of the heads (Section 2, Figure 2d):** "we consider predicting depth from the convolutional layer (we will refer to this choice as D1), or from the top LSTM layer (D2) or predicting loop closure (L). The auxiliary losses are computed on the current frame via a single layer MLP." In Figure 2d, the "Loop (L)" and "Depth (D2)" outputs both sit on top of the second LSTM, and "Depth (D1)" sits on the encoder. — [arXiv 1611.03673v3, p.3](https://arxiv.org/pdf/1611.03673v3)
- **[paper] L head (Section 2.2):** "Learning to predict the binary loop label is done by minimizing the Bernoulli loss L_l between l_t and the output of a single-layer output from the hidden representation h_t of the last hidden layer of the model, followed by a sigmoid activation." — [arXiv 1611.03673v3, p.4](https://arxiv.org/pdf/1611.03673v3)
- **[paper] Head sizes (Appendix B.2):** "The depth predictor modules g_d, g_d' and the loop closure detection module g_l are all single-layer MLPs with 128 hidden units. The depth MLPs are followed by 64 independent 8-dimensional softmax outputs (one per depth pixel). The loop closure MLP is followed by a 2-dimensional softmax output." — [arXiv 1611.03673v3, Supp. p.1](https://arxiv.org/pdf/1611.03673v3)
- **[paper] Figure 8 (Appendix B.2)** names the outputs "depth predictions g_d(f_t) and g_d'(h_t) as well as loop closure detection g_l(h_t)". Here f_t is the 256-unit conv+FC output and h_t is the 256-unit second-LSTM output. The diagram shows 128 hidden units, then 2 outputs for g_l(h_t), and 128 hidden units, then 64x8 outputs for each depth head. — [arXiv 1611.03673v3, Supp. p.2](https://arxiv.org/pdf/1611.03673v3)
- **[paper] Backbone (Appendix B.2, Section 2):**
  - The encoder is conv 8x8/4 with 16 maps, then conv 4x4/2 with 32 maps, then FC 256, giving f_t.
  - "a first LSTM with 64 or 128 hiddens and a second LSTM with 256 hiddens".
  - Extra inputs "are all concatenated to vector f_t". The paper says "We opt to feed the velocity and previously selected action directly to the second recurrent layer, with the first layer only receiving the reward."
  - Policy and value are "computed using a separate linear layer from the topmost layer of the model".
  - [arXiv 1611.03673v3, pp.2–3 and Supp. p.1](https://arxiv.org/pdf/1611.03673v3)
- **[paper] Why D2 is attached to the LSTM (Section 4):** "predicting depth from the last LSTM layer (hence providing structure to the recurrent layer, not just the convolutional ones) performs better." Section 5.3 adds: "depth prediction from the policy LSTM yields optimal results." — [arXiv 1611.03673v3, pp.6, 8](https://arxiv.org/pdf/1611.03673v3)

### Inferences
- **[inference] Sigmoid versus softmax.** A sigmoid on one logit with Bernoulli loss and a 2-way softmax with cross-entropy are the same function family. The user's BCE-on-one-logit head is therefore faithful in output and loss.
- **[inference] Head and input.** The user's 128-unit MLP matches the paper's g_l. Reading "the LSTM output" matches the paper only if it is the output of the LSTM from which π and V are computed, which is the case for a single-LSTM PPO agent.

### Gaps
- The paper does not give the hidden-layer nonlinearity of g_l or whether the head reads h_t or the cell state. "Hidden representation h_t" suggests the LSTM output h.

---

## Q2. Does the paper stop gradients anywhere? Which parameters do the auxiliary losses update?

### Takeaway
The paper never says that the depth or loop-closure gradients are stopped. Everything it does say describes the auxiliary gradients being added to the shared parameters (conv-net and LSTMs) together with the A3C gradient. The only stop-gradient in the paper is for the post-hoc **position decoder**, a probe, and the authors state it explicitly. No source I found supports the supervisor's view that the loop-closure loss should update only the recurrent backbone and not the encoder.

### Cited Findings
- **[paper] Gradient combination (Section 2):** "The agent is trained by applying a weighted sum of the gradients coming from A3C, the gradients from depth prediction (multiplied with β_d1, β_d2) and the gradients from the loop closure (scaled by β_l)." — [arXiv 1611.03673v3, p.3](https://arxiv.org/pdf/1611.03673v3)
- **[paper] Shared modules (Appendix B.1):** "Some modules, such as the conv-net used for perceiving visual inputs, or the LSTMs used for learning the navigation policy, are shared among multiple tasks, while other modules, such as depth predictor g_d or loop closure predictor g_l, are task-specific. The navigation network that outputs the policy and the value function is trained using reinforcement learning, while the depth prediction and loop closure prediction networks are trained using self-supervised learning." — [arXiv 1611.03673v3, Supp. p.1](https://arxiv.org/pdf/1611.03673v3)
- **[paper] Asynchronous accumulation (Appendix B.1):** "the multiple tasks (navigation, depth and loop closure prediction) can be trained at their own schedule, and they add gradients to the shared parameter vector as they arrive. Within each thread, we use a flag-based system to subordinate gradient updates to the A3C reinforcement learning procedure." The "flag-based system" is not explained further. Appendix B.2 adds: "The parameters of each of the modules point to a subset of a common vector of parameters." — [arXiv 1611.03673v3, Supp. pp.1–2](https://arxiv.org/pdf/1611.03673v3)
- **[paper] Stated purpose: shaping the shared representation (Section 2.1, on depth):** "if the prediction loss shares representation with the policy, it could help build useful features for RL much faster, bootstrapping learning." Also: "Since the role of the auxiliary loss is just to build up the representation of the model, we do not necessarily care about the specific performance obtained or nature of the prediction." — [arXiv 1611.03673v3, p.3](https://arxiv.org/pdf/1611.03673v3)
- **[paper] The only stop-gradient in the paper (Section 5.1, position decoder):** "Note that we do not backpropagate the gradients from the position decoder through the rest of the network. The position decoder can only see the representation exposed by the model, not change it." — [arXiv 1611.03673v3, p.7](https://arxiv.org/pdf/1611.03673v3)
- **[paper] Doubling of gradient updates (Appendix C.5):** the depth-auxiliary agent "gets about twice as many gradient updates for the same number of frames seen in the environment: once for the RL task and once for the auxiliary depth prediction task", and "we believe that the auxiliary task do more than simply accelerate training." — [arXiv 1611.03673v3, Supp. p.5](https://arxiv.org/pdf/1611.03673v3)
- **[paper] Conclusion:** "Our approach of augmenting deep RL with auxiliary objectives allows end-end learning". — [arXiv 1611.03673v3, p.9](https://arxiv.org/pdf/1611.03673v3)

### Inferences
- **[inference] What L updates under the paper's wiring.**
  - The second LSTM receives f_t directly (Section 2 and Appendix B.2), and no stop-gradient is described. The L gradient would therefore flow g_l → LSTM 2 → LSTM 1 and the encoder. This is the same routing as the user's PPO implementation.
  - The paper never spells out the gradient path into the conv-net for L specifically. The paper states that the gradients are added and the modules are shared. That the encoder is reached is my reading of that.
- **[inference] Actor/critic heads.**
  - The L head and the π/V linear layers are sibling branches on h_t. The L loss has no gradient path into the π/V weights in either the paper's design or the user's.
  - "Not updating the actor/critic heads" is therefore true by construction. It needs no detach. The only real design choice is whether L reaches the encoder.
  - One exception: if the user's implementation shared an MLP trunk between the L head and π/V, L would reach it.
- **[inference] Wording.** The authors explicitly mark the probe that does not backpropagate (Section 5.1) and say no such thing for D or L. The natural reading is end-to-end backpropagation of the auxiliary losses into the shared modules.

### Gaps
- No released DeepMind code for Nav A3C was found, so the exact gradient routing cannot be checked in code.
- The meaning of the "flag-based system to subordinate gradient updates to the A3C reinforcement learning procedure" is unexplained. It sounds like scheduling, not masking, but that is unverified.
- The OpenReview reviews and author responses could not be read because of the bot challenge.

---

## Q3. How are loop-closure labels defined (η1, η2, "visited", time steps), and what positive rates are reported?

### Takeaway
l_t = 1 if the current position is within η1 of some earlier position in the episode **and** the agent has been more than η2 away from p_t at some time in between. Positions come from integrating velocity, with η1 = 1 maze square and η2 = 2 squares. The paper reports no positive rate or class balancing. It reports only an F1 of 0.83 at test time.

### Cited Findings
- **[paper] Label definition (Section 2.2):** "we detect loop closures based on the similarity of local position information during an episode, which is obtained by integrating 2D velocity over time. Specifically, in a trajectory noted {p_0, p_1, ..., p_T}, where p_t is the position of the agent at time t, we define a loop closure label l_t that is equal to 1 if the position p_t of the agent is close to the position p_t' at an earlier time t'. In order to avoid trivial loop closures on consecutive points of the trajectory, we add an extra condition on an intermediary position p_t'' being far from p_t. Thresholds η1 and η2 provide these two limits." — [arXiv 1611.03673v3, p.4](https://arxiv.org/pdf/1611.03673v3)
- **[paper] Thresholds (Appendix B.2):** "Loop closure uses the following thresholds: maximum distance for position similarity η1 = 1 square and minimum distance for removing trivial loop-closures η2 = 2 squares." — [arXiv 1611.03673v3, Supp. p.2](https://arxiv.org/pdf/1611.03673v3)
- **[paper] Intent (Section 1):** "the agent is trained to predict if the current location has been previously visited within a local trajectory." — [arXiv 1611.03673v3, p.1](https://arxiv.org/pdf/1611.03673v3)
- **[paper] Evaluation (Section 4, Figure 4 right):** "Over 100 test episodes of 2250 steps each, within a large maze (random goal 2), the Nav A3C*+D1L agent demonstrated very successful loop detection, reaching an F-1 score of 0.83." The Figure 4 caption notes "false positives that occur when the agent is actually a few squares away from actual loop closure." — [arXiv 1611.03673v3, p.6](https://arxiv.org/pdf/1611.03673v3)
- **[paper, follow-up] Privileged information:** DeepMind's 2018 follow-up calls loop closure an auxiliary that "uses privileged map information". — [arXiv 1804.00168v3, Supp. B.1, p.13](https://arxiv.org/pdf/1804.00168v3)

### Inferences
- **[inference] Formal reading of the rule.** l_t = 1 if there exist t' < t'' < t with ‖p_t − p_t'‖ ≤ η1 and ‖p_t − p_t''‖ ≥ η2. This is the most literal formalisation of the wording. The paper gives no equation.
- **[inference] Scale comparison with the user's thresholds.**
  - Assumption: a DeepMind Lab maze square is about 100 world units. This is not verified in this research.
  - Under that assumption, the paper's η1 ≈ 100 and η2 ≈ 200 units.
  - The user's η1 = 20 and η2 = 40, with rooms of about 100 units per cell, are about 5x tighter relative to cell size. That should give a markedly lower positive rate and a harder, more "exact revisit" target than the paper's roughly "same cell" target.
  - The user's step of at most 13 units means η2 = 40 is reached after about 3 or more steps away.
  - The paper also uses action repeat 4, so its per-agent-step displacement is larger.

### Gaps
- The paper does not report a label positive rate, class weighting or balancing.
- It does not say whether the trajectory or label history resets at in-episode respawns (random-goal mazes respawn the agent after each goal).
- It does not say whether the velocity-integrated positions are noisy or effectively ground truth.
- It does not say whether "close" uses Euclidean distance or grid-cell identity.

---

## Q4. What are β_l and β_d, what are the search ranges, and does L help?

### Takeaway
β_l was sampled from {1, 3.33, 10}, β_d (D1, conv) from {3.33, 10, 33} and β_d' (D2, LSTM) from {1, 3.33, 10}. The best value chosen is not reported. In the paper's own tables, the best agent is Nav A3C+D2 without L. Adding L to D1D2 gives small, consistent gains in AUC, but D1D2L is still a little worse than D2 alone. DeepMind's follow-up later described loop closure as having "performed poorly in the original paper".

### Cited Findings
- **[paper] Search ranges (Appendix B.2):** "Coefficient β_d of the depth prediction loss from convnet features L_d sampled from {3.33, 10, 33}. Coefficient β_d' of the depth prediction loss from LSTM hiddens L_d' sampled from {1, 3.33, 10}. Coefficient β_l of the loop closure prediction loss L_l sampled from {1, 3.33, 10}." Other settings in the same appendix:
  - learning rate in [1e-4, 5e-4]
  - entropy in [1e-4, 1e-3]
  - unroll chunks of 50 or 75 steps
  - 16 workers, RMSProp
  - 64 sampled runs per configuration, with results reported as the mean of the top 5
  - [arXiv 1611.03673v3, Supp. p.2 and p.6](https://arxiv.org/pdf/1611.03673v3)
- **[paper] Table 1 AUC (mean of top 5 of 64 runs), Nav A3C+D2 vs Nav A3C+D1D2L:**

  | Maze | D2 | D1D2L |
  |---|---|---|
  | I-maze | 203.5 | 199.9 |
  | Static 1 | 104.3 | 102.3 |
  | Static 2 | 157.6 | 156.1 |
  | Random Goal 1 | 71.1 | 64.2 |
  | Random Goal 2 | 82.1 | 78.5 |

  Random Goal 1 final score is 96 vs 81, and goals reached are 100/100 vs 81/100.

  Position-decoding accuracy is higher with D1D2L on Random Goal 2 (81.5 vs 72.4). — [arXiv 1611.03673v3, Table 1, p.7](https://arxiv.org/pdf/1611.03673v3)
- **[paper] Table 2 AUC, Nav A3C+D1D2 (no L):**

  | Maze | D1D2 (no L) |
  |---|---|
  | I-maze | 197.2 |
  | Static 1 | 100.3 |
  | Static 2 | 151.6 |
  | Random Goal 1 | 63.2 |
  | Random Goal 2 | 75.1 |

  Nav A3C+D1 scores 196.7, 103.2, 153.1, 57.6 and 66.0. — [arXiv 1611.03673v3, Table 2, p.9](https://arxiv.org/pdf/1611.03673v3)
- **[paper] Headline claim (Section 4):** "adding the auxiliary prediction targets of depth and loop closure (Nav A3C+D1D2L, black curve) speeds up learning dramatically on most of the mazes ... It has the strongest effect on the static mazes because of the accelerated learning, but also gives a substantial and lasting performance increase on the random goal mazes." This claim is relative to plain Nav A3C. — [arXiv 1611.03673v3, p.6](https://arxiv.org/pdf/1611.03673v3)
- **[paper] Robustness (Appendix C.4):** "auxiliary tasks make learning more robust to the choice of hyperparameters." — [arXiv 1611.03673v3, Supp. p.4](https://arxiv.org/pdf/1611.03673v3)
- **[paper] Rationale for L:**
  - Section 2: "the agent is trained to detect loop closures as an additional auxiliary task that encourages implicit velocity integration."
  - Section 2.2: "Loop closure, like depth, is valuable for a navigating agent, since can be used for efficient exploration and spatial reasoning."
  - Section 1: "The second task directly invokes loop closure from SLAM".
  - [arXiv 1611.03673v3, pp.1–4](https://arxiv.org/pdf/1611.03673v3)
- **[paper] Missing Table 1 rows:** Section 4 lists a "Nav A3C with loop closure prediction (Nav A3C+L)" learning curve in Figure 3, but Table 1 has no stand-alone Nav A3C+L row. Footnote 4 says Nav A3C*+D1L "uses depth regression and reward clipping" and that "it does worse". — [arXiv 1611.03673v3, pp.5–6](https://arxiv.org/pdf/1611.03673v3)
- **[follow-up] DeepMind's later assessment:** "We did not implement loop-closure prediction as it performed poorly in the original paper and uses privileged map information." — [Mirowski et al. 2018, "Learning to Navigate in Cities Without a Map", arXiv 1804.00168v3, Supp. B.1, p.13](https://arxiv.org/pdf/1804.00168v3)

### Inferences
- **[inference] Size of the L effect.**
  - Comparing Table 2 (D1D2) with Table 1 (D1D2L): adding L raises AUC on all five mazes by about 1–4.5 points, a gain of roughly 1–5%.
  - D1D2L stays below D2 alone on all five mazes.
  - The values are best-5-of-64 means with no error bars, so these differences are probably within noise.
  - Net reading: L is roughly neutral to slightly positive on top of depth. It is not a key ingredient. Its strongest documented benefit is on position decodability (Random Goal 2: 81.5% vs 72.4%), and that comes from one best agent.
- **[inference] Weight comparison with the user.** The user's coefficient of 1.0 equals the lowest β_l value in the paper's grid. A3C losses in this era are typically summed over the unroll, so the absolute scales are not directly comparable to a PPO mean loss.

### Gaps
- Which β_l values were in the top-5 runs is not reported.
- There is no stand-alone Nav A3C+L AUC in the tables. The Figure 3 curves exist but were not read numerically.

---

## Q5. How do open-source reimplementations wire the loop-closure head and its gradients?

### Takeaway
None of the open-source "Nav A3C" reimplementations I found implement the loop-closure head at all. The three that exist implement only D1/D2 depth. All three backpropagate the depth losses end-to-end into the LSTMs and the conv encoder, with no detach or stop_gradient. There is therefore no faithful open-source reference for L-head gradient routing.

### Cited Findings
- **[reimpl] tgangwani/GA3C-DeepNavigation** (TensorFlow, GA3C-based; 63 stars; last push May 2017). [Repo](https://github.com/tgangwani/GA3C-DeepNavigation)
  - The README says the network is "the same as in the paper, **but for the loop-prediction loss**", meaning loop closure is not implemented. — [README](https://github.com/tgangwani/GA3C-DeepNavigation/blob/HEAD/README.md)
  - In `NetworkVP.py`:
    - D1 is `dense_layer(self.enc_out, 128, 'depth1')` (L93). D2 is `dense_layer(self.rnn_out, 128, 'depth2')` (L137), on the 256-unit second LSTM.
    - LSTM 2 input is `concat(enc_out, lstm_outputs_1)` plus velocity and action (L120).
    - The losses are combined at L184: `cost_p = -(...) + Config.BETA1*self.d1_loss + Config.BETA2*self.d2_loss`, minimised over all variables.
    - The only `stop_gradient` is on the value baseline in the policy-gradient term (L146/L154).
    - [NetworkVP.py](https://github.com/tgangwani/GA3C-DeepNavigation/blob/HEAD/NetworkVP.py#L184)
  - `Config.py` sets BETA1 = BETA2 = 1 (L108–109). — [Config.py](https://github.com/tgangwani/GA3C-DeepNavigation/blob/HEAD/Config.py#L107-L109)
  - Faithfulness: the architecture follows the paper closely (64/256 stacked LSTMs, 64x8 depth classification), but it has no L and uses a GA3C training scheme.
- **[reimpl] zeus7777777/nav_a3c** (TensorFlow, DeepMind Lab; 14 stars; last push Oct 2017). The README says code is "borrowed from" the awjuliani A3C tutorial and from GA3C-DeepNavigation. [Repo](https://github.com/zeus7777777/nav_a3c)
  - In `network.py`:
    - Depth is predicted from `lstm2_output` (L77–86) and from the conv FC `fc1` (L88–96).
    - The loss at L121 is `policy_loss + 0.5*value_loss - ENTROPY_REG*entropy + BETA_DEPTH*depth_loss + BETA_DEPTH*depth_loss2`.
    - Gradients are taken with respect to **all** trainable variables in the worker scope (L124: `tf.gradients(self.loss, tf.get_collection(TRAINABLE_VARIABLES, scope_name))`).
    - There is no loop-closure head and no stop_gradient on auxiliary inputs.
    - [network.py](https://github.com/zeus7777777/nav_a3c/blob/HEAD/network.py#L121-L127)
  - Faithfulness: a small hobby reimplementation without L.
- **[reimpl] agiantwhale/pytorch-nav-a3c** (PyTorch; 1 star; last push May 2018; forked from ikostrikov/pytorch-a3c, whose README is left unchanged; uses VizDoom `.wad` maps, not DeepMind Lab). [Repo](https://github.com/agiantwhale/pytorch-nav-a3c)
  - In `model.py`:
    - `lstm1 = LSTMCell(256+1, 64)` and `lstm2 = LSTMCell(256+64+3+3, 256)`.
    - Depth heads `fc_d1_f(f)` (conv features) and `fc_d1_h(hx2)` (second LSTM), each 128 → 64x8 (L41–45, L80–84).
    - No loop-closure head. — [model.py](https://github.com/agiantwhale/pytorch-nav-a3c/blob/HEAD/model.py#L80-L86)
  - In `train.py`:
    - The depth losses use `F.binary_cross_entropy_with_logits` on one-hot bins (L85–88), a deviation from the paper's softmax.
    - The losses are summed into `final_loss` and one `final_loss.backward()` is called (L103–107).
    - There is no `.detach()` on auxiliary inputs.
    - [train.py](https://github.com/agiantwhale/pytorch-nav-a3c/blob/HEAD/train.py#L83-L107)
  - Faithfulness: low. It is a different environment and loss, with no L.
- **[search result]** GitHub repository searches for "nav-a3c", "nav a3c", "learning to navigate in complex environments", "loop closure auxiliary" and "loop closure deepmind lab", plus code searches for `loop_closure_loss` and similar, found no other Nav A3C reimplementation with a loop-closure head. Web searches also found none. Other "a3c-navigation" repos found (e.g. williamd4112/a3c-navigation, the AI2-THOR target-driven ones) are unrelated architectures. — [GitHub search, Nov 2026](https://github.com/search?q=nav-a3c&type=repositories)

### Inferences
- **[inference] What the reimplementations share.** The community reimplementations uniformly treat the auxiliary losses as end-to-end losses into the shared encoder and LSTMs. That matches the paper's description and the user's current implementation. These are low-traffic hobby repos, though, so they are weak evidence about DeepMind's internal code.

### Gaps
- No official DeepMind Nav A3C code was released, as far as I could find.
- No public loop-closure reimplementation was found, so there is no code-level reference for L-head gradient routing in Nav A3C.

---

## Q6. Did DeepMind's follow-ups (Cities 2018 / StreetLearn) change how auxiliary gradients are routed?

### Takeaway
DeepMind's follow-up (CityNav/StreetLearn) dropped loop closure and kept a heading-prediction auxiliary on an LSTM. Its official code sets **`heading_stop_gradient=False` by default**, so the auxiliary gradient flows into the LSTM and on into the convnet. The paper says this is intended "to provide additional gradients for training the convnet". Stop-gradients are applied by default only to the XY / target-XY decoders, which act as probes. This is the same pattern as Nav A3C's position decoder.

### Cited Findings
- **[follow-up paper] Heading auxiliary on the goal LSTM:** "The CityNav agent also adds an auxiliary heading (θ) prediction task on the outputs of the goal LSTM." Also: "auxiliary tasks can speed up learning by providing extra gradients as well as relevant information... The optional heading prediction is an intuitive way to provide additional gradients for training the convnet." — [arXiv 1804.00168v3, Section 4.1, p.4](https://arxiv.org/pdf/1804.00168v3)
- **[follow-up paper] Head and weight (Supp. C.1–C.2):** "an MPL with a hidden layer of 128 units, connected to the hidden units of each goal LSTM ... outputs a softmax of 16-dimensional vectors". Also: "The costs for all auxiliary heading prediction tasks, of the value prediction, of the entropy regularization and of the policy loss are added before being sent to the RMSProp ... The weight of heading prediction is 1". — [arXiv 1804.00168v3, Supp. C.1–C.2](https://arxiv.org/pdf/1804.00168v3)
- **[follow-up paper] Loop closure dropped (Supp. B.1):** "From [34], we kept the 2-LSTM architecture and substituted depth prediction (which we cannot perform on this dataset) by heading and neighbor traversability prediction. We did not implement loop-closure prediction as it performed poorly in the original paper and uses privileged map information." — [arXiv 1804.00168v3, Supp. B.1, p.13](https://arxiv.org/pdf/1804.00168v3)
- **[follow-up paper] Freezing is only for transfer:** in the transfer experiments, they "freeze both the policy LSTM and the convolutional encoder" and train only a new goal LSTM. This is transfer-time freezing, not auxiliary-gradient routing. — [arXiv 1804.00168v3, Section 5, p.6](https://arxiv.org/pdf/1804.00168v3)
- **[official DeepMind code] deepmind/streetlearn** (commit ccf1d60, Jul 2020):
  - `locale_pathway.py` has defaults `heading_stop_gradient=False`, `xy_stop_gradient=True` and `target_xy_stop_gradient=True` (L35–42).
  - `_build` applies `tf.stop_gradient(lstm_output)` only when the corresponding flag is set (L136–158).
  - The LSTM input is `concat([embedding, target_position])` with no stop on the convnet embedding (L127–133).
  - The docstring: "heading_stop_gradient: Boolean for stopping gradient between the LSTM core and the heading prediction MLP."
  - The same defaults appear in `city_nav_agent.py` (L39–46) and `goal_nav_agent.py` (L50–57).
  - `experiment.py` constructs the agents with the defaults (L676–685), sets `heading_prediction_cost` to 1.0 (L87), and adds `heading_loss` to `total_loss` (L503–510).
  - [locale_pathway.py](https://github.com/deepmind/streetlearn/blob/ccf1d60b9c45154894d45a897748aee85d7eb69b/streetlearn/python/agents/locale_pathway.py#L34-L158); [experiment.py](https://github.com/deepmind/streetlearn/blob/ccf1d60b9c45154894d45a897748aee85d7eb69b/streetlearn/python/experiment.py#L503-L510)

### Inferences
- **[inference] DeepMind's convention across both works.** DeepMind's navigation line separates two kinds of head. "Auxiliary losses" (depth, loop closure, heading) are meant to shape the shared representation, so their gradient flows through the LSTM and into the encoder. "Decoders/probes" (position decoding, XY) are stop-gradiented so they read the representation without changing it.
- **[inference] Implication for the user.** Under this convention, the user's current wiring (BCE head on the LSTM output, gradient through the LSTM into the encoder, no path into the actor or critic) is the faithful one. The supervisor's variant, which stops the gradient at the encoder input to the LSTM, would be a deliberate deviation. It is a reasonable ablation (e.g. "L shapes memory only"), but it would need to be labelled as a departure from Mirowski et al.
- **[inference] How to implement the supervisor's variant.**
  - Detaching the encoder output before it enters the LSTM would also block the RL gradient. Not what's wanted.
  - Instead, run a second LSTM pass on a detached encoder output, used only for the L loss.
  - Or zero the encoder's gradient contribution from L by computing L-only gradients separately (e.g. `torch.autograd.grad` restricted to LSTM and head parameters).
  - The paper describes neither.

### Gaps
- No Nav A3C-era DeepMind code exists to confirm that the 2017 agents used the same flag defaults as StreetLearn. The StreetLearn defaults are the closest official evidence of DeepMind's practice.
- I did not check other DeepMind follow-ups, such as Banino et al. 2018 (grid cells) or the UNREAL agent's auxiliary routing, in this pass.
