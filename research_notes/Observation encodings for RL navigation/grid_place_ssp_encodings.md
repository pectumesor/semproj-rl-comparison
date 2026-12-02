# Grid-cell, place-cell and SSP encodings in RL and navigation agents: what was encoded (self, goal, or observations)

Source note: items marked **[read]** were read in full text this session (PDF extracted with pdftotext or HTML fetched). Items marked **[search]** were confirmed only from search-result abstracts or snippets. Items marked **[bg]** come from background knowledge of well-known papers. The canonical URL is given, but the page was not re-fetched this session, so the report writer should treat [bg] details as "likely correct, verify before quoting numbers".

Summary table (what is encoded):

| Work | What is encoded | How | Task | Effect |
|---|---|---|---|---|
| Banino et al. 2018 (Nature) | Self-location (current), and goal location as remembered self-location code | Learned (supervised path-integration LSTM, place/HD targets) | DeepMind Lab arena and mazes, A3C-style actor-critic | Beat place-cell, A3C and human; shortcuts |
| Gustafson & Daw 2011 (PLoS CB) | Self-location as value-function basis | Hand-crafted grid/place basis | TD learning in mazes | Grid/place bases as useful linear bases |
| Komer & Eliasmith 2020 (CogSci) | Self-location + goal location + maze-ID context | Hand-crafted SSP / HexSSP | Supervised imitation of optimal policy | HexSSP > SSP > RBF > others (small margin) |
| Bartlett, Stewart, Orchard 2022 (ICCM/CogSci) | Self-state (x, y, heading) in MiniGrid | Random SSP vs grid SSP vs one-hot | Shallow TD actor-critic | After tuning, baselines catch up |
| Bartlett et al. 2023 (ICCM) | Self-state (x, y, heading); CartPole state | HexSSP vs tabular bins | Shallow A2C, RatBox, CartPole | Robust to speed change; no RFF baseline |
| Dumont et al. 2023 (Front. Neurosci., SSP-SLAM) | Self-position AND egocentric landmark vectors AND allocentric landmark positions | Hand-crafted SSP (OVC population) | SLAM, not RL | Better self-localization; OVC, grid, place cells |
| EDEN 2025 (arXiv 2506.03046) | Self-position + heading | Hand-crafted cosine grid code as ground truth; learned LSTM encoder from AprilTag/DINOv2 + velocity | PPO, MiniWorld and Gazebo | Grid > raw xy in a walled scenario |
| GridPE 2024 (arXiv 2406.07049) | Token/patch position in transformer | Grid-cell Fourier sum via RFF | ImageNet ViT/PVT | Faster convergence (not RL) |

---

## Q1. Banino et al. 2018 (Nature 557:429–433): architecture, results, critiques

### Takeaway
Banino's grid code encodes **only the agent's own allocentric self-location**, plus a "goal grid code" that is simply the self-location code stored at the moment the goal was last reached. Vision was used to *predict place and head-direction cells of the agent's own location*, which corrected path-integration drift. It was not used to encode where observed things are. The grid code was concatenated into the policy LSTM next to a CNN embedding of the raw image. They did not encode observations or landmark positions with a grid code.

### Cited Findings
- **Grid network, supervised:** An LSTM with 128 hidden units receives egocentric linear velocity and sin/cos of angular velocity [v_t, sin φ_t, cos φ_t]. Its initial state is a linear transform of the ground-truth place and HD codes at t=0. It projects through a 512-unit linear "bottleneck" layer, with dropout 0.5, to softmax predictions of place cells and head-direction cells, trained with cross-entropy against synthetic targets. **[read]** — [Banino et al. 2018 PDF](https://www.its.caltech.edu/~jkenny/nb250c/papers/Banino-2018.pdf)
- **Synthetic targets:** Place-cell targets are the posterior of a Gaussian mixture with N centres drawn uniformly at random before training. HD targets are a mixture of von Mises with M random centres. The place-field configuration was constant across episodes in each environment. **[read]** — [Banino 2018](https://www.its.caltech.edu/~jkenny/nb250c/papers/Banino-2018.pdf)
- **Emergence:** 129 of 512 linear-layer units (25.2%) were grid-like. 10.2% resembled HD cells, 8.7% border cells, and a few were place cells. Grid-like units did not emerge without regularization such as dropout. In the 2.2 m arena, mean error after a 15 s trajectory was 16 cm, versus 91 cm for an untrained network. **[read]** — [Banino 2018](https://www.its.caltech.edu/~jkenny/nb250c/papers/Banino-2018.pdf)
- **Visual drift correction:** A "vision module" CNN on 64×64 RGB frames was trained supervised to predict place and HD cell activations. These predictions were fed as input to the grid LSTM about 5% of the time ("occasional, imperfect observations of salient environmental cues"). Velocity inputs were noisy (Gaussian σ=0.01). **[read]** — [Banino 2018](https://www.its.caltech.edu/~jkenny/nb250c/papers/Banino-2018.pdf)
- **Policy inputs:** The actor-critic "policy LSTM" has 256 units, a 6-way softmax actor and a linear critic. Its input is the CNN embedding of the image, concatenated with reward r_t, previous action a_{t-1}, the current grid code g_t, and the goal grid code g* (the linear-layer activations at the last goal visit, or zeros before the first visit). The authors note the "grid code" also contains HD-like and border-like units. **[read]** — [Banino 2018](https://www.its.caltech.edu/~jkenny/nb250c/papers/Banino-2018.pdf)
- **Tasks:** DeepMind Lab first-person tasks. The square arena (10×10, about 2.5 m) is Morris-water-maze-like, with an unmarked goal and distal cues rendered at infinity (direction but not distance information). "Goal-driven" and "goal-doors" are procedurally generated 11×11 multi-room mazes, with layout, textures and goal re-sampled each episode. In goal-doors, doors change state when the goal is reached. After each goal visit (+10) the agent is teleported. Episodes last 5,400 steps. Generalization was tested on 11×17 mazes with frozen weights. Probe mazes were Tolman's sunburst and a double E-maze to test shortcuts. **[read]** — [Banino 2018](https://www.its.caltech.edu/~jkenny/nb250c/papers/Banino-2018.pdf)
- **Comparison agents:** (a) A "place cell agent" receiving **ground-truth** place and HD codes instead of grid codes (privileged self-location). (b) A "place cell prediction agent". (c) A plain A3C baseline. The grid agent outperformed them all and a human expert. In the supplement, the grid agent scored 289 vs 238 for the place-cell agent, and also beat place-cell agents with 256 and 660 heterogeneous place fields matched to the grid code (best place agent 225). **[read]** — [Banino 2018](https://www.its.caltech.edu/~jkenny/nb250c/papers/Banino-2018.pdf); [Banino 2018 supplement](https://www.its.caltech.edu/~jkenny/nb250c/papers/Banino-2018-supp.pdf)
- **Vector-navigation evidence:** (1) Substituting a "fake" goal grid code sent the agent to that location. (2) Withholding g* was strongly deleterious. (3) Euclidean distance and allocentric goal direction were decodable from the policy LSTM, more strongly than in the place-cell agent (Δr = 0.17 and 0.22). (4) Silencing the 25% most grid-like units in the goal code hurt more than sham lesions (score 126.1 vs 151.7 against patchy non-grid lesions). The authors themselves call the lesion deficit "significant but relatively small". **[read]** — [Banino 2018](https://www.its.caltech.edu/~jkenny/nb250c/papers/Banino-2018.pdf); [supplement](https://www.its.caltech.edu/~jkenny/nb250c/papers/Banino-2018-supp.pdf)
- **Shortcuts:** In the sunburst and double E-maze probes, the grid agent took newly opened shortcuts and traversed unvisited space more than the place-cell agent. **[read]** — [Banino 2018](https://www.its.caltech.edu/~jkenny/nb250c/papers/Banino-2018.pdf)
- **Critiques:** Schaeffer, Khona & Fiete (NeurIPS 2022) trained over 11,000 path-integration networks. Most path-integrated, but fewer than 10% showed possibly grid-like units. Grid units emerged only with a specific, fine-tuned place-cell readout, emergence was hyperparameter- and seed-sensitive, and multiple modules did not emerge. **[search]** — [Schaeffer et al. NeurIPS 2022](https://papers.neurips.cc/paper_files/paper/2022/file/66808849a9f5d8e2d00dbdc844de6333-Paper-Conference.pdf); [project page](https://rylanschaeffer.github.io/content/research/2022_neurips_no_free_lunch/main.html); [MIT news](https://mcgovern.mit.edu/2022/11/02/study-urges-caution-when-comparing-neural-networks-to-the-brain)
- **Follow-up:** "Disentangling Fact from Grid Cell Fiction" (arXiv 2312.03954) restates the evidence and responds to a rebuttal from authors of a supporting path-integration paper. **[search]** — [arXiv 2312.03954](https://arxiv.org/html/2312.03954v3)
- **Nature News & Views:** The commentary noted that the inability to manipulate the network's calculations directly makes the computational principles hard to examine. **[search]** — [search summary of commentary; DeepMind blog](https://deepmind.google/discover/blog/navigating-with-grid-like-representations-in-artificial-agents/)

### Inferences
- In Banino, the visual stream is converted into a **self-location** code (place-cell prediction from the image), not a code of where the seen features are. Their intra-maze wall cues and distal buildings play the role of the student's "Perlin colour": cues that identify location, from which self-location is inferred.
- The "place cell agent" received privileged ground-truth self-location and still did worse than the grid agent. So in Banino's setting, giving an allocentric self-position code was not by itself a decisive shortcut. Their claimed benefit is specifically the **current-minus-goal vector computation** in goal-return tasks with teleporting and repeated goal visits. The student's earlier null result (xy ≈ RFF ≈ grid, in rooms where position wasn't needed) is consistent with this: the claimed grid advantage needs a task where a remembered goal location must be re-reached by vector navigation.
- The comparison in Banino was grid code vs place code vs nothing, never grid vs random Fourier features. Neither the paper nor the supplement reads as containing such a comparison.

### Gaps
- I found no independent replication of Banino's RL agent results (as opposed to the path-integration emergence result). Search found only critiques of grid emergence, not of the downstream RL benefit.
- The exact N (place cells) and M (HD cells) values were not extracted this session. I believe N=256 and M=12 [bg], but this was not verified.

---

## Q2. When grid codes emerge and whether they help downstream (Cueva & Wei 2018; Sorscher 2019/2023; Schaeffer 2022; TEM 2020; Gao 2021; Dorrell 2023)

### Takeaway
This normative/emergence literature is about the **agent's own position** (path integration of self-motion). It is almost entirely silent on downstream RL benefit. Emergence depends on readout and target choices (place-cell tuning shape, non-negativity, center-surround). None of these works encode observations or landmark positions as policy inputs.

### Cited Findings
- **Sorscher et al. 2023 (Neuron 111:121–137):** RNNs trained to path integrate, analysed with pattern-formation theory. Non-negative firing and center-surround (difference-of-Gaussians) place-cell readouts are essential for hexagonal grids. Broad place fields give square grids. **[search]** — [Sorscher et al. 2023 (NSF PAR)](https://par.nsf.gov/servlets/purl/10513491)
- **Critique of Sorscher:** Schaeffer, Khona, Fiete et al. (arXiv 2311.16295) argue that the readout assumptions do not hold in biological place cells. **[search]** — [arXiv 2311.16295](https://arxiv.org/pdf/2311.16295v1.pdf)
- **Schaeffer, Khona & Fiete 2022 (NeurIPS):** "No Free Lunch". Path integration does not generically produce grid cells, and the result depends on a hand-chosen supervised readout. **[search]** — [NeurIPS 2022 PDF](https://papers.neurips.cc/paper_files/paper/2022/file/66808849a9f5d8e2d00dbdc844de6333-Paper-Conference.pdf)
- **Dorrell et al. 2023 (ICLR):** "Actionable" representations encode how a variable transforms, not just the variable. Under non-negativity, bounded activity and precise-coding constraints, multiple modules of hexagonal grid cells are optimal for representing 2D space. This is still about self-position. **[search]** — [arXiv 2209.15563](https://arxiv.org/abs/2209.15563v3); [MLAnthology](https://mlanthology.org/iclr/2023/dorrell2023iclr-actionable)
- **2026 review:** "If Grid Cells are the Answer, What is the Question? A Review of Normative Grid Cell Theory" (arXiv 2601.12424) exists. Seen only as a search result title. **[search]** — [arXiv 2601.12424](https://arxiv.deeppaper.ai/papers/2601.12424v1)
- **Cueva & Wei 2018 (ICLR, arXiv 1803.07770):** An RNN trained on velocity inputs to output 2D position develops grid-like, border and band-like units, with energy and noise regularization. Published concurrently with Banino, and DeepMind's blog points to it. Self-position only, no RL. **[bg]** / blog pointer **[search]** — [arXiv 1803.07770](https://arxiv.org/abs/1803.07770); [DeepMind blog](https://deepmind.google/discover/blog/navigating-with-grid-like-representations-in-artificial-agents/)
- **Sorscher et al. 2019 (NeurIPS):** "A unified theory for the origin of grid cells through the lens of pattern formation". Grid structure depends on place-cell tuning-curve shape. **[search]** — [NSF PAR](https://par.nsf.gov/servlets/purl/10291261)
- **Whittington et al. 2020 (Cell 183:1249), Tolman-Eichenbaum Machine:** Factorizes structural ("grid-like", MEC) and sensory (LEC) codes. Place-like cells arise as conjunctions of structure and sensory observation, learned by self-supervised next-observation prediction on graphs. This is the closest emergence model in which observations are bound to a position code, but it is not an RL policy-input study. **[bg]** — [Cell 2020](https://doi.org/10.1016/j.cell.2020.10.024)
- **Gao et al. 2021 (NeurIPS):** "On path integration of grid cells: group representation and isotropic scaling" (arXiv 2006.10259). Grid patterns follow from a group-representation (transformation) model of self-displacement. Self-position only. **[bg]** — [arXiv 2006.10259](https://arxiv.org/abs/2006.10259)

### Inferences
- The fragility of emergence (Schaeffer 2022) undercuts using Banino-style *learned* grids as a strong prior. It does not bear on *hand-crafted* grid codes, which the student uses. For hand-crafted codes the real question is "grid vs other Fourier bases". Theory (Dorrell, Sorscher) gives reasons grids are efficient codes of self-position, not reasons they improve a downstream policy.
- TEM's conjunctive "position ⊗ observation" coding is the closest theoretical precedent for "place code of what is seen", but in TEM the position is the agent's own.

### Gaps
- No work in this family tests grid codes as RL inputs against random Fourier features.

---

## Q3. Spatial Semantic Pointers in RL: what state was encoded, effect, and hexagonal vs random SSP vs RFF

### Takeaway
Every SSP-for-RL or navigation-policy paper found encodes the **agent's own state** (x, y, heading). Komer 2020 additionally encodes the **goal location**. The baselines are tabular, one-hot, tile coding and RBF. Random SSPs appear in Bartlett 2022 and Komer 2020, and after hyperparameter tuning the gap to grid/hex SSPs largely shrinks. No paper benchmarks HexSSP against random Fourier features (RFF) in RL, although the Waterloo group states that SSPs are essentially RFF.

### Cited Findings
- **Komer & Eliasmith 2020 (CogSci 2020, "Efficient navigation using a scalable, biologically inspired spatial representation"):**
  - **Setup:** The policy network's input is [SSP(agent location), SSP(goal location), maze-context vector], each 256-D, 768-D in total. The output is a 2D movement direction. Training is **supervised regression onto an optimal policy**, not RL. Mazes are random mazelab layouts (10, 25 or 50 mazes).
  - **Baselines:** RBF (σ swept and tuned), one-hot (16×16), tile coding (4 offset 8×8 grids), a learned encoding, raw 2D, and random vectors. Dimensionality was matched at 256.
  - **Results:** With 50 mazes, angular RMSE was HexSSP 0.538 (SD 0.004), SSP 0.545 (SD 0.004), RBF 0.568 (SD 0.007). The differences were significant but small, and the authors note "other methods are still comparable". They argue the main SSP advantage is generalization beyond preset bounds.
  - **Observations:** Obstacles and walls are not given as observations. They enter only through the maze-ID context vector.
  - **[read]** — [Komer & Eliasmith 2020 PDF](https://cognitivesciencesociety.org/cogsci20/papers/0323/0323.pdf)
- **Bartlett, Stewart & Orchard 2022 (ICCM 2022, "Fast Online Reinforcement Learning with Biologically-Based State Representations"):**
  - **Setup:** MiniGrid 8×8. The state is a 3-D vector (x, y, facing direction), encoded as baseline lookup table, one-hot, random SSP, or grid-cell SSP, and fed to a shallow TD(0)/TD(λ) actor-critic in which only one layer learns.
  - **Results:** An earlier manual search had grid cells winning. After a more extensive hyperparameter search, baseline, one-hot and random-SSP improved, "in some cases showing performance as good as grid cells". The authors' remaining claim is that grid cells need less tuning. Reported minimum trials to goal: baseline 134 vs random SSP 102 (TD(λ)); with TD(0), about 105 for both random-SSP and grid configurations.
  - **[read]** — [Bartlett et al. ICCM 2022 PDF](https://cs.uwaterloo.ca/~jorchard/academic/ICCM_Bartlett2022.pdf)
- **Bartlett, Stewart & Orchard, CogSci 2022 ("Biologically-Based Neural Representations Enable Fast Online Shallow Reinforcement Learning"):** Grid-cell vs one-hot representation in a TD actor-critic on a 2D grid world. Grid representations sped up learning. **[search]** — [eScholarship](https://escholarship.org/uc/item/49v0x3rz); [lab news](https://neurocog.uwaterloo.ca/jekyll/update/2022/05/20/CogSci.html)
- **Bartlett, Simone, Dumont, Furlong, Eliasmith, Orchard & Stewart (ICCM 2023, "Improving Reinforcement Learning with Biologically Motivated Continuous State Representations"):**
  - **Method:** HexSSP, φ(x) = F⁻¹{e^{iΘx}}, with Θ built from a regular simplex rotated and scaled (Dumont & Eliasmith 2020). The authors explicitly call this "fractional power encoding". A shallow A2C in Nengo learns only the readout weights.
  - **RatBox task:** A continuous 600×600 arena with 4 obstacles. The state is the agent's own (x, y, heading). The baseline is **tabular discretization only** (6, 8, 10 or 12 bins per dimension), with 100 NNI simulated-annealing hyperparameter searches per condition and 10 seeds.
  - **Results:** HexSSP and 6-bin solved RatBox, while finer bins failed. HexSSP was more robust to halving agent speed after tuning. The paper also covers CartPole, where its state is encoded the same way.
  - **Missing baselines:** No RFF, RBF or random-SSP baseline in this paper.
  - **[read]** — [Bartlett et al. ICCM 2023 PDF](https://compneuro.uwaterloo.ca/files/ICCM_Bartlett2023.pdf); code: github.com/maddybartlett/ImprovedRLContinuousStateReps (cited in paper)
- **HexSSP vs random SSPs in the encoder:** HexSSPs are claimed to be more robust to noise than random SSPs, hence better for spiking implementation. This cites Dumont & Eliasmith 2020 (CogSci 2020, "Accurate representation for spatial cognition using grid cells"). **[read, claim within Bartlett 2023]** — [Bartlett 2023](https://compneuro.uwaterloo.ca/files/ICCM_Bartlett2023.pdf); [Dumont & Eliasmith 2020 (S2)](https://www.semanticscholar.org/paper/Accurate-representation-for-spatial-cognition-using-Dumont-Eliasmith/688c62fa64d4b5612d2028ba7027fc280eee7867)
- **SSPs ≈ RFF, stated by the authors:** Dumont et al. 2023 say SSP encoding "is similar to the encoding used in Random Fourier Features" (Rahimi & Recht 2007; Furlong & Eliasmith 2022). **[read]** — [Dumont et al. 2023, Front. Neurosci.](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2023.1190515/pdf)
- **Kernel of random-phase SSPs:** A Voelker technical report shows that SSP similarity under uniform random phases is a product of sinc functions of the displacement. **[search]** — [arXiv 2007.13462](https://arxiv.org/pdf/2007.13462)
- **2026 preprint on kernels:** "Neurally-plausible radial basis kernels using distributed Fourier embeddings" (arXiv 2605.08458) contrasts HexSSPs with RFF and standard SSPs for realizing radial kernels. Seen as a snippet only. It appears to be kernel/representation work, not RL. **[search]** — [arXiv 2605.08458](https://arxiv.org/pdf/2605.08458)
- **Earlier CartPole work:** Grid-cell-like state representations improved a DQN on CartPole (Yu et al. 2020, cited in Bartlett 2023). **[read, as citation]** — [Bartlett 2023](https://compneuro.uwaterloo.ca/files/ICCM_Bartlett2023.pdf)

### Inferences
- The SSP-for-RL evidence base is small, uses shallow (one learned layer) networks, and compares against tabular/one-hot baselines, where any smooth continuous basis is expected to win. With a deep PPO MLP, the advantage of a fixed basis over raw input is much smaller (spectral bias aside). The student's finding grid ≈ RFF is consistent with Bartlett 2022's "after tuning, alternatives catch up" and Komer 2020's small HexSSP-vs-SSP margin (0.538 vs 0.545).
- Mathematically, a HexSSP is an RFF/fractional-power encoding whose frequency matrix Θ is constrained to rotated and scaled simplex triples. A Solstad-style hexagonal code with 4 modules × 16 phases is in the same family. Grid ≈ RFF is therefore the expected outcome unless the task specifically rewards translation-invariant vector arithmetic.

### Gaps
- I found no paper comparing hexagonal SSP vs random SSP vs RFF (bandwidth-tuned) in RL with all tuned. Bartlett 2022 compares random SSP vs grid SSP (tuned) in MiniGrid only. Komer 2020 compares Hex vs random-axis SSP, but supervised.
- I could not verify any 2024–2026 Bartlett/Stewart/Orchard follow-up applying SSPs to deep RL. Search did not surface one (absence of evidence).

---

## Q4. Recent RL and other work: EDEN, GridPE, Gustafson & Daw, 2023–2026 grid-cell RL

### Takeaway
Recent work again encodes **self-position** (EDEN) or **token position** (GridPE). EDEN is the most directly comparable PPO study. Raw normalized xy failed to route around a wall in its complex scenario, while grid codes succeeded. This is a single-run result with no variance, and the grid code is hand-crafted cosines. No 2023–2026 paper found encodes observations with grid codes.

### Cited Findings
- **EDEN (arXiv 2506.03046, June 2025, cs.RO):**
  - **Encoder:** The grid encoder estimates the agent's own position and orientation. Ground-truth grid cells are hand-crafted periodic cosines over rotated coordinates: 72 cells (3 base cells × 12 shifts × 2 orientations), max scale 10 (Gazebo) or 5 (MiniWorld). A learned LSTM encoder maps velocity plus sensory features (AprilTag data in MiniWorld, 40-D; DINOv2 features in Gazebo, 386-D) to the 72 activations plus sin/cos heading, trained with MSE.
  - **Policy and task:** SB3 PPO (recurrent LSTM in Gazebo) receives grid (74-D) + velocity. Gazebo adds a 36-D LiDAR. Baselines: raw 96×96 RGB, YOLO goal centroid, and normalized xy + sin/cos heading. The goal is fixed (centre of lower-right quadrant). Scenarios are an open room and a complex room with an occluding wall.
  - **Results:** All solved the open room except raw pixels. In the complex scenario normalized xy failed, and grid beat pixels and YOLO in MiniWorld. In Gazebo, YOLO learned fastest and grid was comparable at 1M steps.
  - **Limitations:** No grid-removal ablation, single runs, no variance. The paper is inconsistent on whether the encoder is trained end-to-end or sequentially.
  - **[read, HTML]** — [arXiv 2506.03046 HTML](https://arxiv.org/html/2506.03046v1); [abs](https://arxiv.org/abs/2506.03046)
- **GridPE (arXiv 2406.07049; v3 retitled "GridPE: A Grid Cell-Inspired Unified Position Embedding for Arbitrary-Dimensional Spaces"):**
  - **Method:** Grid activations are modelled as a sum of Fourier basis functions (VCO theory) and realized via RFF. The inner product is translation-invariant (depends only on displacement), and an "optimal" scale ratio is derived.
  - **Evaluation:** Tested as a positional encoding in ViT/PVT on ImageNet, with faster convergence and better accuracy reported. Not RL. Sources disagree on ImageNet-100 vs -1k. No venue found.
  - **[search]** — [arXiv 2406.07049](https://arxiv.org/pdf/2406.07049); [v1 HTML](https://arxiv.org/html/2406.07049v1)
- **Gustafson & Daw 2011 (PLoS Comput Biol 7(10):e1002235), "Grid Cells, Place Cells, and Geodesic Generalization for Spatial Reinforcement Learning":** Grid and place cells studied as basis functions for representing value functions (agent's own location) in TD learning. **[search]** — [PMC3203050](https://pmc.ncbi.nlm.nih.gov/articles/PMC3203050)
- **Details [bg]:** Euclidean grid/place bases generalize badly across walls. Place fields that respect geodesic (wall-aware) distance generalize better. — [PMC3203050](https://pmc.ncbi.nlm.nih.gov/articles/PMC3203050)
- **Côté-Gauthier, Precup & Prémont-Schwarz (arXiv 2611.26504, 19 Nov 2026), "Grid Cells as Spectral Successor Features: A Reusable Basis for Continual RL":** Builds a basis from eigenvectors of a uniform-random-walk transition matrix (the "grid cells = SR eigenvectors" view) over state-action pairs in a two-goal gridworld. Adapting to a goal change by linear regression on reward kept near-maximal return, while the SimpleSF and DQN baselines collapsed at each change. **[read, abstract page]** — [arXiv 2611.26504](https://arxiv.org/abs/2611.26504)
- **Simkuns et al. 2025 (Sensors 25:1576), "Deep Learning-Emerged Grid Cells-Based Bio-Inspired Navigation in Robotics":** A Banino-style grid network trained on robot trajectories (self-position). **[search]** — [Sensors 2025 PDF](https://rcastoragev2.blob.core.windows.net/66118ed466864ba040d259ab220eb402/sensors-25-01576.pdf)

### Inferences
- EDEN's "raw xy fails, grid succeeds" contrasts with the student's "xy ≈ grid". Plausible reasons include EDEN's fixed goal with a wall (position needed and value function sharply non-smooth in xy), single seeds, and no RFF control. The student's rooms reportedly did not require position. EDEN is therefore weak evidence that a periodic code helps PPO when **position is task-relevant and the value landscape is non-smooth**, consistent with the spectral-bias explanation.
- Gustafson & Daw's geodesic point is directly relevant to encoding hit points allocentrically. A grid code of a world coordinate generalizes by Euclidean proximity, including across walls, which is the wrong inductive bias in floorplans [bg-dependent inference].

### Gaps
- No 2023–2026 RL paper was found that compares grid codes with tuned RFF for PPO navigation.
- I did not obtain EDEN's per-modality numbers (in Fig. 4 only).

---

## Q5. Has anyone encoded the agent's OBSERVATIONS (landmark, hit-point or boundary positions) with grid/place/SSP codes as policy input?

### Takeaway
**Closest precedent: SSP-SLAM (Dumont, Furlong, Orchard & Eliasmith, Front. Neurosci. 2023).** It encodes the **egocentric vector to each seen landmark** as an SSP (an "object vector cell" population). It then binds that with the self-position SSP to obtain an **allocentric SSP of the landmark's world position**, which is exactly "grid-code the hit point's world coordinates". This was used for mapping and loop closure, **not as an RL policy input**. Separately, egocentric boundary-vector models (Hartley 2000; Bicanski & Burgess 2018/2020) encode wall distance × direction with Gaussian tuning. These are the biological analogue of ray casts, but again not studied as RL policy inputs. I found no RL paper that feeds grid/SSP codes of observed hit points or landmark positions into a policy. This appears to be a genuine gap (absence of evidence, not proof).

### Cited Findings
- **SSP-SLAM inputs:** Landmark identity and distance are given directly, with visual processing out of scope. The input population encodes φ(x_i − x(t)), "the SSP representation of the vector from the agent to each landmark within the agent's field of view". The authors call this population the object vector cell (OVC) population: "an egocentric representation of feature locations". **[read]** — [Dumont et al. 2023 PDF](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2023.1190515/pdf)
- **SSP-SLAM allocentric binding:** The path-integrator SSP φ̂(x(t)) is bound with the OVC code to get the allocentric landmark location, φ̂(x(t)) ⊛ φ(x_i − x(t)) = φ̂(x_i) ≈ φ(x_i), stored in an "object location" population. An associative memory maps landmark semantic pointers (bound shape × colour) to these locations, forming the map used for loop closure. **[read]** — [Dumont et al. 2023](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2023.1190515/pdf); [NengoZoo SSP-SLAM](https://zoo.nengo.ai/submissions/ssp-slam/index.html)
- **SSP-SLAM results:** Learned maps are accurate and greatly improve self-position estimation. Grid, place and object-vector cells appear in the model. The path integrator ran on the NengoLoihi emulator. There is no RL component. **[read]** — [Dumont et al. 2023](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2023.1190515/pdf)
- **Dumont's 2025 PhD thesis:** "Symbols, Dynamics, and Maps: A Neurosymbolic Approach to Spatial Cognition" consolidates SSP path integration and SLAM. **[search]** — [UWSpace](https://uwspace.uwaterloo.ca/items/649f2899-c48a-4ff9-b37e-879b413eba5f/full); [compneuro page](https://compneuro.uwaterloo.ca/publications/dumont2025.html)
- **Bicanski & Burgess 2020 (Nat Rev Neurosci), "Neuronal vector coding in spatial cognition":** Reviews boundary-, object- and landmark-vector cells, egocentric and allocentric. It notes that egocentric boundary cells occur in dorsomedial striatum, which is implicated in RL of mappings from egocentric sensory input. **[search]** — [UCL Discovery AAM](https://discovery.ucl.ac.uk/id/eprint/10108517/1/Bicanski_Neuronal%20vector%20coding%20in%20spatial%20cognition_AAM2.pdf)
- **Earlier BVC models [bg]:** Hartley et al. 2000 (Hippocampus 10:369) model place cells as thresholded sums of BVCs. Each BVC has a product of Gaussian tuning to boundary distance (width growing with distance) and allocentric direction. Barry et al. 2006 (Rev Neurosci) extended this. Bicanski & Burgess 2018 (eLife 7:e33752) is a model of spatial memory and imagery in which egocentric BVCs (parietal) are transformed to allocentric BVCs (retrosplenial, HD-gated), and allocentric BVCs drive place cells. These are memory/imagery models, not RL. — [Bicanski & Burgess 2018 eLife](https://elifesciences.org/articles/33752)
- **Object-vector cells:** Object-vector cells in MEC respond to objects at specific distances and directions (Høydal et al. 2019, Nature 568:400). The search summary also reported that they are abundant and appear from the first trial. **[search]** — [ResearchGate: Object-vector coding in MEC](https://www.researchgate.net/publication/345646004_Object-vector_coding_in_the_medial_entorhinal_cortex)
- **Egocentric boundary cells from vision:** EBC-like vector coding can be learned from visual input with a simple sparse-coding synaptic rule (J. Neurosci. 2023, 43(28):5180). **[search]** — [J Neurosci 2023](https://www.jneurosci.org/content/43/28/5180)
- **Spatial Memory Pipeline (Uria et al., bioRxiv 2020):** Prediction of visual inputs is sufficient to produce rodent-like spatial representations, including EBCs. **[search]** — [bioRxiv 2020.11.11.378141](https://www.biorxiv.org/content/10.1101/2020.11.11.378141v1.full)
- **Ray-tracing EBC model:** A Hasselmo-lab 2025 bioRxiv preprint combines path integration with forward ray tracing, which simulates some egocentric boundary cell responses. **[search]** — [Hasselmo 2025 bioRxiv PDF](https://www.bu.edu/hasselmo/Hasselmo2025BioRXiv.pdf)
- **Analysis tooling:** The neurospatial package casts one ray per direction to compute egocentric or allocentric boundary-cell rate maps. This is analysis tooling, not an agent. **[search]** — [GitHub PR](https://github.com/edeno/neurospatial/pull/88)
- **Search result:** Searches specifically for "object-vector / landmark codes as RL policy input" returned no such paper. **[search]** — [search summary; no positive hit]
- **Fourier features of observations (non-grid):** There is precedent for feeding sinusoidal/Fourier features of the *whole observation vector* to RL networks.
  - Li & Pathak (NeurIPS 2021) "Functional Regularization for RL via Learned Fourier Features": learned Fourier features beat fixed RFF, and the gap widens with input dimension. **[search]** — [NeurIPS 2021 PDF](https://proceedings.neurips.cc/paper/2021/file/9f0609b9d45dd55bed75f892cf095fcf-Paper.pdf)
  - Yang et al. (ICLR 2022) "Overcoming the Spectral Bias of Neural Value Approximation" (Fourier feature networks for value functions) **[bg]** — [arXiv 2206.04672](https://arxiv.org/abs/2206.04672)
  - Brellmann et al. "Fourier Features in RL with Neural Networks" **[bg; venue, year and URL not verified, so do not cite without checking]**
  - These encode proprioceptive/state observations, not landmark or hit-point positions.

### Inferences
- **"Grid-code of each ray's hit-point world coordinates"** = SSP-SLAM's object-location population φ(x_i), computed per ray rather than per landmark. That representation exists in the literature, but only as a mapping/SLAM substrate. Using it as PPO policy input appears untested. A per-ray sum (bundle) of these, Σ_i φ(x_i), is a kernel-density "image" of the visible wall points in allocentric space. In SSP terms this is a point-cloud map snapshot (Dumont 2023 describes SSP kernel density estimation).
- **"Sinusoids of egocentric distance / egocentric hit vector"** = SSP-SLAM's OVC code φ(x_i − x), or equivalently RFF on (d_i cos θ_i, d_i sin θ_i). It is also equivalent to the Fourier-feature-of-observations line (Li & Pathak 2021; Yang 2022). This half is **not** a gap: it is "Fourier features on the observation vector", which has RL precedent (though not specifically for ray casts). Gaussian distance × direction tuning is exactly the Hartley 2000 BVC formula.
- **Allocentric hit-point codes leak self-position.** Each hit point satisfies x_i = x(t) + d_i·u(θ_i + heading). Given the egocentric distances already in the observation and the fixed ray angles, any encoding of world-frame hit points lets the network recover x(t) and heading in principle. Encoding hit points allocentrically is therefore partly "giving the agent its position" in disguise, plus wall geometry. It should be compared against the earlier "self-position given" condition, not against pure ego-observations.
- **The student's Perlin colour** sampled at the hit point is a 1–3 channel smooth random function of allocentric hit location, i.e. a very low-dimensional, low-frequency "random feature" of x_i. A grid/RFF code of x_i is its high-dimensional, multi-frequency generalization. Biologically, Perlin colour is closest to Banino's / DeepMind Lab's location-identifying wall textures and cues. In Banino those were used (through a CNN) to infer self-location, not encoded per seen point.

### Gaps
- No RL paper found that feeds grid/place/SSP codes of observed features, landmarks or hit points as policy input. This includes no deep-RL use of SSP-SLAM-style OVC or object-location codes. Absence of evidence after targeted searches, not proof.
- No RL paper found that uses BVC-style Gaussian distance × direction tuning of ray casts as an explicit input encoding.
- Not verified: the exact citation for Brellmann et al. and its arXiv ID.

---

## Q6. Allocentric place codes as a shortcut or information leak in navigation benchmarks

### Takeaway
Direct evidence is sparse and mostly indirect. Strong egomotion/position signals (GPS+compass) make PointGoal navigation solvable even blind, which shows how much privileged position alone carries. By contrast, Banino's privileged ground-truth place code did not beat a learned grid code, and EDEN's raw xy failed. A position code is a strong signal when the task is "go to a coordinate". It is not automatically a shortcut otherwise.

### Cited Findings
- **Wijmans et al. 2023 (ICLR, top-5%), "Emergence of Maps in the Memories of Blind Navigation Agents" (arXiv 2301.13261):** Agents given only egomotion (GPS+compass, i.e. self-position relative to start plus goal vector) and no vision reach 95.1% success in novel environments, with path efficiency at 62.9% of optimal. Memoryless agents get about 0%. Maps and collision-detection neurons emerge in memory, and probe agents reusing the memory take shortcuts. **[search]** — [arXiv 2301.13261](https://arxiv.org/pdf/2301.13261); [ICLR 2023](https://iclr.cc/virtual/2023/oral/12560)
- **Banino 2018:** A privileged ground-truth place-cell agent was outperformed by the learned-grid agent (289 vs 238 score). **[read]** — [supplement](https://www.its.caltech.edu/~jkenny/nb250c/papers/Banino-2018-supp.pdf)
- **EDEN 2025:** Privileged normalized xy + heading failed in the walled scenario where the grid code succeeded. **[read]** — [arXiv 2506.03046](https://arxiv.org/html/2506.03046v1)
- **Habitat PointNav results [bg]:**
  - DD-PPO (Wijmans et al., ICLR 2020, arXiv 1911.00357) reached about 99% success with GPS+compass.
  - Without the GPS+compass sensor performance falls sharply, motivating learned visual odometry (Partsey et al., CVPR 2022, "Is Mapping Necessary for Realistic PointGoal Navigation?"). Exact numbers not verified this session.
  - [arXiv 1911.00357](https://arxiv.org/abs/1911.00357); [Partsey et al. CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/html/Partsey_Is_Mapping_Necessary_for_Realistic_PointGoal_Navigation_CVPR_2022_paper.html)

### Inferences
- In benchmarks where the goal is specified in the same allocentric frame as the given position (PointNav), a self-position code is close to an answer key for the direction to the goal. In benchmarks with a fixed goal per room (EDEN, likely the student's rooms), position plus a memorized map is also a shortcut, because the policy can memorize a position→action table.
- If the student encodes hit points allocentrically, the agent can recover self-position (see the leak argument in Q5). In fixed-layout rooms it can then memorize routes rather than learn perception-driven navigation. This should be controlled by randomizing the world-frame offset or rotation per episode, or by testing on held-out layouts.
- Banino randomized maze layout, goal and textures per episode yet kept place-field centres fixed. Their place code is thus a fixed allocentric frame over a changing layout, which limits route memorization.

### Gaps
- I found no paper that explicitly names or measures "allocentric position code as information leak or shortcut" in RL navigation benchmarks. The evidence above is indirect.
- Not verified this session: exact PointNav numbers with and without GPS+compass.
