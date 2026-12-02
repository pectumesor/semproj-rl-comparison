# Range/ray observation encodings for RL navigation, and how observation representation interacts with memory

Scope note: sources were checked in November 2026. Items marked "(verified: full text)" were read in the PDF during this session. "(abstract/listing)" means only the abstract or a venue listing was checked. "(not fetched this session)" means the citation comes from background knowledge and the report writer should treat it as lower confidence.

## 1. What representations of lidar/ray/depth scans are used for RL navigation policies, and which papers compare them? What were the measured effects?

### Takeaway
Common encodings are: raw normalised range vectors (often 1D-CNN'd, sometimes frame-stacked), min-pooled angular sectors, polar or Cartesian local occupancy images, autoencoder latents, and depth images. Only a few papers compare encodings head to head, and the measured effects are mixed and task-dependent. NavRep found that a polar "rings" occupancy grid generalised better than raw 1D ranges. Gebauer & Bennewitz found that a better-reconstructing occupancy-image VAE made RL worse. So encoding quality as measured by a proxy metric does not predict RL performance.

### Cited Findings
**Raw normalised ranges vs polar occupancy grid (NavRep)**
- NavRep (Dugas, Nieto, Siegwart, Chung; ETH ASL; arXiv 2012.04406, ICRA 2021) compares two lidar encodings (verified: full text).
  - "1D": the 1080 raw distances normalised to [0,1].
  - "rings": a 64x64 polar grid with even angular sections and exponentially spaced radius bins, so resolution is finer near the robot. Each cell holds {0, 0.5, 1} for free, unknown or occupied.
  - The paper trains 2 end-to-end and 18 unsupervised (VAE + LSTM/Transformer world-model) architectures. The end-to-end baselines use "the same CNN architecture and dimensions" as the V and C modules, "to make comparisons fair". — [NavRep arXiv 2012.04406](https://arxiv.org/abs/2012.04406)
- NavRep measured effects (verified: full text):
  - End-to-end models beat NavRep latents on the validation tasks, but they dropped more from training to testing.
  - "The 1D LiDAR end-to-end model fails completely in the realistic map even though it is a top performer during training."
  - The authors attribute this to resolution sensitivity: local features vary more across maps in the 1D encoding than in rings, and rings "more easily allows using the same model with different sensors of varying resolution".
  - Each model was tested in 27 unseen scenarios with about 10,000 episodes per model. A TEB classical planner reached 76% success. — [NavRep arXiv 2012.04406](https://arxiv.org/abs/2012.04406)
- NavRep on memory features (verified: full text):
  - Giving the controller the world model's LSTM/Transformer hidden state h in addition to the per-step latent z gave no significant gain relative to seed variance.
  - z+h controllers took about 9x longer to train than z-only controllers, and h-only controllers were worst.
  - The deployed real-robot model was "Transformer architecture (rings, z-only)". — [NavRep arXiv 2012.04406](https://arxiv.org/abs/2012.04406)

**Better reconstruction, worse RL (Gebauer & Bennewitz)**
- "The Pitfall of More Powerful Autoencoders in Lidar-Based Navigation" (Gebauer & Bennewitz, Univ. Bonn; arXiv 2102.02127, 2021, submitted to IROS 2021) (verified: full text).
  - The authors convert 2D lidar scans into a local egocentric binary occupancy image (20 m x 20 m) before a VAE. This is meant to handle the "step edges" that 1D convolutions over raw ranges average away, and it reconstructs significantly better than a VAE built on the Pfeiffer et al. encoder.
  - In a TD3 navigation task with a 2x128 MLP policy, all pretrained-AE agents solved the task. The agent without a pretrained AE did not learn within 1000 epochs, about 3 days.
  - The better-reconstructing pipeline "slows down the training and even leads to random reward drops after the task has been solved". β-VAE (β up to 5) gave no benefit.
  - Their guideline: optimising an input pipeline for RL "should never be considered as a detached problem from the actual RL task"; alternate between the pipeline metric and downstream RL performance. — [arXiv 2102.02127](https://arxiv.org/abs/2102.02127)
  - Note the contrast with NavRep, which found world-model error and controller performance correlated across its V/M variants. — [NavRep](https://arxiv.org/abs/2012.04406)

**Other common encodings**
- Raw scans, frame-stacked and processed by a 1D CNN: Long et al., ICRA 2018 (arXiv 1709.10082) feed three consecutive laser scans to 32 1D filters (kernel 5, stride 2), trained with multi-robot PPO. This is a widely copied design (abstract/listing plus search snippet). — [Long et al. arXiv 1709.10082](https://arxiv.org/abs/1709.10082)
- Min-pooled sectors:
  - IPAPRec (IEEE/ASME Trans. Mechatronics; arXiv 2103.11686) discusses compressing raw scans with 1D min-pooling.
  - It argues that small changes in short-range readings can flip strategies, and that agents fail in open scenes whose scans are out of the training distribution (search snippet; title page verified). — [IPAPRec arXiv 2103.11686](https://arxiv.org/abs/2103.11686)
  - A 2025 UGV study uses a 32-bin min-range lidar descriptor. It compares RL algorithms (SAC beats Dueling DQN), not encodings (search snippet). — [OpenReview 31kGZSzDWs](https://openreview.net/pdf?id=31kGZSzDWs)
- Unity ML-Agents RayPerceptionSensor. This is the closest standard analogue to the student's observation (abstract/listing: API docs).
  - Each ray emits (numDetectableTags + 2) floats: a one-hot over detectable tags, a "missed everything" flag, and the normalised hit fraction/distance (1 on a miss).
  - The total size is (numDetectableTags+2) x numRays. — [ML-Agents RayOutput API docs](https://docs.unity3d.com/Packages/com.unity.ml-agents@1.0/api/Unity.MLAgents.Sensors.RayPerceptionOutput.RayOutput.html)
  - Inference: the student's channels (one-hot none/goal/wall + normalised distance) are this layout, extended with hit RGB.
- Cost maps vs lidar: an MDPI Robotics 2024 study comparing observation types reports that the lidar-observation agent had the lowest success rate of the types tested (search snippet only). — [MDPI Robotics 13(11):166](https://www.mdpi.com/2218-6581/13/11/166)
- Range-image pretraining: RangeNav (arXiv 2610.29845, 2026) projects scans to a panoramic range image for a pretrained encoder. Invalid returns are filled with the maximum range (search snippet only). — [RangeNav arXiv 2610.29845](https://arxiv.org/html/2610.29845)

**Depth / GPS in embodied navigation (Habitat)**
- Habitat PointNav (DD-PPO; Wijmans et al., arXiv 1911.00357, ICLR 2020): the agent navigates "directly from an RGB-D camera and a GPS+Compass sensor" (abstract/listing; venue from background knowledge). — [DD-PPO arXiv 1911.00357](https://arxiv.org/abs/1911.00357)
- Blind agents (Wijmans et al., "Emergence of Maps in the Memories of Blind Navigation Agents", arXiv 2301.13261, ICLR 2023 top-5%/outstanding paper) (verified: full text).
  - The agent senses only egomotion plus goal (GPS+compass) and uses an LSTM policy. It reaches 95.1% ± 1.3% success, similar to a depth-camera sighted agent (95.1 vs 94.0).
  - Its paths are much less efficient (SPL 62.9 vs 83.0). — [arXiv 2301.13261](https://arxiv.org/abs/2301.13261)

### Inferences
- The literature supports a prediction that encoding effects will show up more in generalisation and transfer (new floorplans, different ray counts) than in training-set success. NavRep's 1D-vs-rings collapse on the realistic map is the clearest precedent.
- A "grid code of hit-point world coordinates" is closest in spirit to the occupancy-image encodings (NavRep rings, Gebauer). But it is allocentric (see Q4), whereas both of those papers use egocentric grids.
- The Gebauer result justifies predicting that richer encodings may not help, and could hurt, sample efficiency.

### Gaps
- I found no paper that directly compares inverse-distance or log-distance transforms of lidar ranges for RL policies. They are folklore in practice, but I found no controlled RL ablation.
- I found no head-to-head published benchmark of raw vs min-pooled vs polar vs Cartesian grid under matched compute beyond NavRep's two-way comparison.
- I did not verify Habitat's original (Savva et al. 2019, arXiv 1904.01201) depth-vs-RGB-vs-blind numbers in this session.

## 2. Any use of sinusoidal/Fourier/positional encodings on range readings or ray angles in RL or robotics policy learning?

### Takeaway
Fourier and learned-Fourier input features are established in RL for low-dimensional state vectors, and spectral bias is the standard justification. One automotive RL paper applies them explicitly to scalar distances/velocities. A 2026 ICML imitation-learning paper applies them to point-cloud xyz. I found no work that Fourier-encodes lidar/ray ranges or ray angles in an RL navigation policy. This appears to be an open gap the student's ablation can claim.

### Cited Findings
- Theory: Tancik et al., NeurIPS 2020 (arXiv 2006.10739). MLPs struggle to learn high-frequency functions of low-dimensional inputs. A random Fourier feature mapping γ(v) = [cos 2πBv, sin 2πBv] turns the NTK into a stationary kernel with tunable bandwidth, set by the scale σ of B. NeRF positional encoding is a special case. — [Tancik et al. arXiv 2006.10739](https://arxiv.org/abs/2006.10739)
- Spectral bias: Rahaman et al. (arXiv 1806.08734, ICML 2019) show deep ReLU networks are biased toward low-frequency functions. — [arXiv 1806.08734](https://arxiv.org/abs/1806.08734)
- Fourier features in RL (Brellmann, Filliat, Frehse, TMLR 2023; arXiv 2206.04672 is a different paper, see below).
  - They report gains in reward and sample efficiency, more robustness to hyperparameters, smoother policies, and less interference, for state-vector inputs.
  - Full Fourier bases grow exponentially with state dimension, so they propose a "light" version with a linear number of features (abstract/listing). — [HAL hal-04316346](https://hal.ip-paris.fr/hal-04316346); [MLAnthology TMLR 2023](https://mlanthology.org/tmlr/2023/brellmann2023tmlr-fourier)
- Learned Fourier features: Li & Pathak, NeurIPS 2021 (arXiv 2112.03257), embed inputs in a learned Fourier basis as functional regularisation. This improves sample efficiency in state- and image-based RL (abstract/listing). — [arXiv 2112.03257](https://arxiv.org/abs/2112.03257)
- Value spectral bias: Yang et al., "Overcoming the Spectral Bias of Neural Value Approximation" (arXiv 2206.04672, ICLR 2022 per background knowledge), applies Fourier features to value networks (abstract/listing). — [arXiv 2206.04672](https://arxiv.org/abs/2206.04672)
- Scalar distances in RL: Schier, Reinders, Rosenhahn, "Learned Fourier Bases for Deep Set Feature Extractors in Automotive RL" (IEEE ITSC 2023).
  - They state that networks' spectral bias hampers learning from scalar features like velocities and distances.
  - Learned Fourier features in a Deep Set extractor gave more sample-efficient training and better performance across three driving environments (abstract/listing). — [BibSonomy entry](https://www.bibsonomy.org/bibtex/d345ab692b3dfa6566f89544b87ac2cd/tntl3s); [code m-schier/LFF-DS](https://github.com/m-schier/LFF-DS)
- Point clouds in policy learning: Gyenes et al., "Fourier Features Let Agents Learn High Precision Policies with Imitation Learning" (arXiv 2606.12334, ICML 2026).
  - They map point-cloud Cartesian coordinates into Fourier space and attribute the weakness of Cartesian input to low-frequency bias.
  - Gains were significant across encoder architectures on RoboCasa/ManiSkill3 and a real robot, and robust across hyperparameters (abstract/listing). — [arXiv 2606.12334](https://arxiv.org/abs/2606.12334)
- A targeted search for sinusoidal/positional encoding of lidar ranges or ray angles in RL navigation returned only papers that rely on fixed ray ordering, for example 36-dimensional sector-averaged lidar vectors and 360-reading arrays. — [World Models from LIDAR arXiv 2512.03429](https://arxiv.org/html/2512.03429); [RangeNav arXiv 2610.29845](https://arxiv.org/html/2610.29845)

### Inferences
- With a fixed ray ordering and an MLP, ray angle is implicit in input position. Fourier-encoding angles therefore matters mainly for permutation-invariant or set/attention encoders. Fourier-encoding distance is the more meaningful ablation for an MLP or CNN.
- Two predictions follow from the spectral-bias literature:
  - Fourier distance features should help most where the policy needs sharp, high-frequency functions of distance, such as collision thresholds or doorway detection.
  - Too large a σ should hurt generalisation, since Tancik shows overfitting and noisy interpolation at high bandwidth.
- A "grid code" of world coordinates is analogous to Fourier/grid-cell encodings of position (NeRF-like multi-scale sinusoids). Applying it to absolute hit coordinates also changes the information content, not just the representation (see Q4).

### Gaps
- I found no prior work on sinusoidal/Fourier encodings of lidar ranges or ray angles in RL navigation. Flag as novel.
- Brellmann et al.'s numeric results and the exact feature construction were not extracted. Only the abstract was read.

## 3. Perception vs memory: does richer or differently encoded observation reduce the need for memory, or create shortcuts? Does input encoding change recurrent memory horizon or credit assignment? Spectral bias in RNNs?

### Takeaway
Several sources establish four points:
- Navigation tasks are often solvable memorylessly, for example by wall following.
- Memory requirements are formally a property of the observation process, so changing observations changes the memory needed.
- Memory benefit should be checked with matched MDP/POMDP or memoryless controls.
- Agents trained with bounded memory budgets underperform on long-horizon tasks.

I found no paper that directly shows an input-encoding change altering a recurrent agent's memory horizon. I also found no study of spectral bias specific to recurrent networks.

### Cited Findings
- POPGym (Morad, Kortvelesy, Bettini, Liwicki, Prorok; arXiv 2303.01859, ICLR 2023) (verified: full text).
  - "Wall following behavior in perfect mazes guarantees complete area coverage without the need for memory."
  - Stochastic RL policies can escape loops in imperfect mazes. Kadian et al. (2020) and Morad et al. (2021) "inadvertently show that memory-free navigation agents learn wall following strategies that are surprisingly effective".
  - POPGym confirms that "memory-free agents are competitive with memory-endowed agents in certain navigation benchmarks".
  - Imperfect mazes can be explored by storing no more than two past locations (Blum & Kozen 1978).
  - The GRU was the best general-purpose memory model (MMER 0.349), and Elman RNNs gave the best performance/efficiency trade-off. — [POPGym arXiv 2303.01859](https://arxiv.org/abs/2303.01859)
- Later POPGym models: FFM reports MMER 0.400 vs GRU 0.349 on POPGym (search snippet; secondary). — [search summary; FFM paper via Liner](https://liner.com/review/reinforcement-learning-with-fast-and-forgetful-memory)
- Ni, Ma, Eysenbach, Bacon, "When Do Transformers Shine in RL? Decoupling Memory from Credit Assignment" (arXiv 2307.03864, NeurIPS 2023 oral) (verified: full text for definitions).
  - Reward/transition memory length is defined as the smallest n such that expected reward (or the next-observation distribution) conditioned on the last n observations equals that conditioned on the full history.
  - Policy memory length is the minimum n ≤ context length such that actions are conditionally independent of older history.
  - Optimal-policy memory lengths are upper-bounded by the reward/transition memory lengths.
  - Transformers scale memory to about 1500 steps but "do not improve long-term credit assignment". Passive/Active T-Mazes decouple the two. — [arXiv 2307.03864](https://arxiv.org/abs/2307.03864)
- Blind navigation agents' memory horizon (Wijmans et al., ICLR 2023; arXiv 2301.13261) (verified: full text).
  - Performance as a function of the memory budget k (agent restricted to the last k steps) does not saturate until about 1000 steps. At k = 1 (memoryless) the blind agent achieves nearly 0% success.
  - In Apx. C.6, agents trained at a specific budget show that "a budget of k = 256, the largest we are able to train, is not sufficient to achieve the performance of unbounded".
  - Memory transplanted into a probe agent lets it take shortcuts, i.e. the memory encodes map-like information. — [arXiv 2301.13261](https://arxiv.org/abs/2301.13261)
- Perception substituting for memory: in the same paper, the blind LSTM agent (no vision) matches a depth-camera agent's success (95.1 vs 94.0) but not its efficiency (SPL 62.9 vs 83.0). Memory can compensate for missing perception on success, but not fully on path efficiency. — [arXiv 2301.13261](https://arxiv.org/abs/2301.13261)
- NavRep: adding the recurrent world-model hidden state h to per-frame lidar latents gave no significant benefit over z-only (see Q1). — [arXiv 2012.04406](https://arxiv.org/abs/2012.04406)
- POPGym Arcade (Wang, He, Zhang, Toledo, Morad; arXiv 2503.01450, ICML 2026 spotlight per arXiv page) (abstract/listing).
  - Environments have fully and partially observable twins with identical observation/action spaces, to enable counterfactual studies of observability.
  - Reported findings: value functions can spread credit over irrelevant history, and out-of-distribution inputs can "contaminate" memory, changing the policy far into the future. — [arXiv 2503.01450](https://arxiv.org/abs/2503.01450)
- MIKASA / "Memory, Benchmark & Robots" (arXiv 2502.10550, ICLR 2026) (search snippet).
  - They validate tasks with a memoryless PPO-MLP on full state (100% success) and show that memoryless baselines fail on medium and high complexity tasks.
  - They note that action chunking can make a "memory" task solvable without explicit memory. — [arXiv 2502.10550](https://arxiv.org/abs/2502.10550)
- Memory classification (arXiv 2412.06531) proposes limiting the agent's context window to isolate long-term memory evaluation (search snippet). — [arXiv 2412.06531](https://arxiv.org/abs/2412.06531)
- Memory Gym (Pleines, Pallasch, Zimmer, Preuss; arXiv 2309.17207, JMLR 26(6) 2025):
  - TrXL is more sample-efficient on Mystery Path and more effective on Mortar Mayhem.
  - GRU is more sample-efficient on Searing Spotlights, and GRU surpasses TrXL by large margins in the endless variants (abstract/listing).
  - The earlier claim of ICLR 2023 for this paper is not supported; the venue is JMLR. — [JMLR v26 24-0043](https://www.jmlr.org/beta/papers/v26/24-0043.html)
- Frame stacking vs recurrence:
  - DRQN (Hausknecht & Stone, arXiv 1507.06527) found recurrence a viable substitute for frame stacking, with no systematic training advantage but better adaptation when observation quality changes at evaluation (search snippet). — [arXiv 1507.06527](https://arxiv.org/abs/1507.06527)
  - A 2025 PPO study reports that frame stacking reaches performance comparable to recurrent architectures on several partially observable tasks (penetration-testing domain). — [arXiv 2509.20008](https://arxiv.org/html/2509.20008)
  - Mapless intralogistics navigation (arXiv 2202.11512) found three stacked frames limited at large initial rotations, while an LSTM with 20-step history did better at higher training cost (search snippet). — [arXiv 2202.11512](https://arxiv.org/pdf/2202.11512)
- Spectral bias in general (Rahaman et al. 2019; frequency principle). A search for RNN-specific spectral bias returned only feedforward/neural-field literature. — [arXiv 1806.08734](https://arxiv.org/abs/1806.08734); [Frequency principle overview arXiv 2201.07395](https://arxiv.org/abs/2201.07395)

### Inferences
- Ni et al.'s definitions make the key point formal: memory length is a property of the observation process. An encoding that is a deterministic, invertible function of the same per-step observation (raw vs Fourier distance) cannot change the task's memory length. Any change in LSTM behaviour would then come from learnability or optimisation, i.e. spectral bias or credit assignment.
  - By contrast, an encoding that adds information, such as world-coordinate hit points, can shrink the memory length toward zero. That is information leakage, not representation.
  - This gives a principled split for the student's ablation: (a) information-preserving re-encodings vs (b) information-adding encodings.
- The student's result that memoryless MLPs match or beat LSTMs in standard floorplans is consistent with POPGym's wall-following argument and NavRep's z-only finding.
- The student's result that the BPTT window sets the memory horizon in the twin-room cue task parallels Wijmans' finding that agents trained at a bounded budget (k = 256) fall short of unbounded memory. It also matches Ni et al.'s distinction between context length and policy memory length. Inference: truncated-BPTT length acts as an effective upper bound on learnable policy memory length, even though the LSTM state is carried forward.
- Prediction: Fourier distance features may speed up an MLP on standard floorplans (perception-limited) but should not lengthen the LSTM's memory horizon on the twin-room task (memory/credit-limited), since that horizon is bounded by BPTT, not by input frequency content. This is a hypothesis with no direct prior evidence.

### Gaps
- I found no paper showing that changing input encoding (holding information fixed) changes a recurrent agent's memory horizon or credit-assignment length. This is a gap the experiment could fill.
- I found no study of spectral bias specifically in recurrent networks or RL recurrent policies.
- I found no paper that directly measures truncated-BPTT length vs achievable memory horizon in PPO-LSTM navigation. Wijmans' k-budget is a sliding-context restriction, not exactly BPTT truncation. Ni, Eysenbach & Salakhutdinov (ICML 2022, arXiv 2110.05038, "Recurrent model-free RL can be a strong baseline for many POMDPs") report context length as an important hyperparameter, but this was not fetched this session.
- "Ma et al." on memory vs observation could not be identified as a distinct paper. Michel Ma is a co-author of Ni et al. 2023.

## 4. Egocentric vs allocentric observation features in navigation RL, especially as information leaks

### Takeaway
In embodied PointNav, allocentric/goal-relative localisation (GPS+compass) is the dominant factor. Removing it was identified as essentially the sole cause of performance collapse under realistic noise. With it, even blind agents succeed about 95% of the time by integrating egomotion in memory. Absolute or allocentric coordinates in observations therefore act as a strong substitute for memory and can leak state. Cognitive-modelling RL work finds egocentric inputs often learn faster and generalise across layouts, with mixed results.

### Cited Findings
- Partsey et al., "Is Mapping Necessary for Realistic PointGoal Navigation?" (arXiv 2206.00997, CVPR 2022) (abstract/listing).
  - Absence of GPS+Compass is "the main (perhaps, only) cause of the drop in performance". With perfect GPS+Compass, an agent under RGB-D sensing and actuation noise reaches 99.8% success on Gibson-v2 val.
  - Their visual-odometry agent raises Habitat Realistic PointNav challenge SPL from 53 to 74 and success from 71 to 94. — [CVPR 2022 open access](https://openaccess.thecvf.com/content/CVPR2022/html/Partsey_Is_Mapping_Necessary_for_Realistic_PointGoal_Navigation_CVPR_2022_paper.html); [arXiv 2206.00997](https://arxiv.org/abs/2206.00997)
  - A secondary abstract (VO for PointNav) reports that without GPS+compass and with realistic noise, previously 99.6%-success agents dropped to 0.3% success. This is a search-snippet attribution, so verify before citing. — [search result linked to arXiv 2206.00997 listing](https://arxiv.org/abs/2206.00997v1)
- Blind agents with GPS+compass + LSTM: 95.1% success. Memory length up to about 1000 steps is used, and memoryless (k = 1) achieves nearly 0%. — [arXiv 2301.13261](https://arxiv.org/abs/2301.13261)
- Egocentric vs allocentric in RL models (search-level; computational-neuroscience venues):
  - A PLOS Comp Biol 2022 model found that task and action space determine which representation emerges, and that egocentric generalisation degraded more with arena size. A reviewer flagged a text/figure mismatch. — [PLOS Comp Biol 10.1371/journal.pcbi.1010320](https://journals.plos.org/ploscompbiol/article?id=10.1371%2Fjournal.pcbi.1010320)
  - A Nature Communications 2025 hippocampus-inspired RL study found allocentric navigation more cue-dependent and egocentric more robust to cue removal. — [Nat Commun 2025](https://www.nature.com/articles/s41467-025-64591-9)
  - A perspective-taking deep RL study found egocentric-input agents learned quickly while allocentric-input agents struggled. — [PMC7390927](https://pmc.ncbi.nlm.nih.gov/articles/PMC7390927)
- Memorylessness of maze exploration with location memory: exploring imperfect mazes needs storing at most two past locations (Blum & Kozen 1978, as cited in POPGym). — [POPGym arXiv 2303.01859](https://arxiv.org/abs/2303.01859)

### Inferences
- A grid code of hit-point world coordinates is an allocentric feature. If the agent's own pose can be recovered from it (e.g. by triangulating from known wall coordinates), it partially supplies GPS-like localisation. By the Partsey/Wijmans evidence, this should reduce the need for memory in path integration and confound a pure "representation" comparison.
- Recommend reporting it as an information-adding condition. Alternatively, also run an egocentric grid code of hit-point coordinates relative to the agent, which holds information fixed.
- In the twin-room cue task, world coordinates do not reveal the cue, so they should not shorten the cue memory. They may still help localisation. Prediction: no change in the BPTT-limited cue horizon, possibly faster learning of the navigation component.

### Gaps
- I found no RL navigation paper that ablates egocentric vs allocentric encodings of lidar hit points specifically.
- The cognitive-modelling egocentric/allocentric results were read only at search-snippet level and come from different task families.

## 5. Methodological guidance for a fair encoding ablation

### Takeaway
The literature gives scattered but concrete guidance:
- Hold the downstream architecture fixed and match capacity (NavRep).
- Judge encodings by downstream RL, not proxy metrics (Gebauer).
- Control feature dimensionality, since full Fourier bases explode with input dimension (Brellmann), and sweep the bandwidth/scale (Tancik).
- Include memoryless and full-observability controls when making memory claims (POPGym, MIKASA, POPGym Arcade).
- Report many seeds with robust aggregate statistics.

### Cited Findings
- Match capacity: NavRep's end-to-end baselines used "the same CNN architecture and dimensions" as the representation-learning pipelines "to make comparisons fair", and they report 3 seeds per architecture. — [arXiv 2012.04406](https://arxiv.org/abs/2012.04406)
- Evaluate downstream: Gebauer & Bennewitz recommend alternating between pipeline metrics and downstream RL performance, because a better proxy metric (reconstruction) gave worse RL. They used 10 RL trials per setup. — [arXiv 2102.02127](https://arxiv.org/abs/2102.02127)
- Dimensionality: Brellmann et al. note that the number of Fourier features grows exponentially with state dimension and propose a linear-size variant with similar benefits. — [HAL hal-04316346](https://hal.ip-paris.fr/hal-04316346)
- Scale tuning: Tancik et al. show that the Fourier feature scale σ sets the kernel bandwidth. Too small underfits high frequencies and too large overfits and gives noisy interpolation, so σ must be swept. — [arXiv 2006.10739](https://arxiv.org/abs/2006.10739)
  - Gyenes et al. (ICML 2026) report robustness across hyperparameters for point-cloud Fourier features. — [arXiv 2606.12334](https://arxiv.org/abs/2606.12334)
- Memory controls:
  - MIKASA validates tasks with a memoryless PPO-MLP on full state, and shows memoryless baselines fail on harder tasks. — [arXiv 2502.10550](https://arxiv.org/abs/2502.10550)
  - POPGym Arcade argues that controlled twin MDP/POMDP comparisons are needed, because POMDP return alone cannot attribute gains. — [arXiv 2503.01450](https://arxiv.org/abs/2503.01450)
  - Constraining the context window isolates long-term memory. — [arXiv 2412.06531](https://arxiv.org/abs/2412.06531)
- Statistical reporting (not fetched this session):
  - Agarwal et al., "Deep RL at the Edge of the Statistical Precipice" (NeurIPS 2021, arXiv 2108.13264) recommends IQM, stratified bootstrap CIs and performance profiles. — [arXiv 2108.13264](https://arxiv.org/abs/2108.13264)
  - Henderson et al., "Deep RL that Matters" (AAAI 2018, arXiv 1709.06560) documents seed and implementation sensitivity. — [arXiv 1709.06560](https://arxiv.org/abs/1709.06560)

### Inferences
- Concrete recommendations for the student's ablation:
  - (a) Keep encoder and backbone widths fixed, and either match input dimension (e.g. K Fourier frequencies on distance chosen so total input size is comparable, or a linear projection to a common width) or report parameter counts explicitly.
  - (b) Sweep σ or the number of frequencies on a small grid and report the best and the sensitivity.
  - (c) Separate information-preserving from information-adding encodings (Q3/Q4).
  - (d) Report AUC/sample efficiency and final success with IQM and bootstrap CIs across at least 5 seeds.
  - (e) Include an MLP (memoryless) control for every encoding, so that "encoding reduces need for memory" can be tested as an interaction (encoding x backbone).
  - (f) Test generalisation to held-out floorplans and to a different ray count, where NavRep saw the largest encoding effects.

### Gaps
- I found no published, navigation-specific protocol for fair observation-encoding ablations. The guidance above is assembled from adjacent work.
