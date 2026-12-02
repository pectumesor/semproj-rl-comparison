# Fourier / sinusoidal input encodings in deep RL and the spectral-bias theory behind them

Scope note: sources were read on 2026-11-20. Primary full texts were read (via ar5iv/arXiv HTML) for Yang et al. 2022, Li & Pathak 2021, Tancik et al. 2020, Mavor-Parker et al. 2024/25 and Gyenes et al. 2026. For Brellmann et al. (TMLR 2023) only the abstract could be read: HAL and OpenReview blocked automated access, and the code repo README says "Coming soon". Items marked "(background, not re-fetched)" are standard facts from well-known papers that I did not re-open this session. The report writer should treat them as lower-confidence than the fetched items.

## 1. Spectral-bias theory and supervised Fourier features: what they predict, and the known downsides

### Takeaway
Spectral-bias theory predicts that plain MLPs fit low-frequency parts of the target first, so high-frequency structure needs many more gradient steps. A Fourier-feature input map turns the network's NTK into a stationary kernel whose bandwidth is set by the frequency scale sigma. That makes high frequencies fast to learn, at the cost of noisy or overfit interpolation when sigma is too large. The scale of the frequencies matters far more than how they are distributed. All of this was derived and tested for low-dimensional coordinate inputs, such as pixel coordinates in [0,1)^d.

### Cited Findings
- Rahaman et al., "On the Spectral Bias of Neural Networks", ICML 2019 (PMLR 97:5301-5310; arXiv:1806.08734), oral. Deep ReLU networks favour low-frequency functions, and the bias shows up as a frequency-dependent learning speed, with higher frequencies fitted later. — [PMLR](https://proceedings.mlr.press/v97/rahaman19a.html); [arXiv](https://arxiv.org/abs/1806.08734v2)
- Rahaman et al.: the magnitude of a frequency-k component of a deep ReLU network function decays at least as fast as O(k^-2) (arXiv v1/v2 statement). — [arXiv](https://arxiv.org/abs/1806.08734v2)
- Rahaman et al.: "somewhat counter-intuitively", higher frequencies become easier to learn as the complexity of the data manifold increases. The slides also note that high-frequency label noise is fitted late, which gives a dip in validation loss. — [PMLR](https://proceedings.mlr.press/v97/rahaman19a.html); [ICML slides](https://ICML.cc/media/icml-2019/Slides/4369.pdf)
- Tancik et al., "Fourier Features Let Networks Learn High Frequency Functions in Low Dimensional Domains", NeurIPS 2020 (arXiv:2006.10739). A Fourier feature map lets an MLP learn high-frequency functions in low-dimensional domains. Using NTK theory, they show a standard MLP fails to learn high frequencies, and that the mapping turns the NTK into a stationary kernel with tunable bandwidth. — [arXiv](https://arxiv.org/abs/2006.10739)
- Tancik et al. mapping: gamma(v) = [cos(2*pi*B v), sin(2*pi*B v)], with B in R^{m x d} and B_ij ~ N(0, sigma^2). Inputs lie in v in [0,1)^d. They use m = 256 frequencies in all experiments and tune sigma per task with a sweep. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2006.10739)
- Tancik et al., failure modes: sigma too small underfits ("Low values of sigma underfit, resulting in oversmoothed interpolation"). Sigma too large overfits, producing high-frequency detail that is not in the data ("noisy interpolation"). — [ar5iv](https://ar5iv.labs.arxiv.org/html/2006.10739)
- Tancik et al.: the standard deviation of the sampled frequencies predicts test performance, and the shape of the distribution matters much less. Gaussian, uniform, uniform-log and Laplacian samples fall on the same performance-vs-scale curve. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2006.10739)
- Tancik et al.: Gaussian RFF beat axis-aligned positional encoding (NeRF-style log-spaced bands per coordinate) and "basic" (circle wrap) on all their tasks. Positional encoding is biased toward frequency content along the axes. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2006.10739)
- Tancik et al.: a dense Fourier basis grows exponentially with input dimension, so they use random sparse sampling, which matched dense features. Deeper networks need fewer Fourier features. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2006.10739)
- NeRF (Mildenhall et al., ECCV 2020, arXiv:2003.08934) uses a deterministic per-coordinate positional encoding gamma(p) = (sin(2^0 pi p), cos(2^0 pi p), ..., sin(2^{L-1} pi p), cos(2^{L-1} pi p)), with L = 10 for position and L = 4 for viewing direction. Removing it badly blurs reconstructions. (background, not re-fetched) — [arXiv](https://arxiv.org/abs/2003.08934)
- SIREN (Sitzmann et al., NeurIPS 2020, arXiv:2006.09661) uses sin activations in every layer and needs a specific initialisation (first-layer frequency factor omega_0 = 30) to train well. (background, not re-fetched) — [arXiv](https://arxiv.org/abs/2006.09661). Yang et al. 2022 likewise report that SIREN is hard to tune because of its initialisation. — [ar5iv 2206.04672](https://ar5iv.labs.arxiv.org/html/2206.04672)

### Inferences
- The theory predicts faster fitting of high-frequency target structure, not better generalisation. With noisy targets, such as bootstrapped RL targets or stochastic returns, a high-bandwidth encoding is expected to fit noise.
- The supervised evidence uses 2-3 input dimensions. The project's observation is 37 rays x 7 channels, about 259 dimensions. Rahaman's manifold result suggests that high-dimensional inputs already make some high frequencies easier, which weakens the "low-dimensional domain" premise behind Fourier features.
- A per-ray distance is a 1D scalar in [0,1]. NeRF-style per-dimension encoding of that single scalar is the closest match to the theory's low-dimensional setting, so it is the most principled variant to test.

### Gaps
- I found no published quantitative "optimal sigma vs number of input dimensions" rule for supervised Fourier features, beyond Yang et al.'s b/d scaling in Section 2.

## 2. RL papers that use Fourier input features: inputs, algorithms, benchmarks, gains, and actor vs critic placement

### Takeaway
Every strong positive deep-RL result is for off-policy actor-critic (SAC, also DDPG) on DMC proprioceptive states, and the gain comes from encoding the critic's input. Encoding only the actor's input gives baseline performance in both Yang et al. 2022 and Li & Pathak 2021. Li & Pathak also tested PPO and found no consistent gains, with critic-only encoding the best setting and only a modest gain. The best scales in deep RL are tiny (sigma about 1e-4 to 1e-2), far below Tancik's 1-10, and they act as low-pass regularisers rather than high-frequency enablers. The two RL papers disagree on whether the mechanism is fitting high frequencies (Yang) or filtering noise (Li & Pathak), and Mavor-Parker et al. 2024/25 found that learned frequencies end up high regardless of initialisation.

### Cited Findings
**Konidaris, Osentoski & Thomas, "Value Function Approximation in Reinforcement Learning using the Fourier Basis", AAAI 2011 (background, not re-fetched)**
- Linear VFA with a fixed cosine basis phi_c(s) = cos(pi c . s), with s normalised to [0,1]^d and integer coefficient vectors c up to order n. The full basis has (n+1)^d terms, exponential in d, so it is practical only for low-dimensional states. It was competitive with or better than RBF and polynomial bases on Mountain Car, Acrobot and similar tasks with Sarsa(lambda). — [PDF, URL not verified this session](https://people.cs.umass.edu/~pthomas/papers/Konidaris2011a.pdf). Check the exact URL and the per-benchmark claims before citing.
- Brellmann et al.'s abstract frames polynomial features and tile coding as the classic linear-RL encodings that "do not scale to high-dimensional inputs" because their size grows exponentially with dimension. — [ML Anthology](https://mlanthology.org/tmlr/2023/brellmann2023tmlr-fourier)

**Yang, Ajay & Agrawal, "Overcoming The Spectral Bias of Neural Value Approximation", ICLR 2022 (arXiv:2206.04672)**
- Analyses off-policy RL as kernel regression. An MLP value net needs many more gradient steps to fit the high-frequency parts of Q*, and repeated Bellman backups "whiten" the value spectrum: higher gamma or a longer horizon adds high-frequency mass. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2206.04672); [ICLR](https://iclr.cc/virtual/2022/poster/6564)
- Architecture: the first layer is replaced by RFF(x)_j = sin(sum_i w_ij x_i + b_j), with b_j ~ U(-pi, pi) and Gaussian weights scaled by bandwidth b divided by input dimension d. The text's notation is ambiguous; the code uses std = b/in_dim with a pi factor. The main variant learns the projection (LFF), which the authors found important for small networks. The feature dimension is about 40x the input dimension, and reducing the ratio below 40 hurt Quadruped-run. Hidden layers have 1024 units, and parameter count is matched to the MLP baseline. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2206.04672)
- Algorithms and benchmarks: SAC as the main algorithm, with DDPG in an appendix showing the same trend, on 8 DMC state-based tasks (Acrobot-swingup to Quadruped-run). Gains are largest in the higher-dimensional domains. Mountain Car and a toy 1D MDP are used for visualisation. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2206.04672)
- Effect sizes: in the toy MDP, FFN fits the value function in about 400 epochs against about 2000 for the MLP. In DMC, FFN matches the MLP at 1/4 of the replay ratio on Walker-walk and 1/6 on Quadruped-run, about 32% less wall-clock time on Quadruped. It also gives lower value error early in training and less variance across seeds. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2206.04672)
- Tuned bandwidths are tiny and per-environment, from b = 0.0001 (Quadruped-run) to 0.003 (Acrobot, Hopper). Mountain Car uses b = 10. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2206.04672)
- Actor vs critic (Appendix A.7): FFN in the critic only matches FFN in both, and an FFN actor with an MLP critic performs like the MLP baseline. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2206.04672)
- Pixels: in DrQv2, the first conv is replaced by a 1x1 conv with sine activation (F-CNN). Performance stays within the CNN's variance, with lower variance. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2206.04672)
- Removing the target network: the MLP fails everywhere. FFN still learns on several tasks but fails on Hopper-hop, Humanoid-run and Acrobot-swingup (Appendix A.12; Section 6's text is more optimistic). — [ar5iv](https://ar5iv.labs.arxiv.org/html/2206.04672)

**Li & Pathak, "Functional Regularization for Reinforcement Learning via Learned Fourier Features", NeurIPS 2021 (arXiv:2112.03257)**
- Layer: F_B(x) = sin(2*pi*B x) || cos(2*pi*B x) || x, which concatenates the raw input. B is (d_fourier/2) x d_in with B_ij ~ N(0, sigma^2) and is trained by backprop. d_fourier = 1024 for states, followed by a 2x1024 ReLU MLP. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2112.03257)
- Theory: in an infinite-width NTK analysis, the initial variance of B acts as functional regularisation. Small sigma favours low frequencies, which reduces the fitting of noise in bootstrapped targets. — [NeurIPS](https://proceedings.neurips.cc/paper/2021/hash/9f0609b9d45dd55bed75f892cf095fcf-Abstract.html); [ar5iv](https://ar5iv.labs.arxiv.org/html/2112.03257)
- State-based SAC on 8 DMC tasks with default SAC hyperparameters: LFF is "clearly better than MLPs in 6 out of 8 environments" and slightly better in the other 2. The text gives no exact numbers. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2112.03257)
- Image-based SAC+RAD on 4 DMC pixel tasks: LFF is applied to the pixels as a 1x1 conv from RGB to d_fourier/2 channels, then sin/cos, concatenated with RGB (d_fourier 64-128). The paper reports "dramatic" sample-efficiency gains. The baseline CNN gets an extra 1x1 conv for parity. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2112.03257)
- PPO on 4 Gym MuJoCo tasks (HalfCheetah, Hopper, Humanoid, Walker2d): no consistent gains. The best setting was LFF on the critic only, with a modest gain. The authors attribute this to policy gradients relying less on value accuracy. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2112.03257)
- Placement ablation for SAC: LFF on Q only matches LFF on both, and LFF on the policy only performs about as badly as the MLP baseline. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2112.03257)
- Sigma: the best values are small, 0.001-0.01 for states (the paper's own text and tables disagree slightly) and 0.01-0.1 for images. During training, the std of B grows from about 0.001 to about 0.1 for states and about 0.5 for images. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2112.03257)
- Fixed (random, untrained) B is worse than learned B, and the gap grows with input dimension. NeRF-style log-uniform initialisation was consistently worse than Gaussian. Dropping the raw-input concatenation hurts on high-dimensional Quadruped and Humanoid. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2112.03257)
- Parameter-matched baseline: a 3-layer MLP with a first layer of about 1100 units. LFF also beats an MLP that concatenates its input, so concatenation alone does not explain the gains. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2112.03257)
- With added target noise (std 1, 10, 30), LFF keeps more performance than the MLP. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2112.03257)
- Code: github.com/alexlioralexli/learned-fourier-features. — [NeurIPS / search record](https://proceedings.neurips.cc/paper/2021/hash/9f0609b9d45dd55bed75f892cf095fcf-Abstract.html)

**Brellmann, Filliat & Frehse, "Fourier Features in Reinforcement Learning with Neural Networks", TMLR 2023 (OpenReview LWotmCKC6Y; HAL hal-04316346)**
- Abstract: in experiments with MLPs, Fourier features give "significant performance gains in both rewards and sample efficiency". The paper also reports smoother policies, less learning interference, more sparsity and more expressive features. Fourier features outperform other common input preprocessing. — [HAL](https://hal.ip-paris.fr/hal-04316346); [research portal](https://researchportal.ip-paris.fr/en/publications/fourier-features-in-reinforcement-learning-with-neural-networks/)
- Because the conventional (Konidaris-style) Fourier basis grows exponentially with state dimension, they propose a "light" version whose feature count grows linearly. It keeps most of the benefit. — [HAL](https://hal.ip-paris.fr/hal-04316346)
- Experiments cover shallow and deep networks, discrete and continuous actions, and on- and off-policy settings with "kinematic" (state-vector) observations. — [HAL](https://hal.ip-paris.fr/hal-04316346); [ML Anthology](https://mlanthology.org/tmlr/2023/brellmann2023tmlr-fourier)
- PDF: openreview.net/pdf/99a7b11c0e3c8083c8abac5303dedc970ed1056b.pdf. The code repo is an empty "Coming soon" stub. — [ML Anthology](https://mlanthology.org/tmlr/2023/brellmann2023tmlr-fourier); [GitHub](https://github.com/DavidBrellmann/Fourier_Features_in_RL_with_NN)

**Schier, Reinders & Rosenhahn, "Learned Fourier Bases for Deep Set Feature Extractors in Automotive Reinforcement Learning", IEEE ITSC 2023 (DOI 10.1109/ITSC57777.2023.10422233)**
- Combines learned Fourier features with a Deep Set extractor over sets of objects. The stated motivation is spectral bias on scalar features "such as velocities and distances". It is evaluated on Country Road (slippery surface, dynamic vehicle model), Parking (kinematic model) and highway-env overtaking, and claims to beat existing Deep Set extractors. The repository gives no numbers. The companion CarEnv simulator ships a SAC example. — [GitHub LFF-DS](https://github.com/m-schier/LFF-DS); [CarEnv](https://github.com/m-schier/CarEnv)

**Mavor-Parker, Sargent, Barry, Griffin & Lyle, "Frequency and Generalisation of Periodic Activation Functions in RL", arXiv:2407.06756 (v2 March 2025)**
- SAC on 8 DMC proprioceptive tasks. Only the critic's first layer is periodic (LFF, or CLFF with sin/cos plus the raw input). The actor is ReLU and frequencies are learned. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2407.06756)
- Learned frequencies converge to high frequency (weight scale about 2) regardless of initialisation, which contradicts the low-frequency regulariser story of Li & Pathak. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2407.06756); [arXiv](https://arxiv.org/abs/2407.06756v2)
- Performance drops sharply at very high initial scale (beta > 0.03). — [ar5iv](https://ar5iv.labs.arxiv.org/html/2407.06756)

**Lewandowski, Schuurmans & Machado, "Plastic Learning with Deep Fourier Features", ICLR 2025 (arXiv:2410.20634)**
- Uses sin and cos concatenated in every layer (an activation function, not an input encoding) to preserve plasticity in continual learning. The abstract's evidence is supervised (CIFAR10/100, tiny-ImageNet). The Plasticine benchmark (arXiv:2504.17490) includes it as a plasticity method for deep RL. — [arXiv](https://arxiv.org/abs/2410.20634); [Plasticine](https://arxiv.org/pdf/2504.17490)

### Inferences
- For PPO the two key papers predict little or no benefit from encoding the policy input. Any effect should come through the value head. The project likely shares the encoder and backbone between actor and critic (worth checking in the code). If so, a Fourier input would affect both heads, and the critic-only ablation that isolates the mechanism cannot be done without separate critic inputs.
- The RL-tuned sigma values are tiny (1e-4 to 1e-2 on unnormalised or roughly unit-scale states). At those scales sin(2*pi*B x) is nearly linear in x, so the layer acts close to a learned linear lift with small curvature. A NeRF-style multi-octave encoding of [0,1] distances (frequencies 1, 2, 4, ... cycles) is a very different, high-bandwidth regime. Prior RL evidence (Li & Pathak's log-uniform ablation) suggests it can hurt.

### Gaps
- Exact Brellmann et al. algorithms (for example whether PPO or DQN was used), environments, Fourier order and effect sizes could not be verified because the full text was inaccessible. The report writer should not state these.
- Schier et al.'s algorithm and effect sizes were not available from the repository page.

## 3. Fourier input features with recurrent or memory-based policies, POMDPs, and PPO specifically

### Takeaway
I found no paper that applies input Fourier features to LSTM/GRU or frame-stack policies, to POMDP or memory tasks, or that studies how input encoding interacts with memory. The only PPO evidence (Li & Pathak 2021) is a null or modest result on fully observed MuJoCo. Studying input-encoding x memory-architecture on a cue-memory task appears to be novel.

### Cited Findings
- Li & Pathak 2021 is the only PPO test I found: no consistent gains, and the best variant (critic-only) gave a modest gain on 4 Gym MuJoCo tasks. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2112.03257)
- A search for Fourier features combined with recurrent policies, LSTMs or POMDPs returned only the feedforward work above. Yang 2022, Li & Pathak 2021, Brellmann 2023 and Mavor-Parker 2024/25 all use MLP or CNN policies and critics on fully observed (proprioceptive or pixel) tasks. — [ar5iv 2206.04672](https://ar5iv.labs.arxiv.org/html/2206.04672); [ar5iv 2112.03257](https://ar5iv.labs.arxiv.org/html/2112.03257); [ar5iv 2407.06756](https://ar5iv.labs.arxiv.org/html/2407.06756)

### Inferences
- In a cue-memory task, the information to be remembered is typically a discrete cue, such as a colour or class seen once. Fourier-encoding a distance changes how geometry is represented but adds no information about the cue. The most plausible effects on memory are indirect: faster perception learning frees capacity or time for credit assignment to the cue, or high-frequency features add input noise that LSTM/GRU gating must filter. Mavor-Parker's noise-sensitivity result (Section 6) makes the second effect a real risk. Both are hypotheses.
- The project's RGB and one-hot channels are already categorical or bounded. Fourier-encoding them makes little sense. Restricting the encoding to the distance channel (and perhaps ray angle) is the cleanest manipulation.

### Gaps
- No evidence was found either way on how Fourier encoding interacts with recurrent hidden-state dynamics, such as saturation or gradient flow through time. This is genuinely open.

## 4. Sinusoidal encoding of range, lidar or depth readings, or angles, for RL policies

### Takeaway
I found no RL navigation paper that Fourier-encodes lidar or ray distances as policy input. The nearest analogues are Schier et al. 2023 (learned Fourier features on scalar distances and velocities in automotive RL) and Gyenes et al. ICML 2026 (multi-scale sinusoidal encoding of 3D point coordinates for imitation-learned manipulation policies). The latter reports large gains and gives concrete band choices.

### Cited Findings
- Schier et al. 2023 motivate learned Fourier features by spectral bias on scalar features "such as velocities and distances" in object-set observations. — [GitHub LFF-DS](https://github.com/m-schier/LFF-DS)
- Gyenes, Gospodinov, Frieling, Krohmer, Schreiber, Jia, Freymuth & Neumann, "Fourier Features Let Agents Learn High Precision Policies with Imitation Learning", arXiv:2606.12334, ICML 2026. Each Cartesian point coordinate is encoded per axis as gamma_k(x) = [sin(2*pi*x/lambda_k), cos(2*pi*x/lambda_k)], with log-spaced wavelengths from lambda_max = 4.0 m to lambda_min = 2.0 cm and L = 16 bands, giving 96 features per point. 16 bands did somewhat better than 8 or 32, and the method was robust to lambda_min. Log-spaced axis-aligned bands beat Gaussian RFF (sigma = 10, the only sigma tested). Raw coordinates can be concatenated when inputs fall outside [-lambda_max/2, lambda_max/2]. — [arXiv HTML](https://arxiv.org/html/2606.12334v1); [abs](https://arxiv.org/abs/2606.12334)
- Gyenes et al. effect sizes (mean success, without -> with FF): RoboCasa PointPatch 13.2% -> 33.9%, DP3 14.8% -> 27.9%, PointTransformer 23.0% -> 29.3%, pretrained PointPatch+RGB 44.4% -> 48.9%. ManiSkill3 PointPatch 48.6% -> 55.8%. Real robot 14.8% -> 40.2%. Gains shrink when the policy already has RGB or pretraining, when tasks are saturated, and with heavy point downsampling. There were slight drops on some ManiSkill3 tasks (for example PullCube 82.7% -> 80.6%). With 5 cm jitter removing fine geometry, FF still gave 24% against 13% without, and the authors hypothesise better learning dynamics. — [arXiv HTML](https://arxiv.org/html/2606.12334v1)
- The search did not find sinusoidal encoding of lidar ranges in RL navigation. LiDAR policies found use CNN, attention or GRU encoders over raw ranges, for example humanoid navigation (arXiv:2609.19272) and crop-row navigation (arXiv:2509.18608). — [arXiv 2609.19272](https://arxiv.org/pdf/2609.19272); [arXiv 2509.18608](https://arxiv.org/pdf/2509.18608)

### Inferences
- Encoding angles as (cos theta, sin theta) is standard practice in Gym and DMC observations (for example the Pendulum and Acrobot observations). It is a "basic" Tancik-style encoding that removes the wrap-around discontinuity. In the project, ray angles are fixed by index, so they are implicit in the input order. Encoding them adds no information unless rays are processed as an unordered set (Deep Sets or attention), as in Schier et al.
- Gyenes et al.'s wavelength-range rule translates directly. Set lambda_max at or above twice the maximum normalised distance (so the mapping is unique) and lambda_min near the smallest geometric detail that matters, such as door or wall-gap width relative to max ray range.

### Gaps
- No direct evidence on Fourier-encoded range sensors in RL. The closest supervised and imitation evidence is on 3D point coordinates, not 1D ranges.

## 5. Practical design guidance: dimension matching, sigma and bands, per-dimension vs random projection, normalisation, CNN encoders

### Takeaway
The literature converges on a few design rules:
- Normalise inputs to a known range ([0,1) in Tancik; Gyenes bounds coordinates by lambda_max).
- Concatenate the raw input with the sin/cos features.
- Match parameter counts with a widened MLP or an extra 1x1 conv baseline.
- Tune the frequency scale, which dominates the choice of distribution. Tiny sigma (about 1e-3) suits value regularisation in RL, while log-spaced bands suit geometric precision.
- Learned B beats fixed random B in high-dimensional RL inputs.
- For conv encoders, apply the encoding per element with a 1x1 conv, or per scalar channel, before the first spatial conv.

### Cited Findings
- Distribution scale matters far more than distribution shape (Tancik). — [ar5iv](https://ar5iv.labs.arxiv.org/html/2006.10739)
- Per-dimension vs joint encoding: Tancik found isotropic Gaussian joint projection beats axis-aligned positional encoding for 2-3D coordinates. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2006.10739). For RL states, Li & Pathak found Gaussian init beat NeRF-like log-uniform, and learned B beat fixed B, with the gap growing with input dimension. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2112.03257). For 3D point coordinates in imitation learning, Gyenes et al. found the opposite: per-axis log-spaced bands beat Gaussian RFF. — [arXiv HTML](https://arxiv.org/html/2606.12334v1). The evidence conflicts and depends on the setting.
- Yang et al. scale the bandwidth by 1/d (input dimension) so one bandwidth range transfers across tasks, and they use a feature-to-input ratio of about 40:1. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2206.04672)
- Raw-input concatenation matters in high-dimensional RL (Li & Pathak's Quadruped and Humanoid ablation). — [ar5iv](https://ar5iv.labs.arxiv.org/html/2112.03257)
- Parameter-matched baselines: Li & Pathak widen the MLP's first layer to about 1100 units and add a 1x1 conv to the CNN baseline. Yang et al. match the MLP's parameter count. — [ar5iv 2112.03257](https://ar5iv.labs.arxiv.org/html/2112.03257); [ar5iv 2206.04672](https://ar5iv.labs.arxiv.org/html/2206.04672)
- CNN placement: Li & Pathak use a 1x1 conv on pixels followed by sin/cos (the "dramatic" gains). Yang et al. use a sine-activated 1x1 conv as the first DrQv2 layer (no mean gain, lower variance). — [ar5iv 2112.03257](https://ar5iv.labs.arxiv.org/html/2112.03257); [ar5iv 2206.04672](https://ar5iv.labs.arxiv.org/html/2206.04672)
- Combining with regularisers: LFF stacks with weight decay, dropout and functional regularisation. Spectral normalisation performed very poorly without retuning. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2112.03257)

### Inferences
- **Matched-dimension design for the project:** encode only the distance channel per ray, with K log-spaced bands. This gives d_ray = 7 - 1 + 1 (raw) + 2K. The 1D CNN over rays then sees 2K extra input channels per ray, which is exactly a 1x1-conv-style per-element encoding and consistent with how both RL papers handle conv encoders. A fair control is a learned linear 1x1 lift of the distance to the same 2K channels, or random Gaussian-frequency features with the same count. Together these separate "more input channels or parameters" from "sinusoidal basis".
- **Two regimes to sweep:**
  - (a) Low-bandwidth, RL-style: Gaussian or learned B with sigma about 1e-3 to 1e-1, which acts as a regulariser.
  - (b) Multi-octave, NeRF/Gyenes-style: frequencies 2^0 to 2^{K-1} cycles per unit range, with K about 4-8, which acts as a geometric precision enabler.
  The literature predicts these behave differently. The hypothesis is that (b) helps where precise distance thresholds matter (doorways, corridors) and (a) helps value-noise robustness.
- **Normalisation:** distances already in [0,1] need no rescaling for per-dimension bands. For a joint random projection over all 259 dims, follow Yang's 1/d scaling.
- **PPO-specific:** because evidence says the benefit sits in the critic, consider a variant where only the value head's input path gets the encoding (if architecturally separable). Report explained variance or value loss alongside success AUC.

### Gaps
- No guidance was found on Fourier encoding inside a 1D CNN over angular sensor arrays specifically.

## 6. Negative or null results and failure cases

### Takeaway
Negative evidence exists and is consistent:
- No consistent gain for PPO (Li & Pathak 2021).
- Encoding the actor alone gives no gain (Yang 2022; Li & Pathak 2021).
- Fixed random features and NeRF-style log-uniform frequencies underperform learned Gaussian features in RL states (Li & Pathak 2021).
- Pixel-level sine convolutions give no mean gain in DrQv2 (Yang 2022).
- High-frequency periodic features are brittle to observation noise (Mavor-Parker 2024/25).
- Large sigma overfits or produces noisy interpolation (Tancik 2020), and periodic RL critics degrade sharply at large initial scales.

### Cited Findings
- PPO: no consistent gains, attributed to policy gradients relying less on value accuracy. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2112.03257)
- Actor-only Fourier features perform like the MLP baseline (SAC). — [ar5iv 2206.04672](https://ar5iv.labs.arxiv.org/html/2206.04672); [ar5iv 2112.03257](https://ar5iv.labs.arxiv.org/html/2112.03257)
- DrQv2 with F-CNN: within the CNN's variance, with no mean improvement. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2206.04672)
- Fixed B is worse, especially at higher input dimension. Log-uniform init is consistently worse. Without concatenation, LFF struggles on Quadruped and Humanoid. Humanoid fails without a target network. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2112.03257)
- Frequency-based regularisation does not help when noise and signal overlap in frequency (Li & Pathak's stated limitation). — [ar5iv](https://ar5iv.labs.arxiv.org/html/2112.03257)
- Under medium observation noise, LFF critics are as good as or worse than ReLU even where LFF wins without noise. In one example (quadruped-run, about 900k steps), the return was about 250 for LFF against about 400 for the comparison network, read from a figure. Representation displacement under noise was about 209 for LFF against about 40 for ReLU, more than 5x. Weight decay of 0.1 partially fixes this: LFF with weight decay matches ReLU on 6/8 tasks under noise, but ReLU with weight decay matches or beats LFF with weight decay everywhere. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2407.06756)
- Sharp performance drop at initial scale beta > 0.03 (SAC critics). — [ar5iv](https://ar5iv.labs.arxiv.org/html/2407.06756)
- Too-large sigma gives noisy interpolation and overfitting in supervised regression. — [ar5iv](https://ar5iv.labs.arxiv.org/html/2006.10739)
- In imitation learning, gains shrink or vanish with RGB plus pretraining or on saturated tasks, with slight drops on some tasks. — [arXiv HTML](https://arxiv.org/html/2606.12334v1)

### Inferences
- The combination of PPO, an encoded policy input, discrete navigation success and a recurrent backbone sits exactly where prior evidence is weakest or null. A null result on success AUC would be consistent with the literature, and is still publishable if framed as a test of the critic-mechanism hypothesis on on-policy, partially observed tasks. A positive result would be novel.
- If the environment has noisy or randomised ray readings, or the twin-room task depends on generalising across layouts, the Mavor-Parker brittleness result predicts that high-bandwidth encodings could hurt generalisation even if training AUC improves. The study should report held-out-layout success, not only training AUC.

### Gaps
- No null results specific to navigation or POMDP settings were found, because no such studies were found at all.
