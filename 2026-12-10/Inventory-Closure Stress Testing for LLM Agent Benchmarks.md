# Inventory-Closure Stress Testing for LLM Agent Benchmarks

## Motivation

Existing agent benchmarks define task inventories by enumeration — OpticsLab draws tasks from 20 laboratory topics, ScienceAgentBench from 102 expert-extracted publication tasks, and τ-bench from hand-authored domain policies — so closure of the task specification under realistic variation is never established, and reported agent performance is only valid on the authors' chosen subset. This structural gap recurs across benchmark trees: the evaluation claims generalization to a task class while the ground-truth generator and the hidden-state distribution are confined to the enumerated support, so any degradation of agents off that support is unmeasured and any claim of closure is unfalsifiable.

## Key Insight

A benchmark's task inventory is closed only if agent success degrades smoothly and predictably as tasks are pushed off the enumerated support; because the physics engine's hidden states are the ground truth, we can synthesize off-support tasks by intervening on latent physical parameters and measure the degradation curve directly rather than inferring closure from in-support accuracy.

## Method

```pseudocode
# ICST: Inventory-Closure Stress Test
Input: benchmark B (e.g., OpticsLab), enumerated topic set T = {t_1..t_20}, physics engine F, agent policy pi
Output: closure profile C(d) and closure verdict V

# Load-bearing assumption (stated explicitly):
# A1. Agent success s is a continuous, monotone function of physical-parameter
#     distance d from the enumerated support, so that off-support success follows
#     a fittable decay s(d)=s_0*exp(-lambda*d). A1 fails when the agent has a
#     discrete capability boundary (e.g., handles defocus but never coma at any
#     magnitude); in that case lambda conflates a capability gap with a
#     specification gap and the cliff-detection gate (step 6) reports OPEN-with-cliff.

1. Latent topic embedding (validated): for each t_i, collect hidden-state parameters theta_i ~ p(theta | t_i) sampled by the engine (n=256 samples per topic); fit a low-dim latent map z_i = E(theta_i) (PCA on theta, k=8).
   Validation gate (precondition for any lambda):
     (a) hold out 4 of the 20 topics, fit E on the remaining 16, report mean
         reconstruction error ||theta - E^{-1}(E(theta))|| / ||theta|| on the held-out 4;
         require <= 0.10.
     (b) monotonicity check: Spearman rho between Euclidean z-distance and a
         physically meaningful parameter deviation (L2 in native physical units,
         z-scored per parameter) on 500 random topic pairs; require rho >= 0.70.
     If either gate fails, report LATENT-MAP-INVALID and do not compute lambda.

2. Off-support task synthesis: for each pair (t_i, t_j) and each interpolation/extrapolation coefficient alpha in {0.25, 0.5, 1.0, 1.5, 2.0}:
     theta_new = F_phys^{-1}( (1-alpha) z_i + alpha z_j )   # invert embedding to physical params
     reject if theta_new violates physical feasibility (pre-registered rules: negative focal length, non-passive medium, out-of-range detector gain, non-physical aberration magnitude > 5x enumerated max)
     instantiate task tau_new with hidden state theta_new; record distance d = ||z_new - nearest z_i|| and native-coordinate distance d_phys = ||theta_new - theta_nearest|| (z-scored per parameter).

3. Novel failure-mode injection: for each unenumerated aberration combination (e.g., coma+astigmatism+defocus jointly, not in the six imperfection classes), synthesize tasks by composing imperfection operators beyond the enumerated set; apply the same feasibility rules as step 2.

4. Agent rollout: run pi on each tau_new for N=5 trials; record success s(tau_new) in {0,1} and error-bar coverage.

5. Closure profile (nonparametric): bin synthesized tasks by d into 10 equal-count bins; report empirical success rate per bin with 95% bootstrap CI (1000 resamples). Also fit s(d) = s_0 * exp(-lambda * d) via nonlinear least squares and report lambda, s_0, and residual R^2 as a descriptive summary only.

6. Closure verdict (pre-registered):
     - Cliff-detection gate: segmented regression on the (d, s) points with a single breakpoint; if the breakpoint model improves BIC by >= 10 over the single-exponential model, OR a Kolmogorov-Smirnov test on the residual distribution rejects normality at p<0.01, report OPEN-with-cliff and the breakpoint location d*.
     - Otherwise: V = CLOSED if lambda <= lambda* (pre-registered lambda* = 0.05 per unit z-distance) and R^2 >= 0.8; else OPEN with the offending distance regime reported.
     - Report both the nonparametric profile and the fitted lambda; the verdict is defined on the profile + cliff gate, not on lambda alone.
```

**Why this design.** We chose latent-space interpolation over the physics engine's hidden-state parameters rather than text-level paraphrase of task prompts because the engine's hidden states are the verifiable ground truth (as established in OpticsLab's design), so an off-support task carries a known correct answer and error bar rather than a re-labeled prompt whose truth is unverifiable — accepting the cost that the latent map must be invertible and physically feasible. We chose a pre-registered exponential decay model s(d) = s_0 exp(-lambda d) as a descriptive summary over a nonparametric monotonicity test because a single scalar lambda gives a comparable closure verdict across benchmarks, accepting the cost that a non-exponential degradation curve (e.g., a cliff) would be mis-fit and must be flagged by the residual R^2 gate and the segmented-regression cliff gate. We chose to synthesize novel aberration compositions from the imperfection operators rather than adding new imperfection classes because composition is the minimal intervention that tests closure of the enumerated set without requiring new physics, accepting the cost that some compositions may be physically redundant with enumerated ones (filtered by a feasibility check). This is not a variant of nearest-neighbor retrieval over a task library (the Toolformer/Gorilla shape): the method does not retrieve an existing task; it intervenes on the hidden-state distribution to generate a task with no in-support counterpart, and the quantity of interest — the decay rate lambda — is undefined for retrieval because retrieval has no off-support points.

**Why it measures what we claim.** The distance d = ||z_new - nearest z_i|| measures distance from the enumerated topic set because the latent map E is fit by PCA on the engine's own hidden-state samples, so Euclidean distance in z is monotone in the physical-parameter deviation under the assumption that the leading principal components capture the directions of task variation; this assumption fails when a topic's variation lies in a low-variance principal direction, in which case d under-reports off-supportness and the closure curve appears flatter than it is — the validation gate (held-out reconstruction error <= 0.10 and Spearman rho >= 0.70 against native-coordinate distance) is the precondition that this assumption holds. The decay rate lambda measures inventory closure because a benchmark whose task specification is genuinely closed must yield agent success that is smooth in d (no cliff), under the assumption A1 that the agent's competence is a continuous function of physical-parameter distance; this assumption fails when the agent has a discrete capability boundary (e.g., it can handle defocus but not coma at any magnitude), in which case lambda conflates a capability gap with a specification gap and the segmented-regression / KS cliff gate reports OPEN-with-cliff rather than fitting an exponential. The error-bar coverage rate measures whether the agent's reported uncertainty is calibrated off-support because coverage is defined against the engine's hidden ground truth, under the assumption that the engine's forward model is the correct physical model; this assumption fails when the engine itself is an approximation, in which case coverage reflects engine fidelity rather than agent calibration.

## Contribution

["A benchmark-agnostic inventory-closure stress-test protocol (ICST) that synthesizes off-support tasks by inverting a latent map over a physics engine's hidden states and fits a closure curve with a pre-registered verdict criterion.", 'An empirical closure profile for OpticsLab reporting the decay rate of agent success as a function of distance from the 20 enumerated topics, including novel aberration compositions not in the six enumerated imperfection classes.', 'A reusable diagnostic that separates specification gaps (cliffs in the closure curve) from capability gaps (smooth decay), applicable to any procedurally instantiated benchmark with hidden ground truth.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | OpticsLab 20-topic engine | Hidden-state ground truth enables verifiable off-support tasks |
| Primary metric | Nonparametric closure profile (10 equal-count distance bins, 95% bootstrap CI) + cliff-detection gate; fitted lambda reported as descriptive summary | Profile + cliff gate is defined on the empirical curve, so a discrete capability boundary is not absorbed into lambda |
| Secondary metric | Error-bar coverage rate vs. engine hidden truth | Tests calibration off-support |
| Baseline | In-support replay agent | Tests whether off-support distance matters at all |
| Baseline | Text-paraphrase augmentation | Tests whether prompt-level perturbation suffices |
| Baseline | Nearest-neighbor task retrieval | Tests whether synthesis beats retrieval interpolation |
| Ablation-of-ours | No feasibility filter (raw latent interpolation) | Isolates role of physical-feasibility rejection |
| Ablation-of-ours | PCA-only distance d vs. native-coordinate distance d_phys | Tests whether the latent map's monotonicity gate is doing work |

### Why this setup validates the claim

The central claim is that a benchmark's enumerated topic set can be probed for closure by synthesizing off-support tasks in the engine's latent hidden-state space and measuring how agent success decays with latent distance. OpticsLab is the right substrate because its hidden physical states are the verifiable ground truth, so an interpolated task carries a known correct answer and error bar rather than a re-labeled prompt. The primary metric is the nonparametric closure profile plus a pre-registered cliff-detection gate (segmented regression BIC improvement >= 10 or KS residual test p<0.01), with the fitted lambda reported as a descriptive summary; this is the right detector because the claim predicts a specific functional form — smooth exponential decay — and the gate flags when the smoothness assumption A1 itself breaks (a cliff), reporting OPEN-with-cliff and the breakpoint location rather than silently fitting an exponential. The validated latent map (held-out reconstruction error <= 0.10, Spearman rho >= 0.70 against native-coordinate distance) is a precondition gate before any lambda is computed, so d is not an artifact of PCA under-reporting off-supportness. The three baselines each test a distinct sub-claim: in-support replay tests whether distance matters at all (if it matches our method, the off-support construction is inert); text-paraphrase augmentation tests whether the intervention must happen in hidden-state space rather than prompt space (if paraphrase produces the same profile, the latent machinery is unnecessary); nearest-neighbor retrieval tests whether synthesis is distinguishable from interpolation over existing tasks (retrieval has no off-support points, so lambda is undefined for it, and any apparent decay it shows would be an artifact). The no-feasibility-filter ablation isolates whether physically infeasible interpolants are the mechanism by which spurious decay appears — if removing the filter collapses the curve into a cliff, the filter is doing real work. The PCA-vs-native-distance ablation tests whether the monotonicity gate is load-bearing. Together these form a falsifiable test: the claim survives only if our method shows a smooth, fitted profile that the baselines cannot reproduce and that the ablations degrade.

### Expected outcome and causal chain

**vs. In-support replay agent** — On a case where the agent is asked to run a task whose hidden state sits between two enumerated topics (e.g., an intermediate combination of defocus and spherical aberration), the in-support replay baseline produces near-perfect success because it only ever sees tasks it was tuned on, so its measured lambda is near zero and its profile is flat. Our method instead instantiates the interpolated hidden state directly and evaluates the same policy on it, so it exposes the off-support region where competence actually degrades. We expect a clear separation: parity on the enumerated topics but a noticeable gap on the interpolated band, with our fitted lambda strictly positive and the replay baseline's lambda indistinguishable from zero.

**vs. Text-paraphrase augmentation** — On a case where the latent interpolation implies a physically distinct regime (e.g., extrapolating alpha=2.0 past a topic boundary toward a stronger aberration), the paraphrase baseline produces a reworded prompt whose ground truth is unverifiable and whose physical parameters are unchanged, so it shows no systematic decay and its error-bar coverage is meaningless against hidden truth. Our method instead synthesizes the task from the inverted latent point with a known correct answer and error bar, so decay is measured against verifiable ground truth. We expect the paraphrase baseline to show a flat or noisy profile with poor coverage calibration, while our method shows monotone decay with coverage that degrades in a structured, distance-dependent way.

**vs. Nearest-neighbor task retrieval** — On a case where no enumerated task is close to the synthesized hidden state, the retrieval baseline produces the nearest existing task, which is in-support by construction, so its success stays high and it reports no off-support failure at all — lambda is undefined because it has no off-support points. Our method instead generates a task with no in-support counterpart via latent inversion, so the quantity of interest is well-defined. We expect the retrieval baseline to look artificially closed (flat profile, high success) even when the true inventory is open, while our method's profile reveals the decay and its cliff gate correctly flags any cliff-shaped degradation that retrieval would have hidden.

### What would falsify this idea

If our fitted lambda is statistically indistinguishable from the in-support replay baseline's, or if text-paraphrase augmentation reproduces the same closure profile as our latent synthesis, then the off-support construction adds nothing and the closure verdict is not measuring inventory closure. Likewise, if removing the feasibility filter leaves the fitted lambda and R^2 unchanged, or if the PCA-vs-native-distance ablation shows no difference in the profile, the physical-feasibility and latent-map mechanisms are not doing the work we claim.

## References

1. OpticsLab: Can LLM Agents Run Laboratory Experiments?
2. ScienceAgentBench: Toward Rigorous Assessment of Language Agents for Data-Driven Scientific Discovery
