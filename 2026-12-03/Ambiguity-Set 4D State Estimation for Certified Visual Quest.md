# Ambiguity-Set 4D State Estimation for Certified Visual Question Answering

## Motivation

Existing 4D VQA pipelines commit to a single estimated 4D world state before answering: NS-4DPhysics (E2/E5) estimates one 4D world state from a physics prior and reasons over it, and Quartet4D (E3) grounds a single target/perspective and builds one trajectory as motion evidence. Because monocular video is partially observable, many 4D states are consistent with the observations, yet neither pipeline represents this set, so answers silently inherit unquantified ambiguity and cannot distinguish a question the video determines from one it does not. The structural root cause is that both branches treat state estimation as point estimation rather than as a set-valued inference problem conditioned on the question.

## Key Insight

Under partial observability the observation determines a set of consistent 4D states rather than one state, and a VQA answer is certifiable exactly when that ambiguity set collapses to a single answer under the question's own answer-equivalence relation — so identifiability is a property of the question-conditioned answer partition, not of estimation accuracy.

## Method

**What it is.** AMB4D-VQA takes a monocular video and a 4D question, and outputs an answer together with a certificate: `determined`, `ambiguous` (with the answer set), or `undetermined`. It maintains an explicit ambiguity set of 4D world states consistent with the observations, then evaluates the question on every member and partitions answers by an answer-equivalence relation induced by the question.

**Load-bearing assumption (stated explicitly).** The ambiguity set `A` is assumed to cover (or uniformly represent) the full set of observation-consistent 4D states, so that the number of answer partitions and the ambiguity gap `delta` computed over `A` equal the true question-conditioned identifiability of the video. This assumption is load-bearing and is checked directly in Phase 1b below; when it fails, the partition count reflects proposal coverage rather than true identifiability.

**How it works.**

```pseudocode
Input: video V, question q, physics prior P, budget K=64
# Phase 1: set-valued state proposal (null-space-aware)
S0 = NS-4DPhysics_state_estimator(V, P)          # point estimate, E2/E5
J = local_jacobian(reprojection_objective, S0, V) # d(reproj_err)/d(4D state), finite differences, step=1e-3
# near-null directions: right singular vectors of J with singular value < 0.1 * max singular value
U_null = right_singular_vectors(J)[sigma_i < 0.1 * sigma_max]
Sigma = fit_residual_covariance(S0, V)            # per-object position/velocity noise from reprojection residuals
# proposal: Gaussian in the full space, but with variance inflated along U_null by factor 10
Sigma_prop = Sigma + 10 * U_null @ U_null.T
A = { s_k ~ N(S0, Sigma_prop) : reprojection_error(s_k, V) <= tau }   # tau = 95th pct of S0 residual; |A| <= K
# Phase 1b: coverage calibration (first-class check, not just partition agreement)
# On DynSuperCLEVR, ground-truth states are known; compute reference set A_ref by perturbing the true state
# within the observation-consistent region defined by the SAME reprojection threshold tau (see experiment).
# Report coverage = |A ∩ A_ref| / |A_ref| as a function of K and tau.
# Phase 2: question-conditioned grounding (E3)
g = Quartet4D_ground(q, V)                        # target object, perspective, time interval
# Phase 3: answer-set evaluation
for s_k in A:
    a_k = NS-4DPhysics_reason(s_k, q, g)          # neural-symbolic reasoning on state s_k
Partition A by equivalence: a_k ~ a_j iff answers agree under q's answer type
# Phase 4: certification
delta = 1 - max_partition_mass / |A|             # ambiguity gap
if |partitions| == 1: return (a, "determined", delta)
elif max_mass/|A| >= 0.9: return (modal a, "ambiguous", delta, answer_set)
else: return ("undetermined", delta)
```

Sampling is a rejection-sampled Gaussian around the NS-4DPhysics point estimate, with variance inflated along the near-null directions of the reprojection Jacobian (computed by finite differences at `S0`); the covariance is estimated once per video from reprojection residuals, not learned. The coverage of `A` against a ground-truth-perturbation reference set is measured directly in Phase 1b.

**Why this design.** We chose a *sampled explicit ambiguity set with a rejection test against reprojection error* over a learned uncertainty head because a learned head would assert calibrated uncertainty that partial observability does not guarantee (Anti-Pattern 3), whereas rejection sampling against a measurable geometric residual makes set membership a checkable property, accepting the cost that the set is only as good as the Gaussian proposal around the NS-4DPhysics estimate. We chose to *partition by answer equivalence* rather than report per-state answer variance because variance over a proposal distribution is not the quantity a user needs — the number of distinct answers the video permits is — accepting the cost that the equivalence relation must be specified per answer type (numeric tolerance, categorical identity). We chose to *reuse Quartet4D's grounding only for the target/perspective*, not its trajectory MLLM, because the trajectory MLLM collapses motion to one world line and would destroy the ambiguity set, accepting the cost that we forgo Quartet4D's trajectory-conditioned answer head and rely on NS-4DPhysics reasoning. Unlike NS-4DPhysics and Quartet4D, which are both point-estimate pipelines, and unlike conformal-prediction wrappers that calibrate a scalar score, AMB4D-VQA's output is a question-conditioned partition of a state set — a domain expert would not describe it as a variant of either, because the certified object (the answer partition) does not exist in either pipeline.

**Why it measures what we claim.** The partition count `|partitions|` measures *question-conditioned identifiability* because it equals the number of distinct answers realizable by states passing the reprojection test under the assumption that the Gaussian proposal covers all observation-consistent states; this assumption fails when a state far outside the proposal in a low-texture region is also consistent, in which case the partition count reflects proposal coverage rather than true identifiability. The ambiguity gap `delta` measures *residual ambiguity mass* because it equals the fraction of consistent states disagreeing with the modal answer under the assumption that rejection-sampled states are uniformly representative of the consistent set; this assumption fails when the proposal is biased toward the point estimate, in which case delta understates ambiguity. The certificate label measures *answer certifiability* because it applies a fixed 0.9 mass threshold under the assumption that a 90% answer mass is sufficient for a user to act; this assumption fails for high-stakes numeric answers, in which case the label reflects a policy choice rather than a property of the video. The coverage calibration in Phase 1b measures *proposal coverage* because it equals the fraction of ground-truth-perturbation reference states that fall inside `A` under the assumption that the perturbation region (defined by the same reprojection threshold `tau`) equals the true observation-consistent set; this assumption fails when the perturbation region is defined by a different threshold than `A`, in which case coverage reflects threshold mismatch rather than proposal quality.

## Contribution

(1) A framework, AMB4D-VQA, that replaces point 4D state estimation with a question-conditioned ambiguity set and emits a per-question certificate (determined / ambiguous with answer set / undetermined) grounded in a reprojection-consistency test. (2) The design principle that 4D VQA identifiability should be defined on the answer-equivalence partition of the consistent state set rather than on estimation accuracy or answer confidence. (3) A diagnostic protocol that separates questions the video determines from questions it does not, enabling evaluation of 4D VQA models on the determined subset alone.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | DynSuperCLEVR | 4D dynamics QA with velocity/acceleration/collision labels; ground-truth world states available for reference-partition construction |
| Primary metric | Partition count agreement | Directly tests question-conditioned identifiability |
| Secondary metric | Proposal coverage (Phase 1b) | Measures fraction of ground-truth-perturbation reference states inside `A`; first-class calibration check |
| Baseline | NS-4DPhysics | Point-estimate neural-symbolic 4D reasoner |
| Baseline | Quartet4D | Question-aligned trajectory MLLM for 4D QA |
| Baseline | Conformal VQA wrapper | Scalar-score uncertainty calibration baseline |
| Ablation-of-ours | Fixed single-state (no ambiguity set) | Isolates contribution of the state-set partition |
| Ablation-of-ours | Gaussian proposal without null-space inflation | Isolates contribution of the null-space-aware proposal |

**Reference-partition construction (pre-registered).** For each DynSuperCLEVR question, the reference answer set is built by perturbing the known ground-truth 4D state within the observation-consistent region defined by the *same* reprojection threshold `tau` used for set `A` (95th percentile of the NS-4DPhysics residual on that video). Perturbations are drawn as a Gaussian with covariance `Sigma_prop` (the same proposal used in Phase 1), rejection-filtered by `reprojection_error(s, V) <= tau`, with `K_ref = 256` samples. The reference partition count is the number of distinct answers under the question's answer-equivalence relation. This procedure is fixed before any evaluation and is reported alongside a sensitivity analysis over `tau` (90th, 95th, 99th percentile).

### Why this setup validates the claim

The central claim is that AMB4D-VQA's certificate — determined / ambiguous / undetermined — tracks question-conditioned identifiability of the video, and that partitioning an explicit state set yields information no point-estimate pipeline exposes. DynSuperCLEVR is the right testbed because it pairs 4D dynamic questions (velocity, acceleration, collisions) with ground-truth world states, so we can compute the *true* answer set per question by perturbing the known state within the observation-consistent region and asking which answers survive — giving a reference partition count to compare against. The pre-registered reference-partition construction uses the same reprojection threshold `tau` and the same proposal covariance `Sigma_prop` as set `A`, so the comparison is not circular: coverage (Phase 1b) measures whether `A` actually contains the reference states, and partition-count agreement measures whether the answers derived from `A` match those derived from the reference set. NS-4DPhysics tests the sub-claim that point-estimate reasoning cannot express ambiguity: it will answer every question with one value, so its partition count is always 1 and it will be confidently wrong exactly where the reference count exceeds 1. Quartet4D tests the sub-claim that trajectory-conditioned MLLMs collapse motion to a single world line: it should also produce a single answer but with different error structure, letting us separate "ambiguity-blind" from "trajectory-biased." The conformal wrapper tests whether a calibrated scalar score can substitute for a partition; if it cannot recover the reference partition count, the claim that a scalar is the wrong object is supported. The fixed-single-state ablation is the key control: it uses the same NS-4DPhysics estimator and grounding but skips the ambiguity set, so any gain in partition-count agreement over it is attributable to the sampling-and-partition mechanism rather than to the estimator or the question conditioning. The no-null-space-inflation ablation isolates the contribution of the null-space-aware proposal: if partition-count agreement drops when the proposal is a plain residual-covariance Gaussian, the load-bearing assumption about coverage is doing real work. Partition-count agreement is the right primary metric because it is the quantity the method claims to certify; accuracy alone would reward a lucky modal guess and hide the failure mode we predict.

### Expected outcome and causal chain

**vs. NS-4DPhysics** — On a collision question where two objects' post-impact velocities are only weakly constrained by reprojection (low-texture contact region, motion blur at impact), NS-4DPhysics returns a single velocity because it reasons over one maximum-likelihood 4D state. Our method instead samples states within the reprojection-consistent region, evaluates the question on each, and finds two distinct answer clusters, so it emits `ambiguous` with both values. We expect a noticeable advantage on the collision and counterfactual subsets, with near-parity on the factual velocity subset where the point estimate is well constrained.

**vs. Quartet4D** — On an acceleration question about an object whose motion is viewed obliquely, Quartet4D grounds the target and expresses motion as one question-aligned trajectory, which averages over the depth ambiguity and yields a single confident acceleration. Our method keeps the ambiguity set alive and partitions it, so when depth-ambiguous states split the answer it reports `undetermined` rather than a false single value. We expect the gap to concentrate on oblique-view and future-prediction questions, with parity on frontal, well-textured cases.

**vs. Conformal VQA wrapper** — On a counterfactual question where the honest answer is a set, the conformal wrapper produces a prediction set calibrated by a scalar score, but the set is over answers, not over world states, so it cannot distinguish "the video permits two answers" from "the model is unsure." Our method's partition is derived from the state set, so it separates these. We expect the wrapper to match us on calibration-style metrics but diverge on partition-count agreement, especially on the collision subset.

**vs. Fixed single-state ablation** — This ablation uses the same NS-4DPhysics estimator and Quartet4D grounding but skips the ambiguity set, so its partition count is always 1. We expect our method to show a concentrated gain in partition-count agreement on the collision, counterfactual, and oblique-view subsets, with near-parity on the factual velocity subset where the reference partition count is also 1.

**vs. No-null-space-inflation ablation** — This ablation uses the plain residual-covariance Gaussian proposal without inflating variance along near-null directions of the reprojection Jacobian. We expect its proposal coverage (Phase 1b) to be substantially lower on velocity/acceleration/collision questions, and its partition-count agreement to drop accordingly, confirming that the null-space-aware proposal is necessary for the load-bearing coverage assumption to hold.

### What would falsify this idea

If the gain in partition-count agreement over the fixed-single-state ablation is uniform across all DynSuperCLEVR subsets rather than concentrated on the collision, counterfactual, and oblique-view subsets where the ambiguity mechanism is predicted to matter, the central claim that the partition reflects question-conditioned identifiability is wrong. Equally, if the conformal wrapper recovers the reference partition count as well as our method, the claim that a scalar score cannot substitute for a state-set partition is falsified. Additionally, if proposal coverage (Phase 1b) is low (e.g., below 0.5) even with null-space inflation, the load-bearing assumption that `A` covers the observation-consistent set is false and the partition count reflects proposal coverage rather than true identifiability.

## References

1. Seeing Motion from the Right Perspective: Improving MLLMs with Question-Aligned Relative Trajectories for 4D Understanding
