# Metric-Calibrated Consistency Rewards for Interactive Video World Models

## Motivation

Across the persistent-3D-map branch (Learning 3D Persistent Embodied World Models), the geometry-grounded long-term-memory branch (Video World Models with Long-term Spatial Memory), and CohereWorld's reward framework, the stored 3D map or geometric memory is treated as an unconstrained estimate: CohereWorld's Cross-Action Branch Consistency Reward compares semantic and geometric feedback across noise-matched action branches and pose-matched revisits, but neither the reward nor the memory construction enforces an explicit scale-and-pose calibration constraint against pose-matched observations. As a result, scale drift and pose drift between branches or revisits are unbounded — two branches can be mutually 'consistent' under the reward while both are metrically wrong relative to the true scene, and a revisiting branch can match a drifted map. The root cause is structural: consistency is measured only in a relative, pairwise sense, with no anchor tying the estimate to a metric frame.

## Key Insight

An explicit scale-and-pose calibration residual against pose-matched observations is the minimal invariant that converts CohereWorld's relative pairwise consistency into metric consistency, because it forces every branch and every revisit to be expressed in a single shared metric frame rather than only agreeing with each other.

## Method

**What it is.** We introduce **MetriCal**, a calibration-constrained post-training framework for interactive video world models. Inputs: a pretrained interactive video world model (action-conditioned, autoregressive), a replay buffer of pose-matched observations (from CohereData / CohereBench episodes with known camera poses), and the model's stored scene representation (the persistent 3D map or geometry-grounded memory). Outputs: post-trained model parameters and a calibrated scene representation that satisfies an explicit scale-and-pose constraint against observations.

**Load-bearing assumption (stated explicitly).** MetriCal assumes that the pose-matched observations and known camera poses in CohereData/CohereBench provide an accurate, drift-free external metric frame, so that a closed-form Umeyama residual against them measures true scale-and-pose drift of the stored map rather than the error of the pose/observation anchor itself. This assumption is load-bearing: if the anchor poses are themselves drifted, the metric-consistency loss can be minimized by a consistently wrong metric frame. To make the assumption testable and to bound its violation, we require at least one externally grounded anchor per episode (a surveyed fiducial marker or a fixed metric prior on the scene) and we reformulate the calibration residual as a relative residual between two independent anchor sets, as specified in Phase 2 and Phase 3 below.

**How it works.**

```pseudocode
# MetriCal post-training, per episode with pose-matched revisits
# Hyperparameters inline: lambda_cal=0.5, lambda_metric=0.1, tau_scale=0.02, tau_pose=0.5deg
# Anchor requirement: each episode must contain >=1 externally grounded anchor
#   (surveyed fiducial or fixed metric prior); episodes without one are excluded.
# Anchor-error sensitivity: report residual under anchor perturbation sigma_a in {0, 0.5, 1, 2}% scale.

for each training episode E with poses {P_t} and revisits V = {(t_i, t_j) : P_{t_i} == P_{t_j}}:
    # Phase 1: warm-up (inherited from CohereWorld)
    train with action-following + visual-quality rewards only

    # Phase 2: cross-action + calibration
    for each shared-history branch pair (b1, b2):
        obs = jointly visible content
        # (a) inherited relative consistency
        r_cons = CohereWorld_cross_action_consistency(b1, b2, obs)
        # (b) NEW: calibration residual reward
        #     project each branch's stored map M_b into the shared metric frame
        #     using the pose-matched observation O and its known pose P
        #     plus the externally grounded anchor A (fiducial / metric prior)
        M_b1_cal = align(M_b1, O, P, A)   # scale+pose alignment via Umeyama on matched anchors
        M_b2_cal = align(M_b2, O, P, A)
        # relative calibration residual between two independent anchor sets
        # (O,P) and A; zero only when both agree in a shared metric frame
        r_cal = -[ ||scale(M_b1_cal) - scale(M_b2_cal)||^2 / tau_scale^2
                  + ||rot_angle(M_b1_cal) - rot_angle(M_b2_cal)||^2 / tau_pose^2 ]
        reward = r_cons + lambda_cal * r_cal
        update policy with PPO on this reward

    # Phase 3: loop + metric-consistency loss
    for each revisit pair (t_i, t_j) in V:
        r_loop = CohereWorld_loop_consistency(t_i, t_j)
        # NEW: metric-consistency loss on stored scene representation
        #     the map at t_j must equal the map at t_i up to the known pose transform,
        #     evaluated relative to the externally grounded anchor A
        L_metric = || M_{t_j} - T(P_{t_j} <- P_{t_i}) M_{t_i} ||^2 / ||A||^2
        reward = r_loop - lambda_metric * L_metric
        update policy with PPO on this reward
```

`align(M, O, P, A)` is a closed-form Umeyama alignment (scale + rotation + translation) solved on the matched anchor points between the stored map and the pose-matched observation, with the externally grounded anchor A included as a fixed reference point; it returns the calibrated map and the residual scale/rotation magnitude relative to A. No learned calibration head is introduced — the alignment is closed-form and differentiable. The normalization by `||A||^2` makes `L_metric` invariant to the absolute scale of the anchor, so the loss is zero only when the map and pose transform agree in the anchor's metric frame.

**Why this design.** We chose a closed-form Umeyama alignment over a learned calibration head because the scale-and-pose constraint is a geometric identifiability condition with a known analytic solution given matched anchors, and a learned head would reintroduce exactly the unconstrained-estimate failure mode we are fixing, accepting the cost that alignment quality depends on anchor coverage. We chose to add the calibration residual as an additive reward term (lambda_cal=0.5) rather than replace CohereWorld's cross-action reward because the relative consistency signal is still useful for content alignment and the two are complementary, accepting the cost of an extra hyperparameter that must be tuned per model scale. We chose to apply the metric-consistency loss only at pose-matched revisits (Phase 3) rather than at every frame because metric anchoring requires a known pose correspondence and applying it densely would require pose labels on non-revisit frames, accepting the cost that calibration is only enforced on the revisit subgraph. Unlike CohereWorld, which optimizes pairwise consistency without any metric anchor, MetriCal's reward is grounded in an external metric frame, so a domain expert would not describe it as a variant of CohereWorld's reward design — the reward is a different mathematical object (a calibration residual, not a pairwise similarity).

**Why it measures what we claim.** The calibration residual `r_cal` measures metric consistency because the Umeyama residual is zero if and only if the stored map is related to the observation by a pure similarity transform with unit scale and identity rotation — the named assumption is that the matched anchor points are correctly corresponded and that the externally grounded anchor A is drift-free, which makes the residual equivalent to scale-and-pose drift; this assumption fails when anchor correspondence is noisy or sparse, or when A itself is drifted, in which case the residual reflects correspondence or anchor error rather than true metric drift. The metric-consistency loss `L_metric` measures long-horizon metric stability because it is zero if and only if the stored map at a revisit equals the pose-transported map from the earlier visit, normalized by the anchor scale — the named assumption is that the pose estimate at the revisit is accurate relative to A, which makes the loss equivalent to map drift; this assumption fails when pose estimation itself drifts over long horizons relative to A, in which case the loss reflects pose error rather than map error. The additive combination `r_cons + lambda_cal * r_cal` measures joint relative-and-metric consistency because the two terms are zero on complementary failure modes (relative mismatch and metric drift respectively) — the named assumption is that the two failure modes are separable and non-cancelling under PPO, which fails when a branch is both relatively inconsistent and metrically drifted, in which case the reward reflects their sum rather than either alone.

## Contribution

['A calibration-constrained post-training framework (MetriCal) that adds a closed-form scale-and-pose calibration residual reward and a metric-consistency loss on the stored scene representation to interactive video world model training.', 'A design principle: metric calibration against pose-matched observations is the minimal invariant that converts relative pairwise consistency into metric consistency, and it can be enforced without a learned calibration head via Umeyama alignment on matched anchors.', 'An extension to CohereBench with metric-drift metrics (scale error, pose error, revisit metric residual) for evaluating calibration of interactive world models.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | CohereData episodes with pose-matched revisits and at least one externally grounded anchor (surveyed fiducial or fixed metric prior) per episode | Provides known poses and loop revisits plus an independent metric reference |
| Primary metric | Scale-and-pose drift at revisits, measured against the externally grounded anchor | Directly measures the claimed calibration target |
| Baseline | CohereWorld (uncalibrated consistency) | Tests whether metric anchoring adds anything |
| Baseline | CohereWorld minus cross-action reward | Tests complementarity of relative and metric terms |
| Baseline | Naive autoregressive + VRAG | Tests against non-metric memory conditioning |
| Ablation-of-ours | MetriCal without Umeyama calibration term | Isolates the calibration residual contribution |
| Ablation-of-ours | MetriCal with multiplicative (product) reward combination instead of additive | Tests the separability/non-cancellation assumption of the additive reward |
| Ablation-of-ours | MetriCal with constrained (Lagrangian) reward combination instead of additive | Tests the separability/non-cancellation assumption of the additive reward |
| Ablation-of-ours | MetriCal with anchor perturbation sigma_a in {0, 0.5, 1, 2}% scale | Quantifies anchor-error sensitivity of r_cal and L_metric |
| Ablation-of-ours | MetriCal with estimated poses from a SLAM front-end instead of ground-truth poses | Tests graceful degradation when the external metric frame is imperfect |
| Controlled diagnostic | Synthetic episodes with injected ground-truth scale/pose drift at known magnitudes {0, 1, 2, 5, 10}% scale and {0, 0.5, 1, 2, 5} deg | Verifies r_cal and L_metric are monotone in injected drift and identifies correspondence-noise and pose-noise thresholds at which the residual decouples from true drift |

### Why this setup validates the claim

The central claim is that grounding consistency rewards in an external metric frame reduces scale-and-pose drift that purely relative consistency objectives cannot see. CohereData episodes with pose-matched revisits and at least one externally grounded anchor are the only setting where an external metric frame is available at all, so they are the natural testbed: without known poses or an independent anchor, the calibration residual is undefined. CohereWorld is the right primary baseline because it optimizes exactly the pairwise and loop consistency signals MetriCal inherits, so any gain over it isolates the contribution of the new calibration term rather than of consistency training in general. The ablation-of-ours removes only the Umeyama residual while keeping the inherited rewards, so it distinguishes "metric anchoring helps" from "more reward terms help." The multiplicative and Lagrangian combination ablations directly test the separability/non-cancellation assumption of the additive reward: if the additive combination is separable, these should match or underperform it; if a branch is both relatively inconsistent and metrically drifted, the additive sum may reflect neither failure mode alone, and the constrained variant should expose that. The anchor-perturbation and SLAM-front-end ablations test the load-bearing assumption that the anchor is drift-free: if the residual degrades gracefully under anchor noise, the metric claim is bounded; if it is gamed by joint map-pose drift, the claim is falsified. The controlled synthetic diagnostic with injected drift verifies that r_cal and L_metric are monotone in true drift and quantifies the correspondence-noise and pose-noise thresholds at which the residual decouples from true drift. The primary metric — scale-and-pose drift at revisits measured against the externally grounded anchor — is chosen because it is the quantity the reward is mathematically zero on; if the reward is doing what we claim, this metric must move, whereas a generic visual-quality metric could improve for unrelated reasons. The naive autoregressive + VRAG baseline tests the alternative hypothesis that explicit state conditioning alone suffices without metric constraints. Together these form a falsifiable test: the predicted effect must appear specifically on revisit subsets, specifically when the calibration term is present, and specifically when the anchor is not perturbed beyond the reported sensitivity bound.

### Expected outcome and causal chain

**vs. CohereWorld (uncalibrated consistency)** — On a case where the agent returns to a previously seen room after a long trajectory, CohereWorld produces a plausible but metrically rescaled reconstruction because its cross-action and loop rewards only enforce pairwise similarity, leaving absolute scale and rotation unconstrained. Our method instead projects each branch's stored map into the shared metric frame via Umeyama alignment against the pose-matched observation and the externally grounded anchor, so the residual reward penalizes exactly the scale-and-rotation deviation. We expect a noticeable gap in scale-and-pose drift on loop-revisit subsets, with near-parity on short single-pass segments where no revisit occurs.

**vs. CohereWorld minus cross-action reward** — On a case where two action branches diverge and later re-observe overlapping content, removing the cross-action reward leaves the branches content-misaligned, so the baseline produces inconsistent jointly visible regions because it has no relative consistency signal to anchor content. Our method keeps the inherited cross-action reward and adds calibration on top, so content alignment is preserved while metric drift is separately penalized. We expect our method to beat this baseline on both relative consistency and metric drift, confirming the two reward terms are complementary rather than redundant.

**vs. Naive autoregressive + VRAG** — On a case where the model revisits a corridor after extended exploration, naive autoregressive generation with retrieval-augmented conditioning produces compounding drift because retrieval conditions on appearance without any metric constraint, so retrieved context cannot correct scale or pose error. Our method instead applies a metric-consistency loss at pose-matched revisits that transports the earlier map by the known pose transform and normalizes by the externally grounded anchor, penalizing deviation. We expect a clear advantage concentrated on long-horizon repeated-loop revisits, with smaller differences on first-visit frames where no correspondence exists.

**vs. MetriCal without Umeyama calibration term** — On a case where the agent revisits a room after a long loop, removing the Umeyama residual leaves only the inherited relative consistency rewards, so the stored map can drift in scale and rotation while remaining pairwise consistent. We expect full MetriCal to reduce scale-and-pose drift relative to this ablation specifically on pose-matched revisits, with no difference on non-revisit frames, isolating the calibration residual contribution.

**vs. MetriCal with multiplicative reward combination** — On a case where a branch is both relatively inconsistent and metrically drifted, the additive reward sums the two terms, potentially masking one failure mode; the multiplicative combination forces both terms to be non-zero for a non-zero reward. We expect the multiplicative variant to be more sensitive to joint failures but potentially less stable under PPO; if the additive combination is separable, the two should match on the primary metric, and any gap quantifies the non-cancellation assumption.

**vs. MetriCal with constrained (Lagrangian) reward combination** — On the same joint-failure case, the Lagrangian variant treats one term as a constraint and the other as the objective, explicitly testing whether the additive sum reflects neither failure mode alone. We expect the constrained variant to match or slightly underperform the additive variant on the primary metric if separability holds, and to outperform it on joint-failure subsets if separability fails.

**vs. MetriCal with anchor perturbation (sigma_a in {0, 0.5, 1, 2}% scale)** — On episodes with a perturbed externally grounded anchor, the calibration residual is computed against a noisy metric frame. We expect r_cal and L_metric to remain monotone in true drift up to a threshold sigma_a* (to be reported), beyond which the residual decouples from true drift and reflects anchor error; this quantifies the anchor-error sensitivity bound.

**vs. MetriCal with estimated poses from a SLAM front-end** — On episodes where ground-truth poses are replaced by SLAM-estimated poses, the external metric frame is imperfect. We expect graceful degradation: the calibration residual remains useful (positive gain over CohereWorld) but with reduced magnitude, and the gain shrinks as SLAM drift increases, testing the load-bearing assumption that the anchor is drift-free.

**vs. Controlled synthetic diagnostic with injected drift** — On synthetic episodes with known injected scale/pose drift, we expect r_cal and L_metric to be monotone in the injected drift magnitude, with correlation coefficients reported, and to decouple from true drift beyond correspondence-noise and pose-noise thresholds that we will report.

### What would falsify this idea

If the gain over CohereWorld is uniform across revisit and non-revisit subsets rather than concentrated on pose-matched revisits, the calibration term is not doing metric work and the central claim is wrong. Likewise, if the ablation without Umeyama alignment matches full MetriCal on scale-and-pose drift, the residual reward is redundant with inherited consistency training; and if the anchor-perturbation or SLAM-front-end ablations show the residual is gamed by joint map-pose drift (i.e., r_cal and L_metric are not monotone in true drift under anchor noise), the load-bearing assumption fails and the metric claim must be dropped.

## References

1. CohereWorld: Reinforcing Spatial and Long-Horizon Consistency in Interactive World Models
