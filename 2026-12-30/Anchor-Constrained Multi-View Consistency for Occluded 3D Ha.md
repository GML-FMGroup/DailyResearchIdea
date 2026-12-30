# Anchor-Constrained Multi-View Consistency for Occluded 3D Hand Reconstruction

## Motivation

HandCrafter reconstructs 3D hand motion by decoding MANO parameters from multi-view diffusion representations, but its generated novel views are used as unconstrained evidence: no invariant ties the decoded MANO pose to the same geometry across synthesized viewpoints, so occlusion-induced spatial ambiguity can be absorbed into plausible-looking but mutually inconsistent hand poses. The same gap appears in UniHOPE, whose de-occlusion and occlusion-invariant feature learning improve robustness without establishing a verifiable consistency relation between generated evidence and the final hand pose. Structurally, this is a missing geometric constraint, not a missing module: the estimator treats synthesized views as independent observations while the 2D joint anchors that could couple them are used only for localization.

## Key Insight

When the sparse 2D joint anchors are shared across synthesized viewpoints, they define a single rigid camera-relative geometry that any valid MANO hypothesis must reproduce in every view, so cross-view agreement of decoded MANO parameters plus anchor reprojection is an observable invariant that separates geometrically consistent reconstructions from occlusion-plausible hallucinations.

## Method

**What it is.** Anchor-Consistent Multi-View Hand Reconstruction (ACMH) takes a monocular hand-object interaction video, its sparse 2D joint anchors, and the novel-view diffusion representations produced by a HandCrafter-style pipeline, and outputs MANO parameters (pose, shape, translation) that are jointly consistent across all synthesized viewpoints and reproject onto the anchors. It adds a differentiable bundle-adjustment refinement stage over per-view MANO decodes, driven by a cross-view parameter-consistency loss and an anchor reprojection loss.

**Load-bearing assumption (stated explicitly).** ACMH assumes that the sparse 2D joint anchors A_{t,k} are a single, view-independent, geometrically accurate observation of the same 3D hand, so that requiring one shared MANO hypothesis to reproject onto the identical anchor set in every synthesized viewpoint is a valid consistency invariant. This assumption is not guaranteed: the anchors are extracted from the single monocular input frame (2D projections in the original camera, not multi-view observations), and under hand-object occlusion they are the least reliable signal. ACMH therefore does not impose the anchors uniformly: it uses a per-view, per-joint uncertainty-weighted anchor term whose weights are estimated from occlusion/visibility, and it adds an explicit anchor-consistency check that down-weights or discards synthesized views whose reprojected anchors disagree with the input-view anchors beyond a calibrated threshold. Camera refinement is made adaptive so that systematic warp-pose error is absorbed by camera uncertainty rather than by hand pose.

**How it works.**

```pseudocode
INPUT: monocular video V, sparse 2D joint anchors A = {(u_{t,k}, v_{t,k})}
       for frames t and joints k, K synthesized novel views
       with diffusion representations {F_t^v}_{v=1..K}

# Phase 1: per-view MANO decoding (inherited crop-free estimator)
for each frame t and view v in 1..K:
    theta_t^v, beta_t^v, T_t^v = Decoder(F_t^v, A_t)      # MANO params per view

# Phase 2: cross-view consistency loss (parameter space)
L_cons = sum_{t, v<w} || theta_t^v - theta_t^w ||_2^2
         + || beta_t^v - beta_t^w ||_2^2
         + || T_t^v - T_t^w ||_2^2

# Phase 3: differentiable bundle adjustment over shared MANO + per-view cameras
Initialize shared (theta_t, beta_t, T_t) = mean_v(theta_t^v, beta_t^v, T_t^v)
Initialize per-view camera extrinsics R_v, t_v from the geometry
foundation model's novel-view warp poses (frozen, refined within an adaptive band)

# Adaptive camera-refinement band: per-view uncertainty prior sigma_v estimated
# from the geometry foundation model's warp-pose confidence; band_v = clip(5 deg * (sigma_v / sigma_0), 2 deg, 15 deg)
# Anchor-consistency check: for each view v, compute mean reprojection disagreement
# d_v = mean_k || pi(R_v * X_{t,k} + t_v) - A_{t,k} ||; if d_v > tau_anchor (calibrated on a held-out set, tau_anchor = 8 px),
# down-weight view v by w_v = exp(-d_v / tau_anchor) (or discard if w_v < 0.1)

for iter in 1..N_ba (N_ba = 20, Adam lr = 1e-3):
    for each frame t, view v, joint k:
        X_{t,k} = MANO_forward(theta_t, beta_t, T_t)[k]   # 3D joint
        p_{t,k}^v = pi(R_v * X_{t,k} + t_v)              # projection
        r_{t,k}^v = p_{t,k}^v - A_{t,k}                  # reprojection residual
    # per-view, per-joint uncertainty weight from occlusion/visibility
    # u_{t,k}^v = predicted visibility (or diffusion-view confidence), clipped to [0.1, 1.0]
    L_anchor = sum_{t,v,k} w_v * u_{t,k}^v * robust_huber(r_{t,k}^v, delta=5px)
    L_ba = L_anchor + lambda_cons * cross_view_param_consistency(theta_t, beta_t, T_t)
           # lambda_cons = 0.1, cross_view_param_consistency = sum_{v<w} ||theta_t - theta_t^{v}||^2
    backprop L_ba into (theta_t, beta_t, T_t) and (R_v, t_v)

OUTPUT: shared MANO parameters (theta_t, beta_t, T_t) per frame,
        refined per-view cameras, and per-view residual map
```

**Why this design.** We chose parameter-space cross-view consistency over image-space photometric consistency because synthesized novel views are diffusion-completed and therefore photometrically unreliable under occlusion, accepting the cost that parameter-space agreement cannot correct a shared bias present in all views. We chose differentiable bundle adjustment over a single feed-forward consistency head because the anchor reprojection residual is a direct geometric observable rather than a learned proxy, accepting the cost of a 20-iteration test-time optimization per clip. We chose to refine the frozen geometry-foundation-model camera poses within a tight adaptive band rather than optimizing them freely, because free camera optimization can absorb hand-pose error into camera motion and collapse the invariant, accepting the cost that large warp-pose errors remain uncorrected. We chose per-view, per-joint uncertainty weighting and an anchor-consistency check because the anchors are single-view 2D observations that are least reliable under hand-object occlusion, accepting the cost that views with genuine but low-confidence anchors may be down-weighted. A domain expert would not describe this as HandCrafter plus a loss: HandCrafter's contribution is crop-free decoding from diffusion representations with anchors used only for localization, whereas ACMH introduces a joint estimation problem in which the anchors constrain a shared MANO hypothesis and per-view cameras simultaneously, producing a residual that is diagnostic of geometric inconsistency rather than a training regularizer.

**Why it measures what we claim.** The cross-view parameter discrepancy `||theta_t^v - theta_t^w||^2` measures geometric consistency of the recovered hand because the assumption that all synthesized views depict the same rigid hand at the same frame makes identical MANO parameters the correct solution; this assumption fails when the diffusion model hallucinates a different hand articulation in a heavily occluded view, in which case the quantity reflects diffusion hallucination rather than true pose ambiguity. The Huber anchor reprojection residual `r_{t,k}^v` measures anchor-constrained geometric faithfulness because the assumption that the sparse 2D anchors are accurate to within the Huber delta makes a zero residual equivalent to a geometrically valid projection; this assumption fails when anchors are noisy or mislabeled under occlusion, in which case the residual reflects anchor noise rather than pose error. The uncertainty weights `u_{t,k}^v` and the anchor-consistency weight `w_v` measure the reliability of the anchor signal because the assumption that predicted visibility/confidence and the calibrated disagreement threshold `tau_anchor` track anchor quality makes down-weighting equivalent to excluding unreliable observations; this assumption fails when the visibility predictor is miscalibrated, in which case the weights reflect predictor bias rather than anchor noise. The bundle-adjustment objective `L_ba` measures the motivation-level property of a geometrically self-consistent 3D hand estimator because the assumption that the shared MANO hypothesis and per-view cameras are the only free variables coupling the views makes minimizing `L_ba` equivalent to enforcing a verifiable consistency invariant; this assumption fails when the geometry foundation model's warp poses are systematically wrong beyond the adaptive band, in which case the objective reflects camera-pose error rather than hand-pose inconsistency.

## Contribution

(1) Anchor-Consistent Multi-View Hand Reconstruction (ACMH), a differentiable bundle-adjustment refinement stage that couples a shared MANO hypothesis with per-view cameras through sparse 2D joint anchors and a cross-view parameter-consistency loss, converting multi-view diffusion evidence into a geometrically constrained 3D hand estimator. (2) A design principle: cross-view consistency in MANO parameter space plus anchor reprojection residuals provides an observable geometric invariant that is diagnostic of diffusion hallucination under occlusion, in contrast to unconstrained decoding from diffusion representations. (3) A per-view residual map produced by the bundle-adjustment stage that localizes which synthesized viewpoints and joints violate the consistency invariant.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | Hand-object interaction videos with sparse 2D joint anchors (e.g., HInt-Ego4D, FreiHand, and a synthetic multi-view set with known cameras) | Matches occlusion-heavy multi-view reconstruction claim |
| Primary metric | PA-MPJPE on occluded hand-object frames | Directly measures 3D pose error under the target condition |
| Baseline | HandCrafter | Tests whether cross-view bundle adjustment improves over feed-forward decoding |
| Baseline | Per-view MANO decode averaged across views | Tests whether optimization beats naive parameter averaging |
| Baseline | Anchor-only single-view refinement | Tests whether multi-view consistency adds value beyond anchors |
| Ablation-of-ours | ACMH without cross-view parameter consistency | Isolates the contribution of the consistency term |
| Ablation-of-ours | ACMH without uncertainty weighting / anchor-consistency check | Isolates the contribution of the load-bearing-assumption repair |
| Diagnostic | Per-view residual map and anchor-disagreement score d_v | Separates anchor-noise residuals from pose-inconsistency residuals |

### Why this setup validates the claim

The central claim is that jointly optimizing a shared MANO hypothesis and per-view cameras against sparse anchors yields more geometrically faithful 3D hand pose than decoding each synthesized view independently. HandCrafter tests the feed-forward baseline that ACMH extends, so any gain isolates the bundle-adjustment stage rather than the diffusion prior. Naive per-view averaging tests whether the improvement comes from optimization at all rather than merely ensembling views, and anchor-only single-view refinement tests whether cross-view coupling contributes beyond anchor reprojection. The ablation without the consistency term separates the two mechanisms in the objective, while the ablation without uncertainty weighting and the anchor-consistency check tests whether the load-bearing assumption (view-independent, accurate anchors) is doing the work. The synthetic multi-view set with known cameras and controlled hallucination provides a controlled check that the consistency residual correlates with true pose error and that the adaptive camera band is sufficient. PA-MPJPE on occluded hand-object frames is the right metric because the predicted benefit is geometric correction under occlusion, where anchor and multi-view constraints should most strongly reduce depth and articulation error.

### Expected outcome and causal chain

**vs. HandCrafter** — On a frame where the hand is heavily occluded by a held object, HandCrafter decodes each diffusion view independently and can produce inconsistent MANO articulations across views because it has no mechanism coupling them. Our method instead optimizes a single shared MANO hypothesis against anchors and per-view cameras, so inconsistent per-view decodes are pulled toward a geometrically valid consensus. We expect a noticeable PA-MPJPE gap concentrated on occluded hand-object frames, with parity on unoccluded frames.

**vs. Per-view MANO decode averaged across views** — On a case where one synthesized view hallucinates a different finger articulation, averaging parameters produces a blended pose that satisfies neither the anchors nor the true geometry because averaging is not anchor-constrained. Our method instead uses anchor reprojection residuals to down-weight inconsistent views through the shared optimization. We expect lower error than averaging specifically on frames with high cross-view disagreement, and similar error when views already agree.

**vs. Anchor-only single-view refinement** — On a case where anchors are sparse and depth is ambiguous, single-view refinement can fit the anchors with a wrong 3D pose because one camera view cannot resolve the ambiguity. Our method instead couples multiple synthesized viewpoints through shared MANO parameters and refined cameras, constraining depth and articulation jointly. We expect the largest gain on sparse-anchor, occluded frames, with smaller differences when anchors are dense.

**vs. ACMH without uncertainty weighting / anchor-consistency check** — On a frame where anchors are noisy or mislabeled under occlusion, the unweighted variant fits the noisy anchors and can improve anchor reprojection residuals without improving PA-MPJPE. Our method instead down-weights low-visibility joints and views whose anchors disagree beyond the calibrated threshold, so we expect the weighted variant to improve PA-MPJPE specifically on high-anchor-noise frames and to show a lower anchor-noise-driven residual component in the per-view residual map.

### What would falsify this idea

If ACMH's gain over HandCrafter and naive averaging is uniform across occluded and unoccluded subsets rather than concentrated where cross-view inconsistency is high, or if removing the consistency term changes nothing, then the claimed multi-view geometric coupling is not the causal mechanism. A second falsifying pattern is if ACMH improves anchor reprojection residuals but not PA-MPJPE, indicating it fits noisy anchors rather than recovering truer 3D pose; a third is if the uncertainty-weighted variant does not reduce the anchor-noise-driven residual component on high-anchor-noise frames.

## References

1. HandCrafter: Monocular 3D Hand Motion Reconstruction with Multi-View Video Diffusion Priors
