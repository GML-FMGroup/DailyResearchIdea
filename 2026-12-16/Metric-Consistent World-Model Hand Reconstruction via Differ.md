# Metric-Consistent World-Model Hand Reconstruction via Differentiable Camera-Hand Residuals

## Motivation

Existing egocentric hand pose pipelines either chain independent detectors, SLAM, and infillers—as in Anneal's prior multi-model pipeline—or rely on a single-forward world-model annotator such as Anneal whose implicit infilling provides no verifiable metric constraint between regressed hand skeletons and camera trajectory under occlusion or out-of-frustum motion. HaWoR decouples camera-space hand reconstruction from adaptive egocentric SLAM and adds a motion infiller, but its world-frame consistency is never enforced as a differentiable invariant against the hand predictions themselves. The structural root cause is that hand motion and camera trajectory are produced by separate or unconstrained heads, so no residual exists that can detect or correct metric drift when hands leave the frustum.

## Key Insight

A differentiable camera-hand metric consistency residual—computed by projecting regressed hand joints through the predicted camera trajectory and intrinsics and comparing against observed or temporally inferred hand evidence—turns Anneal's implicit world-model infilling into an explicit, optimizable invariant that exposes and corrects world-frame drift under occlusion without reintroducing a separate SLAM/infiller pipeline.

## Method

**What it is.** MCHC-Anneal (Metric-Consistent Hand-Camera Anneal) augments Anneal's single-forward world-model annotator with a differentiable hand-camera metric consistency residual and a lightweight test-time refinement step. Inputs are an egocentric RGB clip (monocular or synchronized stereo) and camera intrinsics; outputs are bimanual 3D hand skeletons in world coordinates, metric head-camera trajectory, and an action-language readout, all produced in one forward pass followed by optional refinement.

**Load-bearing assumption (stated explicitly).** The projection residual `r_vis(t)` is treated as a hand-side metric-consistency signal under the assumption that the predicted camera trajectory `C_world` and intrinsics `K` are accurate enough that any residual between projected hand joints and 2D hand evidence is attributable to hand-side world-frame drift rather than to camera-pose error. This assumption is not free: it fails when camera pose drifts, in which case `r_vis` reflects camera error rather than hand error. To make the assumption checkable rather than silent, the residual is computed with an evidence-derived observability weight (not a predicted-frustum mask) and is paired with a camera-trajectory consistency term that exposes camera-side error separately; the test-time refinement is explicitly restricted to hand-side correction, so any camera-side error that survives is reported as a residual diagnostic rather than absorbed into the hands.

**How it works.**

```pseudocode
# One-pass Anneal forward (inherited)
inputs: clip X [T,H,W,3], intrinsics K
H_cam, C_world, L = Anneal(X, K)          # hand joints in camera frame, camera poses, language
H_world = C_world ∘ H_cam                 # lift hands to world frame

# Differentiable metric consistency residual
for t in 1..T:
    # Evidence-derived observability weight (replaces predicted-frustum mask)
    # w_obs(t) = 2D keypoint confidence from the 2D hand evidence, in [0,1],
    #            zeroed when no 2D evidence exists at frame t
    u_obs, w_obs = detected_2d_hand_keypoints(X_t)   # or Anneal's implicit 2D evidence
    u_pred = project(K, C_world_t, H_world_t)
    r_vis(t) = w_obs(t) * ||u_pred - u_obs||^2        # weighted, not hard-gated
    r_kin(t) = ||H_world_t - (C_world_t ∘ H_cam_t)||^2   # lift consistency
    r_temp(t) = ||H_world_t - interp(H_world_{t-1}, H_world_{t+1})||^2  # temporal smoothness
    # Camera-trajectory consistency term (exposes camera-side error separately)
    # r_cam(t) = epipolar residual of static scene structure across consecutive frames
    r_cam(t) = epipolar_residual(X_t, X_{t+1}, C_world_t, C_world_{t+1}, K)
L_cons = mean_t [ r_vis(t) + lambda_kin r_kin(t) + lambda_temp r_temp(t) + lambda_cam r_cam(t) ]
# lambda_kin = 1.0, lambda_temp = 0.1, lambda_cam = 0.5

# Training: add L_cons to Anneal's regression loss with weight lambda_cons = 0.1
# Test-time refinement (TTR): optimize only a low-rank hand correction delta_H
# (rank r = 8, applied to the hand-joint output layer; C_world and the 15.2B backbone frozen)
# for K_ref = 5 gradient steps on L_cons + lambda_prior ||delta_H||^2 (lambda_prior = 1e-3),
# step size eta = 0.01, early stop if residual < tau = 1e-3.
# Because C_world is frozen, r_cam(t) is reported as a diagnostic: if r_cam stays high
# while r_vis is driven to zero, the residual is being absorbed by the hands and the
# camera-side error is flagged rather than hidden.
```

**Why this design.** We chose to add the consistency residual as a differentiable loss term during Anneal adaptation rather than as a post-hoc filter because a post-hoc filter cannot propagate gradient into the hand and camera heads, accepting the cost that training requires differentiable projection and keypoint evidence. We chose to freeze the 15.2B backbone and refine only a low-rank hand correction at test time rather than fine-tuning the full world model because full fine-tuning would destroy the amortized 6.7 s/clip inference budget and the pretrained world prior, accepting the cost that refinement can only correct hand-side drift and not camera-trajectory error. We chose an evidence-derived observability weight (2D keypoint confidence) rather than a predicted-frustum mask because a frustum mask derived from a drifting camera pose is self-masking and can silence genuine drift, accepting the cost that low-confidence 2D evidence down-weights the residual even when the hand is genuinely visible. We chose temporal interpolation residuals over a learned infiller network (as in HaWoR) because interpolation is a closed-form, differentiable constraint that requires no extra parameters and directly penalizes the dropout regimes where Anneal's implicit infilling is unverified, accepting the cost that fast non-linear hand motion can be over-smoothed. We added the epipolar camera-trajectory term `r_cam` because without it the residual is degenerate: a wrong hand-camera pair can drive `r_vis` to zero, so `r_cam` provides the identifiability signal that attributes error to the camera head rather than dumping it into the hands. A domain expert would not describe this as a variant of HaWoR's separate SLAM-plus-infiller pipeline or of Anneal alone, because the mechanism couples the hand and camera heads through a single differentiable geometric residual that neither system computes.

**Why it measures what we claim.** The projection residual `r_vis(t)` measures world-frame metric consistency between regressed hand skeletons and the predicted camera trajectory because it assumes the camera intrinsics and pose are correct and that 2D hand evidence is a faithful projection of the true 3D hand; this assumption fails when camera pose drifts or 2D evidence is noisy, in which case the residual reflects camera error rather than hand metric error. The lift consistency `r_kin(t)` measures whether the world-frame hand output is geometrically consistent with the camera-frame hand output and camera pose because it assumes the composition `C_world ∘ H_cam` is the correct world-frame lift; this assumption fails when the camera-frame hand estimate is itself biased, in which case the residual is near zero despite a wrong world hand. The temporal residual `r_temp(t)` measures occlusion robustness because it assumes hand motion is locally smooth across dropout frames; this assumption fails during fast ballistic motion, in which case the residual penalizes correct motion instead of drift. The observability weight `w_obs(t)` measures whether a consistency constraint is observable because it assumes 2D keypoint confidence reflects whether the hand is actually observed; this assumption fails when a confident 2D detector hallucinates a hand under occlusion, in which case the weight up-weights a spurious residual. The camera-trajectory term `r_cam(t)` measures camera-side consistency because it assumes static scene structure obeys the epipolar constraint under the predicted camera poses; this assumption fails in dynamic scenes, in which case `r_cam` reflects scene motion rather than camera drift.

## Contribution

["A differentiable hand-camera metric consistency residual and visibility-gated consistency loss that can be added to Anneal's single-forward world-model annotator without reintroducing a separate SLAM or infiller pipeline.", 'A lightweight test-time refinement procedure that optimizes only a low-rank hand correction against the consistency residual while freezing the world-model backbone and camera trajectory, preserving amortized inference cost.', 'A design principle that explicit geometric residuals over implicit world-model infilling provide verifiable world-frame consistency under occlusion and out-of-frustum motion.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Egocentric clip benchmark with world-frame hand GT | Provides world-frame hand and camera supervision |
| Primary metric | World-frame hand position error (MPJPE) | Directly measures the claimed metric-consistent output |
| Secondary metric | Camera-trajectory ATE and `r_cam` diagnostic | Separates camera-side error from hand-side error |
| Baseline | Anneal (single-forward world model) | Tests whether consistency residual adds value over inherited model |
| Baseline | HaWoR (SLAM plus motion infiller) | Tests against separate camera-trajectory and infilling pipeline |
| Baseline | EgoAllo (body-conditioned hand estimation) | Tests against body-constraint approach to world-frame hands |
| Baseline | Naive reprojection-loss variant (same backbone, unweighted `r_vis` only) | Tests whether the coupled residual differs from standard reprojection training |
| Ablation-of-ours | MCHC-Anneal without test-time refinement | Isolates the contribution of low-rank hand correction |
| Ablation-of-ours | MCHC-Anneal with predicted-frustum mask instead of `w_obs` | Isolates the observability-weight choice |
| Ablation-of-ours | MCHC-Anneal without `r_cam` | Isolates the camera-identifiability term |
| Diagnostic | Synthetic clip with known GT camera and hand trajectories, controlled drift injected into camera pose only vs. hand only | Measures residual sensitivity to each error source separately |

### Why this setup validates the claim

The central claim is that coupling the hand and camera heads through a differentiable geometric residual yields more metrically consistent world-frame hand estimates than either a single-forward world model (Anneal) or a decoupled SLAM-plus-infiller pipeline (HaWoR), and that a low-rank test-time refinement can correct residual hand-side drift without retraining the 15.2B backbone. Anneal is the right primary baseline because it shares our inherited one-pass architecture, so any gain over it must come from the consistency residual and refinement rather than from the backbone or input modality. HaWoR tests the specific sub-claim that a joint differentiable residual is preferable to separate camera-trajectory estimation and motion infilling, while EgoAllo tests whether body-derived kinematic constraints already supply the metric consistency we claim to add. The naive reprojection-loss variant is the mechanism-level control: if our coupled residual (with `w_obs` and `r_cam`) matches an unweighted `r_vis`-only loss, the coupling claim is not supported. The two ablations isolate the observability weight and the camera-identifiability term, and the synthetic drift diagnostic directly tests the load-bearing assumption by perturbing camera pose and hand pose independently and measuring how `r_vis` and `r_cam` respond. World-frame hand position error is the correct primary metric because the claim is explicitly about world coordinates, not camera-frame reconstruction; a method could improve camera-frame accuracy while worsening the lifted world-frame output, and only a world-frame metric detects that. The falsifiable logic is therefore: if the residual genuinely couples hand and camera heads, gains should appear specifically on clips where camera motion and hand visibility interact, not uniformly everywhere.

### Expected outcome and causal chain

**vs. Anneal** — On a clip where the wearer turns quickly while both hands are near the frustum edge, Anneal's single forward pass produces a camera-frame hand estimate and a camera trajectory that are individually plausible but mutually inconsistent, so the lifted world-frame hand drifts because no term ever compares the two heads. Our method instead adds a differentiable projection residual and a lift-consistency residual during adaptation, forcing the hand head to move toward the trajectory implied by the camera head, and the low-rank test-time correction absorbs residual hand-side bias. We expect a noticeable world-frame error reduction concentrated on high-camera-motion and near-boundary clips, with near-parity on static, fully visible clips.

**vs. HaWoR** — On an occlusion segment where a hand leaves the view frustum mid-motion, HaWoR first estimates camera trajectory with SLAM and then fills missing hand frames with a separate infiller network, so errors in the two stages do not see each other and the infilled trajectory can be metrically inconsistent with the recovered camera path. Our method instead penalizes temporal and lift consistency inside one differentiable objective, so the filled hand motion is pulled toward the camera-consistent world position rather than a free-standing interpolation. We expect the largest gap on occlusion-heavy clips and near-parity where hands stay visible throughout.

**vs. EgoAllo** — On a clip with fast bimanual manipulation where body pose is ambiguous, EgoAllo's body-derived kinematic constraints can reduce world-frame hand error but cannot correct a camera-trajectory bias, because its hand estimate is conditioned on body rather than coupled to the camera head through a projection residual. Our method instead ties hand and camera heads together directly, so camera-side drift is penalized through the same residual that constrains the hands. We expect a modest but consistent advantage on fast-motion clips and parity on slow, body-dominated motion, with the ablation showing that removing refinement erases part of the gain.

**vs. naive reprojection-loss variant** — On the same high-camera-motion clips, the unweighted `r_vis`-only variant can drive the residual to zero by absorbing camera-side error into the hand correction, producing a near-zero residual with a wrong world-frame hand. Our method's evidence-derived `w_obs` and `r_cam` term expose that absorption, so we expect the coupled residual to show lower world-frame MPJPE and a lower `r_cam` diagnostic on those clips, with near-parity on static clips.

**Synthetic drift diagnostic** — When camera pose is perturbed independently, `r_cam` should rise while `r_vis` rises only in proportion to the perturbation; when hand pose is perturbed independently, `r_vis` should rise while `r_cam` stays flat. If both residuals respond identically to both perturbations, the residual is not identifiable and the load-bearing assumption is not supported.

### What would falsify this idea

If the world-frame error gain over Anneal is uniform across static, fully visible clips and high-camera-motion or occlusion clips alike, rather than concentrated where the predicted hand-camera inconsistency occurs, then the residual is not measuring the claimed coupling and the central claim is wrong. Likewise, if removing the test-time refinement leaves performance unchanged, the refinement mechanism is not contributing as claimed, and if the synthetic drift diagnostic shows `r_vis` and `r_cam` responding identically to camera and hand perturbations, the residual is not identifiable.

## References

1. Anneal: Hand Pose, Camera Trajectory, and Action Language from a Single World Model for Egocentric Video
