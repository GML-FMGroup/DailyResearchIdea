# Ray-Depth-Reprojection Cycle Consistency for Joint World-Action Generation

## Motivation

Across world-model navigation work, action (camera motion) and appearance are coupled only inside a learned latent space, so geometric coherence is an empirical by-product rather than a structural property. WAMderer makes this concrete: its image-aligned camera-ray tokens, auxiliary depth branch, and geometry-guided residual consistency loss all interact through a shared spatiotemporal positional encoding, yet nothing forces the predicted rays, the predicted depth, and the generated image to agree geometrically — the 'residual consistency loss' is a soft penalty whose satisfaction is measured, not enforced. The same meta-level gap recurs elsewhere: NWM (E5) predicts future observations and plans by simulating them without any explicit geometric invariant tying action parameters to observation geometry, so 'coherent traversal' remains a benchmark score rather than a testable constraint.

## Key Insight

If camera-ray tokens are decoded into explicit per-pixel ray directions and the auxiliary depth map is warped along those same rays, then the generated image and its reprojected counterpart must agree up to a photometric residual — an algebraic identity that holds for any consistent geometry, so disagreement is a detectable violation rather than a latent-space artifact.

## Method

**What it is.** We introduce **RDRI (Ray-Depth-Reprojection Invariant)**, a differentiable layer inserted between WAMderer's joint generator and its losses. Inputs: the generator's camera-ray tokens $\mathbf{r}\in\mathbb{R}^{H\times W\times 6}$ (origin + direction per pixel), auxiliary depth $D\in\mathbb{R}^{H\times W}$, and generated observation $\hat{I}\in\mathbb{R}^{H\times W\times 3}$. Outputs: a reprojection-consistency scalar $\mathcal{L}_{\text{rdri}}$, a decoded camera pose $\hat{T}$, and a per-pixel validity mask $M$.

**Load-bearing assumption (stated explicitly).** RDRI assumes that the generator's predicted per-pixel ray directions $d(u,v)$ and auxiliary depth $D(u,v)$ are accurate enough that a closed-form Umeyama fit on back-projected points $X=o+D\cdot d$ recovers a camera pose $\hat{T}$ that is a faithful estimate of the true inter-frame rigid motion. If this assumption fails, $\mathcal{L}_{\text{rdri}}$ and $\mathcal{L}_{\text{action}}$ reflect the generator's own ray/depth estimation error rather than genuine geometric incoherence. To keep this assumption testable rather than asserted, we anchor the geometry to an external, non-learned signal during a calibration phase (Phase 0 below) and add a non-degeneracy constraint (minimum parallax / depth-variance floor) plus a scale-consistency term so the residual cannot be minimized by collapsing depth or rays.

**How it works.**
```pseudocode
# Phase 0: external geometry anchor (calibration, non-learned)
#   For a calibration set of 512 frame pairs from CARLA, supply d_ext and D_ext
#   from an off-the-shelf estimator (monocular depth: MiDaS; flow: RAFT).
#   Fit T_hat_ext = umeyama(X_ext_t, X_ext_{t+1}) with X_ext = o + D_ext * d_ext.
#   Record residual distribution R_ext = |I_t - warp(I_{t+1}; T_hat_ext)|.
#   This anchors the scale of "what a faithful T_hat looks like" and is used
#   only to calibrate thresholds; it is NOT a training loss.

# Phase 1: decode geometry from shared features (single parameterization)
(r, D, I_hat) = Generator(z)                  # r: ray tokens, D: depth, I_hat: image
rays = decode_rays(r)                          # unit directions d(u,v) + origins o(u,v)
X = o + D * d                                  # back-project each pixel to 3D point

# Phase 1b: explicit correspondence before Procrustes (replaces identity matching)
#   Compute forward-backward flow F_{t->t+1} with RAFT (frozen, off-the-shelf)
#   on (I_hat_t, I_hat_{t+1}); keep pixels with forward-backward consistency
#   error < 1.0 px. This yields matched pixel pairs (u,v)_t <-> (u',v')_{t+1}.
#   Umeyama is fit on these matched pairs, not on identity (u,v)<->(u,v).

# Phase 2: rigid warp between consecutive predicted frames
T_hat = umeyama(X_t[matched], X_{t+1}[matched])   # closed-form Procrustes on matched pixels
X' = T_hat^{-1} @ X_{t+1}                      # warp frame t+1 points into frame t
(u', v') = project(X', K)                      # K: known intrinsics
I_warp = grid_sample(I_hat_{t+1}, (u', v'))    # differentiable image warp

# Phase 2b: non-degeneracy constraint (prevents collapse to zero depth / identity motion)
#   parallax_floor: require median |T_hat translation| >= 0.02 m (CARLA scale)
#   depth_var_floor: require Var(D) >= 0.01 m^2 over the matched set
#   scale_consistency: || log(median(D_t / warp(D_{t+1}))) ||_1  (penalizes scale drift)
#   These enter L_total as L_degen = relu(parallax_floor - |t_hat|) + relu(depth_var_floor - Var(D))
#   and L_scale = || log(median(D_t / warp(D_{t+1}))) ||_1.

# Phase 3: hard cycle-consistency residual (both directions)
M = visibility_mask(D_t, D_{t+1}, u', v')      # occluded / out-of-frame pixels masked
L_rdri = mean( M * |I_hat_t - I_warp| ) + mean( M * |D_t - warp(D_{t+1})| )

# Phase 4: bind action head to the same geometry
L_action = ||T_hat - T_pred||_F                # T_pred from the action head
L_total  = L_gen + lambda_rdri * L_rdri + lambda_act * L_action
           + lambda_degen * L_degen + lambda_scale * L_scale
# lambda_rdri=1.0, lambda_act=0.5, lambda_degen=0.1, lambda_scale=0.1
```
The key structural commitment: $T_{\text{pred}}$ (the action head's camera motion) and $\hat{T}$ (the pose recovered from rays+depth) are *the same variable* in two parameterizations, so $\mathcal{L}_{\text{action}}$ is not a soft consistency hint but an equality constraint on a shared geometric quantity. The mask $M$ uses forward-backward depth warping to exclude occlusions; we commit to a fixed 1-pixel occlusion tolerance rather than a learned mask. The correspondence step (Phase 1b) uses frozen RAFT flow with a 1.0-px forward-backward consistency threshold; the non-degeneracy and scale terms (Phase 2b) are active from step 0 with the stated floors.

**Why this design.** We chose a *closed-form Procrustes/Umeyama* pose recovery over a learned pose regressor because the algebraic identity $X' = T^{-1}X$ is exact for rigid scenes, so any residual is attributable to geometry rather than to regressor capacity — accepting the cost that non-rigid or degenerate (planar, low-parallax) scenes will inflate the residual. We chose a *bidirectional* image+depth residual over image-only photometric loss because depth warping catches geometry errors that happen to be photometrically benign (e.g., textureless walls) — accepting the cost of doubling the warp computation. We chose to *share the ray token parameterization* between the action head and the depth branch rather than keep them as separate latent encodings because a shared parameterization makes $\mathcal{L}_{\text{action}}$ a genuine equality constraint rather than a soft regularizer — accepting the cost that a failure in ray decoding now propagates to both heads. We chose to *anchor the Umeyama fit to external flow correspondences and to add non-degeneracy/scale floors* rather than trust identity matching and unconstrained depth, because the self-referential loop (rays and depth are both generator outputs) otherwise admits degenerate minima (zero depth, identity motion) documented in unsupervised depth-pose learning — accepting the cost of a frozen RAFT forward pass and two extra loss terms. A domain expert would not describe this as a variant of WAMderer's geometry-guided residual consistency loss, because that loss penalizes *latent* disagreement under a learned encoding, whereas RDRI penalizes disagreement under a *closed-form, invertible* geometric map — the matched prior method (WAMderer) has no invertible map to be consistent with.

**Why it measures what we claim.** The reprojection residual $\mathcal{L}_{\text{rdri}}$ measures *geometric coherence between action and observation* because the Umeyama warp is an exact rigid-motion inverse, so a zero residual implies the predicted rays, depth, and image are mutually consistent under a single rigid transform; this assumption fails when the scene contains independently moving objects or when depth is systematically biased, in which case $\mathcal{L}_{\text{rdri}}$ reflects unmodeled non-rigidity rather than incoherence of the generated traversal. The action-consistency term $\mathcal{L}_{\text{action}}$ measures *action-observation binding* because $T_{\text{pred}}$ and $\hat{T}$ share the ray-token parameterization, so equality of the two is equivalent to the action head and the geometry branch agreeing on one camera motion; this assumption fails when the ray decoder is underdetermined (e.g., pure rotation with no depth variation), in which case the term reflects decoder ambiguity rather than true binding. The visibility mask $M$ measures *which residuals are geometrically meaningful* because forward-backward depth warping identifies pixels that are observable in both frames; this assumption fails at depth discontinuities, where the mask may admit a small number of spurious residuals that reflect boundary aliasing rather than geometric error. The non-degeneracy terms $\mathcal{L}_{\text{degen}}$ and $\mathcal{L}_{\text{scale}}$ measure *whether the residual is being minimized by a degenerate solution* because they penalize collapsed depth variance, near-zero parallax, and scale drift; this assumption fails when the floors are set too tight for legitimate low-parallax segments, in which case they reflect over-constraint rather than degeneracy.

## Contribution

(1) RDRI, a differentiable ray-depth-reprojection invariant layer that converts WAMderer's soft latent residual penalty into a hard, closed-form cycle-consistency constraint binding camera-motion parameters to observation geometry through a shared ray-token parameterization. (2) A design principle: when action and appearance are generated jointly, coherence should be enforced through an invertible geometric map (Umeyama warp) rather than a learned latent penalty, because invertibility makes violations detectable rather than merely penalized. (3) A masked bidirectional image+depth residual that excludes occlusions via forward-backward depth warping, providing a per-pixel attribution of coherence failures to geometry versus appearance.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | CARLA traversal dataset (aligned RGB, depth, poses) | Matches WAMderer's grounding; gives exact rigid-motion ground truth |
| Primary metric | Video-action coherence: predicted trajectory vs. motion recovered from generated video | Directly probes the action-observation binding claim |
| Secondary metric | Goal-reaching rate (success %) on held-out CARLA navigation episodes | Measures the navigation task the topic targets, not only trajectory coherence |
| Baseline | WAMderer (geometry-guided residual consistency loss) | Tests whether closed-form invertible map beats latent consistency |
| Baseline | WAMderer + same ray/depth/action inputs and parameter budget as RDRI (head-to-head ablation) | Isolates the invertibility of the map from extra supervision or capacity |
| Baseline | Image-only photometric reprojection variant | Tests whether depth warping adds value over pure photometric loss |
| Baseline | Learned pose regressor replacing Umeyama | Tests whether closed-form exactness, not extra capacity, drives gains |
| Ablation-of-ours | RDRI with unidirectional residual and no visibility mask | Isolates the contribution of bidirectional depth + occlusion masking |
| Ablation-of-ours | RDRI without Phase 1b flow correspondences (identity matching) | Tests whether explicit correspondence is necessary to avoid degenerate Umeyama fits |
| Ablation-of-ours | RDRI without Phase 2b non-degeneracy/scale floors | Tests whether the floors are what prevent collapse to zero depth / identity motion |
| Calibration | 512 CARLA frame pairs with external MiDaS depth + RAFT flow (Phase 0) | Anchors the residual scale and supplies the sensitivity curve for the rigidity assumption |

### Why this setup validates the claim

The central claim is that binding the action head and the geometry branch to a single closed-form invertible rigid map yields tighter action-observation coherence than latent consistency losses. The CARLA dataset is the right testbed because it provides exact camera poses and aligned depth, so the Umeyama-recovered pose $\hat{T}$ can be checked against ground truth rather than against a proxy. The WAMderer baseline tests the core sub-claim—that a closed-form invertible map beats WAMderer's learned-encoding residual—because both methods target the same coherence objective and differ only in the map's nature. The head-to-head WAMderer variant with identical ray/depth/action inputs and parameter budget isolates whether the invertibility of the map, rather than extra supervision or capacity, is the source of any gain. The learned-pose-regressor baseline isolates whether the closed-form exactness, rather than simply more parameters, produces the effect; if the regressor matches Umeyama, the design rationale collapses. The image-only photometric baseline tests the depth-warping sub-claim, and the two ablations (unidirectional/no-mask; no-flow-correspondence; no-degeneracy-floors) test the bidirectional-plus-occlusion and the anti-degeneracy sub-claims respectively. The primary metric—coherence between predicted trajectories and motion recovered from generated videos—is the right detector because it is exactly the quantity the shared-parameterization equality constraint is supposed to tighten; the secondary goal-reaching rate checks that any coherence gain survives into the navigation task. The Phase 0 calibration on 512 externally-estimated frame pairs supplies the sensitivity curve (residual inflation vs. injected depth bias and non-rigid motion) that grounds the 'zero residual implies consistency' claim in a measured relation rather than an assertion.

### Expected outcome and causal chain

**vs. WAMderer** — On a case where the generated traversal contains a viewpoint change over a textureless wall, the baseline produces a latent residual that stays small because its learned encoding can absorb the geometry error into the latent space, so its predicted trajectory drifts from the motion recovered from its own video. Our method instead penalizes disagreement under an invertible rigid map, so the same error surfaces as a large reprojection residual that the generator must correct, and we expect a noticeable coherence gap on textureless and low-parallax subsets but parity on richly textured scenes.

**vs. WAMderer + same ray/depth/action inputs and parameter budget** — On the same textureless and low-parallax subsets, if the head-to-head baseline closes the coherence gap, then the gain is attributable to extra supervision or capacity rather than to invertibility; we expect the gap to persist, with the largest differences on the subsets where the latent encoding can absorb geometry error, which would confirm that the closed-form invertible map—not the inputs—is the source.

**vs. Learned pose regressor** — On a case with a pure-rotation segment and little depth variation, the regressor baseline produces an underdetermined pose estimate that fits the photometric loss without matching the true camera motion, because a learned regressor has no algebraic constraint tying its output to the rays. Our method instead recovers $\hat{T}$ in closed form from rays plus depth, so the equality constraint to $T_{\text{pred}}$ is exact, and we expect the regressor to show inflated action-consistency error specifically on low-parallax segments while matching us elsewhere.

**vs. Image-only photometric variant** — On a case where a generated frame is geometrically wrong but photometrically benign (e.g., a flat wall shifted slightly), the image-only baseline produces a near-zero residual because photometric agreement does not require correct depth, so its depth predictions drift. Our method instead adds the bidirectional depth-warp residual, catching the geometry error, and we expect a clear depth-consistency gap on flat/textureless regions with parity on textured regions.

**vs. RDRI without flow correspondences (identity matching)** — On any segment with non-trivial camera motion, identity matching pairs pixels that do not correspond to the same scene point, so Umeyama fits a pose to mismatched points and the residual is dominated by correspondence error rather than geometry. Our method uses frozen RAFT forward-backward flow with a 1.0-px threshold, so the fit is on true correspondences; we expect the identity-matching ablation to show inflated $\mathcal{L}_{\text{rdri}}$ and degraded coherence on all moving segments, confirming that explicit correspondence is necessary.

**vs. RDRI without non-degeneracy/scale floors** — On low-parallax or planar segments, the unconstrained residual admits the degenerate minimum (collapsed depth, near-identity motion) documented in unsupervised depth-pose learning, so the residual goes to zero without improving true coherence. Our method adds the parallax floor (0.02 m), depth-variance floor (0.01 m²), and scale-consistency term; we expect the no-floor ablation to show near-zero training residual but poor ground-truth pose agreement and low goal-reaching rate, confirming that the floors prevent the degenerate solution.

### What would falsify this idea

If the RDRI gain in video-action coherence is uniform across textured, textureless, low-parallax, and non-rigid subsets rather than concentrated where the predicted failure modes (latent absorption, regressor underdetermination, photometric benignness) occur, then the mechanism we claim is not the cause of the improvement and the central claim is wrong. Additionally, if the Phase 0 sensitivity curve shows that $\mathcal{L}_{\text{rdri}}$ inflates under injected depth bias or non-rigid motion as much as under true geometric incoherence, then the residual cannot distinguish the two and the load-bearing assumption is falsified.

## References

1. WAMderer: Spatially Grounded World-Action Model for Coherent Traversals
