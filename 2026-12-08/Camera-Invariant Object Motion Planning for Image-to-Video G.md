# Camera-Invariant Object Motion Planning for Image-to-Video Generation

## Motivation

Image-to-video models such as MoPlan (arxiv:2612.10531) explicitly plan which object moves and where, but the plan is expressed in first-frame pixel coordinates under an implicit static-camera assumption, so object displacement and camera egomotion are confounded in a single coordinate system. The abstract reports 'Entanglement, coupling camera and object motion' as one of three recurring I2V failure modes across five open-source models, meaning the planner's representation itself cannot separate the two signals it is supposed to control. Because the plan is anchored to the first frame's pixel grid, a plan learned for one viewpoint is not transferable and cannot be verified as identifying object motion independently of camera motion.

## Key Insight

Expressing per-object trajectories in a canonical camera-relative frame whose transform is predicted by a separate, explicitly supervised camera-motion decoder makes object displacement and camera egomotion identifiable from each other by construction, since the pixel-space observation is exactly the composition of the two and the camera decoder is anchored to geometric supervision rather than learned independence.

## Method

**What it is.** CAMPLAN (Camera-Anchored Motion Planner) is a Stage-1 motion planner for I2V generation that outputs two disentangled quantities from a first frame I0 and text prompt T: (a) a camera egomotion trajectory Ĉ ∈ R^{H×6} (per-timestep rotation+translation increments over horizon H=4s at 8 fps, H=32 steps), and (b) a set of per-object camera-relative trajectories Ô_k ∈ R^{H×3} in a canonical object-centric frame. The composition Ĉ ⊕ Ô recovers first-frame pixel trajectories, which Stage 2/3 of MoPlan-style fine-tuning can consume unchanged.

**Load-bearing assumption (stated explicitly).** The method assumes that a camera-egomotion decoder supervised with L1 plus reprojection loss on synthetic scenes with known poses recovers a camera trajectory accurate enough that canonicalization removes exactly the camera-induced warp, leaving the object head's output a pure camera-relative object displacement rather than a mixture of object motion and residual camera error. This assumption is load-bearing because the entire disentanglement claim rests on it: if the camera decoder is inaccurate, the canonical-frame object trajectory Ô_k absorbs a fraction of the camera error, and the reported 'camera-relative' trajectory error measures object motion plus camera-decoder error rather than object motion alone. The method does not assume the assumption holds; it includes a calibration and verification story (Phase 1b and Phase 5 below) that measures the residual camera leakage and reports it alongside every object trajectory.

**How it works.**

```pseudocode
Input: first frame I0, text prompt T, detected object boxes B={b_k}, horizon H=32

# Phase 1 — camera egomotion decoder (supervised, geometric anchor)
C_hat = CameraDecoder( DINOv2(I0), T )          # MLP head, 6-DoF per step
# trained with GT camera poses from synthetic scenes (Kubric/RealEstate10K-style)
# loss_cam = L1(C_hat, C_gt) + lambda_geo * reproj_loss(I0, C_hat, depth)
# reproj_loss computed only on pixels where motion_mask=0 (static pixels)

# Phase 1b — dynamic-content masking and real-clip calibration
motion_mask = MotionMaskHead( DINOv2(I0), T )   # per-pixel binary mask, 1 = independently moving
# motion_mask trained with GT dynamic-object masks from synthetic scenes (BCE loss)
# reproj_loss excludes pixels with motion_mask=1
# camera head fine-tuned on N_calib=512 real clips with pseudo-GT poses from a masked SfM pass
# (COLMAP with dynamic pixels masked by motion_mask), loss_cam_real = L1(C_hat, C_pseudo)

# Phase 2 — canonicalization: warp first frame into camera-stabilized view
I0_canon, W = stabilize(I0, C_hat)               # W: per-pixel warp field

# Phase 3 — camera-relative object planner
for each object k:
    feat_k = ROIAlign( DINOv2(I0_canon), W(b_k) )
    O_hat_k, sigma_k = ObjectTrajectoryHead( feat_k, T, C_hat, motion_mask(b_k) )  # transformer, 3-DoF/step + per-object confidence sigma_k

# Phase 4 — recompose to first-frame pixel space for downstream Stage 2/3
P_hat_k = recompose(O_hat_k, C_hat)              # P_hat_k = C_hat ⊕ O_hat_k

# Phase 5 — leakage verification (run at eval time, not training)
# linear probe of camera parameters from I0_canon features; report leakage magnitude
# if leakage > threshold, report O_hat_k with error bars sigma_k and flag the clip

Output: C_hat, {O_hat_k, sigma_k}, {P_hat_k}
```

Training uses four losses: camera supervision (L1 + reprojection on synthetic scenes with known poses, reprojection restricted to static pixels via motion_mask), motion-mask supervision (BCE against GT dynamic-object masks on synthetic scenes), object-trajectory supervision in the canonical frame (L1 against GT object tracks after removing GT camera motion), and a counterfactual-consistency loss that swaps the text between two otherwise-identical scenes and requires the object head — but not the camera head — to change its output. The camera head is additionally fine-tuned on N_calib=512 real clips with pseudo-GT poses from a masked SfM pass, with loss_cam_real = L1(C_hat, C_pseudo), to close the synthetic-to-real gap before the disentanglement claim is made. The object head outputs a per-object confidence sigma_k derived from the motion-mask uncertainty in the object's ROI, so recompose() reports a calibrated camera-relative trajectory with error bars rather than a point estimate.

**Why this design.** We chose an explicitly supervised camera decoder over a learned independence/disentanglement head because the pixel-space observation is exactly the composition of camera and object motion, so no statistical regularizer can manufacture separation the data does not contain; the camera decoder instead exploits a geometric anchor (known camera poses and reprojection consistency) that is causally upstream of the composition, accepting the cost that we need synthetic scenes with GT poses for camera supervision. We chose to canonicalize the first frame before object planning rather than predict object trajectories directly in pixel space because canonicalization makes the object head's input distribution invariant to camera motion, so a plan learned on one viewpoint transfers to another, accepting the cost of a warp-induced resampling blur that we mitigate with ROI-aligned features. We chose to recompose to pixel space for downstream Stage 2/3 rather than change the generator's conditioning surface because MoPlan's Stage 2/3 (arxiv:2612.10531) already consume pixel-space plans, so recomposition lets us inherit that machinery unchanged, accepting the cost that any camera-decoder error propagates into the recomposed plan. A domain expert would not describe this as a variant of MoPlan: MoPlan's Stage 1 emits a single pixel-space plan with camera motion implicitly folded in, whereas CAMPLAN emits two separately supervised quantities whose composition is the MoPlan plan, and the camera head is anchored to geometric supervision rather than to a learned independence objective.

**Why it measures what we claim.** The camera decoder's reprojection loss measures camera egomotion because it asserts that warping I0 by Ĉ and a depth map reproduces the observed second frame under the standard pinhole projection assumption; this assumption fails when the scene contains independently moving objects large enough to dominate the reprojection residual, which is why the loss is computed only on pixels where motion_mask=0, and the motion-mask head is supervised to identify those pixels. The canonical-frame object trajectory Ô_k measures camera-relative object displacement because canonicalization removes exactly the camera-induced warp, under the assumption that the camera decoder's Ĉ is correct; this assumption fails when Ĉ has residual error, in which case Ô_k absorbs a fraction of that error and the reported object trajectory is a mixture — which is why the object head emits a per-object confidence sigma_k and Phase 5 reports the measured leakage magnitude. The counterfactual-consistency loss measures the object head's sensitivity to text versus the camera head's insensitivity, under the assumption that the paired scenes differ only in which object moves; this assumption fails when the pair also differs in camera trajectory, in which case the loss penalizes the camera head for a legitimate difference and the signal reflects scene-pair noise rather than disentanglement. The linear probe of camera parameters from I0_canon features in Phase 5 measures residual camera-motion leakage into the canonical-frame object features because it asserts that if canonicalization removed all camera-induced variation, camera parameters should not be linearly decodable from I0_canon; this assumption fails when the probe itself is underfit, in which case a low leakage score reflects probe weakness rather than successful canonicalization, so the probe is trained to convergence on held-out synthetic scenes with known poses and its accuracy is reported alongside the leakage magnitude.

## Contribution

(1) CAMPLAN, a Stage-1 motion planner that represents per-object trajectories in a canonical camera-relative frame with a separately supervised camera-egomotion decoder, making object displacement and camera motion independently recoverable from a single first frame. (2) A recomposition operator that maps camera-relative plans back to first-frame pixel space, so existing MoPlan-style Stage 2/3 fine-tuning inherits the disentangled plan without modifying the generator's conditioning surface. (3) A counterfactual text-swap training signal that isolates the object head's text sensitivity from the camera head's geometric sensitivity, providing a diagnostic for whether the two heads have actually separated.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | PisaBench (I2V motion subset) | Real-video motion references expose inertia/entanglement failures |
| Dataset | Kubric synthetic scenes with GT poses and GT object tracks (held-out split) | Provides exact camera poses and object tracks for leakage measurement and synthetic-only proof |
| Primary metric | Object-trajectory error in camera-relative frame | Directly separates object motion from camera motion |
| Secondary metric | Camera-motion leakage: linear-probe accuracy of camera parameters from I0_canon features | Quantifies residual camera error absorbed into the canonical frame |
| Secondary metric | Calibration error of per-object confidence sigma_k (expected calibration error, 10 bins) | Tests whether error bars are calibrated |
| Baseline | Wan2.2-I2V-A14B | Strong open I2V model with documented motion failures |
| Baseline | MoPlan Stage-1 pixel-space planner | Same downstream machinery, entangled plan |
| Baseline | Camera-agnostic object planner (no canonicalization) | Tests whether camera anchoring drives the gain |
| Baseline | Masked SfM / RAFT-based camera-motion estimator feeding the same object head | Head-to-head test of learned camera decoder vs. classical estimator |
| Ablation-of-ours | CAMPLAN with camera head replaced by learned disentanglement head | Tests geometric anchor vs statistical separation |
| Ablation-of-ours | CAMPLAN without motion-mask exclusion in reprojection loss | Tests whether dynamic-content masking is necessary for camera accuracy |
| Ablation-of-ours | CAMPLAN without real-clip calibration (synthetic-only camera head) | Tests synthetic-to-real gap |

### Why this setup validates the claim

The central claim is that separately supervising camera egomotion with a geometric anchor, then planning object motion in the camera-stabilized frame, yields cleaner camera-relative object trajectories than any planner that folds camera motion into a single pixel-space plan. PisaBench is the right dataset because its real videos provide ground-truth motion timing and direction, so a camera-relative trajectory error can be computed against physical reference rather than against a model's own output. Kubric synthetic scenes with GT poses and GT object tracks are the right complement because they provide exact camera poses and object tracks, enabling the leakage measurement (linear probe of camera parameters from I0_canon features) and a synthetic-only proof of the disentanglement claim without any real-video fine-tuning. Wan2.2-I2V-A14B tests the sub-claim that an end-to-end generator without explicit motion planning conflates camera and object motion; MoPlan's Stage-1 planner tests the sub-claim that a single entangled pixel-space plan absorbs camera motion into object estimates even when downstream fine-tuning is held fixed; the camera-agnostic planner tests whether canonicalization itself, not merely more supervision, produces the separation; the masked SfM / RAFT-based camera-motion estimator tests whether CAMPLAN's learned camera decoder beats a strong classical estimator feeding the same object head, and if it does not, the novelty is reframed around the counterfactual-consistency training signal rather than the architecture. The ablation replacing the camera decoder with a learned disentanglement head is the decisive control: if statistical separation were sufficient, it would match CAMPLAN, and only if it falls short does the geometric anchor earn its cost. The motion-mask ablation tests whether dynamic-content masking is necessary for camera accuracy, and the real-clip calibration ablation tests whether the synthetic-to-real gap matters. The primary metric is camera-relative object-trajectory error because that quantity is exactly what the method claims to improve, and it is measured after removing camera motion, so a method that merely predicts plausible pixels cannot score well by accident. The leakage metric is the quantitative grounding experiment that measures residual camera-motion leakage into the canonical-frame object features; if leakage is non-trivial, the object head's explicit camera-conditioning input is ablated to test whether it mitigates the leakage.

### Expected outcome and causal chain

**vs. Wan2.2-I2V-A14B** — On a case where the prompt asks an object to fall while the camera pans, the baseline produces object motion that inherits the pan direction and mistimes the fall because its generator has no component that decides object displacement separately from camera-induced pixel flow. Our method instead predicts the camera trajectory first, canonicalizes the frame, and plans the object's fall in the stabilized frame, so the recomposed plan carries the fall independent of the pan. We expect a large gap on camera-moving subsets and near-parity on static-camera subsets, with the half-fall timing error shrinking toward the real-video reference.

**vs. MoPlan Stage-1 pixel-space planner** — On a case where the camera translates laterally while an object stays still, the baseline's single pixel-space plan reports the object as moving because camera-induced pixel displacement is folded into the object estimate, and downstream fine-tuning then animates a stationary object. Our method instead removes the camera warp before planning, so the object head sees a stationary object and emits a near-zero camera-relative trajectory. We expect the gap to concentrate on instances with significant camera egomotion and to vanish on tripod-static clips, which is the signature that disentanglement rather than general quality drives the improvement.

**vs. Camera-agnostic object planner (no canonicalization)** — On a case where the same object motion appears from two different viewpoints, the baseline's object head must implicitly infer and subtract camera motion from raw pixels, so its plan drifts when the viewpoint changes and it fails to transfer a learned plan across viewpoints. Our method instead feeds the object head a camera-stabilized view whose input distribution is viewpoint-invariant, so the same motion plan is produced from either viewpoint. We expect a visible cross-viewpoint consistency gap and a larger error increase for the baseline when camera motion amplitude grows, while our error stays roughly flat.

**vs. Masked SfM / RAFT-based camera-motion estimator feeding the same object head** — On clips with dynamic content, the classical estimator may be more accurate than the learned camera decoder because it explicitly masks moving objects and solves a geometric problem, but it may fail on textureless or fast-motion regions where RAFT optical flow is unreliable. Our method instead learns the camera decoder from synthetic scenes with GT poses and fine-tunes on real clips with pseudo-GT poses from a masked SfM pass, so it can interpolate where classical methods fail. We expect CAMPLAN to match or exceed the classical estimator on most clips, with the gap concentrated on textureless or fast-motion regions; if the classical estimator wins overall, we reframe the novelty around the counterfactual-consistency training signal rather than the architecture.

**vs. CAMPLAN with camera head replaced by learned disentanglement head** — On clips with significant camera egomotion, the learned disentanglement head has no geometric anchor and must separate camera and object motion statistically, which is underdetermined because the pixel-space observation is exactly the composition of the two. Our method instead uses a camera decoder anchored to geometric supervision (known poses and reprojection consistency), so the separation is causally upstream of the composition. We expect CAMPLAN to outperform the learned disentanglement head on camera-relative trajectory error, with the gap concentrated on clips with substantial egomotion; if the learned head matches CAMPLAN, the geometric anchor is not doing the causal work we attribute to it.

**vs. CAMPLAN without motion-mask exclusion in reprojection loss** — On clips with large independently moving objects, the reprojection loss without motion-mask exclusion is confounded by object motion, so the camera estimate absorbs object motion and the canonical-frame object trajectory becomes a mixture. Our method instead excludes masked dynamic pixels from the reprojection loss, so the camera estimate is anchored to static structure. We expect the no-mask ablation to show higher camera-motion leakage and higher camera-relative trajectory error on dynamic-content clips, with the gap vanishing on static-scene clips.

**vs. CAMPLAN without real-clip calibration (synthetic-only camera head)** — On real PisaBench clips, the synthetic-only camera head faces a domain gap because it was trained on clean GT poses and tested on real video where poses are not clean. Our method instead fine-tunes on N_calib=512 real clips with pseudo-GT poses from a masked SfM pass, closing the synthetic-to-real gap before the disentanglement claim is made. We expect the no-calibration ablation to show higher camera-motion leakage and higher camera-relative trajectory error on real clips, with the gap smaller on synthetic held-out scenes.

### What would falsify this idea

If CAMPLAN's gain over MoPlan's Stage-1 planner is uniform across camera-motion magnitude rather than concentrated on clips with substantial egomotion, the disentanglement claim is wrong and the improvement is just extra supervision. Likewise, if the learned-disentanglement ablation matches CAMPLAN on camera-relative trajectory error, the geometric anchor is not doing the causal work we attribute to it. Additionally, if the camera-motion leakage measured by the linear probe is non-trivial and the per-object confidence sigma_k is not calibrated, the camera-relative trajectory error metric is measuring a mixture rather than pure object motion, and the disentanglement claim is not supported.

## References

1. Decide Motion Before Pixels: Planning Object Motion for Image-to-Video Generation
