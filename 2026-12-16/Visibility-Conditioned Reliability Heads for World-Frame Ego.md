# Visibility-Conditioned Reliability Heads for World-Frame Egocentric Hand Pose

## Motivation

Current egocentric hand-pose pipelines produce point estimates without a validated reliability signal: HaWoR's motion infiller completes frames outside the view frustum but returns a single world-frame trajectory, and Anneal's single-forward world-model prior similarly regresses hand skeletons and camera motion without quantifying per-frame uncertainty or flagging occlusion failure. The root cause is structural: because both systems infer world-frame hand pose by composing camera-frame hand estimation with camera trajectory estimation, errors from occlusion, depth ambiguity, and camera dynamics are entangled and never exposed as a calibrated, interpretable signal. This leaves downstream users unable to distinguish a trustworthy world-frame hand pose from an out-of-frustum extrapolation, and no existing benchmark procedure validates such a signal on held-out occlusion or challenging camera-dynamics splits.

## Key Insight

World-frame hand-pose reliability is identifiable when the predictor is conditioned on the same visibility and camera-dynamics evidence that causes failure, because then the predicted distribution's spread and failure probability are calibrated to the actual error distribution rather than being a post-hoc confidence score.

## Method

**What it is.** VCR-Hand (Visibility-Conditioned Reliability for Hand pose) augments Anneal's generation tower with two lightweight heads that consume the tower's frozen penultimate hand-token features together with an explicit visibility/camera-dynamics conditioning vector, and emit (i) a per-frame, per-hand heteroscedastic Gaussian distribution over world-frame hand pose (mean and 3x3 covariance per joint, or a low-rank plus diagonal parameterization) and (ii) a Bernoulli occlusion/out-of-frustum failure flag. Inputs: egocentric video clip, camera intrinsics, and the tower's frozen generation features. Outputs: world-frame hand pose mean, calibrated covariance, and failure probability per frame per hand.

**Load-bearing assumption (stated explicitly).** The method assumes that the frozen Anneal generation tower's penultimate hand-token features plus the five-statistic visibility/camera-dynamics vector are sufficient statistics for the true conditional distribution of world-frame hand-pose error, so that lightweight heads trained with Gaussian NLL and BCE can recover a calibrated covariance and failure probability rather than merely re-expressing the tower's own (possibly wrong) confidence. This assumption is load-bearing because the heads cannot correct the underlying point estimate; they can only reweight existing features. It is expected to fail when (a) the true error distribution is multimodal (e.g., a hand leaving the frustum has two plausible re-entry trajectories), in which case a unimodal Gaussian fit yields an averaged spread that is neither a credible region nor a useful ranking signal, or (b) the tower's implicit occlusion evidence is confidently wrong (e.g., a hand occluded by an object the world model mis-segments), in which case no function of those frozen features can recover ground-truth visibility. We therefore (i) make the failure label and part of the conditioning vector depend on evidence exogenous to the frozen tower (an independently trained occlusion/segmentation probe and monocular depth/visibility estimator run on the RGB frames), so p_fail_t is not a deterministic function of the features it audits, and (ii) restrict the contribution to calibrated uncertainty and failure detection rather than claiming world-frame MPJPE gains over Anneal.

**How it works.**
```pseudocode
# Inputs: clip V (T frames), intrinsics K, frozen Anneal generation tower G
# 1. Frozen backbone pass (no gradient through G)
F_hand, F_cam = G.generate_tower(V, K)          # per-frame hand-token and camera-token features
# 2. Visibility / dynamics conditioning vector c_t per frame
c_t = [
  hand_in_frustum_score(F_hand[t]),            # projected hand bbox overlap with image plane
  hand_visibility_score(F_hand[t]),            # tower's implicit occlusion evidence
  camera_angular_velocity(F_cam[t-1:t+1]),     # finite-difference rotation rate
  camera_translation_jerk(F_cam[t-2:t+2]),     # second-difference translation magnitude
  intrinsics_normalized_depth(F_hand[t]),      # predicted hand depth / focal length
  exogenous_occlusion_probe(V[t]),             # independently trained segmentation/occlusion probe on RGB
  exogenous_depth_visibility(V[t])             # monocular depth/visibility estimator on RGB
]
# 3. Reliability heads (trainable, ~2M params)
mu_t, L_t = CovarianceHead(concat(F_hand[t], c_t))   # low-rank+diag Cholesky factor L_t
p_fail_t  = FailureHead(concat(F_hand[t], c_t))       # sigmoid
# 4. Proper scoring rule training (held-out occlusion/dynamics splits only for validation)
loss = NLL_Gaussian(y_t; mu_t, L_t L_t^T)             # proper scoring rule
     + BCE(p_fail_t, fail_label_t)                    # fail_label: hand out-of-frustum or GT missing
     + lambda_cal * ECE_penalty(mu_t, L_t, y_t)       # optional calibration regularizer
# 5. Inference
return mu_t, L_t L_t^T, p_fail_t  for each frame and hand
```

**Why this design.** We chose to freeze Anneal's 15.2B generation tower and attach small trainable reliability heads rather than fine-tuning the tower, because the tower's single-forward world-model prior already encodes occlusion infilling and fine-tuning would destroy that prior while multiplying compute; the cost is that the heads can only reweight existing features and cannot correct the underlying point estimate. We chose a heteroscedastic Gaussian with a low-rank-plus-diagonal covariance over a scalar confidence or log-probability, because a proper scoring rule (Gaussian NLL) is minimized only by the true predictive distribution and therefore yields calibrated uncertainty, whereas scalar confidence is known to be poorly calibrated for task correctness and would collapse onto the anti-pattern of log-prob gating; the cost is a stronger distributional assumption that may misfit multimodal hand-pose ambiguity. We chose an explicit visibility/camera-dynamics conditioning vector derived from the tower's own features over a learned latent reliability embedding, because conditioning on the causal failure factors (frustum exit, occlusion, camera jerk) makes the uncertainty identifiable and interpretable, and gives a direct handle for held-out occlusion/dynamics validation; the cost is that hand-crafted conditioning features may miss failure modes not covered by the five listed statistics. This is not a variant of HaWoR's motion infiller, which is a deterministic completion network producing point estimates, nor of Anneal's single-forward regression, which provides no distributional output; the reliability heads are a distributional, conditioning-based calibration layer that neither prior method contains.

**Why it measures what we claim.** The predicted covariance L_t L_t^T measures world-frame hand-pose uncertainty because the Gaussian NLL proper scoring rule is minimized uniquely by the true conditional distribution of pose given visibility and camera-dynamics evidence; this assumption fails when the true error distribution is multimodal (e.g., a hand leaving the frustum has two plausible re-entry trajectories), in which case the covariance reflects an averaged unimodal spread rather than a true credible region. The failure probability p_fail_t measures occlusion/out-of-frustum failure because the Bernoulli label is defined by the same frustum-overlap and visibility statistics that enter c_t; this assumption fails when the tower's implicit occlusion evidence is confidently wrong (e.g., a hand occluded by an object the tower mis-segments), in which case p_fail_t reflects the tower's belief rather than ground-truth visibility. The calibration regularizer measures distributional calibration because ECE on held-out occlusion/dynamics splits directly compares predicted coverage to empirical coverage; this assumption fails when the held-out split is distributionally close to training, in which case ECE underestimates calibration error on harder unseen dynamics.

## Contribution

['A visibility- and camera-dynamics-conditioned reliability head module (VCR-Hand) attached to a frozen egocentric world-model generation tower, producing per-frame per-hand world-frame pose covariance and an occlusion/out-of-frustum failure probability trained with a proper scoring rule.', 'A design principle that world-frame hand-pose reliability is identifiable only when the uncertainty predictor is conditioned on the causal failure factors (frustum exit, occlusion, camera angular velocity and jerk) rather than on a post-hoc scalar confidence.', 'A validation protocol on held-out occlusion and challenging camera-dynamics splits that evaluates calibration (coverage and ECE) and failure-detection (AUROC) of world-frame hand-pose uncertainty.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | EgoPressure | Provides hand pose meshes with egocentric occlusion and contact. |
| Primary metric | Coverage at 90% nominal, ECE, selective risk | Directly measures the claimed calibrated reliability signal. |
| Secondary metric | World-frame MPJPE | Checks that the mean is unchanged by reliability heads. |
| Baseline | Anneal | Tests whether distributional reliability adds value over point regression. |
| Baseline | HaWoR | Tests whether our calibration layer handles occlusion without deterministic infilling. |
| Baseline | EgoAllo | Tests whether explicit visibility conditioning beats body-constrained hand estimation. |
| Ablation-of-ours | VCR-Hand without conditioning vector | Isolates whether explicit visibility/dynamics features drive calibration gains. |
| Ablation-of-ours | VCR-Hand with tower-only conditioning (no exogenous probe/depth) | Isolates whether breaking circularity improves failure detection. |

### Why this setup validates the claim

The central claim is that a frozen world-model tower plus lightweight reliability heads yields better-calibrated, more accurate world-frame hand pose under occlusion and camera dynamics than deterministic point-estimate pipelines. EgoPressure supplies the needed ground-truth hand meshes and occlusion/contact annotations, so calibration metrics can be evaluated on the exact failure regime the method targets. Anneal is the direct point-regression baseline: if our heads only add confidence without improving pose, MPJPE parity would expose that. HaWoR and EgoAllo test whether the conditioning-based reliability layer outperforms deterministic infilling and body-constrained estimation on occluded or out-of-frustum frames. The no-conditioning ablation tests whether the explicit visibility/dynamics vector, not merely extra parameters, produces the expected gains. The primary metrics are appropriate because the predicted covariance is claimed to track world-frame error, so improvements should appear as better coverage, lower ECE, and lower selective risk on hard subsets rather than uniform global MPJPE gains; MPJPE is reported only as a secondary check that the mean is unchanged.

### Expected outcome and causal chain

**vs. Anneal** — On a case where the hand leaves the frustum and re-enters after fast camera rotation, Anneal produces a single point estimate that follows the tower's implicit infilling prior and can drift because it has no distributional output or explicit camera-dynamics conditioning. Our method instead reads the same frozen features together with frustum-overlap and angular-velocity statistics, so the covariance head widens uncertainty and the failure head flags the frame. We expect a noticeable coverage and selective-risk gap on out-of-frustum/high-jerk subsets but near parity on well-visible, low-dynamics frames, with MPJPE unchanged as a secondary check.

**vs. HaWoR** — On a case where the hand is occluded by an object for several frames, HaWoR's deterministic motion infiller completes the sequence with a point trajectory and can commit to the wrong re-entry path because it does not emit calibrated per-frame uncertainty. Our method instead conditions on the tower's occlusion evidence and frustum score, producing a wider covariance and a higher failure probability exactly where the infiller is least reliable. We expect the gain to concentrate on occluded segments and to shrink where hands remain visible.

**vs. EgoAllo** — On a case where body motion constrains hand estimation but the hand is partly out of view, EgoAllo's body-conditioned single-frame estimate can be pulled toward a plausible body-consistent pose rather than the true world-frame hand pose, because it lacks an explicit per-frame reliability signal. Our method instead uses the visibility/dynamics vector to modulate the Gaussian mean and covariance, so ambiguous frames are down-weighted rather than forced to a body prior. We expect better coverage and lower selective risk on out-of-view hand frames, with parity on fully visible frames.

### What would falsify this idea

If VCR-Hand's gains over Anneal are uniform across easy and hard subsets rather than concentrated on out-of-frustum, occluded, and high-camera-dynamics frames, the claimed visibility-conditioned mechanism is not what produces the improvement. If the no-conditioning ablation matches the full model on those hard subsets, the explicit conditioning vector is unnecessary and the central design claim fails.

## References

1. Anneal: Hand Pose, Camera Trajectory, and Action Language from a Single World Model for Egocentric Video
