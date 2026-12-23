# Perturbation-Stable Geometry-Aware Sparse Attention for Feed-Forward 3D Reconstruction

## Motivation

WorldMirror 3 makes deep-layer patch attention linear in the number of views by lifting tokens into a shared 3D space using intermediate camera and depth predictions, but those predictions are themselves fallible during training and inference. A depth or pose error can silently change the 3D-neighbor set, so the sparse support that is supposed to approximate true cross-view correspondences can drop correct neighbors or admit spurious ones with no check on how the support changes under bounded prediction error. This is a structural failure of prediction-conditioned sparsity, not a data-scarcity issue addressed by MVBoost's pseudo-GT refinement or Fin3R's encoder distillation.

## Key Insight

If the sparse support is constructed from an uncertainty-inflated 3D neighborhood and trained to be invariant under bounded perturbations of the intermediate geometry, then the attended set remains a consistent superset of the true correspondence set rather than an unverified cost-saving heuristic.

## Method

**What it is.** Perturbation-Stable Geometry-Aware Sparse Attention (PS-GASA) is a drop-in replacement for the deep-layer geometry-aware sparse attention in WorldMirror 3. It takes patch tokens and intermediate per-view camera/depth predictions, produces a sparse cross-view attention support and attention output, and adds a differentiable support-consistency objective during training. The load-bearing assumption, stated explicitly: the per-patch variance head on predicted depth is calibrated well enough that a kappa-sigma inflated 3D radius actually contains the true cross-view correspondences, so the top-k support is a certified superset of true neighbors rather than a self-referential function of the same fallible depth/camera predictions it is meant to protect against. This assumption is not taken on faith: kappa is set by conformal prediction on held-out real-scene residuals, and the perturbation distribution used in the stability branch is fitted to the empirical residual field of the intermediate depth/camera head rather than assumed i.i.d. Gaussian.

**How it works.**

```pseudocode
# Inputs per deep layer: patch tokens T, predicted cameras C, predicted depths D,
# per-patch depth uncertainty sigma (from a small variance head on D)
# Calibration set: 512 held-out real scenes (not used for training); residuals
#   r_D = D_pred - D_gt, r_C = C_pred - C_gt collected per patch and per view.
# Fit residual model: per-patch bias b_vp and cross-patch correlation Sigma_res
#   (empirical covariance over a 7x7 patch neighborhood, shrunk toward diagonal
#    with shrinkage 0.1); sample perturbations from N(b, Sigma_res) in the
#   stability branch below.
# Conformal calibration of kappa: on the 512-scene calibration set, compute the
#   nonconformity score s_vp = ||X_true_vp - X_pred_vp|| / sigma_vp for each patch;
#   set kappa = the (1 - alpha) empirical quantile with alpha = 0.05, giving a
#   finite-sample coverage guarantee of >= 95% on exchangeable scenes.
for each view v, patch p:
    X_vp = lift(T_vp, C_v, D_vp)                 # 3D point in shared frame
    r_vp = r0 + kappa * sigma_vp                 # uncertainty-inflated radius, kappa from conformal calibration

    # 1. Certified superset support (training and inference)
    S_vp = { (u,q) : ||X_uq - X_vp|| <= r_vp + r_uq }   # local 3D neighbors across views
    S_vp = topk_by_distance(S_vp, K)                    # K = 64, margin delta = 0.1*r_vp

    # 2. Perturbation-stability training branch (training only)
    # Perturbations drawn from the fitted residual field (spatially correlated,
    # per-patch bias included), NOT i.i.d. Gaussian:
    eps_C, eps_D ~ N(b, Sigma_res)   # b = per-patch bias, Sigma_res = 7x7 correlation
    C' = C + eps_C,  D' = D + eps_D,  mask = dropout(0.1)
    X'_vp = lift(T_vp, C' * (1-mask), D' * (1-mask))
    S'_vp = topk_by_distance({ (u,q) : ||X'_uq - X'_vp|| <= r'_vp + r'_uq }, K)

    # 3. Differentiable support-consistency loss
    L_sup = mean_{v,p} [ 1 - |S_vp ∩ S'_vp| / |S_vp ∪ S'_vp| ]
             + lambda_margin * mean_{v,p} max(0, d_{K+1}(v,p) - d_K(v,p) - delta)

    # 4. Attention over the stable support
    A_vp = softmax_{ (u,q) in S_vp } ( Q_vp K_uq^T / sqrt(d) )
    O_vp = sum_{(u,q) in S_vp} A_vp * V_uq

loss = L_recon + beta * L_sup          # beta = 0.1, lambda_margin = 0.5
```

**Why this design.** We chose an uncertainty-inflated radius over a fixed radius because the intermediate depth error is heteroscedastic across patches, and a fixed radius either wastes attention budget on easy regions or drops true neighbors in uncertain ones, accepting a modest increase in average support size. We chose a top-k support with an explicit margin term over a hard threshold because top-k gives a fixed compute budget per query while the margin term prevents the k-th and (k+1)-th neighbors from sitting on the boundary where perturbation would flip membership, accepting that the margin can exclude a small number of borderline true neighbors. We chose a support-consistency loss on the discrete neighbor set over a direct loss on attention weights because the failure mode is a change in which correspondences are available, not a smooth reweighting, accepting that the Jaccard term is non-differentiable and must be relaxed through the distance-based top-k scores. We chose to perturb only camera and depth rather than tokens because the stated instability source is intermediate geometry prediction; this keeps the intervention targeted but means the method does not address token-level feature noise. We chose conformal calibration of kappa and a fitted residual field over nominal Gaussian noise because the radius is computed from the very predictions whose error it must bound, and a learned variance head is known to be miscalibrated under distribution shift; the calibration set and residual fit are the independent error signal that prevents self-certification. This is not a variant of Fin3R's encoder distillation or MVBoost's pseudo-GT refinement: those improve the geometry predictor's inputs, whereas PS-GASA constrains the support that the predictor induces, and a domain expert would not describe a support-consistency objective over a prediction-conditioned sparse kernel as a data or feature distillation method.

**Why it measures what we claim.** The support-consistency loss (Jaccard overlap between clean and perturbed supports) measures support stability under bounded intermediate-prediction error because we assume the perturbation distribution matches the actual depth/camera error distribution encountered at inference; this assumption fails when the intermediate predictor has systematic bias outside the assumed noise family, in which case the loss reflects robustness to synthetic noise rather than to real prediction errors. The uncertainty-inflated radius measures superset coverage of true correspondences because we assume the variance head is calibrated so that true 3D points lie within kappa standard deviations of the predicted point; this assumption fails when the variance head is miscalibrated on out-of-distribution scenes, in which case the radius reflects predicted uncertainty rather than true geometric error. The top-k margin term measures resistance to support flips because we assume the distance gap between the k-th and (k+1)-th neighbors is a sufficient statistic for flip probability under perturbation; this assumption fails when perturbations are correlated across neighbors, in which case the margin reflects local spacing rather than joint flip risk. The conformal kappa measures coverage because we assume the 512 calibration scenes are exchangeable with the test scenes; this assumption fails when the test distribution shifts, in which case the radius reflects calibration-set coverage rather than test-set coverage. The fitted residual field measures the real error mode because we assume the held-out residual covariance is stationary across scenes; this assumption fails when the error correlation structure changes with scene scale, in which case the stability branch reflects the calibration-scene error mode rather than the target-scene error mode.

## Contribution

["A perturbation-stable geometry-aware sparse attention module (PS-GASA) that replaces WorldMirror 3's prediction-conditioned neighbor selection with an uncertainty-inflated support and a differentiable support-consistency objective.", 'A design principle: sparse attention support should be trained as an invariant under bounded intermediate-geometry perturbation rather than treated as a cost-saving heuristic, with an explicit top-k margin to control support flips.', 'A support-stability diagnostic (clean-vs-perturbed Jaccard overlap and superset coverage rate) for evaluating prediction-conditioned sparse attention in feed-forward 3D reconstruction.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Large-scale multi-view scenes (thousands of views) | Stresses the sparse-support regime the method targets |
| Dataset | Calibration set: 512 held-out real scenes | Fits residual field and conformal kappa |
| Primary metric | Reconstruction accuracy on held-out views | Directly reflects whether support stability preserves geometry |
| Secondary metric | Support-flip rate under real prediction errors | Directly measures the mechanism, not just the outcome |
| Secondary metric | Variance-head ECE and reliability diagram | Tests the load-bearing calibration assumption |
| Baseline | WorldMirror 3 | Tests whether PS-GASA improves on the sparse attention it replaces |
| Baseline | VGGT | Tests whether stability gains survive the global-attention reference |
| Baseline | WorldMirror 3 with support jitter | Isolates instability from general capacity effects |
| Baseline | WorldMirror 3 with radius inflation only (no consistency loss) | Isolates the consistency objective from radius inflation |
| Ablation-of-ours | PS-GASA without support-consistency loss | Tests whether the stability objective is what drives gains |
| Ablation-of-ours | PS-GASA with i.i.d. Gaussian perturbations instead of fitted residual field | Tests whether the correlated error model matters |
| Ablation-of-ours | PS-GASA with nominal kappa instead of conformal kappa | Tests whether calibration matters |

### Why this setup validates the claim

The central claim is that constraining the deep-layer sparse support to be stable under intermediate camera/depth perturbation improves feed-forward reconstruction on large scenes where the geometry predictor is noisy. Large-scale multi-view scenes are the right test because that is exactly where support membership is most fragile: thousands of views mean many near-tied 3D neighbors, so small depth or camera errors can flip which patches are attended to. WorldMirror 3 is the direct test of the sub-claim that replacing its geometry-aware sparse attention with a perturbation-stable version improves accuracy at the same compute budget; VGGT tests whether any gain is merely relative to a weaker sparse mechanism or reflects a genuinely better support; the jitter baseline tests whether the gain comes from stability rather than from added capacity or regularization. The radius-inflation-only baseline is the load-bearing control for the consistency objective: if inflating the radius alone matches the full method, the Jaccard/margin loss is not what drives the gain. The i.i.d.-Gaussian and nominal-kappa ablations test the two calibration assumptions directly. The support-flip-rate metric and the variance-head ECE/reliability diagram are the diagnostic experiments that validate the linking assumptions: they measure whether the variance head is calibrated on held-out scenes and whether the k-th/(k+1)-th distance gap correlates with actual support-flip frequency under real prediction errors. Reconstruction accuracy on held-out views is the right primary metric because support flips manifest as geometric errors in regions of high neighbor density, so a metric that aggregates over the scene will show a concentrated, not uniform, effect.

### Expected outcome and causal chain

**vs. WorldMirror 3** — On a large scene where many patches sit at nearly equal 3D distance from a query patch, WorldMirror 3's fixed-radius top-k support flips membership when the intermediate depth prediction is off by a small amount, so the attended correspondences change between forward passes and the reconstructed geometry jitters. Our method inflates the radius by per-patch uncertainty (with kappa set by conformal prediction on 512 held-out scenes) and adds a margin term that pushes the k-th and (k+1)-th neighbors apart, so the same query keeps a stable support under that error. We expect a noticeable accuracy gap concentrated on high-neighbor-density regions and near-parity on sparse, well-separated regions, and a lower support-flip rate under real prediction errors.

**vs. VGGT** — On a scene with thousands of views, VGGT's global attention is accurate but its cost grows quadratically, forcing downsampling or fewer views and producing blurred or missing detail in dense regions. Our method keeps linear patch-to-patch attention over a small stable support, so it can use higher resolution and more views under the same budget. We expect our method to match or exceed VGGT on small scenes and to show a clear advantage on large scenes, with the gap widening as view count grows.

**vs. WorldMirror 3 with support jitter** — On a scene where the geometry predictor has systematic bias, adding random support jitter during training degrades the clean support rather than stabilizing it, so the model learns to tolerate noise without learning which neighbors are reliable. Our method instead optimizes a consistency objective between clean and perturbed supports, so it explicitly rewards supports that do not change under bounded error. We expect the jitter baseline to be roughly neutral or worse than WorldMirror 3, while our method improves, isolating stability as the cause.

**vs. WorldMirror 3 with radius inflation only (no consistency loss)** — This baseline inflates the radius by the same conformal kappa but omits the Jaccard/margin objective. If it matches the full method, the consistency loss is not the novel component; if the full method beats it, the consistency objective is doing work beyond radius inflation. We expect the full method to beat this baseline, with the gap concentrated in high-neighbor-density regions.

### What would falsify this idea

If the accuracy gain over WorldMirror 3 is uniform across high- and low-neighbor-density regions rather than concentrated where support flips are expected, or if the no-consistency-loss ablation matches the full method, then the support-stability mechanism is not what produces the improvement and the central claim is wrong. Additionally, if the variance head's ECE on held-out scenes is high or the k-th/(k+1)-th distance gap does not correlate with actual support-flip frequency under real prediction errors, the calibration and margin assumptions are falsified.

## References

1. WorldMirror 3: Scalable Feed-Forward 3D Reconstruction with Geometry-Aware Sparse Attention
