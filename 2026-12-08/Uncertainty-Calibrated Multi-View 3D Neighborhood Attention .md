# Uncertainty-Calibrated Multi-View 3D Neighborhood Attention for Feature Upsampling

## Motivation

ManyUp anchors its multi-view 3D neighborhood attention on dense pointmaps from geometric foundation models and treats those pointmaps as exact geometric bridges, so every K-nearest-3D-patch attention logit is computed as if the cross-view correspondence were noiseless; the same exact-bridge assumption recurs in MITracker (fused 3D feature volume) and CoMatcher (cross-view projection consistency), meaning the field's fusion machinery has no channel through which bridge reliability can reach the aggregation weights. Structurally this fails because when pointmaps are noisy or sparse (textureless regions, thin structures, large baselines), the K-NN 3D neighborhood itself is wrong, and attention will confidently aggregate features from geometrically incorrect patches with no mechanism to discount them.

## Key Insight

Per-3D-patch geometric covariance from the pointmap backbone is a sufficient statistic for how much a cross-view 3D correspondence can be trusted, so injecting it as an additive logit penalty on K-NN attention makes feature fusion provably degrade toward single-view behavior exactly where the geometric bridge is uninformative, rather than requiring the fusion network to learn reliability from scratch.

## Method

**What it is.** UQ-ManyUp (Uncertainty-Calibrated Multi-view Neighborhood Attention) is a feature-agnostic upsampling-and-aggregation module that takes as input (i) multi-view high-resolution pixel features from an arbitrary frozen VFM, (ii) dense per-view pointmaps and their per-pixel covariance estimates from a geometric foundation model, and outputs per-view upsampled features that have been aggregated across views with reliability-weighted 3D neighborhood attention.

**Load-bearing assumption (stated explicitly).** The method assumes that the per-pixel covariance returned by the geometric foundation model is a calibrated, zero-mean-Gaussian sufficient statistic for true pointmap error, so that the analytic Mahalanobis-plus-logdet logit `g_ij` ranks cross-view 3D correspondences by actual reliability without any learned or data-fitted recalibration. This assumption is load-bearing: if the backbone's covariance is systematically overconfident (as is common in textureless regions for DUSt3R/MASt3R-style pointmap heads), a confidently-wrong covariance produces a large positive `g_ij` for a geometrically misplaced patch, leading to active mis-aggregation rather than graceful degradation. To make this assumption testable and to remove the untested calibration premise, we replace the fixed `lambda=1.0` with a single scalar temperature `tau` (initialized at 1.0) that scales `g_ij`, and we add a covariance-inflation term `sigma_0^2 * I` (with `sigma_0^2` a scalar initialized to 0.01) to every patch covariance `Cov_q` before computing `g_ij`. Both `tau` and `sigma_0^2` are fit on a small held-out calibration split (512 frames from ScanNet scenes disjoint from test) by maximizing correspondence likelihood (minimizing negative log-likelihood of ground-truth pointmap displacements under the Gaussian model) and then optionally fine-tuned by maximizing segmentation mIoU on the same split. This preserves the analytic, backbone-agnostic structure while removing the untested calibration assumption.

**How it works.**

```pseudocode
INPUT: views v=1..V; pixel features F_v (HxWxd); pointmaps P_v (HxWx3);
       per-pixel covariance Sigma_v (HxWx3x3) from geometric backbone
OUTPUT: aggregated upsampled features G_v (HxWxd) for each view

# Phase 1: lift pointmaps to 3D patches with propagated uncertainty
for each view v and pixel p:
    x_vp = P_v[p]                                  # 3D location
    Sigma_vp = Sigma_v[p]                          # 3x3 covariance
    # aggregate to patch level (patch size s=8): inverse-variance weighted mean
    for each 3D patch q in the voxel grid containing x_vp:
        w_vp = trace(Sigma_vp)^-1                  # scalar precision weight
        mu_q  = sum(w_vp * x_vp) / sum(w_vp)
        Cov_q = (sum(w_vp^2 * Sigma_vp)) / (sum(w_vp))^2   # propagated patch covariance
        # covariance inflation to account for miscalibration and spatial correlation
        Cov_q = Cov_q + sigma_0^2 * I              # sigma_0^2 initialized 0.01, fit on calibration split

# Phase 2: uncertainty-penalized K-NN 3D attention
for each high-res pixel query i in view v:
    N(i) = K nearest 3D patches (K=16) to mu_{v,i} across ALL views
    for each patch j in N(i):
        # Mahalanobis distance between query location and patch mean,
        # normalized by the patch's own covariance (including inflation)
        d2_ij = (mu_{v,i} - mu_j)^T (Cov_{v,i} + Cov_j)^-1 (mu_{v,i} - mu_j)
        # geometry reliability logit: expected negative Mahalanobis under the
        # model that the correspondence is correct
        g_ij  = -0.5 * d2_ij - 0.5 * logdet(Cov_{v,i} + Cov_j)
        # content logit from feature similarity (learned Q,K projections)
        c_ij  = (W_q f_i)^T (W_k f_j) / sqrt(d)
        logit_ij = c_ij + tau * g_ij               # tau initialized 1.0, fit on calibration split
    alpha_i = softmax_j(logit_ij)
    G_v[i]  = sum_j alpha_ij * W_v f_j

# Phase 3: residual fusion with single-view fallback
G_v[i] = LayerNorm( F_v[i] + G_v[i] )
return {G_v}
```

The key architectural commitment: `tau` and `sigma_0^2` are scalars fit on a small calibration split (512 frames) by maximizing held-out correspondence likelihood (minimizing negative log-likelihood of ground-truth pointmap displacements under the Gaussian model) and optionally fine-tuned by maximizing segmentation mIoU on the same split; they are not learned jointly with the attention projections. The attention projections W_q, W_k, W_v and the output LayerNorm are trained once on a held-out multi-view dataset and applied zero-shot to unseen frozen VFMs.

**Why this design.** We chose an *analytic* Mahalanobis reliability logit over a learned confidence head because a learned head would have to be retrained for every new geometric backbone and would collapse onto the same calibration problem that plagues log-prob-based gating (Kadavath et al.); the analytic form is backbone-agnostic and requires no calibration data, accepting the cost that it is only as good as the geometric backbone's covariance estimate. We chose to propagate covariance to *patch* level via inverse-variance weighting rather than averaging per-pixel covariances because patch-level K-NN requires a single covariance per patch and inverse-variance weighting is the minimum-variance unbiased combination under independent per-pixel noise, accepting the cost that correlated pixel noise (e.g., from a shared decoder) will be under-estimated. We chose to keep the content logit `c_ij` unpenalized and only add `tau * g_ij` rather than multiplying the softmax probability by a confidence scalar, because additive logit penalties preserve the softmax normalization and let the model fall back to content similarity when geometry is uninformative (large Cov), whereas multiplicative gating would zero out all neighbors and produce degenerate uniform attention; the cost is that a systematically biased covariance (confidently wrong) will not be corrected by content. Unlike ManyUp, which treats the pointmap as an exact bridge and learns correspondences purely through content attention over a fixed 3D neighborhood, UQ-ManyUp makes the *neighborhood selection itself* reliability-aware: a patch with huge covariance contributes a large negative `g_ij` and is effectively excluded, which is precisely the behavior a domain expert would recognize as a Bayesian fusion step rather than a variant of ManyUp's content-only attention.

**Why this measures what we claim.** The quantity `g_ij = -0.5 d2_ij - 0.5 logdet(Cov_i + Cov_j)` measures *geometric correspondence reliability* because under the assumption that the pointmap error is zero-mean Gaussian with the reported covariance, the negative log-likelihood of the observed displacement between query and patch is exactly `0.5 d2_ij + 0.5 logdet(...)`, so `exp(g_ij)` is the likelihood ratio of "correct correspondence" to "chance correspondence"; this assumption fails when the geometric backbone's covariance is mis-calibrated (e.g., overconfident in textureless regions), in which case `g_ij` reflects the backbone's *self-reported* uncertainty rather than the true error, and the method degrades to ManyUp's behavior when Cov is uniform. The quantity `alpha_ij` measures *calibrated cross-view feature contribution* because softmax over `c_ij + tau * g_ij` is the posterior over which patches generated the query feature under a generative model where content similarity is the likelihood and geometry is the prior; this assumption fails when content features are themselves unreliable (e.g., a frozen VFM with poor semantics), in which case `alpha_ij` reflects geometry alone. The final `G_v[i]` measures *multi-view fused feature* because the residual `F_v[i] + G_v[i]` preserves the single-view feature when `g_ij` is very negative for all j (all cross-view patches deemed unreliable), so the output is monotone in geometric reliability; this assumption fails when the single-view feature is itself the thing that needs correction, in which case the residual simply passes through the uncorrected feature.

**Hyperparameters.** Patch size s=8; K=16 neighbors; `tau` initialized 1.0, fit on calibration split (512 frames); `sigma_0^2` initialized 0.01, fit on calibration split; covariance estimated by the geometric backbone (e.g., DUSt3R/MASt3R-style pointmap head with a variance head).

## Contribution

(1) A reliability-calibrated multi-view 3D neighborhood attention module (UQ-ManyUp) that injects analytic Mahalanobis-based logit penalties derived from pointmap covariance into K-NN cross-view attention, making feature fusion degrade gracefully to single-view behavior when the geometric bridge is uninformative. (2) A design principle: per-patch geometric covariance propagated via inverse-variance weighting is a sufficient statistic for cross-view correspondence trust, so fusion weights can be set analytically without a learned calibration head and without retraining per geometric backbone. (3) A diagnostic analysis of when pointmap-anchored fusion (ManyUp, MITracker, CoMatcher) fails under noise and sparsity, and how the reliability penalty changes the failure mode from confident-wrong aggregation to conservative fallback.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | ScanNet multi-view RGB with DUSt3R pointmaps | Dense views plus geometric covariance for reliability test |
| Primary metric | Open-vocabulary segmentation mIoU on held-out scenes | Directly reflects cross-view fused feature quality |
| Baseline | ManyUp (frozen VFM, pointmap bridge) | Tests whether uncertainty weighting beats exact-pointmap assumption |
| Baseline | Per-view upsampling, no cross-view fusion | Tests whether fusion itself contributes beyond resolution |
| Baseline | Uniform-covariance UQ-ManyUp (tau=1, isotropic Cov) | Isolates the value of per-pixel covariance geometry |
| Baseline | Learned confidence head (2-layer MLP, hidden=256, GeLU) predicting per-neighbor reliability | Tests whether analytic logit is just a reparameterization |
| Baseline | Kalman-style inverse-covariance feature averaging | Tests against probabilistic fusion baseline |
| Ablation-of-ours | UQ-ManyUp with tau=0 (content-only logits) | Removes reliability term, recovers ManyUp-like behavior |
| Ablation-of-ours | UQ-ManyUp with tau swept over {0.1, 0.5, 1.0, 2.0, 5.0} | Sensitivity to temperature scaling |
| Ablation-of-ours | UQ-ManyUp with sigma_0^2 swept over {0, 0.01, 0.1, 1.0} | Sensitivity to covariance inflation |

### Why this setup validates the claim

The central claim is that reliability-weighted 3D neighborhood attention improves cross-view fusion precisely where the geometric backbone's pointmaps are uncertain, without hurting where they are accurate. ScanNet's multi-view RGB with DUSt3R pointmaps gives us both regimes: texture-rich regions with tight covariance and textureless or occluded regions where covariance balloons. The primary metric, open-vocabulary segmentation mIoU, is the right detector because it directly scores whether the fused feature carries correct semantics across views; a fusion that mis-weights a bad neighbor will smear semantics and drop mIoU. ManyUp tests the sub-claim that analytic reliability beats treating the pointmap as exact. The per-view no-fusion baseline tests whether fusion contributes at all. The uniform-covariance variant isolates whether the *per-pixel* covariance structure matters versus merely having some scalar weight. The learned confidence head tests whether the analytic logit is merely a reparameterization of a learned reliability predictor. The Kalman-style inverse-covariance feature averaging tests against a standard probabilistic fusion baseline. The tau=0 ablation tests whether the geometry term is doing the work rather than the content attention. The tau and sigma_0^2 sweeps test sensitivity to the calibration parameters. Together these form a falsifiable lattice: each baseline removes one ingredient, and the predicted gain should localize to the subset where that ingredient is supposed to matter.

### Expected outcome and causal chain

**vs. ManyUp** — On a case where a textureless wall or reflective surface yields a confidently wrong pointmap, ManyUp attends over a fixed 3D neighborhood and pulls features from geometrically misplaced patches, producing semantic bleed across views because its content-only attention cannot veto a bad geometric neighbor. Our method instead assigns that patch a large negative Mahalanobis logit from its inflated covariance, so it is softly excluded and the query falls back toward reliable neighbors or its own feature. We expect a noticeable mIoU gap concentrated on low-texture and occlusion-heavy subsets, with near-parity on texture-rich subsets.

**vs. Per-view upsampling (no fusion)** — On a case where a single view sees an object under heavy occlusion, per-view upsampling produces a locally sharp but semantically incomplete feature, because it has no mechanism to import evidence from other views. Our method aggregates K nearest 3D patches across all views, so the occluded region inherits feature content from unoccluded views. We expect a clear gain on occlusion-heavy subsets and near-parity on fully visible subsets, confirming the improvement comes from cross-view evidence transfer rather than upsampling alone.

**vs. Uniform-covariance UQ-ManyUp** — On a case where covariance is anisotropic along a depth edge, the uniform-covariance variant treats all directions as equally uncertain, so it down-weights a neighbor that is actually reliable along the edge tangent and up-weights one that is unreliable along depth. Our method uses the full 3x3 covariance in the Mahalanobis term, preserving directional reliability. We expect a modest but consistent gap on depth-discontinuity subsets, with parity elsewhere, showing the per-pixel covariance geometry is load-bearing.

**vs. Learned confidence head** — On a case where the backbone's covariance is miscalibrated, a learned confidence head could in principle correct it, but it would need to be retrained per backbone and may overfit to the training VFM. Our analytic logit with calibrated tau and sigma_0^2 should match or exceed the learned head on held-out scenes without per-backbone training. We expect near-parity on the primary metric, with our method being more robust across backbones (tested zero-shot on a second VFM).

**vs. Kalman-style inverse-covariance feature averaging** — On a case where features from different views have different reliability, Kalman-style averaging uses inverse covariance to weight features but does not account for correspondence reliability in the neighborhood selection. Our method down-weights unreliable neighbors before averaging. We expect a gain on subsets with high geometric uncertainty, confirming that reliability-aware neighborhood selection adds value beyond feature-level covariance weighting.

### What would falsify this idea

If the gain over ManyUp is uniform across texture-rich and texture-poor subsets rather than concentrated where covariance is high, the reliability term is not doing what we claim and the improvement is coming from some other aspect of the architecture. Equally, if the tau=0 ablation matches full UQ-ManyUp, the geometric logit is inert and the central claim fails. If the learned confidence head significantly outperforms our analytic logit, the calibration assumption is insufficient and the method's core premise is undermined.

## References

1. ManyUp: Multi-View Any Feature Upsampling
