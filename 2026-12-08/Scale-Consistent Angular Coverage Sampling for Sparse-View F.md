# Scale-Consistent Angular Coverage Sampling for Sparse-View Feed-Forward Gaussian Splatting

## Motivation

Feed-forward 3DGS methods face a structural tension: CoReSplat replaces hierarchical scale separation with a single depth-derived scaffold sampled by angular-gap coverage, which maximizes image-space evenness but discards the coarse-to-fine error-compensation invariant that HiSplat showed is necessary for sparse-view fidelity. HiSplat's two-level fusion modules (Error Aware Module, Modulating Fusion Module) enforce that fine Gaussians only refine regions where coarse Gaussians are already well-placed, but this invariant lives inside an explicit hierarchical architecture and is absent from CoReSplat's single-scale query scaffold. When views drop from 4 to 2, the angular-gap criterion starves regions visible in only one view, and without a scale-consistency signal the fixed query budget allocates fine primitives to already-covered regions while coarse structure degrades — the exact failure HiSplat's invariant was designed to prevent.

## Key Insight

The angular-gap coverage criterion and the coarse-to-fine error-compensation invariant are not independent: if the scaffold spacing at each query is used to normalize the expected residual between a coarse and a fine Gaussian prediction, then angular-gap sampling automatically becomes scale-consistent, because large angular gaps produce large scaffold spacing which proportionally relaxes the residual tolerance — making HiSplat's explicit fusion modules unnecessary.

## Method

**What it is.** We introduce SCACS (Scale-Consistent Angular Coverage Sampling), a feed-forward 3DGS reconstruction framework that takes $N\in\{2,4\}$ posed or pose-free images and a depth-derived scaffold, and outputs a set of 3D Gaussians whose coarse and fine components are jointly constrained by a scale-normalized residual regularizer tied to the angular-gap sampling criterion. Inputs: images $\{I_i\}$, camera poses (or pose-free), monocular depth maps $\{D_i\}$, fixed query budget $Q=8192$. Outputs: Gaussian parameters $\{\mu_j, \Sigma_j, \alpha_j, c_j\}$ for $j=1..Q$.

**How it works.**

```pseudocode
# Phase 1: Angular Coverage Sampling (ACS) with spacing record and depth-confidence weight
scaffold = unproject(depth_maps, poses)          # depth-derived point scaffold
for each query q in budget Q:
    gap(q) = max angular separation between the two nearest input view rays through q
    spacing(q) = median nearest-neighbor distance in scaffold within angular cone of gap(q)
    # depth-confidence weight: inverse of multi-view depth reprojection inconsistency
    # For each pixel, reproject depth from view i to view j and compute absolute difference;
    # conf(q) = 1 / (1 + mean_{i,j} |D_i(pi) - D_j(pi->j)|)   (range [0,1])
    sample q ~ proportional to gap(q)             # coverage-priority sampling

# Phase 2: Dual-scale Gaussian prediction from shared query features
f_q = SRGA_attention(q, images, poses)            # Scene-Ray RoPE self-attn + cross-attn w/ angular bias
mu_coarse(q) = q + Delta_coarse(f_q) * spacing(q) # coarse offset scaled by local scaffold spacing
mu_fine(q)   = mu_coarse(q) + Delta_fine(f_q) * spacing(q) / s   # s = 2 fixed scale ratio
Sigma_coarse, Sigma_fine = predict_covariances(f_q)  # fine covariance constrained to be <= coarse

# Phase 3: Scale-consistency regularizer on rendered residuals with depth-confidence gating
# Global calibration parameter alpha (scalar, initialized to 1.0, learned during training)
for each training view v:
    R_coarse(v) = render(mu_coarse, Sigma_coarse) - I_v
    R_fine(v)   = render(mu_fine,   Sigma_fine)   - I_v
    # Normalize residual difference by calibrated, confidence-weighted local scaffold spacing
    # Effective tolerance: T(q) = alpha * spacing(q) * conf(q)
    L_scale(v) = mean_over_pixels( conf(pixel) * |R_coarse - R_fine| / (alpha * spacing(pixel) + eps) )
    L_recon(v) = mean_over_pixels( |R_fine| )

Loss = L_recon + lambda_scale * L_scale + lambda_reg * L_reg   # lambda_scale=0.5, lambda_reg=1e-3
```

The key coupling: `spacing(q)` appears both in the ACS sampling weight (Phase 1) and as the normalizer of the scale-consistency loss (Phase 3), now modulated by a depth-confidence weight `conf(q)` and a single global calibration scalar `alpha`. This is not a coincidence — it is the mechanism. When the view count drops to 2, angular gaps widen, `spacing(q)` grows, and the scale-consistency loss automatically tolerates larger coarse-fine residuals exactly where coverage is sparse, preventing the fine Gaussians from overfitting to the single-view evidence while the coarse Gaussians carry the multi-view structural prior. The depth-confidence weight `conf(q)` ensures that this relaxation only occurs where the depth-derived scaffold is reliable; in regions where depth is noisy or single-view, `conf(q)` is small, which suppresses the tolerance relaxation and prevents the normalizer from inverting the intended behavior. The global scalar `alpha` calibrates the mapping from spacing to residual tolerance and is fit on training scenes (single parameter, not per-scene).

**Why this design.** We chose to normalize the coarse-fine residual by scaffold spacing rather than by a learned uncertainty head because HiSplat's Error Aware Module already demonstrated that per-region compensation is necessary, but a learned head would need per-scene optimization that CoReSplat's feed-forward setting forbids; spacing is a free geometric quantity already computed by ACS, so we reuse it as the compensation scale. We chose a fixed scale ratio $s=2$ rather than a learned hierarchical decomposition because HiSplat's two-level fusion modules introduce parameters that cannot be trained from 2-view supervision without overfitting, whereas a fixed ratio forces the coarse and fine Gaussians to share the same query features and differ only in offset magnitude — this collapses the two-module fusion into a single shared-feature mechanism whose inputs and outputs live on the same surface. We chose to keep the ACS sampling weight proportional to angular gap rather than uniform because CoReSplat's reported LPIPS advantage depends on coverage evenness, and our regularizer only works if the spacing signal is correlated with actual angular coverage. A domain expert would not describe this as "HiSplat + CoReSplat" because HiSplat's invariant is implemented as separate fusion modules operating on separate Gaussian sets, whereas SCACS enforces the same invariant as a single residual-normalization term on a shared query surface — the fusion modules are structurally absent, replaced by a loss that couples the sampling criterion to the reconstruction objective.

**Why it measures what we claim.** The scale-consistency loss $L_scale$ measures coarse-to-fine error compensation because it assumes that the local scaffold spacing, weighted by depth confidence and calibrated by a global scalar, is a valid proxy for the expected reconstruction error at that location — an assumption that holds when the scaffold is dense relative to the angular sampling rate and depth is reliable, so that spacing tracks the distance to the nearest reliable depth sample. This assumption fails when the depth maps are noisy or when a region is visible in only one view, in which case spacing reflects depth uncertainty rather than view-coverage uncertainty; the depth-confidence weight $conf(q)$ mitigates this by down-weighting the loss where depth is unreliable, but if $conf(q)$ itself is noisy, $L_scale$ would still penalize fine Gaussians for correcting genuine coarse errors rather than for overfitting. The angular-gap sampling weight measures coverage evenness because it assumes that larger angular separation between adjacent views implies less redundant multi-view evidence at that query — an assumption that fails under pose-free settings where estimated poses have correlated errors, in which case the gap reflects pose uncertainty rather than true coverage. The shared query feature $f_q$ measures cross-scale consistency because it assumes that coarse and fine Gaussians at the same query should agree on appearance evidence — an assumption that fails at genuine depth discontinuities, where the coarse Gaussian legitimately spans two surfaces that the fine Gaussian must separate.

## Contribution

['SCACS, a feed-forward 3DGS framework that replaces explicit hierarchical fusion modules with a scale-normalized residual regularizer whose normalizer is the same scaffold-spacing quantity used by angular-gap coverage sampling, producing scale-consistent coarse and fine Gaussians from a single shared query feature.', "A design principle: when the sampling criterion and the consistency regularizer share the same geometric quantity, the regularizer's tolerance automatically adapts to view sparsity without a learned controller, which we operationalize as a fixed scale ratio and a spacing-normalized loss.", 'An ablation protocol on DL3DV-Benchmark that isolates the contribution of spacing normalization from the contribution of dual-scale prediction by comparing against a dual-scale variant without spacing normalization and a single-scale variant with spacing normalization.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | DL3DV-Benchmark | Same benchmark as CoReSplat; supports 2/4-view pose-free. |
| Dataset | RE10K (RealEstate10K) | Additional sparse-view benchmark to test transfer of spacing-coupling. |
| Primary metric | LPIPS | Perceptual fidelity sensitive to coarse-fine mislocation artefacts. |
| Secondary metric | PSNR, SSIM | Standard reconstruction fidelity. |
| Baseline | CoReSplat | Tests whether scale-consistency beats coverage-only sampling. |
| Baseline | HiSplat | Tests whether shared-feature residual beats separate fusion modules. |
| Baseline | 3D-HGS | Tests whether spacing-normalized residual beats kernel reshaping. |
| Ablation-of-ours | SCACS w/o spacing normalizer | Tests whether spacing coupling, not dual-scale, drives gains. |
| Ablation-of-ours | SCACS w/o depth-confidence weight | Tests whether confidence gating is necessary. |
| Ablation-of-ours | SCACS w/o global calibration alpha (alpha=1 fixed) | Tests whether calibration matters. |
| Calibration experiment | Correlation between spacing(q) and actual coarse-fine residual magnitude | Directly measures the proxy assumption; report Pearson r on 2-view and 4-view subsets, and under noisy-depth (add Gaussian noise σ=0.1 to depth) and pose-free conditions. |

### Why this setup validates the claim

The central claim is that tying the coarse-fine residual normalizer to the same angular-gap-derived spacing used for sampling is what converts sparse 2-view evidence into scale-consistent Gaussians. DL3DV-Benchmark with 2 and 4 views is the right testbed because it is exactly where CoReSplat reports its LPIPS advantage, so any gain over CoReSplat cannot be attributed to a different benchmark regime. Adding RE10K tests whether the spacing-coupling transfers beyond a single dataset, addressing the significance concern. CoReSplat tests the coverage sub-claim: if our spacing coupling matters, we should beat it specifically at 2 views where angular gaps are widest, not uniformly. HiSplat tests the fusion sub-claim: its separate Error-Aware and Modulating-Fusion modules are the mechanism we replace with a single shared-feature residual, so a win there isolates the structural simplification. 3D-HGS tests whether generic kernel reshaping suffices; if it matches us, our scale-coupling story is unnecessary. The ablation removing only the spacing normalizer isolates the coupling mechanism from the hierarchical architecture. The additional ablations (w/o depth-confidence weight, w/o calibration) test the two components of the repaired normalizer. The calibration experiment directly measures the correlation between spacing and residual magnitude, providing empirical grounding for the proxy assumption; we expect Pearson r > 0.5 on 4-view subsets and lower (r ~ 0.3) on 2-view subsets, with further degradation under noisy depth, which would justify the confidence gating. LPIPS is the right primary metric because coarse-fine mislocation manifests as perceptual blur and artefact, which LPIPS detects more sharply than PSNR, and because it is the metric on which CoReSplat's own advantage is stated, making comparison apples-to-apples. Together these form a falsifiable test: the predicted gain must be concentrated at 2 views and vanish under the ablation.

### Expected outcome and causal chain

**vs. CoReSplat** — On a 2-view scene with a wide angular gap across a textured wall, CoReSplat samples queries by angular coverage but treats all residuals uniformly, so its fine primitives overfit to the single-view evidence in the sparse region, producing blur and floaters there. Our method instead grows spacing where the gap widens, which relaxes the scale-consistency loss exactly in that region (modulated by depth confidence) and lets coarse Gaussians carry the multi-view structural prior while fine Gaussians stay conservative. We expect a noticeable LPIPS gap concentrated on 2-view sparse-coverage subsets, with near-parity at 4 views where spacing shrinks and the normalizer becomes near-uniform. On RE10K, we expect the same trend, confirming transfer.

**vs. HiSplat** — On a 2-view scene with a depth discontinuity, HiSplat's separate Error-Aware and Modulating-Fusion modules operate on distinct Gaussian sets and must learn per-region compensation from two-view supervision, which overfits and mislocates fine Gaussians near the discontinuity. Our method instead forces coarse and fine Gaussians to share one query feature and differ only in offset magnitude, so the residual term directly penalizes cross-scale disagreement without extra fusion parameters. We expect a larger LPIPS advantage on discontinuity-heavy scenes and a smaller but non-negative margin on smooth regions, indicating the gain tracks the fusion-parameter removal rather than generic smoothing.

**vs. 3D-HGS** — On a 2-view scene with shape and color discontinuities, 3D-HGS reshapes kernels into half-Gaussians to sharpen edges, but this is a per-primitive geometric fix that ignores view-coverage variation, so it cannot suppress fine-Gaussian overfitting in sparsely covered regions. Our method instead modulates the coarse-fine residual by local scaffold spacing, so the correction pressure itself scales with coverage. We expect 3D-HGS to match us on well-covered 4-view subsets but to fall behind on 2-view sparse subsets, with the gap widening as the angular gap grows, confirming that coverage-aware residual scaling, not kernel shaping, is the operative mechanism.

### What would falsify this idea

If our LPIPS gain over CoReSplat were uniform across 2-view and 4-view subsets, or if removing the spacing normalizer (the ablation) left performance unchanged, then the claimed spacing-coupling mechanism would be wrong and any gain would be attributable to dual-scale prediction alone. Equivalently, if 3D-HGS matched us on the sparse 2-view subsets, or if the calibration experiment showed near-zero correlation between spacing and residual magnitude, the coverage-aware residual story would be falsified.

## References

1. CoReSplat: Coverage-Aware Scaffold Refinement for Feed-Forward 3D Gaussian Splatting
