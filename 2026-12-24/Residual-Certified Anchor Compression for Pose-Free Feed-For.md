# Residual-Certified Anchor Compression for Pose-Free Feed-Forward Novel View Synthesis

## Motivation

Feed-forward novel view synthesis pipelines increasingly compress encoded multi-view features before decoding, but ZPressor++ derives its anchor budget solely from exponential spectral entropy of a multi-scale spherical RBF similarity matrix and selects anchors by deterministic maximum coverage, so the compression rule has no mechanism to detect when it has discarded features that are critical for target-view fidelity under pose noise or out-of-domain content. The root cause is structural: feature-space coverage is treated as a sufficient proxy for reconstruction quality, even though the anchor budget and the decoder's fidelity are coupled through quantities the coverage statistic never observes. This gap recurs across compression-based NVS systems, where adaptive budgets are justified by representation statistics rather than by a reconstruction-tied consistency quantity.

## Key Insight

A reconstruction-tied multi-view residual surrogate computed over the compressed anchors and their linked features is monotone in discarded anchor information, so it can serve as a fidelity-consistency invariant that converts the spectral-entropy coverage rule into a certified compression-to-fidelity check and triggers anchor inflation before decoding.

## Method

**What it is.** Residual-Certified Anchor Compression (RCAC) takes encoded multi-view visual features and a query-agnostic feature graph, and outputs a compressed anchor set together with a per-scene residual certificate and an inflation decision; it wraps the ZPressor++ anchor construction without requiring camera poses or target-view queries.

**How it works.**
```pseudocode
# Inputs: encoded features F (N views x P tokens x D), multi-scale spherical RBF kernel K
# Hyperparameters: scales S = {0.5, 1.0, 2.0} (bandwidth multipliers on median pairwise distance),
#   entropy budget tau = 0.25, residual threshold rho (calibrated, see step 5),
#   inflation step delta = max(1, ceil(0.05 * B0)), max rounds R = 4,
#   reference subset size B_ref = ceil(0.25 * B0), low-res proxy factor 0.5

1. Build similarity matrix M = K(F, F) over scales S (N*P x N*P, float32).
2. Compute exponential spectral entropy H(M); set base budget B0 = ceil(tau * H(M)).
3. Select anchors A = deterministic_max_coverage(M, B0); link each anchor a in A
   to its top-k associated features L(a) under the same kernel (k = 8).
4. Compute residual surrogate R(A): for each held-out feature cluster c not covered by A,
   R_c = || f_c - sum_{a in A} w_{c,a} * g(L(a)) ||^2, with w from kernel weights;
   R(A) = weighted mean of R_c over clusters weighted by cluster mass.
   Also compute the kernel-degeneracy diagnostic D(A) = spectral entropy of the
   residual covariance matrix Cov({R_c}) over uncovered clusters.
5. Calibrate threshold rho on noisy-pose and OOD validation episodes: fit a monotone
   quantile map from R(A) to held-out synthesis PSNR residual, set rho at the 90th
   percentile of episodes whose PSNR drop exceeds 0.5 dB. Calibration set size: 512
   episodes (256 noisy-pose, 256 OOD), each with 8 held-out target views.
6. Certification loop (up to R = 4 rounds):
   if R(A) <= rho and D(A) <= D_max (D_max = 95th percentile of D on clean validation):
       emit (A, R(A), certified=True)
   else:
       inflate B <- B + delta, reselect A by maximum coverage, recompute R(A), D(A).
7. Emit (A, R(A), certified) to the 3DGS or latent-NVS decoder.
```

**Why this design.** We chose a reconstruction-tied residual surrogate over a second learned confidence head because the residual is computed directly from the same kernel weights that drive anchor selection, so the certificate and the compression rule share one surface and cannot disagree; accepting the cost that the surrogate is a proxy rather than an exact target-view error. We chose deterministic maximum-coverage reselection with a fixed inflation step delta over query-specific merge trees because query-agnostic reuse is the property that makes ZPressor++ scalable to dense view sets; accepting the cost that inflation is coarse and may over-allocate anchors. We chose to calibrate rho on noisy-pose and OOD validation episodes rather than assume feature coverage is sufficient, because pose noise and OOD content shift the residual-to-fidelity mapping; accepting the cost of requiring a small calibration set. A domain expert would not describe this as a variant of ZPressor++ because ZPressor++ stops at spectral-entropy budgeting and maximum coverage, whereas RCAC adds a residual certificate that can veto and inflate the budget before decoding, changing the compression rule from a representation statistic into a fidelity-consistency check.

**Why it measures what we claim.** The residual surrogate R(A) measures discarded-anchor information relevant to synthesis because the assumption that kernel-weighted reconstruction error over uncovered clusters is monotone in the fidelity loss induced by dropping those clusters; this assumption fails when pose noise corrupts the kernel weights, in which case R(A) reflects kernel misalignment rather than true information loss. The calibrated threshold rho measures the fidelity-consistency boundary because the assumption that the residual-to-PSNR mapping is stable across noisy-pose and OOD episodes; this assumption fails under severe domain shift, in which case rho reflects the calibration distribution rather than the target episode. The inflation decision measures certified compression because the assumption that adding anchors by maximum coverage reduces R(A) monotonically; this assumption fails when the kernel is degenerate, in which case inflation reflects coverage saturation rather than recovered fidelity. The kernel-degeneracy diagnostic D(A) measures whether the residual covariance over uncovered clusters is informative because the assumption that residual variance tracks true information loss; this assumption fails when the kernel is degenerate, in which case D(A) flags coverage saturation rather than recovered fidelity.

## Contribution

(1) A residual-certified anchor compression framework that augments pose-free, query-agnostic anchor budgeting with a reconstruction-tied multi-view residual surrogate and a calibrated inflation loop. (2) A design principle that feature-space coverage statistics must be paired with a reconstruction-tied consistency quantity before being used as an anchor budget, with the certificate computed on the same kernel surface as selection. (3) A calibration protocol mapping residual surrogate values to held-out synthesis fidelity on noisy-pose and OOD validation episodes.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | DL3DV-10K with held-out noisy-pose and OOD episodes | Dense views stress compression; episodes test calibration |
| Primary metric | Synthesis PSNR on held-out target views | Directly measures fidelity loss from discarded anchors |
| Baseline | ZPressor++ | Tests whether certification adds fidelity beyond entropy budgeting |
| Baseline | Fixed-anchor-budget compression | Tests whether adaptive inflation beats static budgets |
| Baseline | Query-specific merge-tree compression | Tests whether query-agnostic reuse costs quality |
| Ablation-of-ours | RCAC without inflation loop | Isolates the veto-and-inflate certification step |
| Ablation-of-ours | RCAC without kernel-degeneracy diagnostic D(A) | Isolates the coverage-saturation guard |
| Diagnostic metric | Spearman correlation between R(A) and actual PSNR drop across anchor budgets | Directly tests the monotonicity assumption |
| Diagnostic metric | Wall-clock overhead of certification loop vs. ZPressor++ | Tests practical feasibility |

### Why this setup validates the claim

The central claim is that a residual certificate tied to the same kernel weights that drive anchor selection can veto and inflate an entropy-derived budget before decoding, converting a representation statistic into a fidelity-consistency check. ZPressor++ is the right primary baseline because it shares the spectral-entropy budgeting and maximum-coverage selection surface, so any gap isolates the certificate rather than the compression paradigm. Fixed-anchor-budget compression tests the sub-claim that adaptive inflation recovers fidelity where a static budget over- or under-allocates, while query-specific merge trees test the sub-claim that query-agnostic reuse is not paid for in quality. The ablation removes only the veto-and-inflate loop, so if the gain survives without it, the certificate is decorative. PSNR on held-out target views is the right metric because the claim is about fidelity loss from discarded clusters, and PSNR directly registers that loss; noisy-pose and OOD episodes are included because the certificate is only meaningful if its threshold transfers to the shifts it was calibrated for. The Spearman correlation diagnostic directly tests the load-bearing monotonicity assumption: if R(A) does not rank-order actual PSNR drop across anchor budgets, the certificate cannot be doing the causal work claimed.

### Expected outcome and causal chain

**vs. ZPressor++** — On a dense-view scene where spectral entropy sets a budget that leaves a few high-mass, poorly covered clusters, ZPressor++ emits anchors without any check on what was discarded, so those clusters are reconstructed from distant anchors and the decoder produces blurred or doubled surfaces. Our method computes R(A) from the same kernel weights, sees the uncovered mass exceed rho, and inflates the budget until coverage recovers. We expect a clear PSNR gap concentrated on dense-view and noisy-pose subsets, with near-parity on clean sparse scenes where the base budget already suffices. We also expect the Spearman correlation between R(A) and actual PSNR drop across anchor budgets to be positive and report its coefficient and 95% confidence interval; if it is weak, the monotonicity assumption is falsified.

**vs. Fixed-anchor-budget compression** — On an OOD scene with unusual feature spread, a fixed budget either over-allocates anchors and wastes capacity or under-allocates and drops coherent regions; because the budget never responds to the scene, the failure is systematic across the episode. Our method starts from the entropy-derived budget and inflates only when R(A) exceeds the calibrated threshold, so allocation tracks observed residual rather than a constant. We expect the gap to widen as scene coverage becomes more heterogeneous, and to shrink to parity on scenes whose entropy estimate already matches their true anchor need.

**vs. Query-specific merge-tree compression** — On a scene with pose noise, a per-query merge tree rebuilds anchors for each target camera and can chase corrupted kernel weights, producing inconsistent anchor sets across nearby queries and flicker between rendered views. Our method builds one query-agnostic anchor set and certifies it once, so nearby queries share the same compressed representation. We expect a temporal and multi-view consistency advantage on noisy-pose episodes, with parity on clean poses where per-query trees are already well aligned.

### What would falsify this idea

If the PSNR gain over ZPressor++ is uniform across clean, noisy-pose, and OOD subsets rather than concentrated where the residual surrogate predicts uncovered mass, or if the no-inflation ablation matches the full method, then the certificate is not doing the causal work claimed and the central idea is wrong. Additionally, if the Spearman correlation between R(A) and actual PSNR drop across anchor budgets is weak or its confidence interval includes zero, the load-bearing monotonicity assumption is falsified.

## References

1. ZPressor++: Adaptive Bottleneck-Aware Compression for Scalable Feed-Forward NVS
