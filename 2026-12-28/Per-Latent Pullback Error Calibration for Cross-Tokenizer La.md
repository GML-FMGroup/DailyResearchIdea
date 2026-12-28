# Per-Latent Pullback Error Calibration for Cross-Tokenizer Latent Hubs

## Motivation

Across latent-space alignment work, alignment quality is optimized only in aggregate: UniLatent's spectral pullback and two-hop routing are evaluated by pooled reconstruction, editing, and speed metrics, while AlignVLM and LABridge likewise report dataset-level alignment scores. This structural property—a single global alignment objective standing in for per-sample latent fidelity—means a downstream decoder receiving a hub latent cannot tell whether that particular representation lies in a well-aligned region or a drifted one, and the failure is invisible because no per-latent error signal is ever estimated or calibrated.

## Key Insight

Because the spectral pullback residual for an unseen tokenizer is a deterministic, computable function of the anchor-tuple geometry and the sample's latent, a split-conformal quantile over held-out anchor residuals yields a per-latent error interval whose coverage is finite-sample valid under exchangeability, turning an aggregate alignment objective into a calibrated per-sample reliability signal that no pooled metric can provide.

## Method

## Pullback Error Calibration (PEC)

**(A) What it is.** PEC augments UniLatent's offline spectral pullback with a per-latent alignment-error estimator and a split-conformal calibration layer. Inputs: an unseen tokenizer's latent $z_t$, its codec embedding, the anchor-tuple set, a held-out calibration split of anchor pairs, and a small unlabeled sample of deployment-tokenizer latents (used only to estimate a density ratio, no labels). Outputs: a point estimate $\hat{e}(z_t)$ of pullback residual, a calibrated interval $[\hat{e}-q_\alpha(z_t),\ \hat{e}+q_\alpha(z_t)]$ whose half-width is a function of the latent, and a reliability score $r(z_t)=1/\big(1+\hat{e}(z_t)/q_\alpha(z_t)\big)$ consumed by downstream decoders for weighting or rejection.

**Load-bearing assumption (stated explicitly).** PEC assumes that held-out anchor-tuple pullback residuals are exchangeable with, and representative of, the residuals of unseen-tokenizer latents at deployment. This is the assumption that makes a split-conformal quantile computed on anchors yield valid per-latent coverage and a reliability score that tracks true pullback drift. It is definitionally strained: anchors lie inside the geometry used to fit the analytic phase core and symmetric grafting, while deployment targets are unseen video codecs whose latents may lie outside that hull. PEC therefore does not rely on the anchor quantile alone; it estimates a density ratio between anchor and deployment latents and uses weighted conformal quantiles, and it makes the interval half-width latent-dependent so that the interval can widen off-hull as the routing rule assumes.

**(B) How it works.**

```pseudocode
# Phase 0: Offline (once per unseen tokenizer, on anchor tuples)
# Anchor set: 13-VAE anchor tuples from UniLatent; split 80/20 train/calibration
# (n_cal = 20% of anchors; report the exact count per codec pair)
for each anchor tuple (z_a, z_b) with known canonical target u*:
    u_hat = spectral_pullback(z_a)          # UniLatent analytic phase core + symmetric grafting
    r_i   = ||u_hat - u*||_2                 # realized pullback residual (ground truth on anchors)

# Phase 1: Fit per-latent residual predictor (small MLP, 2x256, GELU)
features(z) = [z, ||z||_2, phase_core_energy(z), spectral_singular_values(z), dist_to_nearest_anchor(z)]
train MLP on {(features(z_a), log r_i)} with Huber loss (delta=0.1), 80/20 anchor split
# Also fit a scalar scale head sigma(features(z)) = softplus(w^T features(z) + b)
# on the same training split, regressing |log r_i - MLP(features(z_a_i))| with MSE loss;
# this makes the conformal half-width a function of the latent rather than a global constant.

# Phase 2: Shift-aware split-conformal calibration on held-out 20% anchors
# Estimate density ratio w(z) = p_deploy(z) / p_anchor(z) between a small unlabeled
# sample of deployment-tokenizer latents (e.g., 512 latents) and the anchor latents,
# via a logistic-regression classifier on the same feature vector (probability ratio).
s_i = |log r_i - MLP(features(z_a_i))| / sigma(features(z_a_i))   # normalized nonconformity
q_alpha = weighted_quantile({s_i}, {w(z_a_i)}, ceil((n+1)(1-alpha))/n)   # alpha = 0.10 -> 90% coverage
# If the deployment sample is unavailable, fall back to unweighted quantile and report it as such.

# Phase 3: Inference per latent
for z_t:
    e_hat = exp(MLP(features(z_t)))
    half_width = sigma(features(z_t)) * q_alpha
    interval = [e_hat * exp(-half_width), e_hat * exp(+half_width)]
    r = 1 / (1 + e_hat / median_anchor_residual)
    emit (e_hat, interval, r) to downstream decoder

# Phase 4: Downstream use (decoder-side, no retraining of UniLatent)
#   decoder weights its cross-tokenizer translation by r;
#   if interval lower bound > tau_drift, route through two-hop anchor path instead of direct pullback
#   tau_drift is set on a held-out set of tokenizers disjoint from both anchor and deployment codecs,
#   by choosing the threshold that minimizes realized decoder error on that held-out set.
```

**(C) Why this design.** We chose a *split-conformal quantile over anchor residuals* rather than a learned uncertainty head (e.g., heteroscedastic Gaussian NLL) because conformal coverage is finite-sample valid under exchangeability without assuming the residual is Gaussian, accepting the cost that coverage degrades if unseen latents violate exchangeability with anchors—which is why the quantile is weighted by an estimated density ratio and the half-width is scaled per latent. We chose *log-residual regression with Huber loss* over direct residual regression because pullback residuals span orders of magnitude across codecs and a log scale stabilizes the predictor, accepting that near-zero residuals are slightly over-penalized. We chose to *reuse UniLatent's existing anchor tuples* rather than collect new paired data because the anchor set already defines the pullback geometry and requires no extra pixel supervision, accepting that calibration is only as broad as anchor coverage. We chose a *decoder-side reliability score with a two-hop fallback rule tied to the interval lower bound* rather than a learned gate because the fallback threshold is set by a conformal quantity, not a self-confidence logit—distinguishing this from log-prob gating (Kadavath et al.) and from a two-module router, since the decision rule is a closed-form inequality on the calibrated interval. An expert would not describe PEC as 'UniLatent + calibration' because the conformal layer changes the *decision surface* of two-hop routing itself: routing is now conditioned on per-latent certified error rather than on a global bridge budget.

**(D) Why it measures what we claim.** The quantity $\hat{e}(z_t)=\exp(\text{MLP}(\text{features}(z_t)))$ measures per-latent pullback alignment error because the assumption that anchor-tuple residuals are representative of unseen-latent residuals (feature-space exchangeability) makes the regressor's output equivalent to the true spectral pullback residual; this assumption fails when an unseen tokenizer produces latents outside the anchor convex hull, in which case $\hat{e}$ reflects extrapolation error of the regressor rather than true pullback drift. The conformal half-width $\sigma(\text{features}(z_t))\,q_\alpha$ measures calibrated uncertainty of that error because the assumption that held-out anchor nonconformity scores (weighted by the density ratio) are exchangeable with test scores makes the interval's marginal coverage equal to $1-\alpha$; this assumption fails under distribution shift between anchor and deployment codecs, in which case the interval reflects anchor-split coverage rather than deployment coverage. The reliability score $r(z_t)=1/(1+\hat{e}/\text{median anchor residual})$ measures downstream usability because the assumption that decoder degradation is monotone in pullback residual makes $r$ equivalent to expected translation fidelity; this assumption fails when a decoder is robust to residual magnitude but sensitive to residual direction, in which case $r$ reflects magnitude-only risk and misses directional drift. The fallback threshold $\tau_{\text{drift}}$ measures the boundary between direct pullback and two-hop routing because the assumption that the interval lower bound tracks realized decoder error makes the inequality a valid routing rule; this assumption fails when the interval is miscalibrated on the deployment codec, in which case $\tau_{\text{drift}}$ reflects anchor-split error rather than deployment error.

## Contribution

["A per-latent pullback error calibration layer (PEC) that couples a residual regressor over UniLatent's anchor-tuple geometry with split-conformal quantiles to emit certified per-latent error intervals and a reliability score.", 'A decoder-side routing rule in which two-hop anchor routing is triggered by a calibrated interval lower bound rather than a global bridge budget, converting aggregate alignment into per-sample reliability-conditioned translation.', 'An evaluation protocol measuring per-sample error coverage and downstream decoder degradation as a function of predicted alignment error across heterogeneous 2D/3D VAE pairs.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | UniLatent 13-VAE anchor tuples, unseen video codecs | Directly tests pullback on held-out tokenizers |
| Dataset (shift diagnostic) | Held-out tokenizer set disjoint from anchor and deployment codecs | Measures exchangeability gap and sets tau_drift |
| Primary metric | Calibrated coverage plus selective translation error | Coverage tests calibration; error tests routing benefit |
| Secondary metric | Coverage-vs-shift curve and two-sample test between anchor and unseen-codec residuals | Quantifies the exchangeability gap directly |
| Baseline | Full-budget pairwise bridges | Tests whether PEC matches dense bridges selectively |
| Baseline | Global two-hop routing | Tests whether per-latent certified error beats fixed routing |
| Baseline | Uncalibrated MLP residual score | Tests whether conformal calibration changes decisions |
| Baseline | Unweighted split-conformal (no density ratio) | Tests whether shift-aware weighting drives coverage |
| Ablation-of-ours | PEC without interval fallback | Isolates routing rule from error estimation |
| Ablation-of-ours | PEC with global-constant half-width (no sigma head) | Tests whether latent-dependent width drives off-hull widening |
| Ablation-of-ours | PEC with each MLP feature removed in turn | Shows which features drive residual prediction |
| Ablation-of-ours | PEC with 5 random anchor splits | Reports variance of q_alpha across splits |

### Why this setup validates the claim

The claim has two coupled parts: the per-latent residual predictor must be calibrated on unseen tokenizers, and the calibrated interval must improve decoder-side routing. The UniLatent anchor tuples and unseen video codecs are the right testbed because they supply known canonical targets for calibration while forcing evaluation on tokenizers outside the anchor set, exactly where exchangeability is strained. Full-budget pairwise bridges test the upper-bound translation quality that PEC should approach only on reliable latents; global two-hop routing tests whether a fixed bridge budget misses cases that per-latent error would catch; the uncalibrated MLP score tests whether conformal quantiles, not just regression, drive the gain; the unweighted split-conformal baseline tests whether the density-ratio weighting is what restores coverage under the anchor-to-deployment shift. The ablation removing the interval-triggered fallback isolates the routing rule from error estimation, and the ablation replacing the latent-dependent half-width with a global constant tests whether the interval can actually widen off-hull as the routing rule assumes. Coverage plus selective translation error is the right metric because it jointly detects miscalibration and the downstream consequence of routing decisions, rather than rewarding raw predictor accuracy that may not change behavior. The coverage-vs-shift curve and two-sample test make the exchangeability assumption empirically checkable rather than asserted.

### Expected outcome and causal chain

**vs. Full-budget pairwise bridges** — On an unseen video codec whose latents fall near the anchor convex hull, the pairwise bridge baseline produces high translation quality but at full bridge cost, because it applies dense pairwise mappings uniformly. Our method instead estimates a low residual for those latents, assigns high reliability, and uses direct pullback with a narrow calibrated interval, because the anchor residuals are representative there. We expect near-parity in translation error on in-hull latents with a clear reduction in bridge usage, and a visible gap only on out-of-hull latents where the interval widens and routing falls back.

**vs. Global two-hop routing** — On a case where an unseen tokenizer has a few high-drift latents mixed with well-covered ones, global two-hop routing produces unnecessary two-hop translations for the well-covered latents and still misses the drift because its decision is tokenizer-global, not per-latent. Our method instead computes a per-latent interval and routes only when the lower bound exceeds the drift threshold, because the conformal quantity is conditioned on each latent's features. We expect lower average translation error on mixed-drift tokenizers and a routing pattern concentrated on the predicted high-residual subset, with parity on uniformly well-covered tokenizers.

**vs. Uncalibrated MLP residual score** — On a deployment codec shifted from the anchor distribution, the uncalibrated MLP produces a confident point estimate that understates residual on extrapolated latents, because it has no finite-sample coverage guarantee and its log-residual regression extrapolates smoothly. Our method instead inflates the interval through the conformal quantile and triggers fallback when the lower bound crosses the threshold, because calibration is anchored to held-out anchor nonconformity scores. We expect the uncalibrated variant to show worse selective error and overconfident routing on the shifted subset, while PEC maintains closer-to-nominal coverage and routes more of those latents through two-hop paths.

**vs. Unweighted split-conformal (no density ratio)** — On a deployment codec whose latent distribution differs from the anchor distribution, unweighted split-conformal computes q_alpha from anchor nonconformity scores alone, so its coverage on deployment latents is a statement about the anchor split rather than the deployment distribution. Our method instead weights anchor nonconformity scores by the estimated density ratio between anchor and deployment latents, so the quantile targets the deployment distribution. We expect the unweighted variant to show coverage below nominal on shifted codecs and to route fewer high-drift latents through two-hop paths, while PEC's coverage stays closer to nominal and its routing decisions align more closely with realized decoder error.

### What would falsify this idea

If PEC's gain over global two-hop routing is uniform across all latent subsets rather than concentrated on the high-predicted-residual, out-of-hull subset, then the per-latent certified error is not driving the improvement and the central claim is wrong. Likewise, if calibrated coverage on unseen codecs is far below nominal while the uncalibrated MLP matches PEC's routing decisions, the conformal layer is not doing the work attributed to it; and if the density-ratio weighting does not improve coverage over unweighted split-conformal on shifted codecs, the shift-aware calibration is not addressing the exchangeability gap it was added for.

## References

1. UniLatent: Scalable Latent Alignment Across Heterogeneous Image and Video VAEs
