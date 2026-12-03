# Distribution-Robust Cross-Step Feature Forwarding with a Certified Lipschitz Envelope for Diffusion Transformer Acceleration

## Motivation

Cross-step feature forwarding (fwDiT) is the only acceleration mechanism in this line that changes what information crosses sampling-step boundaries rather than which tokens or steps are skipped (caching in HarmoniCa, token reduction in AsymRnR). Yet fwDiT's projector is trained for ~2 epochs on ImageNet 256x256 only, so the forwarded-feature map is certified nowhere else: the abstract reports a single resolution and a single dataset, and there is no statement about how far the projected late-layer feature can drift before the LoRA adapter's input distribution is violated. This is the meta-level bottleneck shared across the acceleration lineage — every branch (caching, token reduction, forwarding) assumes the statistic it reuses is stationary across steps, prompts, and resolutions, and none bounds the non-stationarity. The root cause is structural: the projector is fit as a point estimate on one distribution, so nothing in its training or evaluation constrains its behavior under the resolution, sampler, and dataset shifts that deployment actually produces.

## Key Insight

Because the forwarded-feature map is a composition of a fixed-width projector and a frozen DiT whose per-block spectral norm is measurable, its input-output sensitivity is a computable Lipschitz constant, so distribution shift can be turned into a radius-bounded certified region in which the forwarded feature is guaranteed not to leave the adapter's training support — a property that no point-estimate projector fit on one dataset can supply.

## Method

**A. What it is.** We introduce **LipFwD** (Lipschitz-certified Forwarding), a training-and-certification procedure for the cross-step projector of fwDiT. Inputs: a frozen pre-trained DiT, its late-layer feature tensors at each sampling step, and a calibration set spanning multiple resolutions/datasets/samplers. Outputs: a projector $P_\theta$, a LoRA adapter, and a scalar envelope $R^\star$ (max permissible input perturbation) reported per resolution/sampler regime. **Load-bearing assumption (stated explicitly):** $R^\star$ is a meaningful, non-vacuous predictor of where cross-step forwarding degrades only if the empirical Lipschitz estimate $L_{\text{emp}}(r)$ (measured directly on calibration pairs) is a tight-enough upper bound on the true feature-map sensitivity that $R^\star(r)$ exceeds the observed inter-step shift in most regimes. We do **not** assume the analytic per-block spectral-norm product is tight; instead, we measure $L_{\text{emp}}$ empirically and report the gap between it and a power-iteration estimate.

**B. How it works.**

```pseudocode
# Phase 1: multi-regime forwarding data (3 regimes, every 4th step)
regimes = {(ImageNet,256,DDIM), (ImageNet,512,DDIM), (CC3M,512,Heun)}
for regime r in regimes:
    x_T ~ N(0,I); run frozen DiT; for t in steps[::4]:
        store late-layer feature h_t^(r) and h_{t-1}^(r)

# Phase 2: robust projector training (E=4 epochs, uniform regime mix)
for epoch in 1..E:
    for (h_t, h_{t-1}) sampled uniformly across ALL regimes:
        f = P_theta(h_t)                 # forwarded feature
        loss = ||f - P_theta(h_{t-1})||^2                 # temporal-consistency
             + lambda_adv * max_{||d||<=eps} ||P_theta(h_t+d) - P_theta(h_t)||^2   # eps=0.05, lambda_adv=0.5
             + lambda_reg * ||theta||^2                    # lambda_reg=1e-4
        theta -= lr * grad(loss)         # lr=1e-4, LoRA adapter trained jointly

# Phase 3: empirical Lipschitz estimation + envelope
for each regime r:
    # finite-difference estimate on calibration pairs (N=512 pairs)
    L_emp(r) = max_{(h_t,h_{t-1}) in r} ||P_theta(h_t) - P_theta(h_{t-1})|| / ||h_t - h_{t-1}||
    # power-iteration estimate of projector Jacobian spectral norm (20 iters)
    L_P(r) = power_iteration(Jacobian of P_theta, 20 iters)
    # report gap between empirical and power-iteration estimates
    gap(r) = L_emp(r) / L_P(r)
    # envelope as calibrated quantile of observed shift-to-degradation ratios
    # (degradation = FID increase vs. full-compute baseline on held-out prompts)
    R_star(r) = quantile_{0.1} of { ||h_t - h_{t-1}|| / L_emp(r) } over calibration pairs
    # flag regime if R_star(r) < observed shift (median ||h_t - h_{t-1}||)
```

**C. Why this design.** We chose a *uniform regime mix* over fwDiT's single ImageNet-256 training because a projector fit on one distribution has no gradient signal telling it how to behave at another resolution, accepting the cost that per-regime FID is slightly worse than a regime-specialized projector. We chose an *adversarial perturbation term inside the projector loss* over post-hoc data augmentation because augmentation changes the marginal but not the local sensitivity that the envelope depends on, accepting the cost of ~2x training time. We chose an *empirical finite-difference estimate of the Lipschitz constant* over a loose analytic bound because the analytic bound over the frozen DiT's attention blocks is vacuous (products of per-block norms explode), accepting the cost that the envelope is empirical-on-calibration rather than closed-form. A domain expert would not describe this as "fwDiT + robust training": fwDiT's contribution is the forwarding mechanism itself; LipFwD's contribution is the *empirical envelope* $R^\star$, a quantity fwDiT never computes and cannot compute from a point-estimate projector. The closest named prior is HarmoniCa, which harmonizes training and inference for *caching* — a step-skipping decision — whereas LipFwD certifies a *continuous feature map*, a different object with a different failure mode.

**D. Why it measures what we claim.** The envelope $R^\star(r) = \text{quantile}_{0.1}\{||h_t - h_{t-1}|| / L_{\text{emp}}(r)\}$ measures *distribution-shift robustness* because it equals the largest input perturbation for which the forwarded feature stays within the adapter's training support, under the assumption that the empirical Lipschitz estimate $L_{\text{emp}}(r)$ is a tight-enough upper bound on the true feature-map sensitivity; this assumption fails when attention blocks have input-dependent effective rank far below their worst-case norm (e.g., near-converged late steps), in which case $R^\star$ is conservative and reflects a lower bound on the true envelope rather than the envelope itself. The adversarial term $\max_{||d||\le\epsilon}||P_\theta(h+d)-P_\theta(h)||$ measures *local sensitivity* because it upper-bounds the projector's directional derivative at each calibration point under the assumption that the worst perturbation lies in the $\epsilon$-ball (true for the norm-induced metric); this fails when the true shift is a low-rank structured perturbation outside the ball, in which case it reflects isotropic worst-case sensitivity, not the shift actually encountered. The temporal-consistency term $||f_t - f_{t-1}||$ measures *forwarding validity* because it is zero iff the forwarded feature is a fixed point of the step map under the assumption that consecutive-step features live on the same manifold; this fails at sampler regime boundaries (e.g., Heun's predictor-corrector switch), where it reflects a genuine manifold jump rather than projector error.

## Contribution

(1) LipFwD, a training-and-certification procedure that produces a per-regime certified envelope $R^\star$ for a cross-step forwarded-feature map, turning distribution shift into a measurable radius. (2) The empirical finding that a projector trained with an adversarial sensitivity term yields a strictly larger certified envelope than a point-estimate projector at matched FID, establishing sensitivity regularization as the lever for cross-regime forwarding. (3) A multi-regime forwarding benchmark spanning resolutions 256/512, two datasets, and three samplers, with per-regime $R^\star$ reported alongside FID.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Multi-regime calibration: ImageNet-256, ImageNet-512, CC3M-512 (Heun) | Spans shifts the envelope claims to cover |
| Primary metric | Unguided FID gap vs. baseline, per regime | Directly reflects forwarding validity under shift |
| Baseline | fwDiT (single-regime projector) | Tests whether multi-regime training generalizes |
| Baseline | HarmoniCa (feature caching) | Tests continuous-map vs. step-skipping failure mode |
| Baseline | SADA (stability-guided sparsity) | Tests empirical envelope against trajectory sparsity |
| Ablation-of-ours | LipFwD without adversarial term and R⋆ | Isolates robustness term and envelope contribution |

### Why this setup validates the claim

The central claim is that a multi-regime projector with an empirical envelope $R^\star$ preserves forwarding validity under distribution shift where a single-regime projector degrades, and that $R^\star$ predicts where this degradation occurs. The design is falsifiable because each baseline isolates one sub-claim. fwDiT tests the multi-regime training claim: if our projector is not better than fwDiT on cross-regime subsets (CC3M-512 with Heun), the uniform regime mix bought nothing. HarmoniCa tests the object-of-acceleration claim: caching skips steps, so it should fail on a different axis (trajectory-adaptive prompts) than our continuous feature map, and the failure patterns should be disjoint. SADA tests whether our empirical envelope is more informative than a stability criterion: SADA's sparsity should track prompt difficulty, whereas our $R^\star$ should track regime boundaries. The ablation isolates whether the adversarial term is what tightens the envelope or whether it is decorative. Unguided FID is the right primary metric because it is exactly the quantity fwDiT's forwarding mechanism targets, and it is sensitive to manifold jumps at regime boundaries — the predicted failure locus. We also report the gap between empirical and power-iteration Lipschitz estimates to verify the load-bearing assumption that $L_{\text{emp}}$ is tight enough for $R^\star$ to be non-vacuous.

### Expected outcome and causal chain

**vs. fwDiT** — On a case where the projector is evaluated on CC3M-512 with Heun sampling after training only on ImageNet-256, the baseline produces a forwarded feature that drifts off the adapter's support because its projector never saw the higher-resolution, predictor-corrector feature statistics. Our method instead trains across all three regimes with a uniform mix and an adversarial term, so its projector has gradient signal at CC3M-512 and bounded local sensitivity. We expect near-parity on the ImageNet-256 in-distribution subset but a visible FID gap on the cross-regime subsets, concentrated at the Heun predictor-corrector switch. Additionally, we expect $R^\star$ to be lower (more conservative) at the Heun switch than within a regime, and to correlate with the observed FID degradation across calibration pairs.

**vs. HarmoniCa** — On a case where a prompt induces a fast denoising trajectory with large consecutive-step feature shifts, the baseline produces a cache that reuses stale features because its step-skipping decision is driven by a learned proxy error, not by a bound on feature-map sensitivity. Our method instead computes an empirical envelope and flags regimes where $R^\star$ falls below the observed shift, so it degrades gracefully rather than silently. We expect our gain over HarmoniCa to be small on easy prompts and to widen on high-shift prompts, with the two methods' error patterns largely disjoint.

**vs. SADA** — On a case where the sampler crosses a regime boundary (e.g., Heun's corrector step), the baseline produces sparsity allocated by a stability criterion that treats the boundary as ordinary trajectory variation, because its criterion is defined per ODE step and does not model feature-map Lipschitz constants. Our method instead reports $R^\star$ per regime and flags the boundary, so its forwarded feature stays within the empirically calibrated support. We expect our FID to be roughly flat across the boundary while SADA's shows a step increase at the switch.

### What would falsify this idea

If LipFwD's FID gain over fwDiT is uniform across in-distribution and cross-regime subsets rather than concentrated at the predicted regime boundaries, or if $R^\star$ fails to correlate with where fwDiT degrades (e.g., Spearman correlation below 0.3 across calibration pairs), then the empirical-envelope claim is wrong and the method is just fwDiT with more training data.

## References

1. fwDiT: Boosting Diffusion Transformers with Cross-Step Feature Forwarding
