# Cardinality- and Resolution-Conditioned Kernel Scaling for Pull-Push Vector Quantization

## Motivation

Pull-Push Vector Quantization (PPVQ) replaces codebook and commitment losses with a Gaussian-kernel pull-push gradient that keeps codes in use, but its kernel bandwidth and gradient normalization are treated as global constants while the number of codes and the spatial resolution change the total gradient mass each code receives. Across the codebook sizes and resolutions that image-generation tokenizers must span, a single fixed bandwidth therefore cannot jointly preserve per-code learning signal and reconstruction fidelity, and the abstract reports neither utilization nor rFID behavior at other resolutions. This is a structural conditioning gap rather than a tuning issue: the same constant kernel implies different per-code gradient budgets whenever codebook cardinality or feature-map resolution changes.

## Key Insight

Per-code gradient mass in a Gaussian pull-push kernel is proportional to the kernel bandwidth times the local code density and the number of encoder features, so fixing bandwidth makes the effective learning rate per code a function of codebook cardinality and resolution unless the bandwidth is rescaled by the square root of codebook size and resolution to hold per-code gradient mass invariant.

## Method

## CardRes-PPVQ: Cardinality- and Resolution-Conditioned Pull-Push Quantization

**(A) What it is.** CardRes-PPVQ is a drop-in replacement for the PPVQ quantizer inside a VQ tokenizer (FVQ/IBQ encoder-quantizer-decoder). It takes encoder features $z \in \mathbb{R}^{N \times d}$ (where $N = H \times W$ is the feature-map spatial resolution and $d$ the channel width), a codebook $C \in \mathbb{R}^{K \times d}$, and the reconstruction gradient $g = \partial \mathcal{L}_{\mathrm{rec}} / \partial \hat{z}$ at the quantized output; it returns the quantized features and a reconstruction-gradient update to every code in $C$, with the kernel bandwidth and gradient normalization computed from $(K, N)$ rather than held globally constant.

**Load-bearing assumption (stated explicitly).** The design assumes that per-code pull-push gradient mass in the Gaussian kernel scales as $\sigma \cdot \rho_K \cdot N$, where $\rho_K$ is the local code density around a code and $N$ is the number of encoder features, so that a closed-form bandwidth $\sigma \propto K^{0.5} N^{0.5}$ combined with column normalization holds each code's effective learning rate invariant across codebook cardinality and spatial resolution. This assumption presumes codes are approximately uniformly spread over the encoder-feature manifold with density scaling as $1/K$, and that the kernel operates in the small-bandwidth regime where mass grows linearly with $\sigma$ rather than saturating at $N$. It is expected to fail when the codebook is non-uniform or collapsed (so local density is not a function of nominal $K$) or when $\sigma$ exceeds typical nearest-code distances (so kernel mass saturates). The calibration and gating steps below make this assumption empirical and falsifiable rather than an assumed power law.

**(B) How it works.**

```pseudocode
# CardRes-PPVQ forward + gradient routing, per training step
# Inputs: z (N x d encoder features), C (K x d codes), g (N x d reconstruction grad)
# Conditioned constants: sigma0 (reference bandwidth at K0, N0), p (cardinality exponent), q (resolution exponent)
# Calibration constants: calib_quantile (e.g. 0.5), calib_k (e.g. 5), support_floor (e.g. 1e-3)

def cardres_ppvq(z, C, g, K, N, sigma0=1.0, K0=4096, N0=256, p=0.5, q=0.5,
                  calib_quantile=0.5, calib_k=5, support_floor=1e-3):
    # 1. Conditioned bandwidth: scale with codebook cardinality and spatial resolution
    sigma_nominal = sigma0 * (K / K0) ** p * (N / N0) ** q

    # 2. Squared distances between every encoder feature and every code
    D2 = cdist2(z, C)                       # N x K

    # 3. Data-dependent calibration of bandwidth from the empirical nearest-code
    #    distance distribution (per step, no extra parameters): set sigma to a fixed
    #    quantile of the distance to the k-th nearest code, then blend with the
    #    nominal scaling so the power-law hypothesis is testable independently
    d_k = kth_smallest(sqrt(D2), k=calib_k, dim=1)   # N
    sigma_data = quantile(d_k, calib_quantile)
    sigma = 0.5 * sigma_nominal + 0.5 * sigma_data   # calibrated bandwidth

    # 4. Gaussian pull-push kernel over distances
    W = exp(-D2 / (2 * sigma ** 2))         # N x K

    # 5. Normalize gradient mass per code (column normalization) gated by kernel
    #    support: only columns whose unnormalized mass exceeds support_floor are
    #    normalized to unit mass; off-manifold codes keep their raw (small) mass
    #    instead of being inflated to full mass
    col_mass = W.sum(dim=0)                 # K
    supported = col_mass > support_floor    # K (bool)
    Wn = W / col_mass.clamp_min(eps)[None, :]   # N x K, each supported column sums to 1
    Wn = torch.where(supported[None, :], Wn, W) # unsupported columns keep raw W

    # 6. Nearest-code assignment for the forward pass (unchanged from VQ)
    idx = argmin(D2, dim=1)                 # N
    z_q = C[idx]                            # N x d

    # 7. Pull-push gradient routed to every code through the normalized kernel
    #    sign term: +1 when selecting code k would lower the loss, -1 otherwise
    #    (sign of the reconstruction-gradient projection onto code-feature direction)
    proj = (g * (C[None, :, :] - z[:, None, :])).sum(dim=2)   # N x K
    push_pull = sign(proj) * Wn                               # N x K
    grad_C = push_pull.T @ (z - C[None, :, :]) / N            # K x d
    grad_z = g + (push_pull @ (C[None, :, :] - z[:, None, :])) / N  # N x d

    # 8. Utilization monitor (logged jointly with rFID, not used as a loss)
    usage = bincount(idx, minlength=K) / N
    util_entropy = -(usage * log(usage + eps)).sum() / log(K)
    dead_code_frac = (usage == 0).float().mean()
    # Diagnostic for the reachability assumption: kernel mass on dead codes
    dead_mass = col_mass[usage == 0].mean() if (usage == 0).any() else 0.0
    return z_q, grad_C, grad_z, dict(sigma=sigma, sigma_nominal=sigma_nominal,
                                     sigma_data=sigma_data, util_entropy=util_entropy,
                                     dead_code_frac=dead_code_frac, dead_mass=dead_mass)
```

Training uses only the reconstruction loss; `grad_C` is applied to the codebook by standard optimizer update, and `grad_z` is backpropagated to the encoder. The bandwidth exponents $(p, q)$ are set to $(0.5, 0.5)$ by default from the gradient-mass invariance argument below, and are swept in ablation. Utilization statistics, `dead_mass`, and rFID are logged at every evaluation checkpoint. The calibration quantile (`calib_quantile=0.5`), nearest-code index (`calib_k=5`), and support floor (`support_floor=1e-3`) are fixed hyperparameters, not learned parameters, so PPVQ's parameter-free property is preserved.

**(C) Why this design.** We chose a closed-form bandwidth scaling $\sigma \propto K^{p} N^{q}$ over learning the bandwidth because the gradient-mass argument gives a specific exponent (0.5) that can be tested and falsified, whereas a learned bandwidth would confound the conditioning hypothesis with optimizer dynamics and would add parameters that PPVQ deliberately avoids; the cost is that if the true dependence on $K$ or $N$ is non-power-law, the closed form will misfit at extreme cardinalities. We chose column normalization of the kernel over row normalization because per-code gradient mass, not per-feature mass, is the quantity the motivation names, accepting that row normalization would instead equalize the influence of each encoder feature and could starve rarely-selected features. We chose to monitor utilization entropy and dead-code fraction jointly with rFID rather than adding a utilization loss because PPVQ's central claim is training with the reconstruction loss alone, and re-introducing an auxiliary utilization term would collapse CardRes-PPVQ back toward the auxiliary-loss methods (VQ-VAE codebook/commitment losses) that PPVQ was designed to replace; the cost is that utilization is diagnostic rather than directly optimized. The data-dependent calibration and support gating are included because the power-law scaling is only valid in the small-bandwidth, uniform-density regime; calibrating $\sigma$ from the empirical nearest-code distance distribution and gating normalization by kernel support makes the invariance claim empirical rather than assumed, at the cost of two fixed hyperparameters. This differs from PPVQ, which uses a global constant bandwidth and unnormalized kernel, and from the rotation-trick and meta-quantization lines, which change the gradient estimator or codebook parameterization rather than conditioning the kernel on codebook cardinality and resolution.

**(D) Why it measures what we claim.** The conditioned bandwidth $\sigma(K,N)$ operationalizes "per-code gradient budget invariance" because the Gaussian kernel's column mass scales as $\sigma \cdot \rho_K$ where $\rho_K$ is local code density, so multiplying by $K^{0.5}N^{0.5}$ holds the expected per-code mass constant under the assumption that codes are approximately uniformly distributed over the encoder-feature manifold and that feature count scales linearly with $N$; this assumption fails when the codebook is highly non-uniform or collapsed, in which case the scaling reflects a nominal cardinality rather than the effective number of active codes. The column-normalized kernel $W_n$ measures "equal credit per code" because dividing each column by its total mass makes every code receive unit total pull-push weight under the assumption that all codes are reachable by the encoder features; this assumption fails when a code lies far from the feature manifold, in which case normalization inflates a negligible kernel response into a spurious full-mass update. The support gate and `dead_mass` diagnostic operationalize the reachability assumption because they measure whether a code's unnormalized kernel mass exceeds `support_floor` before normalization; this assumption fails when off-manifold codes have near-zero mass, in which case `dead_mass` reveals the spurious full-mass updates that gating prevents. Utilization entropy and dead-code fraction measure "codebook utilization" because they are computed from the nearest-code assignment histogram under the assumption that assignment frequency tracks code participation in reconstruction; this assumption fails when a code is selected frequently but contributes little to reconstruction, in which case the metric reflects assignment popularity rather than useful code usage. rFID measures "reconstruction fidelity" because it is computed on decoded reconstructions under the assumption that the evaluation distribution matches the training distribution; this assumption fails under distribution shift, in which case rFID reflects generalization gap rather than tokenizer fidelity.

## Contribution

["CardRes-PPVQ, a pull-push vector quantization mechanism whose Gaussian kernel bandwidth and per-code gradient normalization are closed-form functions of codebook cardinality and feature-map resolution, preserving PPVQ's reconstruction-loss-only training.", 'A design principle that per-code gradient mass in kernel-based quantizers should be held invariant under changes in codebook size and resolution, with the square-root scaling exponents as the default and an ablation protocol to test them.', 'A joint utilization-and-rFID evaluation protocol (utilization entropy, dead-code fraction, and rFID logged together across codebook sizes and resolutions) for kernel-based quantizers.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | ImageNet 256×256 | Matches PPVQ evidence and tests resolution scaling |
| Dataset | ImageNet 128×128 and 512×512 | Tests resolution conditioning across N |
| Primary metric | rFID | Directly measures reconstruction fidelity of quantizer |
| Secondary metric | Utilization entropy, dead-code fraction, dead_mass | Diagnoses codebook utilization and reachability |
| Baseline | PPVQ | Isolates effect of conditioned bandwidth and normalization |
| Baseline | FVQ original quantizer | Tests substitution claim against unmodified tokenizer |
| Baseline | IBQ original quantizer | Tests generality across quantizer architectures |
| Baseline | VQGAN original quantizer | Tests generality across a third tokenizer family |
| Ablation-of-ours | CardRes-PPVQ fixed bandwidth | Separates conditioning from PPVQ gradient routing |
| Ablation-of-ours | CardRes-PPVQ no support gate | Tests reachability assumption behind column normalization |
| Ablation-of-ours | CardRes-PPVQ data-calibrated only | Tests empirical calibration vs. power-law scaling |
| Ablation-of-ours | CardRes-PPVQ learned bandwidth | Tests conditioning vs. hyperparameter reparameterization |
| Codebook sizes | K ∈ {1024, 4096, 16384, 65536} | Spans >1 order of magnitude in cardinality |
| Pilot | CIFAR-10 64×64, K ∈ {256, 1024} | Validates scaling law before full sweep |

### Why this setup validates the claim

This design makes the central claim falsifiable by holding the tokenizer architecture and reconstruction-only training fixed while varying only the quantizer. PPVQ is the critical baseline because it already routes reconstruction gradients to every code; any gain over it must come from our cardinality- and resolution-conditioned bandwidth and column normalization rather than from pull-push routing itself. The FVQ, IBQ, and VQGAN original quantizers test whether CardRes-PPVQ is a genuine drop-in improvement across architectures, not an artifact of one codebook design. The fixed-bandwidth ablation is the decisive control: if conditioning is doing the work, removing it should erase the gain at large codebook sizes and higher resolutions. The no-support-gate ablation tests the reachability assumption: if gating matters, removing it should inflate dead-code mass and degrade rFID at large K. The data-calibrated-only ablation tests whether the power-law scaling is doing work beyond empirical calibration. The learned-bandwidth baseline tests whether conditioning is merely a hyperparameter reparameterization. rFID is the right primary metric because the claim is about reconstruction fidelity of the quantized tokenizer, and it is exactly the metric PPVQ reports across codebook sizes, making the comparison direct. The CIFAR-10 pilot validates the scaling law at low cost before committing to the full ImageNet sweep.

### Expected outcome and causal chain

**vs. PPVQ** — When the codebook grows to large cardinality at high spatial resolution, PPVQ's constant bandwidth makes each code's Gaussian pull-push mass shrink because local code density rises and more features compete for each code, so distant or rarely touched codes receive vanishing updates and some remain dead. CardRes-PPVQ instead scales bandwidth with $K^{0.5}N^{0.5}$, calibrates it from the empirical nearest-code distance distribution, and column-normalizes supported codes, restoring unit per-code gradient mass, so we expect a modest rFID advantage over PPVQ that widens at the largest codebook sizes and is near parity at small $K$. At 128×128 and 512×512, the resolution exponent $q$ should produce a similar widening with $N$.

**vs. FVQ original quantizer** — On a case where the encoder feature distribution shifts during training, FVQ's auxiliary codebook and commitment losses pull codes toward encoder features in encoder space rather than along the reconstruction gradient, so codes can be updated in a direction misaligned with reconstruction and rFID plateaus. CardRes-PPVQ routes the reconstruction gradient through a normalized Gaussian kernel, pushing codes away when selection would raise loss, so we expect lower rFID at every tested codebook size, with the gap most visible where auxiliary losses are known to misalign.

**vs. IBQ original quantizer** — When many codes are reachable but unevenly used, IBQ's quantizer leaves some codes with negligible gradient mass, so utilization entropy stays low and dead-code fraction stays high even as rFID improves slowly. CardRes-PPVQ's column normalization gives every reachable code equal total pull-push weight, so we expect higher utilization entropy and lower dead-code fraction jointly with lower rFID, with the utilization gap concentrated at large $K$ where the baseline starves codes.

**vs. VQGAN original quantizer** — VQGAN's codebook and commitment losses similarly misalign code updates with reconstruction, and its quantizer is a third architecture family. We expect CardRes-PPVQ to lower rFID across codebook sizes, with the largest gains at large $K$ and high resolution, confirming the conditioning is not specific to FVQ/IBQ.

**vs. CardRes-PPVQ fixed bandwidth** — Removing the $(K,N)$-conditioned bandwidth and calibration should erase the gain at large $K$ and high $N$, with rFID matching PPVQ, confirming that conditioning is the causal driver.

**vs. CardRes-PPVQ no support gate** — Removing the support gate should inflate `dead_mass` and degrade rFID at large $K$, confirming that the reachability assumption behind column normalization is load-bearing and that gating prevents spurious full-mass updates.

**vs. CardRes-PPVQ data-calibrated only** — If the data-calibrated-only variant matches the full method, the power-law scaling is not doing work beyond empirical calibration; if it underperforms at extreme $K$ or $N$, the closed-form scaling contributes.

**vs. CardRes-PPVQ learned bandwidth** — If a learned bandwidth matches the conditioned version, the conditioning is merely a hyperparameter reparameterization; if it underperforms or adds instability, the closed-form conditioning is preferable.

### What would falsify this idea

If CardRes-PPVQ's rFID gain over PPVQ is uniform across all codebook sizes and resolutions rather than concentrated at large $K$ and high $N$, or if the fixed-bandwidth ablation matches the conditioned version everywhere, then the cardinality- and resolution-conditioning claim is wrong and the improvement comes from something other than the proposed mechanism. If the no-support-gate ablation matches the gated version and `dead_mass` is negligible, the reachability assumption is not load-bearing and the column-normalization claim is unsupported.

## References

1. Pull-Push Vector Quantization: Learning Every Code without Auxiliary Losses
