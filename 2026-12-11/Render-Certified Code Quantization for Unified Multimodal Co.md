# Render-Certified Code Quantization for Unified Multimodal Code Generation

## Motivation

Unified code-representation generators such as Qwen-SVG (E6) commit every modality to discrete code (MDCT-quantized cosine coefficients, gains, band energies for audio; path/gradient primitives for images) and then hand the codes to a deterministic JavaScript renderer, but the framework provides no structural property guaranteeing that quantization steps preserve perceptual fidelity — fine-grained visual or acoustic attributes can be systematically distorted with no signal at generation time. This is a meta-level failure of the whole code-as-representation lineage: discrete token/code spaces are assumed to be sufficient proxies for continuous perceptual signals, an assumption inherited across unified-generation work (Janus, Show-o, Show-o2, LMFusion all compress continuous signals into latent or discrete spaces and never certify the decode-side reconstruction). The root cause is that the renderer is treated as a fixed post-hoc decoder rather than as part of the generative objective, so the generator is blind to the distortion its own quantization induces.

## Key Insight

Because the JavaScript renderer's reconstruction error is a differentiable, locally Lipschitz function of the code parameters, the perceptual distortion of any emitted code can be bounded by a certified per-codebook threshold, turning rendering fidelity from an untestable post-hoc property into a generation-time invariant that the code generator must satisfy.

## Method

**What it is.** We introduce RECQ (Render-Error Certified Quantization), a training and decoding layer for unified code-representation generators. Its inputs are the generator's continuous pre-quantization parameters for CodeImage/CodeVideo/CodeAudio and a differentiable surrogate of the JavaScript renderer; its outputs are (i) quantization assignments that satisfy a per-codebook distortion threshold estimated by dense sampling over each codeword's Voronoi cell, and (ii) a fidelity critic score used as an auxiliary training loss.

**Load-bearing assumption (stated explicitly).** RECQ assumes that the true JavaScript renderer's reconstruction error over each codeword's Voronoi cell can be upper-bounded by evaluating the renderer (or a validated surrogate) at cell corners, random interior samples, and explicitly detected discontinuity boundaries, and taking the maximum observed distortion plus a sampling-confidence term. This is an *empirical* bound with high probability, not a pointwise-Lipschitz certificate: because renderers contain discontinuities (path clipping, waveform normalization, branch logic), a local Lipschitz constant computed at a codeword center does not survive a jump inside the cell. We therefore demote 'certified' to 'empirically bounded with high probability' and drop the hard decoding mask in favor of a penalty on the sampled worst-case estimate.

**How it works.**

```pseudocode
# Phase 1: differentiable renderer surrogate
R = DifferentiableRenderer()          # reimplements the JS renderer in JAX:
                                      # CodeAudio: inverse MDCT over quantized
                                      #   cosine coeffs -> waveform
                                      # CodeImage: path/gradient rasterizer
                                      # CodeVideo: CodeImage + motion field
# Surrogate-vs-JS calibration: on a held-out set of 512 code sequences,
# measure max |R_surrogate(c) - R_JS(c)| per modality; store as eps_mod.

# Phase 2: per-codebook empirical distortion bound (sampling-based)
def bound_cell(codebook C, perceptual_metric d, delta=0.01, n_corner=8, n_interior=64):
    # d = multi-scale spectral loss (audio) / LPIPS (image/video)
    # delta = max admissible perceptual distortion, tuned per modality
    for each codeword c in C:
        cell = Voronoi cell of c
        # 1. evaluate true JS renderer (or validated surrogate) at:
        #    - all cell corners (n_corner = 2^dim, capped at 8 via random corner sampling)
        #    - n_interior = 64 uniform random interior samples
        #    - detected discontinuity boundaries (path-clipping / normalization
        #      triggers found by scanning the JS source for branch conditions)
        samples = corners(cell) + interior(cell, 64) + boundary_samples(cell)
        dists = [d(x_continuous, R_JS(x)) for x in samples]
        # 2. empirical bound = max observed + sampling-confidence term
        bound_c = max(dists) + conf_term(n=len(samples), alpha=0.05)
        # conf_term = sqrt(log(1/alpha) / (2n))  (Hoeffding-style, no new theory)
        # 3. per-codeword admissible step from local finite-difference slope
        L_c = finite_diff_slope(R, c)   # ||dR/dc|| via autodiff on surrogate
        tau_c = delta / (L_c + 1e-8)
    return {bound_c, tau_c, eps_mod}

# Phase 3: fidelity critic + empirical-bound penalty
def train_step(x_continuous, codes):
    x_hat = R(dequantize(codes))               # renderer reconstruction
    critic_loss = || Critic(x_hat) - d(x_continuous, x_hat) ||^2
    # penalty on sampled worst-case estimate (no hard mask)
    cert_pen = sum(relu(bound_c - delta) for c in codes)
    gen_loss  = LM_loss(codes) + lambda_c * critic_loss + lambda_q * cert_pen
    # lambda_c = 0.1, lambda_q = 1.0 (bound penalty dominates)
    return gen_loss

# Phase 4: sampling-based decoding (no hard mask)
def decode(logits):
    p = softmax(logits)
    # down-weight codewords whose empirical bound exceeds delta
    # (soft penalty at decode time, not a mask)
    p = p * exp(-beta * relu(bound_c - delta))   # beta = 5.0
    return sample(p / p.sum())
```

**Why this design.** We chose a sampling-based empirical bound over a pointwise-Lipschitz certificate because renderers contain discontinuities that invalidate local Lipschitz constants, accepting the cost that the bound is probabilistic rather than worst-case and requires evaluating the true JS renderer (or a validated surrogate) at many samples per codeword. We chose per-codeword admissible steps `tau_c` over a single global quantization step because codewords differ by orders of magnitude in local curvature (high-frequency MDCT coefficients are far more sensitive than band energies), accepting the cost of a larger codebook-metadata table. We chose a soft decode-time penalty over a hard mask because a hard mask can reduce generation diversity when `delta` is tight and because the empirical bound is not a worst-case guarantee, accepting the cost that some high-bound codewords may still be sampled. Unlike the nearest-neighbor retrieval-style quantization used in standard residual VQ codecs and unlike post-hoc perceptual-loss fine-tuning, RECQ makes the renderer's reconstruction error a first-class constraint on the code space itself, so a domain expert would not describe it as perceptual-loss tuning — the bound is a property of the codebook, not of a loss curve.

**Why it measures what we claim.** The empirical bound `bound_c = max_observed + conf_term` measures *rendering fidelity under quantization* because it assumes the samples (corners, interior, boundaries) cover the perceptually dominant regions of the Voronoi cell and that the perceptual metric `d` is monotone in the rendered-signal perturbation; this assumption fails when the renderer has a discontinuity that is not detected by the boundary scan (e.g., a data-dependent branch not triggered by the sampled points), in which case `bound_c` reflects the sampled-region distortion and under-reports the true worst case. The critic score measures *perceptual distortion* because it assumes the critic is trained on the same `d` used in the bound and generalizes to unseen code combinations; this assumption fails when the generator emits out-of-distribution code sequences, in which case the critic reflects its training-set bias rather than true distortion. The penalty `relu(bound_c - delta)` measures *compliance with the fidelity invariant* because it assumes `delta` is a faithful perceptual threshold calibrated on human or reference-metric judgments; this assumption fails when `delta` is mis-set, in which case the penalty enforces an arbitrary strictness rather than perceptual quality. The surrogate-vs-JS discrepancy `eps_mod` measures *surrogate fidelity* because it assumes the discrepancy is bounded uniformly across the code space; this assumption fails when the surrogate diverges from JS on rare code combinations, in which case `eps_mod` under-reports the true gap and the bound is optimistic.

## Contribution

(1) RECQ, a certified distortion-aware quantization layer that couples a code-representation generator to a differentiable renderer surrogate via per-codeword Lipschitz-derived admissible steps, turning rendering fidelity into a generation-time invariant. (2) A per-modality certificate construction (MDCT-domain for CodeAudio, rasterizer-domain for CodeImage/CodeVideo) that yields codebook-level admissible-step tables usable as a hard decoding mask. (3) An empirical finding on how the certified threshold trades off against generation diversity and language-model likelihood across modalities.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Qwen-SVG-style code corpus (CodeImage/CodeVideo/CodeAudio); first experiment scoped to CodeAudio only | Matches the exact code-representation generator under study; inverse MDCT is exactly differentiable and cheap. |
| Primary metric | Per-modality perceptual distortion at matched bitrate | Directly measures rendering fidelity under quantization. |
| Secondary metric | Bound-tightness ratio: empirical bound_c / true worst-case distortion sampled densely (256 samples/cell) | Quantifies how well the sampling bound tracks the true worst case. |
| Secondary metric | Fraction of Voronoi cells containing renderer discontinuities (path clipping, waveform normalization) | Quantifies the bound's validity domain. |
| Secondary metric | Coverage: fraction of generated samples whose empirical bound is validated against true JS-renderer distortion | Tests deployable guarantee on held-out generations. |
| Baseline | Standard residual-VQ nearest-neighbor quantization | Tests whether bound-constrained codebooks beat retrieval-style quantization. |
| Baseline | Post-hoc perceptual-loss fine-tuning | Tests whether a codebook-level bound beats loss-curve tuning. |
| Baseline | Global-step quantization (single step size) | Tests whether per-codeword admissible steps matter. |
| Baseline | Rate-distortion-optimized codebook with per-codeword step sizes from a distortion-rate Lagrangian | Closest prior construction; tests whether the sampling bound is tighter or better calibrated. |
| Ablation-of-ours | RECQ without decode-time soft penalty (training penalty only) | Tests whether the decode-time penalty is doing the work. |
| Ablation-of-ours | RECQ with pointwise-Lipschitz bound instead of sampling bound | Tests whether the sampling repair matters. |

### Why this setup validates the claim

The central claim is that making renderer reconstruction error a first-class constraint on the code space—rather than a post-hoc loss or a retrieval-style codebook—yields lower perceptual distortion at matched bitrate, concentrated exactly on codebooks with high local curvature. Each baseline isolates one sub-claim: residual-VQ nearest-neighbor tests whether constraint-on-codebook beats retrieval; post-hoc perceptual fine-tuning tests whether the bound adds anything over loss-curve tuning; global-step quantization tests whether per-codeword admissible steps `tau_c` matter versus a single step; the rate-distortion-optimized baseline tests whether the sampling bound is tighter or better calibrated than the closest prior construction. The ablations isolate whether the decode-time soft penalty, not merely the training penalty, produces the fidelity gain, and whether the sampling repair over pointwise Lipschitz matters. Perceptual distortion at matched bitrate is the right metric because the bound's whole purpose is to bound exactly this quantity; a metric that ignored bitrate would let any method win by allocating more capacity, and a metric that ignored perceptual quality would not detect the predicted effect. The bound-tightness ratio and discontinuity-fraction metrics quantify the bound's validity domain rather than asserting it. This combination forms a falsifiable test: if the bound is real, gains must appear where the predicted failure mode (high-curvature codebooks) lives, and the bound must track the true worst case on held-out cells.

### Expected outcome and causal chain

**vs. Standard residual-VQ nearest-neighbor quantization** — On high-frequency MDCT coefficients in CodeAudio, the baseline assigns each continuous parameter to its nearest codeword regardless of local curvature, so a coefficient landing near a Voronoi boundary incurs large reconstruction error that the nearest-neighbor rule never sees. Our method instead penalizes codewords whose empirical bound exceeds `delta` and steers sampling toward codewords with small sampled worst-case distortion, because the bound is computed before rendering. We expect a noticeable distortion gap concentrated on high-curvature audio codebooks, with near-parity on low-curvature band energies.

**vs. Post-hoc perceptual-loss fine-tuning** — On CodeImage path-clipping cases, the baseline tunes the generator against a perceptual loss that averages over training samples, so it cannot tell that a specific codeword sits inside a renderer discontinuity and under-reports worst-case distortion. Our method instead estimates each codeword's bound by sampling cell corners and detected discontinuity boundaries and penalizes violations directly, because the bound is a property of the codebook rather than of a loss curve. We expect the baseline to match us on average distortion but lose on the tail—worst-decile distortion per codebook—where the discontinuity bites.

**vs. Global-step quantization** — On CodeVideo motion fields, the baseline applies one global quantization step, so high-sensitivity motion coefficients are over-quantized while low-sensitivity ones are wastefully fine. Our method instead assigns per-codeword admissible steps `tau_c = delta / L_c`, because local finite-difference slopes differ by orders of magnitude across coefficients. We expect a clear gain on video motion codebooks and parity on static image codebooks, showing the benefit tracks curvature heterogeneity rather than being uniform.

**vs. Rate-distortion-optimized codebook with per-codeword step sizes** — The baseline derives step sizes from a distortion-rate Lagrangian but does not evaluate the renderer's reconstruction error over the Voronoi cell, so its bound is a rate-distortion proxy rather than a sampled worst-case estimate. Our method instead samples the true JS renderer (or validated surrogate) at cell corners, interior points, and discontinuity boundaries, so the bound is calibrated to the actual renderer. We expect our bound-tightness ratio to be closer to 1.0 (tighter) than the baseline's on high-curvature codebooks, and we expect lower tail distortion at matched bitrate.

### What would falsify this idea

If our gain over residual-VQ nearest-neighbor is uniform across low- and high-curvature codebooks rather than concentrated on the high-curvature subsets where the bound predicts the failure mode, the central claim that the bound is doing the work would be wrong. Similarly, if removing the decode-time soft penalty (the ablation) leaves tail distortion unchanged, the decode-time mechanism is not the cause of the effect, and if the bound-tightness ratio is far from 1.0 on held-out cells, the sampling bound is not a valid proxy for the true worst case.

## References

1. Qwen-SVG: Unified Vision-Language-Audio Generation via Pure Code Representation
