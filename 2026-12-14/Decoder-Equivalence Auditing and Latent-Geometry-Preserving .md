# Decoder-Equivalence Auditing and Latent-Geometry-Preserving Distillation for Unified RGB–RGBA Image Generation

## Motivation

Qwen-Image-2.1 asserts that latent-aligned RGB and RGBA VAEs permit decoder swap without retraining and that decoupled RGB–RGBA post-training followed by on-policy distillation preserves RGB quality, but the abstract reports no evidence that the two decoder paths remain representationally equivalent or that the hybrid-granularity causal mask preserves cross-modal alignment. Structurally, decoupled post-training optimizes two different decoders on different objectives while only the RGB latent space is directly trained, so the RGBA decoder is a fixed readout whose compatibility with drifted RGB latents is an assumption rather than an enforced invariant. This is the recurring meta-level gap of treating latent alignment as a one-time architectural property instead of a property that must be audited and maintained through every post-training stage.

## Key Insight

Decoder equivalence is a metric-preserving readout invariant between two fixed decoders, so it can be measured directly as latent-distance, Jacobian-spectrum, and conditional-KL discrepancies and maintained during on-policy distillation by anchoring the RGBA path to the RGB path through decoder-swap and round-trip consistency rather than trusting static VAE alignment.

## Method

## What it is
**LEDA (Latent-Equivalence Decoder Audit)** is an audit-plus-regularizer for Qwen-Image-2.1's unified RGB–RGBA pipeline. Inputs are matched text prompts and image latents; outputs are (i) an equivalence report over pairwise latent distances, local Jacobian spectra, and reconstruction/conditional KL between the RGB-decoder and RGBA-decoder paths, and (ii) a modified on-policy distillation loss that adds a decoder-swap/cycle-consistency anchor.

**Load-bearing assumption (stated explicitly):** LEDA assumes the RGB and RGBA decoders are approximately isometric, locally equivalent readouts of one shared latent space, so that round-trip encoding is approximately the identity on decoder-manifold latents and decoder-swap/cycle-consistency residuals measure decoder-induced drift rather than ordinary autoencoder reconstruction error. This assumption is not taken on faith: Phase 0 calibrates it on the released checkpoints before any post-training, and Phase 2's anchor is defined as a baseline-subtracted, cross-decoder discrepancy so that encoder non-invertibility cancels rather than being mistaken for drift.

## How it works

```pseudocode
# Phase 0: Assumption calibration on released checkpoints (no training)
# Measure the assumption's own residuals before any post-training update.
for image x in calibration_set:                          # 512 real images, fixed seed
    z_rgb  = Encode_RGB(x)  ; z_rgba = Encode_RGBA(x)
    e_rgb  = || Encode_RGB(Decode_RGB(z_rgb))  - z_rgb  ||_2   # encoder non-invertibility, RGB
    e_rgba = || Encode_RGBA(Decode_RGBA(z_rgba)) - z_rgba ||_2 # encoder non-invertibility, RGBA
    e_cross = || Encode_RGBA(Decode_RGB(z_rgb)) - z_rgb ||_2   # cross-decoder swap residual
report_calib = {mean, p95 of e_rgb, e_rgba, e_cross}
# These are the reference floors; Phase 2 residuals are reported relative to them.

# Phase 1: Decoder-equivalence audit (no training)
for prompt p in matched_prompt_set:                      # 2k prompts, fixed seed
    z_rgb = Encode_RGB(Generate_RGB(p))                   # latent in RGB latent space
    z_rgba = Encode_RGBA(Generate_RGBA(p))               # latent in RGBA latent space
    # 1a. pairwise latent distance preservation
    D_lat = | ||z_rgb - z_rgb'|| - ||z_rgba - z_rgba'|| |  # over prompt pairs (p,p')
    # 1b. local Jacobian spectrum of each decoder at z
    #     (Hutchinson trace estimation, 16 random probes, not full SVD)
    J_rgb  = d Decode_RGB(z_rgb)/dz   ; J_rgba = d Decode_RGBA(z_rgba)/dz
    D_spec = Wasserstein( singular_values(J_rgb), singular_values(J_rgba) )
    #     reported only after Procrustes/CCA alignment of the two Jacobians,
    #     so rotation-invariant spectrum agreement is not mistaken for equivalence
    # 1c. reconstruction + conditional KL between decoder paths
    D_rec  = || Decode_RGB(z_rgb) - Decode_RGBA(z_rgb) ||_1
    D_kl   = KL( p(x|p, RGB-decoder) || p(x|p, RGBA-decoder) )
report = aggregate(D_lat, D_spec, D_rec, D_kl)           # equal weights, sensitivity over {0.1,0.3,0.6}

# Phase 2: Latent-geometry-preserving on-policy distillation
for each on-policy rollout (p, x_sample, z_sample):
    # standard Qwen-Image-2.1 on-policy distillation loss L_distill (unchanged)
    # added anchor terms, restricted to on-manifold latents:
    z_on = Encode_RGB( Decode_RGB(z_sample) )             # project rollout latent onto decoder manifold
    z_rgb_rt  = Encode_RGB( Decode_RGB(z_on) )            # RGB round-trip
    z_rgba_rt = Encode_RGBA( Decode_RGBA(z_on) )          # RGBA round-trip
    # cross-decoder discrepancy: encoder non-invertibility cancels
    L_cycle   = || z_rgba_rt - z_rgb_rt ||_2^2
    x_swap    = Decode_RGBA( z_on )                       # decoder swap
    L_swap    = || Encode_RGBA(x_swap) - z_rgb_rt ||_2^2
    # baseline-subtracted against Phase 0 calibration floors
    L_anchor  = lambda_c * max(0, L_cycle - e_cross_calib) + lambda_s * max(0, L_swap - e_cross_calib)
    # lambda_c=0.1, lambda_s=0.1; e_cross_calib from Phase 0
    L_total   = L_distill + L_anchor
    update model on L_total

# Phase 3: Causal-mask equivalence benchmark
for mask in {hybrid(token-level text, chunk-level image), uniform causal}:
    run controlled alignment benchmark (prompt-image alignment + text rendering)
    report alignment gap between the two masks
```

## Why this design
We chose to audit decoder equivalence with three complementary quantities (latent-distance preservation, Jacobian-spectrum Wasserstein distance, and conditional KL) rather than a single reconstruction error because decoder equivalence is a readout property that can fail in geometry even when pixel reconstruction looks fine; accepting the cost that three metrics are harder to aggregate into one scalar and require matched prompt pairs. We chose to add the anchor as a cycle-consistency plus decoder-swap loss during on-policy distillation rather than freezing the RGBA decoder or retraining it from scratch because freezing cannot correct drift induced by the RGB-side RL and continual-training updates, while retraining discards the latent-alignment claim entirely; accepting the cost that the anchor adds two encoder passes per rollout. We chose to evaluate the hybrid-granularity causal mask against a uniform causal mask on a controlled alignment benchmark rather than on the full generation suite because the claim is about cross-modal causal-mask equivalence, which is only identifiable when prompt complexity and image chunking are held fixed; accepting the cost that the benchmark is narrower than end-to-end quality evaluation. A domain expert would not describe this as a variant of standard consistency regularization (e.g., CycleGAN-style cycle loss) because the anchor is applied across two fixed decoders sharing one latent space, so it enforces a cross-decoder readout invariant rather than a domain-translation mapping between two separate latent spaces.

## Why it measures what we claim
`D_lat` (pairwise latent-distance preservation) measures decoder-equivalence invariance because the assumption that both decoders are isometries on the shared latent space makes distance preservation equivalent to readout equivalence; this assumption fails when the RGBA decoder has a different local metric (e.g., after transparency-aware continual training), in which case `D_lat` reflects a global scale mismatch rather than a functional incompatibility. `D_spec` (Jacobian-spectrum Wasserstein distance) measures local geometric compatibility because the assumption that decoder Jacobians share singular-value spectra when they are locally equivalent makes spectrum distance a proxy for local readout equivalence; this assumption fails when the two decoders differ only by an orthogonal rotation, in which case `D_spec` reflects rotation-invariant spectrum agreement but misses directional mismatch — which is why `D_spec` is reported only after Procrustes/CCA alignment. `D_kl` (conditional KL between decoder paths) measures distributional equivalence of generated images under matched prompts because the assumption that both decoders are conditioned on the same latent and prompt makes KL a direct divergence between output distributions; this assumption fails when prompt conditioning is routed differently through the two decoders, in which case `D_kl` reflects conditioning-path differences rather than latent-geometry drift. `L_cycle` and `L_swap` measure whether the anchor preserves latent geometry through post-training because the assumption that round-trip encoding is identity when latents lie on the decoder's manifold makes round-trip error a direct signal of drift; this assumption fails when the encoder is only approximately inverse, in which case the anchor reflects encoder reconstruction error rather than decoder-induced drift — which is why the anchor is defined as the cross-decoder discrepancy `||z_rgba_rt - z_rgb_rt||` and baseline-subtracted against the Phase 0 calibration floor, so encoder non-invertibility cancels.

## Contribution

(1) A decoder-equivalence audit protocol (LEDA) that jointly measures pairwise latent-distance preservation, local Jacobian-spectrum discrepancy, and conditional KL between RGB- and RGBA-decoder paths on matched prompts, operationalizing the previously unverified latent-alignment claim. (2) A latent-geometry-preserving on-policy distillation objective that adds RGB/RGBA round-trip and decoder-swap consistency anchors to Qwen-Image-2.1's distillation loss, maintaining decoder equivalence through decoupled post-training. (3) A controlled cross-modal causal-mask equivalence benchmark comparing hybrid-granularity (token-level text, chunk-level image) against uniform causal masking on prompt-image alignment.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Matched prompt set with RGB/RGBA pairs (2k prompts, fixed seed) | Enables direct decoder-path comparison under identical prompts |
| Calibration set | 512 real images, fixed seed | Establishes encoder non-invertibility floors before post-training |
| Primary metric | Decoder-equivalence composite score (equal weights; sensitivity over {0.1,0.3,0.6}) | Captures geometry, spectrum, and distributional readout divergence |
| Baseline | Standard Qwen-Image-2.1 on-policy distillation | Tests whether anchor adds value beyond existing training |
| Baseline | Frozen RGBA decoder | Tests whether freezing prevents drift without our anchor |
| Baseline | Retrained RGBA decoder | Tests whether preserving alignment beats discarding it |
| Ablation-of-ours | LEDA without swap anchor | Isolates contribution of decoder-swap term |
| Ablation-of-ours | LEDA without Phase 0 baseline subtraction | Isolates whether calibration floor matters |

### Why this setup validates the claim

The central claim is that LEDA's audit-plus-anchor preserves RGB–RGBA decoder equivalence through post-training better than standard distillation, freezing, or retraining. The matched prompt set is essential because decoder equivalence is only identifiable when prompts and latent samples are held fixed across paths; without matched pairs, observed divergence could reflect prompt-conditioning differences rather than latent-geometry drift. The 512-image calibration set is essential because the load-bearing assumption — that the decoders are approximately isometric readouts and round-trip encoding is approximately the identity — is only testable if we measure the encoder's own non-invertibility floor before any post-training update; without it, the anchor's residuals cannot be attributed to decoder drift. The composite score combines pairwise latent-distance preservation, Procrustes-aligned Jacobian-spectrum Wasserstein distance, and conditional KL so that a method cannot score well by reconstructing pixels while failing geometrically — the exact failure mode the audit is designed to catch. Standard on-policy distillation tests whether the anchor adds anything beyond the existing objective; freezing tests whether drift is better prevented by immobility than by correction; retraining tests whether the latent-alignment claim is worth preserving at all. The no-swap ablation isolates whether the cross-decoder readout invariant, rather than generic cycle regularization, drives any gain; the no-calibration ablation isolates whether baseline subtraction is what makes the anchor interpretable. Together these form a falsifiable test: if the anchor works, it should improve equivalence specifically on samples where RGB-side updates induce decoder drift, not uniformly everywhere.

### Expected outcome and causal chain

**vs. Standard Qwen-Image-2.1 on-policy distillation** — On a case where RGB-side reinforcement learning and continual training update the shared latent space while the RGBA decoder remains fixed, standard distillation produces measurable RGB–RGBA readout divergence because nothing in its loss penalizes cross-decoder drift. Our method instead adds cycle-consistency and decoder-swap anchors that pull both decoders' round-trip encodings back toward the shared latent, so we expect a noticeable equivalence-score gap concentrated on prompts where RGB-side updates are strongest, with near-parity on prompts where the RGB path barely moves. Because the anchor is baseline-subtracted against the Phase 0 calibration floor and defined as the cross-decoder discrepancy, this gap should be visible even when the encoders' absolute round-trip error is non-negligible.

**vs. Frozen RGBA decoder** — On a case where transparency-aware continual training shifts the latent manifold, freezing the RGBA decoder produces growing reconstruction and conditional-KL divergence because the frozen decoder cannot track the moving latent geometry. Our method instead allows both decoders to update while anchoring their round-trip encodings to the same latent, so we expect lower equivalence error than freezing specifically on post-continual-training samples, while freezing may match us on samples untouched by transparency updates.

**vs. Retrained RGBA decoder** — On a case where the RGB latent space has drifted after RL, retraining the RGBA decoder produces a decoder that fits the new latent but discards the original latent-alignment guarantee, so cross-decoder equivalence is not preserved by construction. Our method instead keeps the original aligned decoders and corrects drift through the anchor, so we expect better equivalence on matched prompt pairs than retraining, with the gap largest on prompts whose latents moved most during post-training.

### What would falsify this idea

If LEDA's equivalence gain is uniform across all prompt subsets rather than concentrated where RGB-side updates induce decoder drift, or if the no-swap ablation matches the full method, then the anchor is not enforcing a cross-decoder readout invariant and the central claim is wrong. Additionally, if Phase 0 calibration shows the cross-decoder swap residual is already at the encoder non-invertibility floor before any post-training, the drift motivation collapses and the result should be reported as a negative-result audit.

## References

1. Qwen-Image-2.1: A General, Fast, and Strong Open Image Generation Foundation Model
