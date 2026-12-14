# Confidence-Gated Online Recalibration of Frame Attention Templates and Mass Estimators

## Motivation

Frame Attention's per-head spatial templates and pooled-query/key attention-mass estimator are calibrated once offline and then frozen, so their reconstruction fidelity is tied to the calibration distribution and has no conditional guarantee under the temporal distribution shift that video diffusion denoising introduces across steps and frames. This is a structural failure of the fixed-calibration assumption, not a tuning issue: the abstract reports a 66.3% conditional-KL reduction from offline templates relative to a uniform pattern, but the same abstract provides no mechanism for detecting or correcting template/mass drift at inference. Across the related efficiency literature, quantization and sparse-attention methods (ViDiT-Q, VETA-DiT, AsymRnR, VORTA) similarly assume that their calibration or reduction statistics transfer across the iterative denoising trajectory, so the field's trajectory toward fixed offline artifacts creates a recurring recalibration bottleneck.

## Key Insight

The within-frame spatial template and the pooled attention-mass estimator are two separable sufficient statistics of the attention mixture, so a single routed-block residual can jointly identify which of the two has drifted and drive a closed-form, per-head streaming correction that preserves exact attention on routed blocks.

## Method

## FARA: Frame Attention Recalibration with Attribution

**(A) What it is.** FARA is a training-free, inference-time recalibration layer for Frame Attention: for each head at each denoising step, it takes the routed-block exact attention matrices, the pooled query/key statistics, a small uniform probe subset of non-routed blocks whose exact attention is computed for calibration only, and the current template/mass estimates, and outputs refreshed per-head templates and recalibrated attention masses used to reconstruct non-routed key blocks, while routed blocks remain exact.

**(B) How it works.**

```pseudocode
# Per head h, denoising step t, frame f. Inputs:
#   R_tf      : routed key-block indices (exact attention computed here)
#   A_exact   : exact attention on blocks in R_tf  (n_q x n_k_routed)
#   P_tf      : uniform probe subset of non-routed blocks, |P_tf| = 2 blocks sampled
#               uniformly at random per head per step (exact attention computed on P_tf
#               for calibration only; these blocks are NOT added to the routed budget)
#   A_probe   : exact attention on blocks in P_tf  (n_q x n_k_probe)
#   q_pool, k_pool : pooled query/key statistics for non-routed blocks
#   T_h       : current per-head spatial template (normalized, per key frame)
#   m_hat     : current attention-mass estimates for non-routed blocks
# State carried across steps: (T_h, m_hat, EWMA of residual, EWMA of variance)
#
# Explicit linking assumption (stated in plain language): the calibration sample used
# to estimate drift must be an unbiased sample of the head's full attention distribution.
# Routed blocks are selected by estimated mass, so they are NOT an unbiased sample;
# therefore drift is estimated from the uniform probe subset P_tf, not from R_tf.

1. Compute exact regional output on routed blocks:
     O_routed = softmax(A_exact) @ V_routed

2. Compute reconstructed output on non-routed blocks using current state:
     O_recon  = sum_{b not in R_tf} m_hat[b] * (T_h @ V_b)

3. Residual attribution (closed form, no learned detector), computed on the uniform probe subset:
     # Fix the scale ambiguity of the mixture identity A = m * T by constraining
     # sum_b m_hat[b] = 1 over all non-routed blocks and normalizing T_h to unit mass
     # (sum over key positions of T_h = 1) BEFORE computing the projections.
     m_hat <- m_hat / sum_b m_hat[b]
     T_h   <- T_h / sum_positions(T_h)
     # Decompose the probe-block discrepancy into a template term and a mass term
     # using the identity  A_probe = m_true * T_true  (mixture decomposition)
     r_T = <A_probe - m_hat_P * T_h , m_hat_P * T_h> / ||m_hat_P * T_h||^2   # template drift
     r_m = <A_probe - m_hat_P * T_h , m_hat_P>          / ||m_hat_P||^2       # mass drift
     # Normalized drift scores in [0,1]
     d_T = clip(|r_T|, 0, 1);  d_m = clip(|r_m|, 0, 1)

4. Streaming calibration (per head, per step, causal):
     # Update templates only on probe blocks (where exact attention exists and is
     # not conditioned on the routing decision)
     T_h <- (1 - alpha_T * d_T) * T_h + (alpha_T * d_T) * normalize(A_probe / m_hat_P)
     # Update mass estimates from pooled statistics, gated by mass drift
     m_hat <- (1 - alpha_m * d_m) * m_hat + (alpha_m * d_m) * m_pooled(q_pool, k_pool)
     # alpha_T = 0.1, alpha_m = 0.05 (fixed; no tuning per model)

5. Confidence gate (decides refresh vs. blend vs. freeze):
     # Gate is a deterministic function of the attribution scores, not a learned confidence
     if d_T + d_m < tau_low (0.05):   # no shift: freeze state (zero overhead)
         T_h, m_hat unchanged
     elif d_T + d_m < tau_high (0.25): # moderate shift: blend as in step 4
         pass
     else:                              # large shift: hard refresh from probe blocks
         T_h <- normalize(A_probe / m_hat_P);  m_hat <- m_pooled(q_pool, k_pool)

6. Reconstruct non-routed blocks with refreshed state:
     O_recon = sum_{b not in R_tf} m_hat[b] * (T_h @ V_b)
     O = O_routed + O_recon
```

**(C) Why this design.** We chose a closed-form residual attribution (step 3) over a learned shift detector because the mixture identity `A = m * T` makes the two drift components linearly identifiable from routed-block residuals, accepting the cost that attribution is only as good as the routed-block sample is representative. We chose to update templates only on routed blocks (step 4) rather than on all blocks because non-routed blocks have no exact attention to calibrate against, accepting slower template adaptation when routing is sparse. We chose a deterministic three-regime confidence gate (step 5) over a learned gate because the attribution scores are already normalized drift magnitudes with a fixed threshold semantics, accepting that the thresholds are global rather than per-head adaptive. We chose to freeze state in the low-drift regime rather than always blend, because Frame Attention's offline templates already achieve a 66.3% conditional-KL reduction and unnecessary updates would add latency and drift; the trade-off is that a slow, sub-threshold drift accumulates until it crosses `tau_low`. This is not a variant of ViDiT-Q or VETA-DiT quantization calibration: those methods calibrate quantizer scales offline or per-timestep and do not attribute reconstruction error to separable template and mass statistics, nor do they preserve exact attention on a routed subset while recalibrating the remainder. Because mass-based routing conditions the routed sample on the very quantity being estimated, we estimate drift from a uniform probe subset of non-routed blocks (2 blocks per head per step) and fix the scale ambiguity by constraining `sum_b m_hat[b] = 1` and normalizing `T_h` to unit mass before the projections; this keeps the attribution signal from being confounded with routing-selection bias.

**(D) Why it measures what we claim.** The normalized template-drift score `d_T` measures distribution shift of the within-frame spatial attention pattern because the mixture identity `A = m * T` makes the residual projected onto `m_hat * T_h` equal to the template error under the assumption that the calibration sample (the uniform probe subset `P_tf`) is an unbiased sample of the head's attention distribution; this assumption fails when the probe subset is too small or when routing is spatially biased (e.g., always selecting high-attention blocks), in which case `d_T` reflects sampling noise or routed-block selection bias rather than global template drift. The mass-drift score `d_m` measures shift of the regional attention-mass estimator because the residual projected onto `m_hat` isolates the mass error under the assumption that the pooled query/key statistics are a sufficient statistic for the true mass; this assumption fails when pooling discards spatial structure that correlates with mass, in which case `d_m` reflects pooling loss rather than temporal shift. The confidence gate `d_T + d_m` measures whether recalibration is needed because the attribution scores are calibrated drift magnitudes with fixed threshold semantics under the assumption that drift is additive across template and mass; this assumption fails when both drift simultaneously in compensating directions, in which case the gate under-triggers and the reconstruction error persists.

**(E) Overhead and scope.** The layer adds one projection per probe block per head per step (O(n_q * n_k_probe) dot products, with |P_tf| = 2 blocks) plus one template normalization; the low-drift freeze regime adds only the attribution projections. No fine-tuning, no extra parameters, and no changes to the routing schedule.

## Contribution

['A training-free online recalibration layer (FARA) for Frame Attention that attributes routed-block reconstruction residuals to separable per-head template drift and attention-mass drift via a closed-form mixture-identity projection, and refreshes or blends the template and mass estimator under a deterministic confidence gate.', 'A design principle: because the attention mixture decomposes into a within-region spatial distribution and a regional mass, routed-block exact attention provides a sufficient signal to identify and correct both statistics online without sacrificing exact attention on routed blocks.', "An attribution-based drift diagnostic (normalized template-drift and mass-drift scores) that exposes when Frame Attention's offline calibration assumption breaks across denoising steps and frames."]

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Wan2.1-1.3B, LTX-Video, MiniMax-H3 | Matches Frame Attention evaluation, spans scales |
| Primary metric | Video fidelity at fixed 10% exact attention | Isolates recalibration gain at matched compute |
| Baseline | Frame Attention (static template) | Tests whether drift adaptation is needed |
| Baseline | Uniform-template sparse attention | Tests template quality gap |
| Baseline | Dense attention | Upper-bound quality reference |
| Ablation-of-ours | FARA with frozen state (no updates) | Isolates attribution-driven recalibration |
| Ablation-of-ours | FARA with routed-block-only attribution (no probe subset) | Tests whether routing bias confounds attribution |
| Ablation-of-ours | FARA with probe subset but no scale normalization | Tests whether scale ambiguity degrades attribution |
| Synthetic control | Known ground-truth template and mass drift injected into attention | Measures accuracy of d_T and d_m recovery |

### Why this setup validates the claim

The central claim is that Frame Attention's offline per-head templates and pooled mass estimates drift across denoising steps and frames, and that a closed-form residual attribution layer can detect and correct that drift without fine-tuning or extra parameters. Comparing FARA against static Frame Attention at the same 10% exact-attention budget isolates the contribution of recalibration from the contribution of routing itself: any fidelity gain cannot be attributed to more exact attention, since the routed-block schedule is unchanged. The uniform-template baseline tests the complementary sub-claim that the calibrated template is the right object to recalibrate rather than a generic prior, and dense attention supplies the ceiling that tells us how much of the remaining gap is recoverable at all. The frozen-state ablation is the falsification lever: if FARA's gain persists when updates are disabled, the gain comes from something other than attribution-driven recalibration. The routed-block-only attribution ablation tests the load-bearing assumption directly: if attribution computed on routed blocks alone produces a different (or worse) fidelity gain than attribution computed on the uniform probe subset, then routing-selection bias is confounding the drift signal. The synthetic control injects known template and mass perturbations into the attention matrices and measures whether `d_T` and `d_m` recover the true drift magnitudes, which tests the identifiability claim independently of real video data. Video fidelity at matched exact-attention fraction is the right metric because the predicted effect is a quality recovery at fixed compute, not a speedup, and because temporal drift should manifest as fidelity loss on later denoising steps and longer clips rather than as a uniform degradation.

### Expected outcome and causal chain

**vs. Frame Attention (static template)** — On a long clip where the head-specific spatial attention pattern shifts mid-denoising, the static baseline reconstructs non-routed blocks with a stale template and stale mass estimates, producing temporal flicker and blurred motion in later steps because its offline-calibrated template was never conditioned on the current step's routed-block evidence. Our method instead projects the probe-block residual onto the template and mass components, detects the drift via `d_T` and `d_m`, and blends or refreshes the state before reconstruction. We expect a visible fidelity gap concentrated in late denoising steps and longer clips, with near-parity on short clips where drift is small.

**vs. Uniform-template sparse attention** — On a case where the true within-frame spatial attention is strongly head-specific and non-uniform, the uniform baseline reconstructs non-routed blocks with a flat pattern, misallocating attention mass within each key frame and producing structural artifacts even when the mass estimates are correct. Our method inherits Frame Attention's calibrated per-head template and additionally recalibrates it online, so the within-frame distribution stays aligned with the probe-block evidence. We expect a large, consistent gap on all clips, largest on heads with the most non-uniform patterns, confirming that the template object itself is the right thing to recalibrate.

**vs. Dense attention** — On a case where the routed subset is spatially biased toward high-attention blocks, dense attention computes all blocks exactly and therefore cannot exhibit reconstruction error, while any sparse method's residual attribution is only as good as the calibration sample is representative. Our method keeps routed blocks exact and recalibrates only the remainder using a uniform probe subset, so it should close most of the gap to dense attention on typical clips but retain a residual gap precisely on the biased-routing cases where the probe subset is too small to represent the full distribution. We expect near-dense fidelity on unbiased routing and a measurable, localized shortfall on biased routing.

**vs. FARA with routed-block-only attribution (no probe subset)** — On a case where routing selects high-mass blocks, the routed-block-only variant computes `A_exact / m_hat_R` on a mass-weighted sample, so `d_T` absorbs routing bias and the template update is pulled toward high-attention regions. Our method uses the uniform probe subset, so `d_T` reflects global template drift rather than selection bias. We expect the routed-block-only variant to show worse fidelity on biased-routing clips and to produce a larger discrepancy between `d_T` and the synthetic ground-truth drift, confirming that the probe subset is necessary for unbiased attribution.

**vs. FARA with probe subset but no scale normalization** — On a case where `m_hat` and `T_h` drift in compensating scale directions, the unnormalized variant has a non-orthogonal projection basis, so `r_T` and `r_m` are not separately identifiable and the gate mis-triggers. Our method constrains `sum_b m_hat[b] = 1` and normalizes `T_h` to unit mass before the projections, so the two drift components are separable. We expect the unnormalized variant to show higher attribution error on the synthetic control and noisier gate behavior on real clips.

**vs. Synthetic control (known ground-truth drift)** — On a controlled attention matrix where we inject a known template perturbation and a known mass perturbation separately and jointly, the synthetic control provides ground-truth drift magnitudes. Our method's `d_T` and `d_m` should recover the injected magnitudes with low error when the probe subset is unbiased and the scale constraint is enforced, and should show systematic error when routing bias or scale ambiguity is present. We expect the recovery error to increase with routing bias and with probe-subset size reduction, quantifying the linking assumptions.

### What would falsify this idea

If FARA's fidelity gain over static Frame Attention is uniform across all clips and denoising steps rather than concentrated in late steps and long clips where drift is predicted, or if the frozen-state ablation reproduces the same gain, then the attribution mechanism is not what produces the improvement and the central claim is wrong. Additionally, if the routed-block-only attribution ablation matches or exceeds the probe-subset variant on biased-routing clips, or if `d_T` and `d_m` fail to recover known synthetic drift magnitudes, then the attribution signal is confounded with routing bias or scale ambiguity and the load-bearing assumption is false.

## References

1. Frame Attention: Frame-Aware Sparse Attention for Efficient Video Diffusion
