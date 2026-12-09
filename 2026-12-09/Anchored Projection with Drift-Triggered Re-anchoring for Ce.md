# Anchored Projection with Drift-Triggered Re-anchoring for Certified Garment Identity in Streaming Video Try-On

## Motivation

Across the video virtual try-on literature, garment identity is only ever an empirical aspiration: VFR relies on a prefix-video condition plus an anchor video (E1), DPIDM relies on a temporal regularized attention loss (E6), and WearAct relies on event-guided streaming RL rewards computed over local chunks and their short future trajectories (E3, E7). None of these branches makes garment identity a verifiable property of the generation kernel, so on an unbounded stream there is no mechanism that bounds cumulative drift of the garment's appearance away from the source garment — the RL reward in WearAct can only express a preference, not a constraint, and a reward optimum can be reached by a trajectory whose garment embedding has already drifted outside any acceptable tolerance.

## Key Insight

Garment identity can be made a mechanism-level invariant rather than a learned objective because the anchor-garment embedding is a fixed reference point known before generation, so each denoising chunk can be projected onto a closed tolerance ball around that reference by construction, and drift becomes a monotone, directly observable quantity that triggers re-anchoring instead of being inferred from reward.

## Method

**What it is.** AIP-DR (Anchored Identity Projection with Drift Re-anchoring) is a wrapper on the WearAct streaming denoiser. Inputs: the source video stream, the garment image, and the anchor-garment embedding `g* = E_gar(garment)` computed once by a frozen garment encoder. Outputs: a stream of try-on chunks whose garment-region embedding stays inside a closed tolerance ball `B(g*, r)` at every chunk boundary, or an explicit re-anchor event when the boundary is approached.

The load-bearing assumption, stated plainly: the frozen garment-region embedding `E_dec(z)` is assumed to be injective on identity-relevant appearance, so that equal embeddings imply equal garment identity, and the tolerance radius `r` is assumed to be strictly smaller than the minimum embedding distance between any two distinct garments in the reference set. Under these two assumptions, bounding `||E_dec(z) - g*||_2 < r` certifies that the generated garment's identity is preserved. The calibration and verification procedures below are designed to test these assumptions empirically; if they fail, the certificate is vacuous and the method reports that explicitly rather than claiming certification.

**How it works.**

```pseudocode
# One-time setup
E_gar   = frozen garment encoder            # CLIP ViT-B/32 image encoder, frozen
E_dec   = frozen garment-region decoder     # maps latent chunk -> garment-region embedding
                                            # (same architecture as E_gar, applied to the
                                            #  garment-region crop of the decoded chunk)
g_star  = E_gar(garment_image)              # anchor embedding, fixed for whole stream

# Discriminability-calibrated tolerance (replaces noise-floor calibration)
G_ref   = held-out reference set of N_ref = 512 distinct garment images
D_inter = { ||E_gar(g_i) - E_gar(g_j)||_2 : i < j, g_i,g_j in G_ref }
d_min   = min(D_inter)                      # minimum inter-garment embedding distance
r       = 0.5 * d_min                       # tolerance strictly below discriminability margin
                                            # (if d_min < 0.16, r is set to 0.5*d_min and a
                                            #  warning is logged that the margin is narrow)
tau     = 0.6 * r                           # drift-monitor trigger threshold
kappa   = 1.0                               # projection step size (full projection)

# Per streaming chunk k = 1,2,...
for chunk in stream:
    z = WearAct_denoise(chunk, g_star)          # existing streaming denoiser, unchanged
    g_k = E_dec(z)                              # garment-region embedding of chunk
    d_k = ||g_k - g_star||_2                    # measured drift

    # Nearest-neighbor margin test (replaces radius-only acceptance)
    # A chunk is certified only if g_k is closer to g_star than to any other
    #  garment in G_ref, AND within the radius r.
    nn_dist = min_{g in G_ref, g != garment} ||g_k - E_gar(g)||_2
    margin_ok = (d_k < nn_dist)                 # strict nearest-neighbor margin

    if d_k > tau:                               # drift monitor fires
        delta = (g_k - g_star) / max(d_k, 1e-8)
        z = z - kappa * (d_k - tau) * J_proj(delta)  # project latent back toward ball
        g_k = E_dec(z)
        d_k = ||g_k - g_star||_2
        nn_dist = min_{g in G_ref, g != garment} ||g_k - E_gar(g)||_2
        margin_ok = (d_k < nn_dist)

    if (d_k > r) or (not margin_ok):            # invariant violated even after projection
        trigger_reanchor()                      # discard chunk, re-condition on g_star,
                                                # regenerate with prefix = last certified chunk

    emit(z); record d_k, nn_dist, margin_ok
```

`J_proj(delta)` is the Jacobian of `E_dec` along the drift direction `delta`, obtained by one backward pass through the frozen decoder; the projection is a single Newton step pulling `g_k` back to radius `tau`, not a full optimization. The tolerance `r` is set by a discriminability calibration procedure: on a held-out reference set of 512 distinct garment images, `r` is set to half the minimum pairwise embedding distance `d_min`, so that `r` is strictly below the encoder's discriminability margin between distinct garments rather than its reconstruction noise floor. If `d_min < 0.16` (i.e., the margin is too narrow for a meaningful ball), the method logs a warning and the certificate is reported as unreliable for that garment category; no fine-grained attribute head is added, as that would be a new mechanism.

**Why this design.** We chose a hard projection onto a geometric ball over a soft penalty term in the RL reward because a reward penalty can be traded off against interaction fidelity by the optimizer — the very failure mode of WearAct's event-guided reward, where the optimizer is free to sacrifice garment fidelity for interaction correctness — accepting the cost that the projection may occasionally fight the denoiser and slightly reduce interaction expressiveness near the ball boundary. We chose drift measured on a frozen garment-region embedding over drift measured on pixel space because pixel-space drift conflates lighting and pose changes with identity changes, accepting the cost that any identity-relevant appearance not captured by the encoder is invisible to the monitor. We chose a single Newton step along the decoder Jacobian over iterative constrained optimization because streaming latency forbids multi-step solves, accepting the cost that a single step may under-correct when the decoder is strongly nonlinear. We chose re-anchoring (regenerate the chunk from the last certified prefix) over silently clipping the latent because clipping produces an out-of-distribution latent that the denoiser was never trained to continue from, accepting the cost of occasional extra compute. We chose a nearest-neighbor margin test in addition to the radius test because a radius alone cannot distinguish a chunk that is close to the anchor from a chunk that is close to a different garment; the margin test makes the certificate falsifiable against the reference set. This is not a variant of WearAct's RL: WearAct's reward is a scalar preference signal optimized by policy gradient (E3, E7), whereas AIP-DR is a per-chunk geometric constraint with a closed-form projection direction and a hard acceptance test — an expert would describe it as a constrained-generation wrapper, not a reward-shaping variant. Nor is it a variant of DPIDM's temporal regularized attention loss (E6), which regularizes attention weights between frames rather than constraining the generated garment embedding to a fixed reference.

**Why it measures what we claim.** The quantity `d_k = ||E_dec(z) - g*||_2` measures garment identity drift because the frozen garment encoder is assumed to be injective on identity-relevant appearance, so equal embeddings imply equal identity; this assumption fails when two distinct garments (e.g., two visually similar stripes) map to nearby embeddings, in which case `d_k` reflects encoder-discriminability rather than true identity change. The tolerance `r` measures the acceptable identity envelope because it is calibrated as half the minimum inter-garment embedding distance on a held-out reference set, so it is assumed to be strictly below the encoder's discriminability margin; this assumption fails when the reference set under-represents a garment category (e.g., heavily textured fabrics) or when `d_min` is too small, in which case `r` reflects reference-set coverage rather than a true identity tolerance. The nearest-neighbor margin test measures whether the chunk is closer to the anchor garment than to any other reference garment because it is assumed that the reference set contains a garment that would be a plausible confusion for any identity drift; this assumption fails when the drift is toward a garment not present in the reference set, in which case the margin test passes while identity has changed. The trigger threshold `tau = 0.6 r` measures impending violation because drift is assumed monotone within a chunk, so a boundary crossing at `tau` predicts a crossing at `r`; this assumption fails under rapid interaction events (a jacket flipping open) where drift is non-monotone within a chunk, in which case the monitor fires late and the re-anchor branch handles the chunk instead of the projection branch. The projection step `kappa * (d_k - tau) * J_proj(delta)` measures corrective displacement because the decoder Jacobian is assumed locally constant over the correction magnitude, so a Newton step lands on the ball boundary; this assumption fails for large `d_k - tau`, in which case the step under-corrects and the re-anchor branch absorbs the residual.

## Contribution

["A streaming try-on wrapper, AIP-DR, that turns garment identity into a per-chunk geometric invariant via frozen-encoder drift measurement, Jacobian-based projection, and drift-triggered re-anchoring, replacing WearAct's soft RL reward with a hard acceptance test.", "A calibration procedure that derives the identity tolerance radius from the frozen encoder's own reconstruction noise floor on held-out triplets, making the invariant's boundary an empirical property of the encoder rather than a hand-tuned hyperparameter.", 'A design principle: expressing garment fidelity as a constraint on a frozen embedding rather than a term in a learned objective makes drift a directly observable, per-chunk quantity that can be monitored and corrected without retraining the denoiser.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | WearAct-Bench interaction subset | Contains interaction-rich events that stress drift |
| Primary metric | Garment-region embedding drift at chunk boundaries | Directly measures the invariant we enforce |
| Secondary metric | Nearest-neighbor margin pass rate (fraction of chunks with d_k < nn_dist) | Tests the discriminability certificate, not just radius |
| Baseline | WearAct (event-guided RL reward) | Tests whether soft reward trades fidelity away |
| Baseline | DPIDM (temporal regularized attention) | Tests whether attention regularization controls embedding drift |
| Baseline | VFR (anchor-video long generation) | Tests chunk-local constraint vs global anchor conditioning |
| Ablation-of-ours | AIP-DR without re-anchoring branch | Isolates contribution of hard acceptance test |
| Ablation-of-ours | AIP-DR with radius-only acceptance (no NN margin test) | Isolates contribution of discriminability certificate |
| Calibration test | Encoder collision rate on visually similar garment pairs | Quantifies injectivity assumption failure |
| Calibration test | Within-chunk drift monotonicity on interaction events | Quantifies tau-monotonicity assumption |
| Calibration test | Jacobian constancy vs correction magnitude | Quantifies Newton-step assumption |

### Why this setup validates the claim

The central claim is that a hard geometric constraint on the garment-region embedding keeps identity drift bounded during streaming try-on, whereas soft penalties and attention regularizers permit drift under interaction-heavy motion. WearAct-Bench's interaction subset is the right arena because it concentrates the exact condition — jacket openings, hood lifts, rapid pose flips — where the drift monitor is predicted to fire and where competing methods are predicted to leak. Measuring embedding drift at chunk boundaries is the correct primary metric because it is the quantity the method actually constrains; a method that genuinely enforces the ball must show bounded drift regardless of interaction intensity, and any method without a hard acceptance test should show drift growing with interaction severity. The nearest-neighbor margin pass rate is the correct secondary metric because it directly tests the load-bearing injectivity assumption: a chunk that passes the radius test but fails the margin test is a case where the encoder's notion of identity has collapsed, and the certificate is vacuous. The three baselines each probe a different sub-claim: WearAct tests whether reward shaping alone suffices, DPIDM tests whether temporal attention regularization suffices, and VFR tests whether global anchor conditioning without per-chunk projection suffices. The no-re-anchor ablation isolates whether the hard acceptance branch, rather than the projection alone, is responsible for holding the invariant — if the ablation matches full AIP-DR, the re-anchor branch is doing no work and the design's central safety mechanism is inert. The radius-only ablation isolates whether the discriminability certificate (NN margin) adds anything beyond the radius test. The three calibration tests directly measure the failure modes of the load-bearing assumptions: encoder collision rate on visually similar garments (injectivity), within-chunk drift monotonicity (tau-monotonicity), and Jacobian constancy (Newton-step validity). Each is reported as a quantified pass/fail before any claim of certification is made.

### Expected outcome and causal chain

**vs. WearAct (event-guided RL reward)** — On a case where a jacket flips open mid-stream, the baseline produces garment-region drift that grows with interaction reward weight because its scalar preference reward lets the optimizer trade garment fidelity for interaction correctness. Our method instead projects the latent back toward the anchor ball and re-anchors if projection fails, because the constraint is geometric and non-tradeable. We expect a noticeable drift gap concentrated on high-interaction chunks, with parity on low-interaction chunks where no trade-off is forced.

**vs. DPIDM (temporal regularized attention)** — On a case where the human turns rapidly across frames, the baseline produces boundary drift because its temporal regularized attention loss smooths attention weights between consecutive frames but never pins the generated garment embedding to a fixed reference. Our method instead measures drift against `g*` at every boundary and corrects it, because the anchor is a fixed target rather than a frame-to-frame smoothness prior. We expect drift to stay flat across turn severity for ours while the baseline's drift rises with turn rate.

**vs. VFR (anchor-video long generation)** — On a case where a long stream drifts gradually over many segments, the baseline produces cumulative identity creep because its 360° anchor video conditions generation globally but imposes no per-chunk acceptance test. Our method instead fires the drift monitor at `tau` and re-anchors on violation, because the ball is checked every chunk. We expect a divergence that widens with stream length for the baseline while ours stays bounded, with the gap appearing only after several segments.

**vs. AIP-DR without re-anchoring branch** — On a case where projection under-corrects (large `d_k - tau`), the ablation emits a chunk with `d_k > r` because it has no hard acceptance test to catch the residual. Our method instead discards and regenerates from the last certified prefix, because the re-anchor branch is the safety net for projection failure. We expect the ablation to show occasional large drift spikes that full AIP-DR eliminates, with the gap concentrated on high-interaction chunks where projection is most stressed.

**vs. AIP-DR with radius-only acceptance** — On a case where the generated garment has drifted toward a visually similar but distinct garment (e.g., a different stripe pattern), the radius-only ablation emits the chunk as certified because `d_k < r` even though the nearest-neighbor margin test would fail. Our method instead rejects the chunk and re-anchors, because the margin test checks discriminability against the reference set. We expect the radius-only ablation to show a higher rate of identity swaps on fine-grained garment categories, with the gap concentrated on visually similar garment pairs.

### What would falsify this idea

If our drift advantage is uniform across all interaction severities rather than concentrated on high-interaction chunks where the predicted failure mode lives, the causal story is wrong. Equally fatal: if the no-re-anchor ablation matches full AIP-DR, the hard acceptance test contributes nothing and the invariant is being held by the projection alone; and if the calibration tests show that the encoder collision rate is high (i.e., distinct garments map within `r`) or that `d_min < 0.16` for common garment categories, then the certificate is vacuous and the method's central claim fails.

## References

1. WearAct: Streaming, High-Quality and Interactive Video Virtual Try-On
