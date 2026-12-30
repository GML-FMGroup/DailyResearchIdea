# Drift-Bounded Anchor Control for Streaming Video Character Replacement

## Motivation

Minute-scale video character replacement requires target identity to remain consistent across successive chunks, yet existing streaming pipelines treat identity as a static anchor rather than a propagated temporal state. DaCapo establishes target identity anchors on keyframes and relies on periodic anchor refresh, a fixed schedule that provides no mechanism for detecting when identity has actually drifted or for adapting refresh timing to the observed drift trajectory. The same localization assumption appears across the field: MIMO encodes identity as canonical spatial codes, ZeroPatcher isolates replacement regions through latent masks, and Animate-X conditions on pose indicators, so none of these systems models identity error as a continuously monitored quantity with a bound that governs when re-anchoring must occur.

## Key Insight

Identity consistency over long horizons is a controlled invariant only if anchor refresh is triggered by a measured drift estimate crossing a bound rather than by elapsed chunk count, because a scheduled refresh can neither detect drift that accumulates between refreshes nor avoid redundant re-anchoring when the synthesized identity remains stable.

## Method

**What it is.** Drift-Bounded Anchor Control (DBAC) is a closed-loop wrapper around DaCapo's streaming DiT synthesis that takes the source video stream, reference identity image, and per-chunk generated latents as inputs and outputs, for each chunk, an anchor-conditioning strength and a binary refresh decision. It replaces DaCapo's fixed periodic anchor refresh with a controller driven by a running estimate of identity drift.

**Load-bearing assumption (stated explicitly).** DBAC assumes that the scalar EWMA of `1 - cos(ID_embed(x_t), ID_embed(reference))` is a calibrated, monotone proxy for perceived identity drift, so that a single bound `B` on this signal correctly times hard re-anchoring and correctly scales anchor conditioning strength `kappa`. This assumption fails when the embedding is dominated by pose or lighting rather than identity, or when embedding-distance scales shift across reference identities; in those cases `e_hat_t` reflects appearance change rather than identity drift and the trigger fires too early or too late. To keep the sensor from being a function of the actuator, drift is measured on an anchor-independent probe (a fixed keyframe set, landmark-aligned crop taken outside the anchor-conditioned region, encoded by a second identity encoder), and `B` is calibrated per reference identity from that identity's own embedding statistics rather than set to a global cosine constant.

**How it works.**

```pseudocode
# State maintained across chunks t = 1..T
#   e_hat_t : running identity-drift estimate (scalar)
#   kappa_t : anchor conditioning strength in [0, 1]
#   B       : per-identity drift bound, calibrated from reference embedding statistics
#             (e.g., 95th percentile of 1 - cos(ID_embed(ref), ID_embed(aug(ref)))
#              over 64 augmented views: random crop, ±30° yaw, ±0.3 brightness)
#   alpha   : EWMA smoothing factor (0.7)
#   gamma   : proportional gain (1.5)
#   h       : refresh hold-off in chunks (2)
#   probe   : fixed keyframe set (every 4th chunk), landmark-aligned crop outside
#             the anchor-conditioned region, encoded by a second identity encoder
#             (ID_embed_2) independent of the anchor conditioning path

initialize e_hat_0 = 0, kappa_0 = 1.0, last_refresh = 0
calibrate B from 64 augmented views of reference_identity (see above)

for each chunk t:
    # 1. Synthesize chunk with current anchor strength
    x_t = DaCapo_stream_step(source_chunk_t, history, anchor, kappa_t)

    # 2. Measure instantaneous identity drift on the anchor-independent probe
    #    (probe crop is outside the anchor-conditioned region, so kappa cannot
    #     trivially drive d_t to zero)
    d_t = 1 - cos( ID_embed_2(probe(x_t)), ID_embed_2(reference_identity) )

    # 3. Update running drift estimate (EWMA)
    e_hat_t = alpha * e_hat_{t-1} + (1 - alpha) * d_t

    # 4. Closed-loop control law
    if e_hat_t >= B and (t - last_refresh) >= h:
        # Trigger hard re-anchoring: re-establish identity anchor on current keyframe
        anchor = re_anchor(x_t, reference_identity)
        last_refresh = t
        # Verified re-anchor: reset estimate only if post-refresh probe confirms
        # the bound is satisfied; otherwise keep e_hat_t and fall back to a
        # conservative refresh (kappa_{t+1} = 1.0, no reset)
        d_post = 1 - cos( ID_embed_2(probe(x_t)), ID_embed_2(reference_identity) )
        if d_post < B:
            e_hat_t = 0
        kappa_{t+1} = 1.0
    else:
        # Modulate anchor conditioning proportionally to drift headroom
        kappa_{t+1} = clip(1.0 - gamma * max(0, e_hat_t - 0.5*B) / B, 0.2, 1.0)

    emit x_t
```

The controller has two coupled actions on the same surface: a proportional modulation of anchor conditioning strength `kappa` that continuously pulls the synthesis toward the reference identity as drift grows, and a threshold-triggered hard refresh that resets the anchor when the modulated strength is insufficient. Both are computed from the same drift estimate `e_hat_t`, so there is no separate router deciding between them; the modulation is always active and the refresh is a boundary event on the same signal.

**Why this design.** We chose a single EWMA drift estimate over a per-chunk raw distance because raw per-chunk identity distance is noisy under motion and occlusion, and thresholding noise would cause spurious refreshes that break temporal continuity; the cost is that the EWMA lags true drift by roughly `1/(1-alpha)` chunks, which we accept because the proportional modulation acts during the lag window. We chose proportional modulation of anchor conditioning strength over a binary refresh-only policy because binary refresh cannot respond to drift below the threshold, leaving identity to degrade until the next trigger; the cost is that `kappa` modulation can under-condition the anchor when the reference identity is genuinely ambiguous, which the hard refresh corrects. We chose a hold-off `h` on refresh over allowing back-to-back refreshes because consecutive re-anchoring on adjacent chunks produces visible identity pops; the cost is that fast drift within the hold-off window is handled only by modulation. We chose to measure drift on an anchor-independent probe and to calibrate `B` per identity because measuring on the anchor-conditioned region makes the sensor a function of the actuator and a global cosine constant cannot be calibrated across identities; the cost is that the probe encoder and per-identity calibration add a small fixed overhead. This differs from DaCapo's periodic anchor refresh, which is a fixed schedule with no drift measurement, and from a generic two-module controller: the modulation and refresh are two regimes of one feedback law on one measured signal, not a scheduler choosing between independent subsystems.

**Why it measures what we claim.** The quantity `e_hat_t`, the EWMA of `1 - cos(ID_embed_2(probe(x_t)), ID_embed_2(reference))`, measures temporal identity drift because we assume that cosine distance in a fixed identity-embedding space is monotone in perceived identity divergence from the reference; this assumption fails when the embedding is dominated by pose or lighting rather than identity, in which case `e_hat_t` reflects appearance change rather than identity drift. The quantity `kappa_t`, the anchor conditioning strength, measures the strength of identity anchoring because we assume that DaCapo's IC-LoRA anchor conditioning is monotone in identity fidelity; this assumption fails when the anchor region is occluded, in which case `kappa_t` reflects conditioning on an unobservable region. The refresh trigger `e_hat_t >= B` measures the claim that identity has approached the allowed bound because we assume the per-identity calibrated bound `B` is aligned to the perceptual threshold of identity change; this assumption fails when the embedding scale shifts across identities, in which case the trigger fires too early or too late relative to perceived drift. The verified re-anchor step measures the claim that the post-refresh identity satisfies the bound because we assume the post-refresh probe is an independent check of identity fidelity; this assumption fails when the probe itself is corrupted by occlusion, in which case the reset is withheld and the conservative refresh path is taken.

## Contribution

(1) A closed-loop drift-bounded anchor controller (DBAC) that replaces DaCapo's scheduled periodic anchor refresh with a single feedback law combining proportional anchor-conditioning modulation and threshold-triggered hard re-anchoring driven by a running identity-drift estimate. (2) A design principle showing that identity consistency in streaming character replacement is governed by a measured drift signal with a bound rather than by elapsed chunk count, with the modulation and refresh regimes coupled on the same signal. (3) An evaluation protocol comparing drift-triggered refresh against fixed-schedule refresh on minute-scale replacement sequences, reporting identity drift trajectories and refresh counts.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | Long-video character replacement clips with occlusions (≥60 s, ≥12 clips) | Tests drift under realistic long-horizon conditions |
| Primary metric | Identity drift over time (cosine distance on anchor-independent probe) | Directly measures the claimed controlled quantity |
| Baseline | DaCapo periodic refresh | Isolates gain from fixed-schedule anchoring |
| Baseline | DaCapo without refresh | Tests whether refresh is needed at all |
| Baseline | Binary drift-threshold refresh only | Isolates proportional modulation's contribution |
| Ablation-of-ours | DBAC without kappa modulation | Tests whether modulation matters beyond refresh |
| Ablation-of-ours | DBAC with fixed global B (no per-identity calibration) | Tests whether calibration matters |
| Ablation-of-ours | DBAC with unverified reset (blind e_hat_t = 0) | Tests whether verified re-anchor matters |
| Diagnostic | Pose/lighting perturbation sweep on reference identity | Quantifies nuisance contribution to e_hat_t |
| Calibration | Perceptual rating study mapping cosine distance to identity-change ratings | Sets B from measured curve, not arbitrary constant |

### Why this setup validates the claim

The central claim is that a single EWMA drift signal driving both proportional anchor modulation and threshold refresh bounds identity drift better than fixed-schedule or refresh-only policies. DaCapo's periodic refresh tests whether adaptive timing beats a fixed schedule; DaCapo without refresh tests the necessity of any re-anchoring; the binary-threshold baseline isolates whether continuous modulation adds value beyond triggering; and the no-modulation ablation checks that the gain is not merely from refresh timing. The fixed-B and unverified-reset ablations test the two load-bearing assumptions directly: that the bound must be calibrated per identity and that the reset must be verified by an independent probe. The pose/lighting perturbation sweep and the perceptual calibration study test the embedding-dominance assumption by quantifying how much of `e_hat_t` is identity versus nuisance and by mapping cosine distance to human-rated identity change. Measuring identity drift over time on an anchor-independent probe directly detects the predicted effect because the method's mechanism is explicitly a drift-bound controller, so any real improvement must appear as lower drift in the lag window before refresh and fewer identity pops across chunks.

### Expected outcome and causal chain

**vs. DaCapo periodic refresh** — On a clip where drift accelerates during fast motion between scheduled refreshes, the baseline produces rising identity distance until the next fixed refresh because its schedule is blind to drift. Our method instead raises kappa as e_hat grows and triggers refresh when the bound is crossed, so we expect lower drift in the inter-refresh interval and fewer large drift excursions, with parity on steady-motion clips where the periodic schedule already suffices.

**vs. DaCapo without refresh** — On a long clip with cumulative appearance change, the baseline produces monotonic drift because no mechanism re-establishes the identity anchor. Our method instead refreshes when e_hat reaches B, resetting the anchor and kappa to 1.0, so we expect drift to stay bounded near B rather than growing without limit, with the gap widening with clip length.

**vs. Binary drift-threshold refresh only** — On a clip with moderate drift below the threshold, the baseline produces gradual identity degradation until the trigger fires because it has no continuous response. Our method instead modulates kappa proportionally during the lag window, so we expect lower pre-trigger drift and a smaller gap between the threshold crossing and perceptual change, with parity on clips where drift jumps abruptly above B.

**vs. DBAC with fixed global B (no per-identity calibration)** — On reference identities whose embedding-distance scale differs from the global constant, the fixed-B variant fires too early or too late, producing either redundant refreshes or missed drift. Our method calibrates B from 64 augmented views of each reference identity, so we expect fewer false triggers and fewer missed drift events, with the gap largest on identities whose inter-class cosine margin deviates most from the global mean.

**vs. DBAC with unverified reset (blind e_hat_t = 0)** — On clips where the post-refresh probe still exceeds B (e.g., occluded anchor region), the blind-reset variant clears the error signal and delays the next refresh, allowing drift to accumulate. Our method checks `d_post < B` before resetting and otherwise takes the conservative refresh path, so we expect lower post-refresh drift and fewer missed re-anchors.

**vs. pose/lighting perturbation sweep** — On controlled perturbations of the reference identity, the diagnostic measures how much of `e_hat_t` is driven by pose and lighting versus identity; we expect the nuisance contribution to be bounded and reportable, and the per-identity calibration to absorb the residual scale shift.

### What would falsify this idea

If DBAC's gain over the binary-threshold baseline is uniform across all subsets rather than concentrated in the sub-threshold drift regime where proportional modulation is predicted to act, or if the no-modulation ablation matches DBAC, then the central claim that coupled modulation and refresh on one signal drives the improvement would be wrong. If the fixed-B and unverified-reset ablations match DBAC, then the load-bearing calibration and verification assumptions are not doing the work claimed.

## References

1. DaCapo: Unified Real-Time Character Replacement for Minute-Scale Videos
