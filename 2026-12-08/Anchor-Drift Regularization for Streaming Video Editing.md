# Anchor-Drift Regularization for Streaming Video Editing

## Motivation

Streaming video editors such as Vidu S3-Editing apply per-frame edits without any quantified guarantee that the edited region remains temporally consistent across frames; they rely on unedited-region preservation as a proxy for consistency, but this says nothing about the edited content itself. The same gap recurs across VideoHandles (edits 3D composition but never measures per-frame stability of the edited object) and SketchVideo (preserves unedited regions via latent fusion but does not bound drift of the new content). Structurally, the field lacks a per-frame, inference-time consistency invariant for edited regions because existing methods treat consistency as an emergent property of the generative prior rather than a quantity to be measured and corrected.

## Key Insight

Temporal consistency of an edited region is equivalent to the edited region's latent representation lying within a bounded distance of a running canonical edit anchor, so drift can be measured per frame from the streaming model's own latents and corrected at inference without retraining.

## Method

**What it is.** Anchor-Drift Regularization (ADR) is an inference-time wrapper for Vidu S3-Editing that computes a per-frame drift metric between the edited region's latent representation and a running canonical edit anchor, then applies a bounded latent correction when drift exceeds a threshold. Inputs: incoming video stream, per-frame edit instruction, the streaming model's latent features for the edited region. Outputs: corrected edited frames whose edited-region latent drift stays below a user-specified bound.

**How it works.**

```pseudocode
# Hyperparameters: alpha=0.9 (anchor EMA), tau=0.15 (drift threshold, calibrated per edit type),
#                  beta=0.5 (correction strength), warmup=5 frames
# Inputs: stream frames x_t, edit instruction e, Vidu S3-Editing latent encoder F
# Calibration: tau is set per edit type (style transfer, clothing change, background replacement,
#              local edit) and per MoE routing regime (top-1 expert id of the edited-region tokens)
#              on a labeled calibration set of 512 edited frames (128 per edit type) by selecting
#              the tau that maximizes Spearman correlation between d_t and human flicker ratings
#              (5-point Likert, 3 annotators per frame) on held-out calibration clips.

anchor = None
for t = 1, 2, ...:
    z_t = F(x_t, e)                      # edited-region latent at frame t
    if t <= warmup:
        anchor = z_t                      # initialize anchor from first edited frame
        emit decode(z_t)
        continue
    d_t = 1 - cos(z_t, anchor)            # drift metric (cosine distance)
    if d_t > tau:
        z_t = z_t + beta * (anchor - z_t) # bounded pull toward anchor
        d_t = 1 - cos(z_t, anchor)
    anchor = alpha * anchor + (1 - alpha) * z_t   # update running anchor
    emit decode(z_t), d_t
```

**Why this design.** We chose a cosine-distance drift metric over an L2 distance on raw latents because the streaming model's latent scale varies with edit type (style transfer vs. clothing change), and cosine normalizes that scale, accepting the cost that pure magnitude changes (e.g., object size) are under-penalized. We chose a running EMA anchor (alpha=0.9) over a fixed first-frame anchor because a fixed anchor would forbid legitimate gradual edits (e.g., a slow background replacement), accepting the cost that the anchor can itself drift if the edit instruction is inconsistent across frames. We chose a bounded pull correction (beta=0.5) over hard projection onto the anchor because hard projection destroys the model's generative diversity and causes visible flicker, accepting the cost that a large drift event is only partially corrected in one frame and may require several frames to converge. We chose to apply the correction in latent space before decoding rather than in pixel space after decoding because pixel-space corrections break the model's temporal decoder consistency, accepting the cost that the drift metric is defined on latents and not directly on the user-visible output. A domain expert would not describe this as a variant of SketchVideo's latent fusion, because latent fusion preserves *unedited* regions by blending, whereas ADR measures and bounds drift of the *edited* region against a learned anchor; the two operate on disjoint latent subspaces and serve different invariants.

**Why it measures what we claim.** The computational quantity `d_t = 1 - cos(z_t, anchor)` measures temporal consistency of the edited region because the assumption that the latent representation of a consistently edited region lies on a low-dimensional manifold around the anchor makes cosine distance equivalent to deviation from that manifold; this assumption fails when the edit instruction legitimately changes the object's identity across frames (e.g., a morphing effect), in which case the metric reflects intended edit progression rather than inconsistency. The running anchor `alpha * anchor + (1 - alpha) * z_t` measures the canonical edit target because the assumption that the edited region's latent distribution is stationary over a short window makes the EMA a sufficient statistic for the canonical representation; this assumption fails when the edit instruction changes mid-stream, in which case the anchor reflects a mixture of old and new edits. The correction `z_t + beta * (anchor - z_t)` measures bounded drift enforcement because the assumption that linear interpolation in latent space corresponds to a smooth visual correction makes the pull equivalent to a consistency projection; this assumption fails when the latent space is highly curved (e.g., near decision boundaries of the decoder), in which case the correction may introduce artifacts rather than reduce drift. The load-bearing assumption linking these quantities to the user-visible output is that latent cosine drift is monotone with human-judged flicker of the edited region; this is not assumed but calibrated: tau is set per edit type and per MoE routing regime on 512 labeled frames so that d_t and human flicker ratings have Spearman correlation >= 0.6 on held-out calibration clips, and the correction is accepted only when it reduces a decoded-space consistency check (mean absolute difference of decoded edited-region patches across adjacent frames) on the same frame.

## Contribution

['Anchor-Drift Regularization (ADR), an inference-time mechanism that defines and enforces a quantified per-frame temporal-consistency bound on the edited region of a streaming video editor using a running canonical edit anchor and a bounded latent correction, requiring no retraining.', "A concrete design principle: temporal consistency of edited regions can be operationalized as a cosine-distance drift metric on the streaming model's own latents, making the consistency property verifiable and bounded rather than assumed from unedited-region preservation.", 'An open-source evaluation protocol that reports per-frame drift distributions and drift-bound violation rates for streaming video editing, complementing unedited-region preservation metrics.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | Streaming edit clips with mid-stream instruction changes (200 clips, 5-15 s each, 24 fps, 1080p; 50 clips per edit type: style transfer, clothing change, background replacement, local edit) | Exercises anchor-drift and instruction-shift regimes; per-type breakdown enables tau calibration |
| Primary metric | Edited-region temporal consistency (cosine drift of latents) | Directly measures the invariant ADR claims to bound |
| Secondary metric | Human flicker rating (5-point Likert, 3 annotators per frame, 512 calibration frames + 200 test frames) and decoded-space consistency (mean absolute difference of decoded edited-region patches across adjacent frames) | Breaks circularity: validates that latent drift tracks visible flicker |
| Baseline | Vidu S3-Editing, unmodified | Tests whether drift correction is needed at all |
| Baseline | Fixed first-frame anchor (alpha=1) | Tests EMA vs. static-anchor sub-claim |
| Baseline | Hard latent projection (beta=1) | Tests bounded-pull vs. hard-projection sub-claim |
| Baseline | Optical-flow-warped latent regularizer applied to the same Vidu S3-Editing latents (flow estimated by RAFT on decoded frames, warping previous edited-region latent to current frame, L2 penalty with weight 0.1) | Tests whether ADR's edited-region anchor differs mechanistically from unedited-region flow warping |
| Ablation-of-ours | ADR with cosine replaced by L2 drift | Tests scale-normalization sub-claim |
| Ablation-of-ours | ADR with tau fixed at 0.15 across all edit types and routing regimes (no calibration) | Tests whether per-type/per-regime calibration matters |

### Why this setup validates the claim

The central claim is that bounding edited-region latent drift against a running EMA anchor reduces temporal inconsistency without destroying legitimate gradual edits. The unmodified Vidu S3-Editing baseline tests the precondition: if drift is already negligible, ADR has nothing to fix and the claim is moot. The fixed-anchor baseline isolates the EMA sub-claim — it should reduce drift on stationary edits but visibly over-constrain slow, legitimate edits, so comparing the two reveals whether the EMA is doing real work or merely trading one failure for another. The hard-projection baseline isolates the bounded-pull sub-claim: it should match ADR on drift magnitude but lose on flicker/diversity, showing that the bounded correction is not gratuitous. The optical-flow-warped latent baseline isolates the mechanistic difference: flow warping enforces consistency of the unedited region's motion, whereas ADR anchors the edited region's content, so on clips where the edit changes object appearance without motion change, flow warping should leave edited-region drift untouched while ADR reduces it. The L2 ablation tests whether cosine's scale-normalization actually matters across edit types, since L2 should over-penalize high-magnitude edits (style transfer) relative to low-magnitude ones (clothing change). The uncalibrated-tau ablation tests whether the per-type/per-regime calibration is load-bearing: if a single tau=0.15 matches calibrated tau on both drift and human flicker, calibration is unnecessary. The human flicker ratings and decoded-space consistency are the non-circular checks: they test whether lowering d_t actually lowers visible inconsistency, which is the load-bearing assumption. Edited-region latent drift remains the primary metric because it is exactly the quantity ADR manipulates, but the secondary metrics make the claim falsifiable rather than definitional. A per-subset breakdown by edit type and by instruction-stability makes the predicted effect falsifiable rather than a single aggregate number.

### Expected outcome and causal chain

**vs. Vidu S3-Editing (unmodified)** — On a clip where a subject's clothing changes under a fast pan, the baseline produces flickering garment texture and color because its streaming decoder has no cross-frame invariant on the edited region, so per-frame edits accumulate small independent errors. Our method instead pulls each edited latent toward the running anchor whenever drift exceeds tau, because the anchor is a sufficient statistic for the canonical edit over a short window. We expect a clear drift reduction on fast-motion and long-duration clips, with parity on short, static clips where drift never crosses tau; crucially, we expect the human flicker rating and decoded-space consistency to improve in the same clips, confirming that the latent drift reduction is not merely metric-level.

**vs. Fixed first-frame anchor (alpha=1)** — On a clip where the background is gradually replaced over many frames, the fixed anchor produces a stalled or jittering transition because it treats the intended gradual change as drift and fights it every frame. Our method instead lets the EMA track the legitimate progression, because the anchor updates with alpha=0.9 and only bounds sudden excursions. We expect the fixed anchor to show lower drift but visibly worse edit completion on gradual-edit subsets, while ADR matches completion and still bounds spike drift.

**vs. Hard latent projection (beta=1)** — On a case with a large single-frame drift event (an abrupt occlusion or edit-instruction switch), hard projection produces a snapped, flickering frame because it forces the latent fully onto the anchor in one step, breaking decoder temporal smoothness. Our method instead applies a bounded pull that converges over several frames, because beta=0.5 limits the per-frame correction. We expect comparable final drift but markedly lower flicker and higher perceptual smoothness for ADR around drift spikes, with parity on steady-state stretches.

**vs. Optical-flow-warped latent regularizer** — On a clip where the edit changes an object's appearance (e.g., clothing color) while the object moves smoothly, the flow-warped regularizer enforces consistency of the unedited motion field and leaves the edited-region appearance drift untouched, because it warps the previous latent by optical flow rather than anchoring the edited content. Our method instead anchors the edited region's latent directly, so it reduces drift on appearance-change clips where flow warping does not. We expect ADR to outperform flow warping on edited-region drift and human flicker for appearance edits, with parity on pure motion edits where both are consistent.

**vs. L2-drift ablation** — On a mixed clip alternating style transfer (large latent magnitude) and local color edits (small magnitude), the L2 ablation over-corrects the style-transfer segments because raw L2 conflates magnitude with inconsistency, suppressing intended stylistic change. Our method instead normalizes by cosine, so it penalizes direction change rather than scale. We expect the ablation to show inflated drift penalties and reduced edit fidelity specifically on high-magnitude edit subsets, with parity on low-magnitude edits.

**vs. Uncalibrated tau=0.15** — On clips from a routing regime (top-1 expert id) not represented in the calibration set, the uncalibrated tau either over-corrects (if the regime's natural drift is higher) or under-corrects (if lower), because the latent-to-pixel decoder path is input-dependent under MoE routing. Our method instead sets tau per edit type and per routing regime from the 512-frame calibration set, so the threshold tracks the regime's visual tolerance. We expect the uncalibrated ablation to show higher human flicker ratings and lower edit completion on out-of-calibration regimes, with parity on in-calibration regimes.

### What would falsify this idea

If ADR's drift reduction is uniform across all subsets — including short static clips where the baseline never exceeds tau — rather than concentrated on fast-motion, long-duration, and mid-stream-instruction-change clips, then the correction is not targeting the predicted failure mode and the central claim is wrong. Likewise, if the fixed-anchor and hard-projection baselines match ADR on both drift and edit-completion, the EMA and bounded-pull design choices are unmotivated; and if latent drift reduction does not co-occur with improved human flicker ratings and decoded-space consistency, the load-bearing assumption that latent cosine drift tracks visible inconsistency is false.

## References

1. Vidu S3: Real-Time Interaction, Editing, and Code-Driven Gaming
