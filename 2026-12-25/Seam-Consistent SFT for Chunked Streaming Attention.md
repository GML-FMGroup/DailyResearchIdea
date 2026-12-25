# Seam-Consistent SFT for Chunked Streaming Attention

## Motivation

Training-time co-adaptation between a streaming attention pattern and a recurrent-state seam rule remains structurally unaddressed: ReSink diagnoses that retaining recurrent state across an eviction seam erases attention sinks and causes repetition loops, yet it is a training-free inference rule, so the model's weights never learn to expect the seam discontinuity. Likewise, StreamingVLM's SFT strategy trains with full attention on short overlapped chunks that mimic the inference-time cache, but because the overlap objective treats every chunk as an independent full-attention sequence, the model is never penalized for producing different predictions when the same token is evaluated with a prefix state that crosses a seam versus from a zero initial state. The result is that the streaming attention pattern and the seam reset are optimized independently, and the overlap objective can reward a representation that is inconsistent with the inference-time seam rule.

## Key Insight

A token's correct prediction under a streaming cache is invariant to whether its prefix state crosses a seam, so the divergence between the seam-reset and prefix-carrying forward passes of the same overlapped token is an exact, label-free signal of the model's lack of co-adaptation to the seam rule, and penalizing it forces the recurrent state at the seam to become a sufficient statistic that the attention pattern can consume.

## Method

**What it is.** Seam-Consistent SFT (SCS) is a supervised fine-tuning objective for chunked streaming attention models that adds a seam-consistency loss over the same overlapped token evaluated under two prefix conditions: a zero-initial-state boundary pass (the ReSink rule) and a prefix-state pass. Inputs are overlapped chunks of length L with overlap O, a per-token SFT target distribution, and the model's current weights; outputs are the updated weights and a per-seam consistency diagnostic.

**Load-bearing assumption (stated explicitly).** SCS assumes that for an overlapped token, the prefix-state pass carries no information beyond what the zero-initial-state boundary pass can reconstruct, or that any such information is task-irrelevant; equivalently, the recurrent state at the seam is a sufficient statistic for the overlapped token's prediction. This assumption is structural, not free: ReSink shows that a zero initial linear state maps the boundary word to a shared sink key with a non-zero sink value, and that carrying recurrent state across an eviction seam erases that trigger and strips the boundary sink across layers, so the two passes are not two estimates of the same quantity. The assumption fails when a long-range dependency crosses the seam and is genuinely unavailable to the zero-state pass, in which case the consistency term would penalize correct behavior. SCS therefore makes the assumption testable rather than silent: the consistency term is one-sided and capacity-aware (below), and a per-position sufficiency gate excludes positions where the prefix pass's own confidence indicates unavailable prefix information.

**How it works.**

```pseudocode
def SCS_step(chunks, model, O=0.25*L, lam=0.5, tau=2.0, eps=1e-6,
             conf_thresh=0.9, gate_mode="confidence"):
    # chunks: list of (prefix_from_previous_chunk, current_chunk) with overlap O
    total_loss = 0
    for (prefix, chunk) in chunks:
        # 1. Standard SFT pass: full attention over the overlapped chunk
        logits_sft = model(prefix + chunk, attn="full")
        L_sft = CE(logits_sft[O:], target[O:])          # only non-overlap positions scored

        # 2. Seam-reset pass: ReSink rule at the seam
        #    boundary token evaluated from zero linear state; subsequent tokens
        #    receive the carried prefix state
        state_zero = model.init_state()
        logits_seam = model(prefix + chunk,
                            attn="streaming",
                            seam_at=len(prefix),
                            boundary_state=state_zero,
                            carry_prefix=True)

        # 3. Prefix-state pass: no reset, state flows across the seam
        #    ENTIRE prefix-state branch is stop-gradiented (not just softmax targets)
        with torch.no_grad():
            logits_prefix = model(prefix + chunk,
                                  attn="streaming",
                                  seam_at=len(prefix),
                                  boundary_state="carry",
                                  carry_prefix=True)

        # 4. Seam-consistency loss on the overlapped positions only
        #    One-sided: penalize only the seam-reset pass for failing to match
        #    the frozen prefix pass, so the objective can only move information
        #    into the zero-state boundary path and cannot be satisfied by erasing
        #    carried state.
        p_seam  = softmax(logits_seam[0:O] / tau)
        p_pref  = softmax(logits_prefix[0:O] / tau).detach()
        kl_pos  = KL(p_pref || p_seam)                  # per-position, one-sided

        # 5. Per-position sufficiency gate: exclude positions where the prefix
        #    pass's own confidence indicates prefix information unavailable to
        #    the zero-state pass. Default gate uses prefix-pass confidence;
        #    gate_mode="top1" uses agreement of top-1 with the SFT target.
        if gate_mode == "confidence":
            conf = p_pref.max(dim=-1).values
            gate = (conf >= conf_thresh).float()
        else:  # "top1"
            gate = (p_pref.argmax(-1) == target[0:O].argmax(-1)).float()
        L_cons = (gate * kl_pos).sum() / (gate.sum() + eps)

        # 6. SFT target anchoring on the seam pass (prevents collapse)
        L_anchor = CE(logits_seam[O:], target[O:])

        total_loss += L_sft + lam * L_cons + L_anchor
    return total_loss / len(chunks)
```

Hyperparameters: overlap fraction O = 0.25L (matches StreamingVLM's overlap regime), consistency weight λ = 0.5, temperature τ = 2.0, sufficiency-gate confidence threshold 0.9 (calibrated on a 512-example held-out chunk set by choosing the threshold that maximizes agreement between gate and a random-prefix control, below), and the seam is placed at the boundary between prefix and chunk. The consistency term is one-sided KL with the entire prefix-state branch stop-gradiented, so it acts as a capacity-aware alignment that can only move information into the zero-state boundary path rather than a mode-collapsing objective.

**Why this design.** We chose a one-sided, detached-target KL over a direct L2 or cross-entropy between logits because the two passes are not supposed to be identical in absolute logit scale—only in their induced distribution over the overlapped tokens—so a distributional divergence avoids penalizing harmless scale differences while still forcing the seam-reset pass to agree with the prefix pass on the prediction; the cost is that KL is insensitive to a shared systematic bias that both passes exhibit, which the SFT anchor term is included to correct. We chose to score consistency only on the overlapped positions rather than the full chunk because the overlap is exactly the region where the same token is seen under both prefix conditions, making the comparison label-free and causally attributable to the seam rule rather than to chunk content; the cost is that the seam's effect on positions outside the overlap is only indirectly constrained through the shared state. We chose to anchor the seam-reset pass to the SFT target (L_anchor) rather than to the full-attention pass because the inference-time model will use the seam rule, so the target distribution must be reachable under the seam rule; the cost is that if the SFT target itself is inconsistent with the seam rule, the anchor will fight the consistency term. We chose a fixed λ = 0.5 rather than an adaptive schedule because a fixed weight keeps the two objectives on a comparable scale across chunks and avoids a controller that would itself need training; the cost is that chunks with naturally high seam divergence receive the same relative pressure as easy chunks. We chose to stop-gradient the entire prefix-state branch and gate per position by prefix-pass confidence because the zero-state pass is structurally denied the prefix state, so a two-sided KL could be minimized by degrading the prefix pass rather than by making the state a sufficient statistic; the cost is that the gate discards positions where the prefix pass is uncertain, so the consistency signal is estimated on a subset of overlapped tokens. This is not a variant of ReSink: ReSink is a training-free inference rule that evaluates only the boundary token from a zero linear state, whereas SCS changes the training objective so the model's recurrent state and attention pattern co-adapt to that rule, and it does so without adding any inference-time slots or special tokens.

**Why it measures what we claim.** The consistency term KL(p_pref || p_seam) on gated overlapped positions measures seam co-adaptation because the two passes differ only in the boundary state at the seam, so any divergence is attributable to the model's failure to make the recurrent state a sufficient statistic for the token's prediction; this assumption fails when the prefix contains information that is genuinely unavailable to the seam-reset pass (e.g., a long-range dependency that the zero-state boundary cannot reconstruct), in which case the KL reflects irreducible information loss rather than a trainable inconsistency. The SFT anchor CE(logits_seam, target) measures whether the seam-reset pass remains a valid predictor of the supervised target because the target distribution is the same one used at inference, so agreement means the seam rule does not destroy task performance; this assumption fails when the target itself was generated under full attention and is therefore not achievable under the seam rule, in which case the anchor reflects an unattainable target rather than model error. The overlap fraction O measures the fraction of positions where the two prefix conditions are directly comparable because overlap is the only region where the same token is scored under both conditions; this assumption fails when the chunk boundary falls inside a semantic unit, in which case the overlap positions are not representative of the seam's effect on downstream tokens. The sufficiency gate measures whether a position's prefix information is reconstructible by the zero-state pass because it conditions on the prefix pass's own confidence (or top-1 agreement with the SFT target); this assumption fails when the prefix pass is confidently wrong, in which case the gate admits a position whose divergence is irreducible rather than trainable. The random-prefix control (a prefix of the same length drawn from a disjoint document) estimates the irreducible divergence floor because it preserves prefix length while removing the true long-range dependency; this assumption fails when the random prefix is distributionally out-of-domain, in which case the control overestimates the floor.

## Contribution

(1) A seam-consistency fine-tuning objective (SCS) that couples the streaming attention pattern and the recurrent-state seam rule through a label-free divergence between seam-reset and prefix-carrying forward passes on overlapped tokens, with a detached symmetric KL and an SFT anchor. (2) A design principle: training-time co-adaptation to a seam rule is achievable without inference-time overhead by exploiting the overlap already present in chunked SFT, and the consistency signal is attributable to the seam because the two passes differ only in the boundary state. (3) A per-seam consistency diagnostic computed during training that exposes which seams the model has failed to co-adapt to.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Long-video QA with KV eviction seams (public long-video QA split, 512-example held-out calibration set for gate threshold) | Directly instantiates seam-reset inference regime. |
| Primary metric | Seam-consistency KL (gated, one-sided) plus target CE plus long-video QA accuracy | Measures predicted mechanism and task validity jointly. |
| Baseline | ReSink inference rule | Tests whether training-time co-adaptation adds value. |
| Baseline | StreamingVLM-style overlap SFT | Tests whether consistency loss is necessary. |
| Baseline | Seam-reset-only SFT (seam pass + SFT anchor, no KL) | Tests whether KL is more than reweighting SFT. |
| Baseline | Pure-attention fine-tuning | Tests whether hybrid seam issue is real. |
| Ablation-of-ours | SCS without consistency term | Isolates contribution of seam-consistency loss. |
| Ablation-of-ours | SCS with two-sided KL (no prefix stop-gradient) | Tests whether one-sided capacity-aware KL is necessary. |
| Ablation-of-ours | SCS without sufficiency gate | Tests whether gating separates trainable from irreducible divergence. |
| Control | Random-prefix control (same-length disjoint prefix) | Estimates irreducible divergence floor. |

### Why this setup validates the claim

The design tests three linked sub-claims. ReSink is the inference-only rule that SCS is meant to improve by training the model to co-adapt; if SCS beats ReSink, the gain cannot be attributed to the rule alone. StreamingVLM-style overlap SFT represents the obvious training alternative that uses overlapped chunks but no seam-consistency objective; if SCS beats it, the consistency term—not merely overlap training—is doing the work. Seam-reset-only SFT is the control that keeps the seam-reset pass and SFT anchor but removes the KL term, so a gain over it shows the KL term is not just a reweighting of existing SFT. Pure-attention fine-tuning is the control that shows the seam problem is specific to chunked streaming attention rather than a generic long-context effect. The ablation removing the consistency term while keeping the seam-reset pass and SFT anchor isolates whether the KL term itself produces the predicted co-adaptation; the two-sided-KL ablation tests whether the one-sided, capacity-aware form is necessary to avoid degrading the prefix pass; the no-gate ablation tests whether the sufficiency gate separates trainable inconsistency from irreducible information loss. The random-prefix control provides an empirical floor for irreducible divergence, so the gated KL can be read as trainable inconsistency rather than irreducible error. The primary metric pairs seam-consistency KL with target CE and QA accuracy, because the claim is precisely that the method makes the seam-reset pass both consistent with the prefix pass and still a valid predictor; a metric that measured only one of these could be satisfied by a degenerate solution. Long-video QA with KV eviction is the right dataset because it is the setting where seam-reset inference is actually used at test time.

### Expected outcome and causal chain

**vs. ReSink inference rule** — On a case where a long-video question depends on content just before a KV eviction seam, the ReSink baseline produces repetition loops or dropped boundary information because the model's recurrent state was never trained to treat the zero-state boundary as a reliable predictor. Our method instead trains the seam-reset pass to match the frozen prefix-state pass on gated overlapped tokens, so the recurrent state becomes a sufficient statistic at the seam. We expect a noticeable gap on seam-adjacent QA subsets but near parity on questions whose evidence lies far from any seam.

**vs. StreamingVLM-style overlap SFT** — On a case where the overlapped chunk boundary falls mid-sentence and the model must carry a long-range dependency across the seam, the overlap-SFT baseline produces inconsistent predictions between the seam-reset and prefix passes because nothing in its objective penalizes that divergence. Our method instead adds a one-sided, gated KL over exactly those overlapped positions, forcing the seam-reset pass to agree distributionally with the frozen prefix pass. We expect lower gated seam-consistency KL concentrated on overlapped positions, with smaller gains on non-overlap positions.

**vs. Seam-reset-only SFT** — On a case where the seam-reset pass is already anchored to the SFT target but still diverges from the prefix pass, the seam-reset-only baseline lowers target CE without closing the seam-consistency gap because it has no term that compares the two prefix conditions. Our method instead adds the gated one-sided KL on top of the same anchor, so we expect the KL term to reduce gated seam-consistency KL and improve QA accuracy beyond the seam-reset-only baseline, not merely lower KL.

**vs. Pure-attention fine-tuning** — On a case where a long-video question requires retaining a boundary token across an eviction seam, the pure-attention baseline produces stable predictions because it never resets state, but it cannot be served under bounded KV-cache streaming. Our method instead matches that stability under the seam-reset rule, so we expect the pure-attention control to show no seam-consistency gap while SCS closes most of the gap between the seam-reset pass and the prefix pass.

**vs. Random-prefix control** — On a case where a long-range dependency crosses the seam and is genuinely unavailable to the zero-state pass, the random-prefix control produces a divergence floor that reflects irreducible information loss rather than trainable inconsistency. Our method's gated KL is expected to fall below that floor only on positions where the prefix pass is confident, confirming that the gate excludes positions with unavailable prefix information.

### What would falsify this idea

If SCS's gain over overlap-SFT is uniform across all positions rather than concentrated on overlapped seam-adjacent tokens, or if the consistency term lowers KL without improving target CE or long-video QA accuracy, or if the two-sided-KL ablation matches the one-sided form (showing the prefix pass is not being degraded), then the central claim that seam co-adaptation is the causal mechanism would be wrong.

## References

1. ReSink: Why Retaining Recurrent State Breaks Attention Sinks in Hybrid LLM
2. StreamingVLM: Real-Time Understanding for Infinite Video Streams
3. Kimi Linear: An Expressive, Efficient Attention Architecture
