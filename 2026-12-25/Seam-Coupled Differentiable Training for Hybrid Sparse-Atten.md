# Seam-Coupled Differentiable Training for Hybrid Sparse-Attention Models

## Motivation

Hybrid models that interleave linear recurrence with sparse or evicted attention face a structural mismatch: the recurrence state and the sparse-attention kernel are optimized under a single next-token objective, while the sink-preservation behavior at eviction seams is only patched at inference by hand-designed rules such as ReSink's zero-linear-state boundary evaluation. Because the training loss never observes the seam transition, the model has no gradient signal to learn a state-reset or sink key that survives an eviction boundary, so the inference-time rule must compensate for a behavior the kernel was never trained to produce.

## Key Insight

The eviction seam is a differentiable boundary if the recurrent state is allowed to reset through a learned gate conditioned on the sparse kernel's own coarse-compression saliency, which makes sink preservation an optimizable property of the kernel rather than an external inference patch.

## Method

**What it is.** Seam-Coupled Training (SCT) is an end-to-end training objective and kernel modification for hybrid models that combine a hierarchical sparse-attention kernel (NSA-style coarse compression plus fine token selection) with a fixed-size linear recurrence. It takes as input a long-context training sequence, the hybrid model's per-layer sparse saliency scores, and the recurrence state; it outputs a trained model whose recurrence state at every eviction seam is gated by a learned seam-reset head and whose sparse kernel is trained with a seam-aware auxiliary loss.

**Load-bearing assumption (stated explicitly).** SCT assumes that the sink key that must be preserved at an eviction seam is the sink key induced by evaluating the boundary token from a zero linear state over the *post-eviction surviving* KV set (the ReSink boundary evaluation), and that this post-eviction sink key is what downstream recurrent layers depend on. The gate is therefore conditioned on the divergence between the carried prefix state and that post-eviction zero-state boundary evaluation, and the auxiliary loss is a consistency term between the carried-state and zero-state boundary logits. This assumption fails when the eviction policy removes the blocks that the coarse compressor weighted most heavily, in which case a pre-eviction saliency-weighted key reflects pre-eviction preference rather than the post-eviction sink; the calibration diagnostic below tests whether the pre-eviction and post-eviction keys diverge.

**How it works.**

```pseudocode
# Per layer l, per training sequence of length T
# Sparse kernel: coarse block scores s_coarse, fine token scores s_fine
# Recurrence: state h_t, eviction seam at positions where block b is evicted
# Gate: 2-layer MLP, hidden=256, GeLU, one scalar output per layer
#   input dim = 2 * d_state (carried prefix state h_{e-1} concatenated with
#   zero-state boundary evaluation h0_e)

for each eviction seam position e in sequence:
    # 1. Post-eviction zero-state boundary evaluation (ReSink-style target)
    #    Evaluate boundary token x_e from a zero linear state over the
    #    retained KV set (blocks not evicted at seam e).
    h0_e = Recurrence(zero_state, x_e, retained_KV_e)
    logits_zero = Decoder(h0_e, x_e)

    # 2. Carried-state boundary evaluation
    logits_carried = Decoder(h_{e-1}, x_e)

    # 3. Learned seam-reset gate conditioned on carried-vs-zero divergence
    g_e = sigmoid(MLP_l([h_{e-1}; h0_e]))   # scalar in (0,1)
    h_e_reset = g_e * h_{e-1} + (1 - g_e) * 0   # reset toward zero state

    # 4. Boundary token evaluated from reset state, prefix state carried forward
    logits_boundary = Decoder(h_e_reset, x_e)
    h_e = h_e_reset  # subsequent tokens receive reset state

    # 5. Seam-aware auxiliary loss: consistency between carried-state and
    #    zero-state boundary logits (KL with temperature tau=1.0)
    L_seam += KL(softmax(logits_carried / tau) || softmax(logits_zero / tau))

L_total = L_ce + lambda_seam * L_seam   # lambda_seam = 0.1
```

The seam-reset gate `g_e` is learned jointly with the sparse kernel: the auxiliary loss pulls the carried-state boundary logits toward the zero-state boundary logits, so the gate learns *when* the zero-state rule is necessary rather than imitating a pre-eviction saliency vector. The gate and kernel share gradients through the boundary evaluation. A calibration diagnostic computes both the pre-eviction saliency-weighted key `k_e = sum_b a_e[b] * K_block[b]` (with `a_e = softmax(s_coarse[e])`) and the post-eviction zero-state sink key `k0_e = sink_key(logits_zero)` at every seam, and logs their cosine distance; this tests the load-bearing assumption directly.

**Why this design.** We chose a learned scalar gate over ReSink's hard-coded zero-linear-state rule because a fixed reset cannot adapt to layers where the recurrence carries genuine long-range information across a seam, accepting the cost that the gate adds one parameter per layer and requires the auxiliary loss to prevent it from collapsing to a no-reset identity. We chose to condition the gate on the divergence between the carried prefix state and the post-eviction zero-state boundary evaluation rather than on pre-eviction coarse-block saliency because the sink key that must be preserved is defined by the post-eviction surviving context, accepting the cost that the gate inherits any instability in the zero-state boundary evaluation. We chose a KL consistency loss between carried-state and zero-state boundary logits over a squared-error loss on a saliency-weighted key because the zero-state boundary logits are a direct target defined by the surviving context, accepting the cost that the loss does not directly constrain downstream repetition behavior. This is not a variant of ReSink: ReSink is a training-free inference rule that evaluates the boundary token from a zero state and passes prefix states forward; SCT changes the training objective and the kernel so the model learns when and how much to reset, with the reset amount itself a function of the carried-vs-zero boundary divergence.

**Why it measures what we claim.** The gate value `g_e` measures the model's learned seam-reset propensity because the auxiliary loss makes `g_e` decrease when the carried-state boundary logits diverge from the zero-state boundary logits; this assumption fails when the zero-state boundary evaluation is itself noisy at the seam, in which case `g_e` reflects noise in the boundary evaluation rather than a genuine sink-preservation decision. The auxiliary loss `L_seam` measures sink preservation because it penalizes the KL divergence between the carried-state and zero-state boundary logits; this assumption fails when the sink key is not the only mechanism preventing repetition loops, in which case `L_seam` reflects a partial proxy for seam stability. The post-eviction zero-state sink key `k0_e` measures the kernel's notion of what should be preserved because it is induced by evaluating the boundary token from a zero linear state over the retained KV set; this assumption fails when the eviction policy removes the blocks that the coarse compressor weighted most heavily, in which case the pre-eviction saliency-weighted key `k_e` reflects the kernel's pre-eviction preference rather than the post-eviction sink — the calibration diagnostic computes both `k_e` and `k0_e` at every seam and logs their cosine distance to test this equivalence.

## Contribution

(1) A seam-coupled training objective and learned per-layer seam-reset gate that jointly optimize a hierarchical sparse-attention kernel and a linear recurrence state at eviction boundaries, replacing inference-time zero-state rules with a trained mechanism. (2) The design principle that the sparse kernel's own coarse-compression saliency can serve as the target for sink-key preservation, coupling the eviction policy and recurrent-state handling through a shared gradient path. (3) A seam-aware auxiliary loss formulation that makes boundary sink preservation an explicit training signal rather than an emergent property.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Long-context training corpus with KV-eviction seams; synthetic 32K-sequence benchmark for small-scale validation | Exercises seam resets under realistic eviction |
| Primary metric | Repetition-loop rate after eviction | Directly detects the failure SCT targets |
| Secondary metric | Cosine distance between pre-eviction saliency-weighted key k_e and post-eviction zero-state sink key k0_e, logged per seam and layer | Tests the load-bearing equivalence directly |
| Secondary metric | Pearson correlation between L_seam and downstream repetition-loop rate across layers and seams | Checks that the auxiliary loss tracks the failure mode |
| Baseline | ReSink (training-free zero-state rule) | Tests whether learned gating beats fixed reset |
| Baseline | Hybrid model, no seam handling | Isolates the contribution of seam coupling |
| Baseline | Pure-attention control | Confirms hybrid-specific mechanism, not generic gain |
| Ablation-of-ours | SCT with gate fixed to identity | Tests whether learned gate matters vs. loss alone |
| Ablation-of-ours | SCT with gate conditioned only on recurrence state (no zero-state boundary evaluation) | Isolates whether the carried-vs-zero conditioning is the novel contribution |
| Ablation-of-ours | SCT with gate fixed to zero-state reset (ReSink) | Isolates learned gate vs. fixed reset |
| Robustness | ≥3 KV-eviction policies (e.g., sink, window, H2O-style) × 2 hybrid architectures (Mamba-attention, linear-attention hybrids) | Shows pathology and fix are not one-configuration artifacts |
| Causal intervention | Perturb boundary sink key directly at seams and measure repetition-loop rate change | Verifies sink key, not other state, drives repetition |
| Scale | 1B-parameter hybrid on 32K sequences for mechanism validation before full pretraining | Concrete feasibility check |

### Why this setup validates the claim

The central claim is that coupling the recurrence reset to the post-eviction zero-state boundary evaluation, and training that coupling end-to-end, reduces repetition loops at eviction seams more than either a fixed training-free rule or no seam handling. The dataset must therefore contain genuine eviction seams, since the failure mode only appears when historical KV entries are dropped while recurrent state persists. The repetition-loop rate is the right primary metric because it is the observable symptom that ReSink diagnoses and that SCT claims to suppress; a generic perplexity or benchmark score would dilute the signal across tokens unaffected by seams. The calibration diagnostic — cosine distance between the pre-eviction saliency-weighted key k_e and the post-eviction zero-state sink key k0_e — directly tests the load-bearing assumption that these two keys coincide; if they diverge, the original saliency-weighted target is invalid and the revised zero-state target is the correct one. The L_seam–repetition correlation checks that the auxiliary loss tracks the failure mode across layers and seams. ReSink tests the sub-claim that a learned, boundary-conditioned gate outperforms a hard-coded zero-state rule. The no-seam-handling hybrid isolates whether any seam intervention is needed at all. The pure-attention control tests whether the effect is genuinely hybrid-specific rather than a generic attention improvement. The identity-gate and state-only-gate ablations separate the learned gate and the carried-vs-zero conditioning from the auxiliary loss, so a gain cannot be attributed to the loss alone or to the mere presence of a learned gate. The multi-policy, multi-architecture sweep and the causal sink-key perturbation verify that the mechanism is not an artifact of one configuration and that the sink key, rather than other state components, drives repetition. Together these form a falsifiable contrast: if SCT's advantage appears only against the no-handling baseline but not against ReSink or the identity ablation, the central mechanism claim fails.

### Expected outcome and causal chain

**vs. ReSink** — On a case where a seam evicts a block whose sink key carries a non-zero value that downstream recurrent layers depend on, ReSink's hard-coded zero-state rule strips the boundary sink uniformly across all layers, producing repetition loops in layers where the recurrence genuinely carried long-range information across the seam. Our method instead learns a per-layer gate that resets strongly only where the carried-state boundary logits diverge from the post-eviction zero-state boundary logits, and carries prefix state where they agree, because the auxiliary loss ties the reset amount to that divergence. We expect a moderate reduction in repetition-loop rate concentrated in layers with high gate variance, with parity on layers where the gate saturates near one.

**vs. Hybrid model, no seam handling** — On a case where evicted KV entries leave a stale recurrent state that no longer matches the surviving context, the unmodified hybrid carries that state forward and drifts into repetition loops at the seam, because nothing in training or inference signals that an eviction boundary has occurred. Our method instead exposes the seam to a learned reset head conditioned on the carried-vs-zero boundary divergence and penalizes carried-state/zero-state logit divergence, so the model receives an explicit training signal at exactly the positions where drift begins. We expect a clear gap on seam-adjacent repetition behavior and near-parity on sequences without eviction, confirming the effect is localized to the predicted failure mode.

**vs. Pure-attention control** — On a case where a long sequence is processed with full attention and no recurrence, the pure-attention control remains stable under eviction because it has no recurrent state to go stale, so it shows no seam-specific repetition pathology. Our method should match this stability while retaining the hybrid's memory and throughput advantages, because the gate suppresses the hybrid-specific failure without removing the recurrence. We expect SCT to close most of the gap to the pure-attention control on repetition-loop rate while preserving the hybrid's efficiency profile, and we expect the identity-gate and state-only-gate ablations to fall between the no-handling hybrid and full SCT.

**vs. Ablation: gate conditioned only on recurrence state** — On a case where the carried prefix state is stale but the post-eviction zero-state boundary evaluation is informative, a gate that sees only the recurrence state cannot tell whether the stale state matches the surviving context, so it resets at the wrong seams. Our method conditions on the carried-vs-zero divergence, so the gate resets precisely where the two disagree. We expect the state-only gate to underperform full SCT on seam-adjacent repetition, isolating the carried-vs-zero conditioning as the novel contribution.

**vs. Causal intervention (sink-key perturbation)** — On a case where the boundary sink key is perturbed directly at seams, we expect repetition-loop rate to change monotonically with perturbation magnitude, confirming that the sink key rather than other state components drives the repetition behavior. If perturbation has no effect, the claimed causal chain from sink key to repetition fails.

### What would falsify this idea

If SCT's repetition-rate gain over the no-handling hybrid is uniform across seam and non-seam positions rather than concentrated where eviction occurs, the claimed seam-specific mechanism is wrong. Equally, if the identity-gate ablation matches full SCT, then the learned boundary-conditioned gate is not doing the work and the central claim about coupling the zero-state boundary evaluation to reset decisions fails; and if the calibration diagnostic shows k_e and k0_e diverge substantially, the original saliency-weighted target is invalid and the revised zero-state target is the only defensible one.

## References

1. ReSink: Why Retaining Recurrent State Breaks Attention Sinks in Hybrid LLM
2. StreamingVLM: Real-Time Understanding for Infinite Video Streams
3. Kimi Linear: An Expressive, Efficient Attention Architecture
