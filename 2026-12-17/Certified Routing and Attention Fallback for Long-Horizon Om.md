# Certified Routing and Attention Fallback for Long-Horizon Omni-Modal Video Generation

## Motivation

Long-horizon video generation now relies on fixed-budget sparsity and token-level expert routing—e.g., PixVerse-Omni's Flow-Adaptive Sparse Attention and Pix-MoE at up to 99% sparsity—to keep million-token spatiotemporal contexts tractable, but these mechanisms assert reliability through co-designed inference rather than any per-token or per-shot certificate that the chosen attention pattern and expert remain valid as the context drifts. The structural root cause is that both the sparse mask and the expert assignment are selected from the same drifting context they are supposed to serve, so an invalid selection is indistinguishable from a valid one by any internal score; the same failure recurs in autoregressive long-video world models where compounding error is irreducible without an explicit memory/state correction (Learning World Models for Interactive Video Generation) and in long-video diffusion where temporal position ambiguity and information dilution degrade short-to-long generalization (LongDiff).

## Key Insight

A routing-and-attention decision is certifiable exactly when it is re-checked against a reference context that does not depend on the decision itself, so a held-out consistency probe over a small set of dense-attention anchor tokens and a frozen expert-usage prior yields a distribution-shift score whose violation is a necessary condition for mask/expert invalidity, and a deterministic re-selection plus dense fallback restores the invariant before error can compound.

## Method

**What it is.** CARA (Certified Attention-Routing Assurance) is a test-time monitor and recovery wrapper for the Omni-One backbone: it takes the per-layer sparse attention mask, the per-token Pix-MoE expert assignment, and the current spatiotemporal token context, and outputs either a certified pass-through or a deterministic re-selection/fallback decision plus a per-shot error-recovery ledger that bounds cumulative drift across shots.

**Load-bearing assumption (stated explicitly).** The monitor's validity rests on one assumption: that the probe set used to compute the mask-shift residual `d_mask` is spatially representative of the full million-token spatiotemporal context, so that a small `d_mask` certifies the sparse mask as valid *everywhere*, including in localized regions (e.g., a newly inserted object or a drifting region) that the probe might otherwise miss. The original hash-fixed anchor set violated this assumption because a uniform 64-token sample (~0.5% of a million-token context) has negligible probability of landing on a localized drifting object. The revision therefore replaces the uniform hash anchor set with a decision-coupled, coverage-guaranteed probe (stratified grid sampling plus top-m attention-mass/entropy tokens under the current mask) and reports per-block residuals rather than a single global cosine, so localized drift cannot be averaged away. The expert-shift statistic is likewise replaced by a token-conditional test (per-token router-logit margin and expert-agreement rate against a top-2 re-route) so token-level misrouting is detectable independent of marginal usage, and `P_expert` is recalibrated conditionally on the observed reference-modality mix rather than on a frozen 2K-shot prior. The additive per-shot drift bound `D_s` is dropped in favor of an empirically validated, non-additive trigger (per-block violation count).

**How it works.**

```pseudocode
# Inputs per generated shot s at layer l:
#   C_l        : spatiotemporal token context (T x H x W tokens)
#   M_l        : Flow-Adaptive Sparse Attention mask (sparsity <= 0.99)
#   E_l        : Pix-MoE expert assignment per visual token
#   A_l        : probe set = K=64 tokens, constructed per layer as:
#                (a) 32 tokens by stratified sampling over the (t,h,w) grid
#                    (one per 2x2x2 block, fixed seed, decision-independent),
#                (b) 32 tokens = top-m by attention-mass/entropy under the
#                    CURRENT mask M_l (decision-coupled, so the probe is
#                    forced to include the tokens the mask actually routes to
#                    and the regions with highest routing uncertainty).
#                A_l is recomputed per shot; the stratified half is frozen
#                across shots, the top-m half tracks the current mask.
#   P_expert   : expert-usage prior estimated on a held-out 2K-shot calibration
#                set, conditioned on the observed reference-modality mix
#                (counts of images/videos/text references per request)
#   tau_mask, tau_expert, tau_block : calibrated thresholds (see below)

for each shot s in 1..N_shots:
    for each layer l:
        # 1. Dense anchor probe: attention output on A_l under FULL dense attention
        y_dense = DenseAttn(C_l, queries=A_l)
        # 2. Sparse prediction on the same anchors under current mask
        y_sparse = SparseAttn(C_l, queries=A_l, mask=M_l)
        # 3. Mask distribution-shift score, reported PER BLOCK (not one global
        #    cosine) so localized drift cannot be averaged away:
        #    for each 2x2x2 spatiotemporal block b containing >=1 probe token,
        #    d_mask[b] = 1 - cos(y_dense[b], y_sparse[b])
        #    d_mask = max_b d_mask[b]   (worst-block residual)
        d_mask = max_b (1 - cos(y_dense[b], y_sparse[b]))

        # 4. Token-conditional expert-shift score (replaces global histogram TV):
        #    for each probe token i, margin_i = top1_logit_i - top2_logit_i
        #    under the current router logits; agreement_i = 1 if the top-1
        #    expert under a top-2 re-route matches E_l[i], else 0.
        #    d_expert = 1 - mean_i agreement_i   (token-level misrouting rate)
        #    plus a margin-shift term: mean_i max(0, margin_i - margin_ref_i)
        #    where margin_ref_i is the calibration-set margin for the same
        #    reference-modality mix.
        d_expert = 1 - mean_i agreement_i

        # 5. Violation test (deterministic, no learned gate)
        if d_mask > tau_mask or d_expert > tau_expert:
            # Re-selection: re-run mask selection with a doubled
            # attention budget (sparsity cap 0.98 -> 0.95), then
            # re-score; if still violated, fall back to dense
            # attention on the affected token block only.
            M_l' = FlowAdaptiveSelect(C_l, budget=2*budget_l)
            d_mask' = max_b (1 - cos(y_dense[b], SparseAttn(C_l, A_l, M_l')[b]))
            if d_mask' > tau_mask:
                M_l' = DENSE_MASK_ON_BLOCK
            # Expert re-selection: top-2 experts per token under
            # current routing logits, re-normalized
            E_l' = TopK(router_logits(C_l), k=2)
            d_expert' = 1 - mean_i agreement_i(E_l')
            if d_expert' > tau_expert:
                E_l' = P_expert.argmax_experts  # frozen safe assignment
            M_l, E_l = M_l', E_l'
            ledger.record(s, l, d_mask, d_expert, action="reselect_or_fallback")
        else:
            ledger.record(s, l, d_mask, d_expert, action="certified")

    # 6. Shot-level recovery invariant (non-additive, empirically validated):
    #    count the number of (layer, block) pairs whose d_mask exceeded
    #    tau_mask; if the count exceeds tau_block * num_layers, trigger
    #    full dense re-render of shot s and reset ledger. This replaces the
    #    additive D_s = sum_l max(0, d_mask_l - tau_mask) bound, whose
    #    additivity assumption is unsupported.
    if violation_count(s) > tau_block * num_layers:
        rerender_dense(shot=s)
        ledger.reset(s)

# Thresholds calibrated on held-out set by conformal quantile:
#   tau_mask   = 95th percentile of worst-block d_mask on in-distribution
#                calibration shots (per reference-modality mix)
#   tau_expert = 95th percentile of d_expert on the same shots
#   tau_block  = 90th percentile of per-shot violation_count / num_layers
```

**Why this design.** We chose a decision-independent anchor set over a learned confidence head because a learned head trained on the same drifting context shares the failure mode it is meant to detect, accepting the cost that anchors must be re-computed densely (K=64 tokens per layer, ~0.5% of a million-token context). We chose deterministic conformal thresholds over a learned router because the monitor's output must be auditable and monotone in the measured residual, accepting the cost that thresholds are distribution-specific and require recalibration when the reference modality mix changes. We chose a two-stage escalation (budget doubling then dense fallback) over immediate dense fallback because most violations are local and recoverable at modest extra attention cost, accepting the cost that a small fraction of shots pay a second selection pass. We chose a per-shot cumulative ledger over per-token gating because compounding error is a shot-level phenomenon, accepting the cost that a single bad shot triggers a full dense re-render. Unlike retrieval-augmented generation as used in Learning World Models for Interactive Video Generation—which retrieves past frames to extend context but provides no per-decision validity test—CARA certifies each mask and expert assignment against a decision-independent probe, so a domain expert would not describe it as retrieval or as a confidence-gated router.

**Why it measures what we claim.** The per-block anchor residual `d_mask` measures spatiotemporal consistency under the current sparse mask because the assumption is that the stratified-plus-top-m probe set is spatially representative of the full dense output distribution, including localized drifting regions; this assumption fails when the probe set happens to avoid the drifting region (e.g., a localized object insertion), in which case `d_mask` reflects only probe-region consistency and misses localized drift. The token-conditional expert-shift score `d_expert` measures routing reliability because the assumption is that the calibration prior `P_expert` (conditioned on the observed reference-modality mix) is the in-distribution expert usage for the current modality mix; this assumption fails under multimodal reference distribution shift (e.g., 30 images and 5 videos exceeding the calibration mix), in which case `d_expert` reflects reference-mix novelty rather than expert invalidity. The per-shot violation count `violation_count(s)` measures compounding-error risk because the assumption is that per-block violations accumulate without cancellation across layers; this assumption fails when two layers' errors cancel, in which case the count overstates true drift and triggers unnecessary dense re-renders.

## Contribution

(1) CARA, a test-time certification and recovery wrapper for sparse attention and token-level expert routing in omni-modal video generation, combining a decision-independent dense-anchor probe with conformal thresholds and a two-stage re-selection/dense-fallback escalation. (2) A per-shot cumulative drift ledger that operationalizes compounding-error control as an explicit re-render trigger, together with a calibration procedure for distribution shift in multimodal reference mixes. (3) An evaluation protocol measuring certified-pass rate, recovery cost, and long-horizon coherence beyond the 90-second, 40-shot regime under multimodal reference shift.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | Omni-One long-shot generation suite | Long multi-shot sequences stress drift accumulation |
| Primary metric | Shot-level drift-recovery rate | Directly measures the claimed invariant |
| Baseline | Full-precision dense inference | Reference for quality ceiling |
| Baseline | Omni-One sparse, no monitor | Tests whether monitoring itself adds value |
| Baseline | Retrieval-augmented generation | Tests whether certification beats context retrieval |
| Baseline | Learned confidence head trained on same drifting context | Tests whether decision-independence is necessary |
| Baseline | Entropy-based router | Tests whether a simple routing heuristic suffices |
| Ablation-of-ours | CARA with random anchor set | Tests anchor decision-independence |
| Ablation-of-ours | CARA with global histogram TV (original d_expert) | Tests token-conditional expert test |
| Ablation-of-ours | CARA with additive D_s bound (original shot trigger) | Tests non-additive violation-count trigger |
| Calibration | 2K held-out shots, stratified by reference-modality mix | Conformal thresholds must match deployment mix |
| Backbone scope | 1–2B open-source video diffusion model with sparse attention | Feasibility on accessible hardware |

### Why this setup validates the claim

The central claim is that a decision-independent dense anchor probe plus a frozen expert-usage prior can certify and repair sparse attention and MoE routing decisions before compounding error degrades long multi-shot videos. The dataset must therefore contain long shot sequences where drift accumulates, which is exactly where the claim is falsifiable. The primary metric, shot-level drift-recovery rate, is the right detector because it counts the specific event the method predicts: a violation is caught and the shot's cumulative drift is brought back within bound. Full-precision dense inference tests the quality ceiling the recovery should approach; Omni-One sparse inference without any monitor tests whether the monitor adds value beyond the backbone; retrieval-augmented generation tests whether certification, not context extension, is the operative mechanism. The learned-confidence-head and entropy-router baselines test whether decision-independence is necessary rather than merely sufficient: if a learned head trained on the same drifting context matches CARA, the decision-independence claim is not load-bearing. The random-anchor ablation isolates the decision-independence assumption: if anchors were not the source of validity, randomizing them would not matter. The global-histogram-TV and additive-D_s ablations isolate the two repaired statistics. The 1–2B backbone scope demonstrates feasibility on accessible hardware with reported wall-clock and memory overhead. Together these form a falsifiable grid: gains should concentrate on drifting shots and vanish where no violation occurs.

### Expected outcome and causal chain

**vs. Full-precision dense inference** — On a long shot sequence where sparse attention and MoE routing begin to drift, the dense baseline produces coherent video because it has no approximation to violate. Our method should approach that quality because its per-block anchor probe detects the violation and its escalation path restores dense attention on affected blocks. The observable signal is near-parity on shot-level drift-recovery rate and perceptual quality, with a modest compute gap only on shots that trigger re-selection.

**vs. Omni-One sparse, no monitor** — On a shot where the sparse mask omits a drifting region or expert routing shifts under multimodal references, the unmonitored sparse baseline produces silent degradation because nothing tests the decision against a dense reference. Our method instead detects the residual on the stratified-plus-top-m probe set and re-selects or falls back, so we expect a clear gap in drift-recovery rate concentrated on shots with high mask or expert shift, and parity on clean shots.

**vs. Retrieval-augmented generation** — On a shot where past-frame retrieval extends context but the current mask is still wrong, retrieval-augmented generation produces incoherent continuation because retrieval supplies context without validating the attention decision. Our method instead certifies each mask and expert assignment against a decision-independent probe, so we expect higher drift-recovery on shots where retrieval fails to fix localized drift, while both methods behave similarly on globally coherent sequences.

**vs. Learned confidence head trained on same drifting context** — On a shot where the drifting region is localized, the learned head shares the failure mode it is meant to detect because it is trained on the same drifting context, so it should miss the violation. Our method's probe is decision-independent and forced to include top-m attention-mass/entropy tokens, so we expect higher drift-recovery on localized-drift shots, with parity on global-drift shots.

**vs. Entropy-based router** — On a shot where the mask is wrong but the router entropy is low, the entropy heuristic certifies a bad mask because entropy is not a validity test. Our method instead measures the dense-vs-sparse residual directly, so we expect higher drift-recovery on low-entropy-but-invalid shots.

### What would falsify this idea

If the drift-recovery gain is uniform across all shots rather than concentrated on shots with high measured mask or expert shift, or if the random-anchor ablation matches CARA, or if the learned-confidence-head baseline matches CARA, then the anchor probe is not measuring the failure mode it claims to certify and the central claim is wrong. Additionally, if the per-block residual and token-conditional expert test do not show a monotone calibration curve against FVD or human-rated drift on a controlled corruption sweep, the equivalence assumptions linking `d_mask` and `d_expert` to actual invalidity are unsupported.

## References

1. Beyond Trial and Error: A Paradigm Shift toward Reliable Omni-Modal Video Generation
