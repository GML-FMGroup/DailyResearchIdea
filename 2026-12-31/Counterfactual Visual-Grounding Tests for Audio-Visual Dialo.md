# Counterfactual Visual-Grounding Tests for Audio-Visual Dialogue Generation

## Motivation

Across audio-visual dialogue generation, conditioning signals are treated as aligned context rather than intervened variables: VisualFD-27k's Streaming Causal Vision-Speech Rollout synchronizes dialogue with unfolding video and reports that visually grounded interruptions and self-revisions occur in 80.8% of dialogues, yet the abstract reports no intervention or ablation establishing that these behaviors are causally sensitive to the visual scene rather than merely temporally synchronized with it, while CoVoMix2's flow-matching dialogue generator and VoxDialogue's acoustic-attribute benchmark likewise condition on or evaluate aligned signals without perturbing them. The root cause is structural: paired counterfactual branches sharing identical history, persona, and speech timing are absent, so any observed correlation between a visual event and a dialogue decision is confounded with the shared temporal schedule. This direction converts that shared residual gap into a testable causal property by holding the non-visual conditioning fixed and varying only the visual stream.

## Key Insight

When dialogue history, persona, and synthesized speech timing are held identical across paired rollout branches and only the visual stream is swapped, masked, or temporally shifted, the difference in generated turn-taking, interruption, and self-revision decisions isolates visual causal grounding from temporal synchronization, because synchronization effects are invariant under these interventions while grounding effects are not.

## Method

**What it is.** We introduce **CF-VGR (Counterfactual Visual-Grounding Rollout)**, an evaluation-and-attribution protocol that takes a pretrained Streaming Causal Vision-Speech Rollout backbone and, for each dialogue, produces a paired set of counterfactual rollout branches whose visual streams differ while history, persona, and synthesized speech timing are frozen, returning per-decision visual-sensitivity attribution scores that separate causal grounding from temporal synchronization.

**Load-bearing assumption (stated explicitly).** The protocol's central assumption is that holding history H, persona P, and synthesized speech timing T fixed makes the visual stream the sole difference between paired rollout branches, so that swap/mask deltas isolate causal visual grounding while shift deltas isolate temporal synchronization. This assumption has two concrete sub-conditions that we test rather than assume: (A1) the backbone's rollout is deterministic (or near-deterministic) given fixed H, P, T, so that a delta between branches is not sampling noise; and (A2) the swapped video preserves the original's event-boundary segmentation and event-type labels, so that a swap delta is not distribution shift from foreign event structure. When A1 fails (stochastic rollout), deltas reflect sampling variance; when A2 fails (event-type mismatch), swap deltas reflect off-manifold input shift. Both failure modes are measured explicitly (seed noise floor and event-type overlap statistics) and reported alongside every delta.

**How it works.**

```pseudocode
INPUT: backbone B (pretrained Streaming Causal Vision-Speech Rollout),
       dialogue d with video V, history H, persona P, speech timing T,
       event segmentation S(V) = {(t0_i, t1_i, type_i)},
       K = 5 rollout seeds, shift grid Delta = {0.25s, 0.5s, 1.0s}
OUTPUT: decision traces {D_branch}, per-decision deltas, 2x2 dissociation table,
        seed noise floor, event-type overlap stats

# Phase 0 — Determinism check (tests assumption A1)
# Run the unmodified branch K times with identical H, P, T, V.
for k in 1..K:
    D_orig[k] = B.rollout(visual=V, history=H, persona=P, timing=T, seed=k)
noise_floor[e] = mean_{k,k'} 1[D_orig[k][e] != D_orig[k'][e]]
# A delta is only interpreted if it exceeds noise_floor[e] + 2*SE.

# Phase 1 — Paired counterfactual branch construction
# All branches share H, P, T exactly; only visual input differs.
# Swap is matched-event: replace visual content within the SAME event
# segmentation S(V) and SAME event-type labels as V, so no foreign event
# types enter (tests assumption A2).
branches = {
  'orig':      V,                                   # unmodified video
  'swap':      V_swap,   # matched-event swap: for each event i in S(V),
                         # replace frames in [t0_i, t1_i] with frames from
                         # another dialogue's event of the SAME type_i,
                         # re-aligned to [t0_i, t1_i]; timing T unchanged
  'mask':      V_mask,   # zero-out visual frames in window [t0_i, t1_i]
                         # around each candidate visual event i
  'shift':     V_shift(delta),  # temporally shift visual stream by delta
                         # for delta in Delta, while T fixed
}
# Event-type overlap statistic (tests A2):
overlap = fraction of events i where type_i(V_swap) == type_i(V)
# Report overlap per dialogue; flag dialogues with overlap < 1.0.

# Phase 2 — Streaming causal rollout per branch, K seeds each
for b in branches:
    for k in 1..K:
        D[b][k] = B.rollout(visual=b, history=H, persona=P, timing=T, seed=k)
    # D[b] = sequence of decisions: turn_take, interrupt, self_revision,
    #        each with timestamp and decision type

# Phase 3 — Decision-level counterfactual sensitivity (expectation over seeds)
for each decision event e in D['orig']:
    delta_swap[e]  = mean_k 1[D['swap'][k][e]  != D['orig'][k][e]]
    delta_mask[e]  = mean_k 1[D['mask'][k][e]  != D['orig'][k][e]]
    delta_shift[e](delta) = mean_k 1[D['shift'][k][e] != D['orig'][k][e]]
    # Significance gate: interpret delta only if > noise_floor[e] + 2*SE.

# Phase 4 — Separate grounding from synchronization (2x2 dissociation)
# Synchronization predicts: shift changes decisions, swap/mask do not.
# Grounding predicts: swap and mask change decisions even when shift
# leaves the temporal schedule intact.
A_ground[e] = mean(delta_swap[e], delta_mask[e])
A_sync[e]   = delta_shift[e](delta)   # reported as dose-response curve over Delta
# Primary result: 2x2 dissociation table (swap/mask x shift) per decision
# subset (visually triggered vs timing-only), NOT an additive subtraction.
# Grounding-dominance score (secondary, reported with caveat):
GDS = mean_e(A_ground[e]) - mean_e(A_sync[e])
# Dose-response slope: fit delta_shift[e](delta) vs delta over Delta;
# report slope and monotonicity per decision subset.
```

**Why this design.** We chose paired branches that share history, persona, and synthesized speech timing over independently re-generated dialogues because only exact sharing makes the visual stream the sole difference between branches, accepting the cost that the backbone must support deterministic rollout given fixed non-visual inputs; we therefore measure that determinism explicitly with K=5 seeded rollouts and a per-decision noise floor rather than assuming it. We chose a matched-event swap intervention (replacing visual content within the same event segmentation and event-type labels) over an unconstrained swap or random noise masking alone because matched-event swap preserves realistic visual statistics and event structure without importing foreign event types, accepting the cost that the matched-event pool may be smaller; we report event-type overlap statistics to quantify this. We chose a graded shift grid (0.25s, 0.5s, 1.0s) as the synchronization control rather than a single shift or a separate timing-only baseline because a dose-response curve separates alignment sensitivity from OOD brittleness, accepting the cost that large shifts may push the backbone outside its training distribution; we calibrate the shift range on held-out unperturbed dialogues. We chose decision-level binary sensitivity over continuous log-probability differences because turn-taking, interruption, and self-revision are discrete events whose occurrence is the quantity of interest, accepting the cost that binary sensitivity discards confidence information; we average over K seeds to reduce sampling variance. This design is not a variant of CoVoMix2's flow-matching dialogue generator or VoxDialogue's acoustic-attribute benchmark: CoVoMix2 generates dialogue from transcriptions and timing without visual intervention, and VoxDialogue evaluates acoustic understanding without counterfactual visual branches, whereas CF-VGR's load-bearing mechanism is the paired intervention that holds all non-visual conditioning fixed.

**Why it measures what we claim.** The computational quantity `delta_swap[e]` and `delta_mask[e]` measure causal visual grounding of decision `e` because the assumption is that holding history, persona, and speech timing identical makes the visual stream the sole difference between branches; this assumption fails when the backbone's rollout is stochastic (A1) or when the swapped video introduces a visual event that the original timing schedule cannot accommodate (A2), in which case the metric reflects rollout noise or timing mismatch rather than grounding — we test A1 via the seed noise floor and A2 via event-type overlap statistics. The computational quantity `delta_shift[e](delta)` measures temporal synchronization sensitivity because the assumption is that shifting the visual stream while keeping speech timing fixed isolates alignment effects; this assumption fails when the backbone is insensitive to timing within the shift range or when large shifts leave the training distribution, in which case the metric reflects insensitivity or OOD brittleness rather than absence of synchronization — we report the dose-response slope over the calibrated grid to distinguish these. The 2x2 dissociation table (swap/mask x shift) measures the separation of causal grounding from mere synchronization because the assumption is that grounding-sensitive decisions show swap/mask deltas above the seed noise floor while shift deltas are non-monotonic; this assumption fails when a visual event is both temporally aligned and semantically causal, in which case the table reflects their entanglement rather than a clean separation — we therefore report the table as the primary result and treat GDS as a secondary summary with this caveat.

## Contribution

['CF-VGR, a paired counterfactual rollout protocol that holds dialogue history, persona, and synthesized speech timing fixed while swapping, masking, and temporally shifting the visual stream to produce decision-level visual-sensitivity attributions.', 'A grounding-dominance score that separates causal visual grounding from temporal synchronization by contrasting swap/mask sensitivity against shift sensitivity on the same decision events.', 'A diagnostic evaluation suite over VisualFD-27k dialogues reporting per-decision-type (turn-taking, interruption, self-revision) grounding sensitivity and synchronization sensitivity for a Streaming Causal Vision-Speech Rollout backbone.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | VisualFD-27k, stratified subsample of 800 dialogues (400 visually triggered, 400 timing-only) | Full-duplex audio-visual dialogues with interruptions and revisions |
| Primary metric | 2x2 dissociation table (swap/mask × shift) per decision subset | Separates semantic visual grounding from temporal synchronization |
| Secondary metric | Grounding-dominance score (GDS), reported with caveat | Summary of grounding vs synchronization separation |
| Secondary metric | Seed noise floor (K=5 identical-conditioning rollouts) | Quantifies sampling variance before interpreting deltas |
| Secondary metric | Event-type overlap statistic | Tests whether matched-event swap preserves event structure |
| Baseline | Original rollout (no intervention, K=5 seeds) | Establishes unperturbed decision trace and noise floor |
| Baseline | Mask-only sensitivity | Tests whether grounding survives realistic scene swaps |
| Baseline | Shift-only sensitivity (dose-response over 0.25s, 0.5s, 1.0s) | Tests whether timing alone explains decisions |
| Ablation-of-ours | Swap-only variant (matched-event swap, no mask) | Isolates contribution of mask intervention |
| Ablation-of-ours | Unconstrained swap variant (foreign event types) | Quantifies event-type mismatch artifact |

### Why this setup validates the claim

VisualFD-27k is the right testbed because its dialogues contain visually triggered interruptions and mid-utterance self-revisions, so visual grounding has observable decision consequences rather than being confounded with generic conversational flow. The 800-dialogue stratified subsample (400 visually triggered, 400 timing-only) makes the experiment runnable within 3–6 months on standard GPU resources while preserving the contrast the claim depends on. The original-rollout baseline anchors the unperturbed decision trace and, via K=5 seeded rollouts, yields a per-decision noise floor against which every delta must exceed significance; this directly tests assumption A1 (determinism). The matched-event swap baseline tests whether grounding survives realistic scene replacement without importing foreign event types, and the event-type overlap statistic quantifies assumption A2. Mask-only sensitivity tests whether a decision depends on visual content at all, while the graded shift-only sensitivity (0.25s, 0.5s, 1.0s) tests whether the same decision is merely tracking temporal alignment and whether the response is monotonic (alignment sensitivity) or non-monotonic (OOD brittleness). The swap-only ablation removes the mask intervention, so any dissociation-table gap between the full protocol and swap-only can be attributed to the complementary visual-content probe rather than to swap artifacts; the unconstrained-swap ablation quantifies the event-type mismatch artifact directly. The 2x2 dissociation table is the appropriate primary metric because it directly operationalizes the central claim without requiring an additive decomposition: grounding-sensitive decisions should show swap/mask deltas above the seed noise floor while shift deltas are non-monotonic, and the two sensitivities should dissociate on the visually triggered subset and converge on the timing-only subset.

### Expected outcome and causal chain

**vs. Original rollout (no intervention)** — On a case where a visual event triggers an interruption, the original rollout produces a decision trace with no counterfactual contrast, so it cannot distinguish visual grounding from ordinary turn-taking. Our method instead replays the same history, persona, and speech timing under matched-event swap and mask branches, because those branches make the visual stream the sole difference, and averages over K=5 seeds to establish a noise floor. We expect the original trace to serve only as the reference anchor, with the diagnostic signal appearing as swap and mask deltas exceeding the seed noise floor on visually triggered decisions and near-zero deltas on timing-only decisions.

**vs. Mask-only sensitivity** — On a case where a matched-event scene swap preserves event structure, mask-only sensitivity produces a weak or noisy signal because zeroing frames destroys visual statistics and can be confounded with low-level input degradation. Our method instead combines matched-event swap and mask deltas, because matched-event swap preserves realistic visual statistics and event-type labels while mask probes local content dependence. We expect mask-only to under-detect grounding on swap-sensitive decisions, while the full protocol shows a clear dissociation-table advantage on the visually triggered subset and parity on the timing-only subset.

**vs. Shift-only sensitivity** — On a case where a visual event is both temporally aligned and semantically causal, shift-only sensitivity produces a decision change because timing is perturbed, misattributing grounding to synchronization. Our method instead treats the graded shift grid as the synchronization control and requires swap and mask deltas to survive above the seed noise floor when shift leaves the schedule intact, because that pattern separates content from alignment. We expect shift-only to over-credit synchronization on entangled events, while the full protocol yields a non-monotonic shift dose-response and swap/mask deltas above the noise floor on those same events.

**vs. Swap-only variant (ablation)** — On a case where a matched-event swap preserves event-type labels, swap-only sensitivity still cannot probe local content dependence without importing foreign event structure. Our method instead averages matched-event swap and mask deltas, because the mask branch probes local visual content without importing foreign event types. We expect the swap-only ablation to show inflated sensitivity on swap-artifact cases (quantified by the unconstrained-swap variant and event-type overlap statistics) and a measurable dissociation-table gap relative to the full protocol, concentrated where mask and swap disagree.

**vs. Unconstrained swap variant (ablation)** — On a case where an unconstrained swap introduces an event type absent from the original, the swap delta is inflated by event-type mismatch rather than content dependence. Our method instead uses matched-event swap with reported event-type overlap statistics, so any residual mismatch is quantified rather than baked into the primary metric. We expect the unconstrained-swap variant to show higher spurious deltas on dialogues with low event-type overlap, confirming that matched-event swap is the load-bearing control for assumption A2.

### What would falsify this idea

If the 2x2 dissociation table shows uniform swap/mask deltas across timing-only and visually triggered subsets rather than concentration where visual events reshape dialogue, the claimed separation of grounding from synchronization is not supported. If swap and mask deltas fall below the seed noise floor while shift deltas are large and monotonic on visually triggered decisions, the backbone is tracking timing rather than visual content, and the central claim fails; likewise, if event-type overlap is low and unconstrained-swap deltas match matched-event-swap deltas, assumption A2 is violated and the swap intervention is not isolating content dependence.

## References

1. VisualFD-27k: Building 27k-Hour Audio-Visual Full-Duplex Dialogue with Streaming Causal Vision-Speech Rollout
