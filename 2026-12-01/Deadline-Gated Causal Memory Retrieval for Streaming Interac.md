# Deadline-Gated Causal Memory Retrieval for Streaming Interactive Video Generation

## Motivation

Streaming interactive video generators such as Semantic Forcing (arxiv:2611.41909) rely on semantic-guided memory retrieval to preserve long-range consistency, but that retrieval inherits an offline-index assumption from retrieval-augmented and world-model designs (cf. VRAG in venue:neurips:2025:44319f7f9bd6): the index is treated as a static store queried at any time, with no invariant tying a retrieved entry's arrival time to the render deadline of the chunk that consumes it. Structurally, this is because interactivity (low latency per chunk) and global-state coherence (long-horizon context) draw from one undifferentiated memory pool, so whenever the retriever reaches for a high-coherence entry that was written after chunk t's render started, the renderer either stalls (breaking interactivity) or silently drops the entry (breaking coherence) — the failure recurs across every tree in this branch that couples streaming synthesis with retrieval.

## Key Insight

A memory entry's admissibility for chunk t is fully determined by a monotone write-clock comparison (entry.write_seq < t's render-start watermark) plus a per-tier reserved budget, so causal availability becomes a hard structural constraint on the retrieval index rather than an emergent hope — and this constraint is what lets the streaming and coherence budgets be allocated without a learned controller.

## Method

**What it is.** DCAM (Deadline-Gated Causal Access Memory) is a streaming retrieval index that sits between Semantic Forcing's language-model planner/renderer and its memory store. Inputs: the stream of planner-emitted visual semantic tokens (with per-token write timestamps), each render request for chunk t, and a fixed total memory budget M. Outputs: a causally-admissible retrieved context set R_t (guaranteed written strictly before chunk t's render begins) plus a per-chunk latency report.

**Load-bearing assumption (stated explicitly).** The admissibility filter `write_seq < W_t` is an exact causal-admissibility test only if `write_seq` is assigned at *materialization* time — i.e., after the token's embedding has been computed and committed — and not at planner-emission time. Under lazy embedding, an entry can pass a nominal seq filter while its content is not yet materialized, collapsing the coherence argument to a no-op. DCAM therefore binds `write_seq` to embedding materialization: the append-only log writes the `(token, embedding)` pair atomically, and `W_t` advances only when a materialized pair is committed. A per-entry `materialized_seq` field is stored alongside `write_seq`; the filter uses `max(write_seq, materialized_seq) < W_t`. If the admissible set is empty because the planner is ahead of the embedder, the degraded path is triggered and logged.

**How it works.**

```pseudocode
# Fixed budgets (tokens): M_total = M_stream + M_global
M_stream = 0.5 * M_total   # reserved for interactivity tier
M_global = 0.5 * M_total   # reserved for global-coherence tier
# Two-tier write-ahead index; write_seq assigned at MATERIALIZATION
on planner_emit(token s, time tau):
    tier = GLOBAL if s.is_event_level else STREAM
    enqueue (s, tau) to tier's pending queue

on embedder_commit(token s, embedding e, time tau_commit):
    # atomic append: token and embedding written together
    seq = next_seq()
    append (s, e, tau, write_seq=seq, materialized_seq=seq) to tier's append-only log
    advance_watermark(seq)   # W_t = max committed seq
    if tier.size > M_tier: evict oldest entry whose write_seq < current_watermark

on render_request(chunk t):
    W_t = watermark()                       # max seq fully materialized before this call
    cands = { e : max(e.write_seq, e.materialized_seq) < W_t }   # CAUSAL ADMISSIBILITY FILTER
    assert all(e.embedding is not None for e in cands)          # exactness invariant
    R_stream = top_k(cands in STREAM, k=8, score=cos_sim(s_t, e.embed))
    R_global = top_k(cands in GLOBAL, k=4, score=cos_sim(s_t, e.embed))
    R_t = R_stream ∪ R_global               # never exceeds M_stream + M_global
    if |R_t| < k_min: return render(s_t, R_t, degraded=True)  # log & continue
    return render(s_t, R_t)
```

**Why this design.** We chose a monotone write-sequence watermark over a wall-clock timestamp check because sequence numbers are totally ordered by construction and immune to clock skew across the planner and renderer processes, accepting the cost that a slow planner tick can delay the watermark and shrink the admissible set. We chose a hard two-tier budget split (M_stream/M_global = 0.5/0.5) over a single shared pool with a learned allocator because a learned controller would reintroduce the very coupling we are removing (the controller becomes the hard problem, as in generic router designs), accepting the cost that the split is a fixed hyperparameter rather than adaptive. We chose append-only logs with oldest-eligible eviction over a mutable index because append-only writes guarantee that any entry's write_seq is stable and therefore the admissibility filter is exact, accepting the cost that evicted entries cannot be recovered. A domain expert would not describe this as "VRAG plus a filter": VRAG (venue:neurips:2025:44319f7f9bd6) retrieves over a global state without a write-time ordering invariant, whereas DCAM's admissibility filter is the load-bearing mechanism and the tier split is derived from it.

**Why it measures what we claim.** `max(write_seq, materialized_seq) < W_t` measures causal availability of a retrieved entry because the assumption that planner-emitted tokens are the only writers and that seq is assigned at materialization time makes the comparison equivalent to "this entry's content existed before chunk t's render started"; this assumption fails when a token is emitted but its embedding is computed lazily after the watermark advances, in which case the filter admits an entry whose content was not yet materialized and the metric reflects nominal rather than actual availability. `|R_t| <= M_stream + M_global` measures the coherence-vs-interactivity budget separation because the assumption that STREAM entries serve local continuity and GLOBAL entries serve long-horizon state makes the tier sizes a direct proxy for the two competing resources; this assumption fails when event-level tokens also carry local detail, in which case the split under-serves local coherence. The `degraded` flag measures interactivity preservation because the assumption that degraded renders complete within the latency budget makes the flag a faithful indicator of deadline adherence; it fails when render cost is dominated by the diffusion step count rather than retrieval, in which case the flag over-reports interactivity.

## Contribution

(1) A streaming retrieval index (DCAM) that enforces a write-sequence causal-admissibility invariant on every retrieved context used for chunk t, replacing Semantic Forcing's offline-index assumption with a checkable structural constraint. (2) A two-tier fixed-budget memory split whose sizes are derived from the admissibility filter, providing a design principle that decouples streaming interactivity from global-state coherence without a learned controller. (3) A per-chunk latency-and-admissibility audit log that makes the interactivity/coherence trade-off directly measurable in streaming interactive video generation.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | EventVid (multi-event subset) | Event-centric, supports long-horizon interactive instruction streams |
| Primary metric | Semantic coherence under streaming instruction changes | Directly detects cross-event drift the index targets |
| Baseline | Semantic Forcing (no retrieval gating) | Tests whether causal gating adds over its own memory |
| Baseline | VRAG (global-state retrieval) | Tests whether write-ordering invariant matters |
| Baseline | Naive autoregressive + extended context | Tests whether admissibility beats raw context |
| Ablation-of-ours | DCAM with shared single-pool budget | Tests whether the two-tier split is load-bearing |
| Ablation-of-ours | DCAM with lazy embedding (write_seq at emission) | Tests whether materialization-time seq is load-bearing |

### Why this setup validates the claim

The central claim is that a monotone write-sequence admissibility filter, paired with a fixed two-tier budget, preserves both interactivity and long-horizon coherence better than retrieval that ignores write ordering. EventVid's multi-event subset is the right test bed because cross-event transitions are exactly where stale or not-yet-materialized context leaks into a render, so the predicted effect has somewhere to appear. Semantic Forcing without gating tests the sub-claim that its own memory store admits causally unavailable entries; VRAG tests the sub-claim that a global-state retriever lacking a write-ordering invariant cannot enforce admissibility even when it retrieves relevant content; naive autoregressive with extended context tests whether admissibility alone beats raw context volume. The shared-pool ablation isolates the tier split from the admissibility filter, so a gain that survives the ablation is attributable to the filter and a gain that vanishes is attributable to the split. The lazy-embedding ablation isolates the materialization-time seq assignment from the filter itself, so a gain that survives this ablation is attributable to the filter and a gain that vanishes is attributable to the exactness of the admissibility test. Semantic coherence under instruction changes is the right primary metric because the failure mode we predict is cross-event drift and repetition, not per-frame fidelity; a fidelity metric would be blind to the effect.

### Expected outcome and causal chain

**vs. Semantic Forcing (no retrieval gating)** — On a case where a user issues a mid-stream instruction that references an earlier event, the baseline retrieves from its memory store without checking whether an entry's content was materialized before the current render began, so it occasionally conditions on partially-written semantic tokens and produces a cross-event transition that contradicts the earlier event. Our method instead filters candidates by `max(write_seq, materialized_seq) < W_t`, so only fully-materialized entries enter the context, and we expect a noticeable coherence gap concentrated on multi-event transition segments with near-parity on single-event segments.

**vs. VRAG (global-state retrieval)** — On a case where the planner emits a global-state token whose embedding is computed lazily, the baseline's retrieval has no ordering invariant to reject it, so it can surface stale global state and cause the renderer to repeat a within-event behavior. Our method instead admits only entries whose stable write sequence precedes the watermark, so the stale entry is excluded, and we expect the gap to appear as reduced repetition on long-horizon subsets while short-horizon quality stays comparable.

**vs. Naive autoregressive + extended context** — On a case where the context window is filled with recent chunks, the baseline has no mechanism to prioritize event-level state over local detail, so it drifts on event boundaries once the window rolls past the governing event. Our method instead reserves a GLOBAL tier for event-level tokens, so long-horizon state survives window turnover, and we expect a clear advantage on the longest instruction sequences with a shrinking gap as sequence length decreases.

**vs. DCAM with shared single-pool budget** — On a case where local continuity tokens and event-level tokens compete for the same pool, the shared-pool variant lets one class crowd out the other, so either local coherence or long-horizon state degrades depending on the stream. Our method instead enforces the fixed split, so neither tier starves, and we expect the ablation to show a deficit on whichever subset its crowding harms while our method stays balanced.

**vs. DCAM with lazy embedding (write_seq at emission)** — On a case where the planner emits a token whose embedding is computed after the watermark advances, the lazy-embedding variant admits the entry because its emission-time seq precedes the watermark, so the renderer conditions on unmaterialized content and produces a cross-event contradiction. Our method instead assigns seq at materialization and filters on `max(write_seq, materialized_seq) < W_t`, so the entry is excluded until its embedding is committed, and we expect the lazy-embedding variant to show a coherence deficit on multi-event transitions while matching our method on single-event segments.

### What would falsify this idea

If the gain over Semantic Forcing and VRAG is uniform across single-event and multi-event subsets rather than concentrated on the cross-event transitions where the predicted admissibility failure occurs, the causal story is wrong and the filter is not the load-bearing mechanism. Likewise, if the shared-pool ablation or the lazy-embedding ablation matches our method on both tiers, the two-tier split or the materialization-time seq assignment is not doing the work we claim.

## References

1. Semantic Forcing: Unfolding Semantic Evolution for Streaming Interactive Video Generation
