# Budgeted Streaming Recall with a Sufficiency Certificate

## Motivation

Across the streaming-video-understanding lineage, memory is compressed heuristically without any criterion tying retained state to future recall: StreamChat's hierarchical memory, StreamBridge's round-decayed buffer, LiveStar's peak-end compression, and StreamDuo's caption distillation all choose what to keep by tuned rules or learned teachers (StreamDuo, E9/E3), so the field cannot say when a fixed budget has silently discarded semantics a later query needs. The root cause is structural: these methods optimize retention against the current or recent context and never maintain an explicit, checkable certificate that the retained set still covers a query-agnostic semantic space, so degradation under unbounded streams is only observed empirically after the fact.

## Key Insight

If retained memory is required to keep a certified covering set over a fixed, query-agnostic semantic basis—verified online by a coverage residual computed from the compression model's own reconstruction error—then eviction is permitted only when the residual stays below a threshold, making recall loss a controlled quantity of the memory state rather than a byproduct of a heuristic schedule.

## Method

**What it is.** SUFFICE-CERT is a training-free memory controller for streaming video MLLMs. It takes the incoming frame/clip stream plus the model's existing compressed memory (e.g., StreamDuo-style clip captions and recent raw frames) and outputs an updated memory whose size stays under a hard budget while maintaining a per-step sufficiency certificate: a scalar coverage residual over a fixed semantic basis, with logged eviction/re-retention decisions.

**Load-bearing assumption (stated explicitly).** The certificate is valid only if the fixed, frozen, query-agnostic semantic basis B (K=64 unit vectors) spans the space of future stream queries, so that the reconstruction residual r(M) = ||B - sum_{m in M} w_m * proj_B(z_m)||_F is a monotone proxy for whether a later query's target event survived compression. This assumption is made explicit because it is the single point on which the certificate's meaning depends: if future queries target semantics outside B (e.g., rare fine-grained actions), r(M) certifies coverage of B only, not true recall. The method therefore (i) keeps B fixed and frozen so the residual is comparable across time, (ii) drops the recency weight w_m from the certificate itself (w_m = 1 for all retained items in r(M)) and uses recency only as an eviction tie-break, so an old item's coverage contribution is not discounted before the certificate is computed, and (iii) calibrates the threshold tau per-step against a running estimate of residual-to-recall error rather than a one-shot held-out calibration.

**How it works.**

```pseudocode
# Fixed, query-agnostic semantic basis B (K=64 unit vectors), built once
# from a frozen text encoder applied to a domain-agnostic probe set
# (2k clip-level action/scene/object descriptions); never updated online.
# B is stored as a K x d matrix; proj_B(z) = B^T z in R^K.

# Certificate residual uses unit weights (w_m = 1); recency is NOT in r(M).
r(M) = || B - sum_{m in M} proj_B(z_m) ||_F        # Frobenius norm, K x d

# Running calibration state (updated every P=50 clips):
#   tau_t = quantile_q( { r(M_s) : s in last 200 steps } ) + beta * err_hat_t
#   where err_hat_t = mean over last 32 probe queries of 1[query failed]
#   and q = 0.90, beta = 0.25.  tau_0 = 0.35 (set on 512 held-out probe queries).

for each incoming clip c_t:
    # 1. Encode candidate memory item
    cap_t = caption_model(c_t)                  # compact semantic caption (StreamDuo-style)
    z_t   = text_encoder(cap_t)                 # embedding in R^d
    u_t   = project_to_basis(z_t, B)            # coefficients over B, u_t = B^T z_t in R^K

    # 2. Coverage residual of current memory M against basis B (unit weights)
    r_before = coverage_residual(M, B)

    # 3. Tentative append
    M' = M U {cap_t, u_t}
    r_after = coverage_residual(M', B)

    # 4. If over budget (|M'| > C, C = fixed token budget, default C = 2048 tokens),
    #    evict greedily the item whose removal increases r least, subject to certificate.
    #    delta_r(m) = r(M'\m) - r(M') is computed incrementally: maintain the K x d
    #    residual matrix R = B - sum_m u_m z_m^T; removing m adds u_m z_m^T back, so
    #    delta_r(m) = ||R + u_m z_m^T||_F - ||R||_F, O(K*d) per candidate.
    #    Candidate shortlist: top-32 items by smallest ||u_m||_2 (ties broken by
    #    recency, oldest first) to bound per-step cost to O(32*K*d).
    while size(M') > C:
        m* = argmin_{m in shortlist(M')} delta_r(m)
        M' = M' \ {m*}
        r_after = coverage_residual(M', B)

    # 5. Sufficiency certificate check (query-agnostic threshold tau_t)
    if r_after > tau_t:
        # re-retention: pull back the most recent evicted item with highest
        # marginal coverage gain, or re-caption the oldest retained clip at
        # higher caption detail (budget-neutral by dropping lowest-delta item)
        re_retain(M', tau_t)
        r_after = coverage_residual(M', B)

    # 6. Emit certificate and updated memory
    cert_t = {r_after, tau_t, size(M'), n_evictions, n_re_retentions}
    M = M'
    log(cert_t)

    # 7. Periodic calibration (every P=50 clips): draw 32 probe queries from the
    #    held-out probe set, answer each against M and against the full stream
    #    buffer, and update err_hat_t and tau_t as above.
```

**Why this design.** We chose a fixed, frozen semantic basis B over a learned or query-conditioned basis because the certificate must be query-agnostic and comparable across time; a learned basis would drift and make the residual non-stationary, accepting the cost that B may under-represent rare domain-specific semantics. We chose greedy marginal-residual eviction over round-decayed or peak-end heuristics (StreamBridge, LiveStar) because it directly optimizes the certified quantity rather than a proxy schedule, accepting higher per-step compute (O(|M|) residual evaluations, capped by C and by the 32-item shortlist). We chose a hard threshold tau with re-retention over a soft penalty because the certificate must be checkable and logged, accepting the cost of occasional budget-neutral re-captioning latency. We removed the recency weight from the residual and kept recency only as an eviction tie-break because a discounted old item would let r(M) stay below tau while the queried item is effectively erased; the certificate must measure coverage, not age. We calibrate tau per-step against a running residual-to-recall error estimate because a one-shot held-out calibration assumes the probe-query distribution transfers to stream queries. Unlike StreamDuo's on-policy self-distillation—which transfers past/present knowledge through teacher views without any retained-state criterion—SUFFICE-CERT operates on the memory state itself and produces an auditable residual, so a domain expert would not describe it as a variant of StreamDuo or of retrieval-based memory.

**Why it measures what we claim.** The coverage residual r(M) operationalizes *retained task-relevant semantics* because the assumption that B spans the query distribution makes residual norm equivalent to uncovered semantic mass; this assumption fails when future queries target semantics outside B (e.g., rare fine-grained actions), in which case r(M) reflects coverage of B only, not true recall. The unit weights w_m = 1 in r(M) operationalize *present-vs-past salience* as *no age discount in the certificate*, because the assumption that coverage contribution is age-independent makes an old item's basis projection count equally; this assumption fails in long-range recall tasks where an old event becomes queried and is evicted for lack of recent support, in which case r(M) under-reports the loss of that item. The re-retention trigger (r_after > tau_t) operationalizes *sufficiency* because the assumption that tau_t calibrated against the running residual-to-recall error estimate transfers to stream queries makes threshold exceedance equivalent to recall risk; this assumption fails under distribution shift in query style, in which case the trigger fires on basis coverage rather than actual query failure.

## Contribution

['SUFFICE-CERT, a training-free streaming memory controller that maintains an explicit query-agnostic sufficiency certificate (coverage residual over a frozen semantic basis) and uses it to drive greedy marginal-residual eviction and re-retention under a hard budget.', 'A design principle: memory compression decisions can be made auditable and comparable across time by optimizing a certified retained-state residual rather than a recency/decay schedule, with per-step certificates logged for diagnosis.', 'An evaluation protocol pairing certificate trajectories with downstream recall accuracy on multi-turn streaming benchmarks to test whether certificate exceedance predicts recall degradation.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | StreamBench + OmniStar long-video subsets (10+ min videos) | Covers multi-turn, long-range, proactive streaming queries |
| Primary metric | Recall@fixed-budget on query-targeted events (C = 2048 tokens) | Directly tests retained semantic coverage under hard memory cap |
| Secondary metric | Spearman rank correlation between per-item delta_r and query-targeted recall on 512 held-out queries | Grounds the residual-to-recall link empirically |
| Secondary metric | Correlation between certificate residual r(M) and downstream query failure rate across stream positions | Tests certificate as online early-warning signal |
| Baseline | Recent-frames-only | Tests whether simple recency suffices under budget |
| Baseline | StreamBridge round-decayed compression | Tests whether heuristic decay matches certified coverage |
| Baseline | LiveStar peak-end memory compression | Tests whether salience heuristics preserve queried history |
| Baseline | Generic online coreset (k-center / submodular coverage maximization, no certificate) | Isolates what the certificate adds beyond coverage maximization |
| Ablation-of-ours | SUFFICE-CERT w/o re-retention | Isolates certificate-triggered recovery from greedy eviction |
| Ablation-of-ours | SUFFICE-CERT with random basis B (K=64 random unit vectors) | Tests dependence on the spanning assumption |
| Ablation-of-ours | SUFFICE-CERT with domain-shifted basis B (probe set from a disjoint domain) | Tests dependence on the spanning assumption |
| Ablation-of-ours | SUFFICE-CERT with recency weight gamma=0.995 restored in r(M) | Tests whether removing age discount from the certificate matters |

### Why this setup validates the claim

The central claim is that a query-agnostic coverage residual over a fixed semantic basis can serve as a checkable sufficiency certificate for hard-budget streaming memory. StreamBench and the long-video OmniStar subsets supply the two regimes where this claim is most exposed: multi-turn queries that force recall of older clips, and continuous streams that force eviction under a fixed token cap. Recall@fixed-budget on query-targeted events is the right primary metric because it measures whether the specific event a later query asks about survived compression, rather than aggregate caption quality or response fluency. Each baseline tests a distinct sub-claim: recent-frames-only tests whether recency alone is sufficient; StreamBridge tests whether round-decayed compression preserves what a certificate would protect; LiveStar tests whether peak-end salience heuristics retain query-relevant history; the generic online coreset tests whether the certificate adds anything beyond standard coverage maximization. The no-re-retention ablation isolates the contribution of the threshold-triggered recovery step from greedy marginal-residual eviction alone, so any gain can be attributed to the certificate mechanism rather than to eviction ordering. The random-basis and domain-shifted-basis ablations directly test the load-bearing spanning assumption: if the certificate's recall gain survives a random or shifted basis, the residual is not tracking query-relevant semantics. The Spearman correlation between per-item delta_r and actual query-targeted recall on 512 held-out queries grounds the residual-to-recall link empirically rather than assuming it.

### Expected outcome and causal chain

**vs. Recent-frames-only** — On a case where a query at clip 200 asks about an event at clip 20, the baseline produces a confident but unsupported answer because its memory contains only the most recent window and has no mechanism to retain or recover older semantics. Our method instead keeps the clip whose basis projection contributes marginal coverage that no recent clip supplies, because greedy residual eviction protects items that carry uncovered basis directions, so we expect a large recall gap concentrated on long-range recall queries and near-parity on recent-event queries.

**vs. StreamBridge round-decayed compression** — On a case where an old but query-relevant event is followed by many visually similar clips, the baseline produces eviction of the old event because round-decayed compression weights items by age and round structure rather than by uncovered semantic mass. Our method instead retains the old clip if its basis coefficients cover directions not represented by newer clips, because the residual certificate penalizes losing that coverage, so we expect a moderate recall gain on long-range multi-turn subsets and parity on short-horizon queries where decay and coverage agree.

**vs. LiveStar peak-end memory compression** — On a case where a query targets a mid-stream event that is neither a peak nor an endpoint, the baseline produces loss of that event because peak-end compression preserves salient boundaries and discards interior clips regardless of query distribution. Our method instead keeps any clip that reduces residual norm against the fixed basis, because eviction is chosen by marginal coverage loss rather than by salience position, so we expect a recall gain on interior-event queries and parity on boundary-event queries.

**vs. Generic online coreset (no certificate)** — On a case where a query targets a rare fine-grained action that is weakly represented in B, the baseline produces a memory that maximizes generic coverage but has no signal that the queried direction is uncovered, so it cannot trigger re-retention. Our method instead fires the certificate when r_after > tau_t and pulls back the most recent evicted item with highest marginal coverage gain, so we expect a recall gain concentrated on queries whose target direction is weakly covered by B, and parity on queries whose target direction is well covered.

### What would falsify this idea

If the recall gain over all three baselines is uniform across recent-event, boundary-event, and long-range interior-event subsets rather than concentrated where the predicted coverage failure occurs, then the residual certificate is not tracking retained query-relevant semantics. Likewise, if removing re-retention leaves recall unchanged while the certificate still reports low residual, or if the random-basis and domain-shifted-basis ablations show the same recall gain as the probe-derived basis, then the certificate is not a valid sufficiency signal.

## References

1. Harmonizing Past and Present: Streaming Video Understanding via Complementary On-Policy Self-Distillation
