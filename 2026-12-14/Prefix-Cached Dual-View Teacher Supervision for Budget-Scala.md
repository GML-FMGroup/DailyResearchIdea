# Prefix-Cached Dual-View Teacher Supervision for Budget-Scalable Visual-Token Adaptation

## Motivation

On-policy self-distillation for visual-token compression (ResiSight) queries the same full-view teacher twice per student prefix—once with all visual tokens and once with only retained tokens—so adapting one decoder across B retention budgets costs O(B) teacher forwards per prefix, and the abstract reports no accounting of this training cost relative to a from-scratch fixed-budget recipe. The root cause is structural rather than incidental: the full-view teacher's logits at a given student prefix depend only on (prefix, retention budget), yet the CBCG/PHR loop recomputes them inside every budget's on-policy rollout, and progressive-distillation frameworks such as EPIC likewise treat teacher guidance as a per-step query rather than a reusable artifact. This makes multi-budget adaptation scale with the number of budgets instead of with the number of unique prefix-budget pairs actually visited.

## Key Insight

The full-view teacher's next-token distribution at a student prefix is a deterministic function of that prefix and the retention budget alone, so a single full-view forward can be reused across every rollout, generation step, and budget that revisits the same prefix, collapsing the dual-view loop's teacher cost from two queries per prefix to one cached lookup plus one retained-view query.

## Method

**What it is.** Prefix-Cached Dual-View Distillation (PCDV) is a training procedure that adapts one decoder across a set of visual-token retention budgets while bounding teacher-forward cost. Its inputs are a frozen full-view teacher T_full, a frozen retained-view teacher T_ret(b) for each budget b in B, a student decoder S, and a rollout buffer; its outputs are updated student parameters and a per-budget cost ledger recording teacher forwards, cached hits, stale-rejected hits, and student tokens consumed.

**Load-bearing assumption (stated explicitly).** PCDV assumes that the full-view teacher's next-token logits at a student prefix are a deterministic function of the conditioning state (the exact visual-token sequence, the retained-token set for budget b, and the student-parameter version that produced the prefix), so a cached entry written at an earlier student state is bit-identical to a recomputation and can be reused across rollouts, generation steps, and budgets without changing the supervision signal. This assumption fails when the student's prefix distribution shifts between cache write and cache read (stale supervision), or when two distinct visual inputs or retained-token sets yield the same text prefix (hash collision). PCDV therefore makes the key include the full conditioning state and adds a staleness gate that falls back to a fresh T_full forward when the check fails.

**How it works.**

```pseudocode
# B = sorted retention budgets, e.g. [0.111, 0.25, 0.5]
# H = hash table keyed by (budget b, hash(visual_token_set), hash(retained_token_set(b)),
#                         token-id prefix p, student_param_version v)
# C_max = max entries per budget (LRU eviction), e.g. C_max = 4096 entries/budget
# age_max = max cache age in optimizer steps, e.g. age_max = 50
# topk = 20 for the staleness consistency check
# beta = 1.0, tau = 0.1 (Hellinger threshold)

for each training step t:
    b ~ Uniform(B)                      # budget sampled per step
    p ~ student rollout prefix under budget b
    v = current student parameter version
    k = hash(b, visual_token_set, retained_token_set(b), p, v)

    if k in H:                          # cache hit
        logits_full, age = H[k]         # reuse stored full-view teacher logits
        hit = True
    else:                               # cache miss: ONE full-view forward
        logits_full = T_full(p, all_visual_tokens)
        H[k] = (logits_full, age=0)     # store; LRU-evict if |H_b| > C_max
        hit = False

    logits_ret = T_ret(b)(p, retained_tokens(b))   # one retained-view forward

    # Staleness gate on a hit: verify cached logits against current retained-view teacher
    if hit:
        agree = topk_agreement(logits_full, logits_ret, k=topk)
        stale = (age > age_max) or (agree < 0.5)
        if stale:
            logits_full = T_full(p, all_visual_tokens)   # fall back to fresh forward
            H[k] = (logits_full, age=0)
            ledger.record_stale_reject(b)
            hit = False

    # CBCG: disagreement between views weights full-view supervision
    w = sigmoid(-beta * D_KL(logits_full || logits_ret))
    # PHR: concentrate on positions stabilized by the image
    h = Hellinger(logits_full, logits_ret)
    mask = (h < tau)

    loss = mean_over_positions[ mask * ( w * CE(S(p), logits_full)
                                       + (1 - w) * CE(S(p), logits_ret) ) ]
    update S with loss
    ledger.record(b, hit, stale_reject, teacher_forwards=(0 if hit else 1) + 1,
                  student_tokens=len(p))
    # increment age of all entries in H_b by 1 step

# Cost closure check after each epoch:
#   teacher_forwards_per_budget = ledger.forwards(b) / ledger.tokens(b)
#   require teacher_forwards_per_budget <= 1 + eps  (one full + one retained)
#   report hit_rate and stale_reject_fraction per budget
```

**Why this design.** We chose a per-budget keyed LRU cache over recomputing the full-view teacher because the full-view logits at a fixed conditioning state are exactly reproducible, so recomputation buys no information and only cost, accepting the memory cost of C_max entries per budget and the risk of cache misses on novel prefixes. We chose to key the cache by (budget, visual-token set, retained-token set, prefix, student-parameter version) rather than by prefix alone because the retained-view teacher and the CBCG disagreement weight depend on the budget and the visual input, so sharing entries across budgets or visual inputs would silently corrupt the disagreement signal, accepting a larger cache footprint. We chose to keep the retained-view teacher forward uncached because retained-view logits are consumed immediately at the same prefix and caching them would double memory for no reuse gain, accepting one unavoidable teacher forward per prefix. We chose LRU eviction over an unbounded cache because long-video rollouts produce unbounded prefix sets, accepting that evicted prefixes pay a recomputation. We chose a staleness gate (top-k agreement with the current retained-view teacher plus an age bound) over trusting every hit because the student's prefix distribution shifts as S is updated, accepting the cost of a fallback full-view forward on stale hits. A domain expert would not describe this as a variant of ResiSight: ResiSight's contribution is the CBCG/PHR weighting of dual-view disagreement, whereas PCDV leaves that weighting intact and changes the computational contract under which the dual-view query is issued, turning a two-query-per-prefix loop into a one-full-plus-one-retained query loop with an explicit cache-hit and stale-reject ledger.

**Why it measures what we claim.** The ledger's `teacher_forwards_per_budget` measures computational closure of multi-budget adaptation because we assume that a cache hit returns logits bit-identical to a recomputation, making the cached and uncached loops functionally equivalent; this assumption fails when the student's prefix distribution shifts between the time an entry is written and the time it is read (so the cached logits were computed under a different student state than the one now being supervised), in which case the ledger reflects a stale-supervision regime rather than a faithful cost reduction. The `w = sigmoid(-beta * D_KL(logits_full || logits_ret))` quantity measures reliance on removed visual evidence because we assume that view disagreement is caused solely by the removed tokens; this assumption fails when the retained-view teacher differs from the full-view teacher in parameters as well as inputs, in which case w reflects teacher mismatch rather than evidence reliance. The `mask = (h < tau)` quantity measures image-stabilized response positions because we assume that small paired Hellinger distance implies the image, not the language prior, determines the prediction; this assumption fails on positions where both views are confidently wrong for the same textual reason, in which case the mask reflects shared prior rather than visual stabilization. The `topk_agreement` check measures staleness because we assume that a cached distribution whose top-k set disagrees with the current retained-view teacher was written under a shifted student state; this assumption fails when the retained-view teacher itself is noisy, in which case the check triggers unnecessary fallbacks rather than detecting true staleness.

## Contribution

(1) PCDV, a prefix-cached dual-view distillation procedure that reuses full-view teacher logits across rollouts, generation steps, and retention budgets via a per-budget LRU cache, with a cost ledger that reports teacher forwards per budget and per student token. (2) A design principle for multi-budget visual-token adaptation: teacher queries should be indexed by the sufficient statistic (prefix, budget) rather than issued per rollout step, which decouples adaptation cost from the number of budgets. (3) A cache-hit and staleness diagnostic that exposes when reused full-view logits were computed under a student state different from the one being supervised.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | Video-MME with long-video QA split | Long rollouts stress prefix cache eviction |
| Primary metric | Accuracy at fixed teacher-forward budget | Separates supervision quality from compute |
| Secondary metric | Cache hit rate and stale-reject fraction per budget | Measures cost closure rather than asserting it |
| Baseline | ResiSight (OPSD) | Same dual-view weighting, uncached two-query loop |
| Baseline | EPIC | Progressive distillation without dual-view gating |
| Baseline | DivPrune | Training-free pruning, no decoder adaptation |
| Ablation-of-ours | PCDV without prefix cache | Isolates cache contribution to the cost ledger |
| Ablation-of-ours | PCDV with prefix-only cache key | Tests budget-keying necessity |
| Ablation-of-ours | PCDV without staleness gate | Tests whether stale hits degrade supervision |

### Why this setup validates the claim

The central claim is that PCDV preserves ResiSight's dual-view supervision quality while bounding teacher-forward cost per student token to one full-view plus one retained-view forward. ResiSight is the right primary baseline because it shares the CBCG/PHR weighting and differs only in the computational contract, so any gap isolates the cache mechanism rather than the loss. EPIC tests whether progressive consistency distillation already supplies equivalent guidance without dual-view gating, and DivPrune tests whether training-free token selection makes decoder adaptation unnecessary. The no-cache ablation is the falsification lever: if removing the cache does not change accuracy at matched teacher-forward budgets, the cost-closure claim is empty. The no-staleness-gate ablation is the second falsification lever: if removing the gate does not change accuracy or the stale-reject fraction, the staleness assumption is not load-bearing in practice. Accuracy at a fixed teacher-forward budget is the right metric because it forces all methods onto the same supervision compute, so gains cannot be attributed to simply spending more teacher forwards. Reporting hit rate and stale-reject fraction per budget makes the cost-closure check a measured quantity rather than a construction.

### Expected outcome and causal chain

**vs. ResiSight (OPSD)** — On a long-video rollout where the student revisits the same prefix across budgets, ResiSight pays a fresh full-view teacher forward every time, so its teacher-forward-per-token ratio grows with prefix reuse and it must either exceed the budget or subsample supervision. PCDV serves the repeated prefix from the budget-keyed cache, keeping the ratio near one full plus one retained forward while still supervising every visited prefix. We expect ResiSight to match PCDV on short clips with little prefix reuse but fall behind on long-video subsets where reuse is high, with the gap concentrated in the high-reuse regime.

**vs. EPIC** — On a case where token compression perturbs the feature space heavily at low retention, EPIC's token- and layer-consistency distillation supplies a single teacher signal that does not distinguish removed-evidence reliance from teacher mismatch. PCDV's CBCG weight down-weights full-view supervision exactly where the two views disagree, and the PHR mask restricts updates to image-stabilized positions. We expect PCDV to show a noticeable accuracy advantage at the lowest retention budget, where perturbation is largest, and near-parity at the highest budget where compression is mild.

**vs. DivPrune** — On a query whose answer depends on a small, visually distinctive region, DivPrune's diversity-based selection can retain redundant background tokens and drop the evidence-bearing token, producing a confident but unsupported answer because no decoder adaptation follows pruning. PCDV keeps the decoder adapted across budgets and gates supervision by view disagreement, so positions resting on removed evidence receive reduced full-view weight rather than a hallucinated target. We expect DivPrune to degrade sharply on detail-localized questions while PCDV holds closer to the uncompressed model, with the gap largest on small-object subsets.

### What would falsify this idea

If PCDV's accuracy at matched teacher-forward budgets is statistically indistinguishable from the no-cache ablation across all retention budgets, the cache provides no supervision-quality benefit and the cost-closure claim is vacuous. If the gain over ResiSight is uniform across short and long clips rather than concentrated where prefix reuse is high, the improvement cannot be attributed to the cache mechanism. If the no-staleness-gate ablation matches PCDV accuracy while the stale-reject fraction is non-negligible, the staleness gate is not load-bearing.

## References

1. ResiSight: Adapting Decoders to Visual Token Compression via On-Policy Self-Distillation
2. Spotlight on Token Perception for Multimodal Reinforcement Learning
3. Efficient Multi-modal Large Language Models via Progressive Consistency Distillation
