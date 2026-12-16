# Token-Recall Certificates for Block and Page Memory Decisions

## Motivation

Existing long-context memory reducers make retention and eviction decisions at a block or page granularity—MoBA routes queries over blocks of keys, and Delta-Softmax physically removes pages under Survival-Time RoPE—but neither establishes that these coarse decisions compose into a guarantee that specific token-level facts remain recallable. The structural cause is that a block or page is treated as a sufficient proxy for the tokens it contains, so a routing or erasure decision that is locally justified at coarse granularity can silently delete or skip the one token a downstream reasoning query needs; LongGen's hybrid of full and sparse layers likewise provides broad token access without certifying that a given persistent fact survives every sparse decision along a reasoning path. This gap is shared across the hybrid-sparsity and erasure branches and is not closed by any single branch.

## Key Insight

A coarse block or page decision is safe for a persistent fact only if the fact's token-level recall obligation is carried as an explicit, query-conditioned dependency through every routing and erasure decision, so the certificate is a compositional invariant over the decisions rather than a property of any individual block or page.

## Method

**What it is.** RecallCert is a training-time and inference-time certificate layer that sits on top of block-routing attention (MoBA-style) and page-erasing attention (Delta-Softmax-style). Its inputs are the query stream, the block-routing scores, the page survival-time scores, and a set of persistent-fact spans identified by a lightweight span tagger; its outputs are (i) a per-query token-level recall certificate listing the fact tokens the current attention path is obligated to reach, and (ii) a constrained routing/erasure mask that forces every obligated token to remain reachable.

**Load-bearing assumption (stated explicitly).** RecallCert assumes that a lightweight span tagger plus a query-conditioned bilinear `retrieval_need` score can identify, at every layer and before any reasoning occurs, the exact set of token-level facts a downstream multi-step reasoning query will need, so that forcing those blocks open and vetoing those pages is sufficient to preserve the reasoning path's true dependency. This assumption is load-bearing and is not verified by construction; Section (D) below states the failure modes under which it breaks and the calibration/verification procedure used to bound the damage.

**How it works.**

```pseudocode
# Phase 1: obligation extraction (per query q, per layer l)
# Tagger: 2-layer MLP (hidden=256, GeLU) over token hidden states,
#   BIO span tagging, trained on 512 span-annotated examples.
# retrieval_need: bilinear score q_h^T W t_h, W in R^{d x d},
#   trained with InfoNCE (temperature tau=0.07) against 8 distractor
#   spans sampled from the same context.
# tau_need is NOT a fixed 0.5: per layer l and target context length L,
#   tau_need(l, L) = quantile_0.95 of the observed routing-score
#   distribution on a 512-example calibration set at length L.
obligations(q, l) = {
    span s in context : tagger(s).is_persistent_fact
                        and max_{t in s} retrieval_need(q, t) > tau_need(l, L)
}
# Obligations are defined over fact SPANS (contiguous or non-contiguous),
# not single tokens; block/page membership is checked against the whole span.

# Phase 2: compositional certificate over coarse decisions
for each layer l with block routing (MoBA):
    route_mask = MoBA_route(q, blocks)          # coarse, B blocks
    for s in obligations(q, l):
        for t in s:
            b = block_of(t)
            if route_mask[b] == 0:
                route_mask[b] = 1               # force-open the block
                cert_events.append((l, 'route_forced', b, t))

for each layer l with page erasure (Delta-Softmax):
    erase_mask = DeltaSoftmax_erase(pages)      # coarse, P pages
    for s in obligations(q, l):
        for t in s:
            p = page_of(t)
            if erase_mask[p] == 1:
                erase_mask[p] = 0               # veto the page removal
                cert_events.append((l, 'erase_vetoed', p, t))

# Phase 3: certificate emission and audit
certificate(q) = {
    obligations: obligations(q, all layers),
    forced_blocks: [b for (_, kind, b, _) in cert_events if kind == 'route_forced'],
    vetoed_pages: [p for (_, kind, p, _) in cert_events if kind == 'erase_vetoed'],
    survival: {t: all(block_of(t) in forced_or_routed and
                      page_of(t) not in erased) for t in obligations}
}
# Phase 4: training signal
loss = task_loss + lambda_cert * sum_{t in obligations} (1 - survival[t])
# lambda_cert = 0.1; the certificate term is a hinge on the
# survival indicator, not a soft proxy.
```

**(D) Equivalence assumption and failure modes.** `survival[t]` measures token-level recall preservation for persistent fact t because the assumption that the tagger's persistent-fact span and the contrastive `retrieval_need` score identify exactly the tokens a downstream reasoning query must reach; this assumption fails when a fact is expressed across multiple non-contiguous tokens or when the query's need for a fact is only inferable after several reasoning steps, in which case `survival[t]` reflects only the tagger's local span recall rather than the reasoning path's true dependency. The quantity `forced_blocks` and `vetoed_pages` measure the compositional cost of the certificate because the assumption that block and page membership is stable across layers and queries; this assumption fails when a token migrates between pages under Survival-Time RoPE re-indexing, in which case the certificate records a veto on a page that no longer holds the token. The quantity `certificate(q)` as a whole measures the compositional invariant because the assumption that every layer's routing and erasure decision is the only mechanism by which a token leaves the attention path; this assumption fails when a token is dropped by a non-block, non-page mechanism such as a linear-attention approximation, in which case the certificate is silent about that loss. To bound the first failure mode, the obligation extractor is validated against ground-truth reasoning-path dependencies by ablating each flagged token and measuring task-score drop; certificate soundness (fraction of true dependencies covered) and completeness (fraction of flagged tokens that are actually needed) are reported on a held-out set.

**Why this design.** We chose to make the certificate an explicit set of forced block openings and page-erasure vetoes rather than a learned bonus score on routing logits, because a bonus score can be satisfied in expectation while still dropping the specific token a reasoning query needs, accepting the cost that forced openings and vetoes reduce the memory savings that MoBA and Delta-Softmax were designed to deliver. We chose a query-conditioned obligation extractor trained with a contrastive loss over distractor spans from the same context rather than a static fact-salience score, because the same fact token is irrelevant to most queries and relevant to a few, accepting the cost of an additional small tagger and a contrastive training stage. We chose to apply the certificate identically at every layer that performs block routing or page erasure rather than only at the final layer, because a fact can be routed away at an early layer and never re-enter the attention path, accepting the cost of per-layer certificate bookkeeping. This is not a variant of MoBA or Delta-Softmax: those methods decide which blocks or pages to keep using coarse scores, whereas RecallCert makes the token-level obligation a first-class constraint that those coarse decisions must satisfy, so a domain expert would not describe it as a routing or erasure variant but as a constraint layer over them.

**Why it measures what we claim.** The quantity `survival[t]` measures token-level recall preservation for persistent fact t because the assumption that the tagger's persistent-fact span and the contrastive `retrieval_need` score identify exactly the tokens a downstream reasoning query must reach; this assumption fails when a fact is expressed across multiple non-contiguous tokens or when the query's need for a fact is only inferable after several reasoning steps, in which case `survival[t]` reflects only the tagger's local span recall rather than the reasoning path's true dependency. The quantity `forced_blocks` and `vetoed_pages` measure the compositional cost of the certificate because the assumption that block and page membership is stable across layers and queries; this assumption fails when a token migrates between pages under Survival-Time RoPE re-indexing, in which case the certificate records a veto on a page that no longer holds the token. The quantity `certificate(q)` as a whole measures the compositional invariant because the assumption that every layer's routing and erasure decision is the only mechanism by which a token leaves the attention path; this assumption fails when a token is dropped by a non-block, non-page mechanism such as a linear-attention approximation, in which case the certificate is silent about that loss.

## Contribution

['RecallCert, a compositional certificate layer that carries token-level persistent-fact obligations through MoBA-style block routing and Delta-Softmax-style page erasure as explicit forced openings and erasure vetoes, rather than treating blocks or pages as sufficient proxies.', 'A query-conditioned obligation extractor trained with a contrastive loss over same-context distractor spans, which makes the recall obligation specific to the query rather than a static fact-salience score.', 'An audit protocol that reports per-query survival of persistent facts alongside the memory savings sacrificed by forced blocks and vetoed pages, exposing the trade-off between coarse memory reduction and token-level recall.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | LongBench v2 with persistent-fact subsets | Matches Delta-Softmax benchmark; isolates fact recall |
| Dataset | BABILong and RULER multi-hop subsets | Ground-truth reasoning-path dependencies for obligation validation |
| Primary metric | Fact-token survival rate | Directly measures certificate invariant, not aggregate score |
| Secondary metric | Certificate soundness / completeness | Fraction of true dependencies covered / flagged tokens needed |
| Secondary metric | Task-score drop under flagged-token ablation | Causal check that obligation set is necessary |
| Secondary metric | Memory and latency overhead vs. obligation density | Quantifies cost of forced openings and vetoes |
| Baseline | MoBA block-routing attention | Tests block-drop failure mode the certificate targets |
| Baseline | Delta-Softmax page erasure | Tests erased-page failure mode the certificate targets |
| Baseline | Full attention | Upper bound on recall without routing or erasure |
| Ablation-of-ours | RecallCert without erasure vetoes | Isolates page-side contribution of the certificate |
| Ablation-of-ours | RecallCert with fixed tau_need=0.5 | Isolates per-layer calibrated threshold contribution |

### Why this setup validates the claim

The central claim is that token-level obligations must be enforced as explicit constraints on coarse block-routing and page-erasure decisions, because those coarse scores can satisfy their objectives in expectation while still dropping the specific token a reasoning query needs. MoBA is the right baseline to test the routing half of this claim: it decides block membership from coarse scores, so any gap between MoBA and RecallCert on persistent-fact queries is attributable to forced block openings. Delta-Softmax tests the erasure half: its thresholded erase kernel is designed to discard overwritten states, so any gap is attributable to erasure vetoes. Full attention bounds the achievable recall and tells us whether RecallCert closes the gap to the uncertified ceiling. The ablation removes erasure vetoes while keeping routing forces, so if the gain is concentrated on page-erasure failures rather than routing failures, the two mechanisms are separable rather than redundant. Fact-token survival is the right primary metric because the claim is about token-level reachability, not aggregate task score; a task-score gain could arise from unrelated effects, whereas survival directly measures whether the obligated token remained on the attention path. LongBench v2 is the right dataset because it contains long-context reasoning and retrieval instances where persistent facts must survive many layers of coarse decisions. BABILong and RULER multi-hop subsets are added because they expose the load-bearing assumption directly: their step-k fact is only determined by the step-(k-1) answer, so they provide ground-truth reasoning-path dependencies against which obligation-extractor soundness and completeness can be measured, and flagged-token ablation on these subsets tests whether the obligation set is causally necessary rather than surface-similar. The fixed-tau ablation tests whether the per-layer calibrated threshold is doing work at 128K, and the overhead sweep across obligation densities (0.1%–10% of tokens) tests whether the certificate preserves most of MoBA/Delta-Softmax's efficiency gains.

### Expected outcome and causal chain

**vs. MoBA block-routing attention** — On a case where a persistent fact sits in a block whose routing score falls below the top-k threshold because the query's need for that fact is only inferable after several reasoning steps, MoBA produces a route mask that excludes the block and the fact becomes unreachable at that layer. Our method instead forces the block open because the obligation extractor flags the fact token and the certificate clause sets route_mask[b] = 1, so the token stays reachable. We expect a noticeable survival-rate gap on persistent-fact subsets that require multi-step retrieval, with near-parity on single-hop subsets where MoBA's coarse scores already suffice. On BABILong/RULER multi-hop subsets we expect the gap to be largest at later hops, where the single-pass obligation extractor is weakest; soundness and completeness numbers on these subsets quantify how much of the gap the certificate actually closes.

**vs. Delta-Softmax page erasure** — On a case where a persistent fact is co-aged with an overwritten state and the thresholded cosine kernel marks its page for erasure, Delta-Softmax produces an erase mask that removes the page and the fact is lost even though it was never overwritten. Our method instead vetoes the page removal because the obligation extractor flags the fact token and the certificate clause sets erase_mask[p] = 0, so the page survives. We expect a survival-rate gap concentrated on overwriting-heavy contexts, with parity on contexts where no erasure occurs.

**vs. Full attention** — On a case where the fact is reachable under full attention, full attention produces survival by construction because every token remains on the attention path at every layer. Our method instead matches that survival while still applying routing and erasure to non-obligated tokens, so we expect RecallCert to approach full-attention survival on persistent-fact queries while retaining the memory savings on the remaining tokens. A large residual gap to full attention would indicate the certificate is missing a loss mechanism.

**vs. RecallCert without erasure vetoes** — On a case where the fact is lost through page erasure rather than block routing, the no-veto ablation produces the same erase mask as Delta-Softmax and the fact becomes unreachable, whereas the full method vetoes the page. We expect the no-veto ablation to match the full method on routing-only failures and to fall back to Delta-Softmax-level survival on erasure failures, so the gap between the two isolates the page-side contribution.

**vs. RecallCert with fixed tau_need=0.5** — On a 128K-context case where the routing-score distribution shifts relative to short contexts, the fixed-threshold variant selects a different obligation set than the per-layer calibrated threshold, so survival and overhead diverge. We expect the fixed-threshold variant to over- or under-select obligations at 128K, with the calibrated variant showing higher soundness at comparable obligation density.

### What would falsify this idea

If the survival-rate gain over MoBA and Delta-Softmax is uniform across all subsets rather than concentrated on the persistent-fact, multi-step, and overwriting-heavy subsets where the predicted failure modes occur, then the certificate is not doing what we claim and the gain is an artifact. Likewise, if the ablation without erasure vetoes matches the full method, the page-side mechanism is redundant and the compositional claim fails; and if flagged-token ablation shows no task-score drop, the obligation set is not causally necessary and the load-bearing assumption is false.

## References

1. Delta-Softmax Attention: Unbounded Recall with Key-Selective Erasure and Constant-Memory Scaling
