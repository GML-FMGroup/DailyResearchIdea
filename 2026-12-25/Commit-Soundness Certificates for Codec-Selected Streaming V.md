# Commit-Soundness Certificates for Codec-Selected Streaming Video Memory

## Motivation

Across the streaming video understanding literature, memory and compression mechanisms retain or discard tokens without any invariant tying a committed response to the temporal evidence that produced it: InfiniPot-V enforces a length-independent KV-cache cap via temporal-redundancy and value-norm ranking, StreamBridge commits round-decayed compressed buffers, and LLaVA-OneVision-2.5's fork-and-commit decoder commits responses produced from Adaptive Peak-Canvas codec-cost-selected tokens, yet none of these can state whether a later multi-turn query is answerable from the committed memory or has become ungrounded. The root cause is structural: selection, compression, and commit are all performed query-agnostically and without recording which temporal anchors, event boundaries, or value-norm-ranked spans survived, so the memory state carries no auditable relation to the evidence the answer depended on. Proactive-timing systems such as LiveStar and Dispider likewise trigger responses without any certificate linking the trigger decision to preserved temporal grounding.

## Key Insight

A commit-soundness contract is enforceable without query knowledge because the sufficiency condition is a query-agnostic closure property over preserved temporal anchors, event-boundary tokens, and value-norm-ranked evidence spans, so every committed answer carries a verifiable certificate of which evidence survived compression and later queries can be answered or explicitly flagged as ungrounded against that certificate.

## Method

**What it is.** We introduce **CODECERT**, a commit-soundness contract for streaming video memory. Its inputs are the codec-cost-selected token set produced by Adaptive Peak-Canvas (APC), the per-step compression decisions (temporal-redundancy merges and value-norm evictions) applied to the KV cache, and the forked decoder's committed response; its outputs are a per-commit **temporal evidence certificate** (a sparse set of temporal anchors, event-boundary tokens, and value-norm-ranked evidence spans with their survival status) and a **grounding verdict** for any later query that is either `GROUNDED(certificate)` or `UNGROUNDED(reason)`. No retraining and no query knowledge are used at commit time.

**Load-bearing assumption (stated explicitly).** CODECERT assumes that a query-agnostic survival fraction over three encoder-derived salience signals — APC coding-cost anchors, coding-cost-discontinuity boundaries, and value-norm-ranked spans — is a sufficient proxy for whether a committed response remains answerable by an arbitrary later multi-turn query. This assumption is load-bearing and is not assumed a priori: it is made checkable by (i) defining the certificate over a coverage set rather than three independent marginal fractions, (ii) calibrating the thresholds on a held-out set of (commit, later-query) pairs, and (iii) emitting UNGROUNDED whenever the retrieved certificate's coverage does not intersect the query's referenced temporal interval. If calibration shows that survival of these codec-derived signals does not predict later-query answerability, the certificate is reframed as a provenance/audit log and the GROUNDED claim is dropped.

**How it works.**

```pseudocode
# Phase 1: Evidence extraction at APC selection time (per incoming frame t at up to 30 fps)
for each frame t:
    blocks = APC_select(bitstream_coding_costs[t], token_budget=B)   # inherited from OV2.5
    anchors[t]      = argmax_blocks(blocks, coding_cost)              # top-k=4 active blocks
    boundaries[t]   = detect_event_boundary(anchors[t], delta=0.15)   # coding-cost discontinuity
    spans[t]        = VaN_rank(blocks, value_norm)                    # top-m=8 spans by value norm
    # coverage set: the temporal interval [t_start, t_end] the response spans, partitioned
    # into event-boundary-delimited segments; each segment records its anchor, boundary,
    # and span tokens and, when evicted, the eviction reason (TaR merge or VaN eviction)

# Phase 2: Certificate construction at fork-and-commit (parent stream keeps running)
cert = Certificate()
for each committed response r at commit time c:
    fork_tokens = tokens_consumed_by_fork_decoder(c)                  # which APC tokens r read
    cert.anchors   = {a in anchors[<=c] : a in fork_tokens}
    cert.boundaries= {b in boundaries[<=c] : b in fork_tokens}
    cert.spans     = {s in spans[<=c] : s in fork_tokens}
    cert.survival  = trace_survival(cert, compression_log[c])         # did compression keep them?
    cert.evicted   = {(token, reason) in compression_log[c] : token in cert.anchors|boundaries|spans}
    cert.coverage  = coverage_set(cert.anchors, cert.boundaries, cert.spans, cert.survival)
    cert.hash      = hash(cert.anchors, cert.boundaries, cert.spans, cert.survival, cert.coverage)
    commit(r, memory=parent_memory, certificate=cert)

# Phase 3: Query-agnostic sufficiency check (bounded, no query knowledge)
# thresholds are calibrated on a held-out set of (commit, later-query) pairs, not fixed a priori
def sufficient(cert, tau_anchor, tau_boundary, tau_span):
    # coverage condition: every event-boundary-delimited segment in the response's
    # temporal interval must retain at least one surviving anchor and one surviving boundary token
    coverage_ok = all(segment_has_surviving_anchor(s) and segment_has_surviving_boundary(s)
                      for s in cert.coverage.segments)
    return (coverage_ok
        and fraction_surviving(cert.anchors)    >= tau_anchor
        and fraction_surviving(cert.boundaries) >= tau_boundary
        and fraction_surviving(cert.spans)      >= tau_span)

# Phase 4: Grounding verdict for a later multi-turn query q
def answer_or_flag(q, memory, certificates):
    cand = retrieve_certificates(q, certificates)                    # by temporal overlap
    if not cand:
        return UNGROUNDED(reason="no certificate covers query interval")
    if all(sufficient(c) for c in cand):
        return GROUNDED(answer(q, memory), cert=cand)
    else:
        return UNGROUNDED(reason=first_failing_condition(cand))
```

**Why this design.** We chose to make the certificate a query-agnostic closure over three complementary evidence types (temporal anchors, event-boundary tokens, value-norm-ranked spans) rather than a single saliency score because InfiniPot-V's value-norm ranking alone can evict low-norm but boundary-defining tokens, accepting the cost of a larger certificate footprint (roughly 3× the anchor set) to preserve boundary evidence. We chose a bounded fraction-survival condition with calibrated thresholds over a learned sufficiency classifier because a learned head would reintroduce the query-dependence we are trying to remove and would require training data of grounded/ungrounded pairs that does not exist, accepting the cost that thresholds are heuristic and may be conservative. We chose to hash and commit the certificate alongside the response rather than recomputing evidence at query time because recomputation after compression cannot recover evicted tokens, accepting the cost of storage proportional to commit count. Crucially, this is not a variant of InfiniPot-V or StreamBridge: those methods decide *what to keep*; CODECERT does not change selection or compression at all, it adds an auditable survival relation between the committed answer and the evidence it consumed, which those methods structurally cannot produce because they discard provenance at compression time.

**Why it measures what we claim.** `fraction_surviving(cert.anchors)` measures *temporal grounding preservation* because we assume that an anchor selected by maximal bitstream coding cost is the token a temporal query will reference; this assumption fails when a query targets a low-coding-cost but semantically central moment (e.g., a static scene with a spoken instruction), in which case the metric reflects codec salience rather than query relevance. `fraction_surviving(cert.boundaries)` measures *event-boundary integrity* because we assume coding-cost discontinuities coincide with semantic event boundaries; this assumption fails at gradual scene changes where cost is smooth, in which case it reflects compression smoothness rather than event structure. `fraction_surviving(cert.spans)` measures *semantic evidence retention* because we assume value-norm ranking identifies the tokens the decoder's answer depended on; this assumption fails when the answer depended on a low-norm token that was nonetheless decisive, in which case it reflects decoder attention magnitude rather than answer necessity. The `sufficient` predicate measures *commit soundness* because we assume that if all three survival fractions exceed their calibrated thresholds and every event-boundary-delimited segment retains a surviving anchor and boundary token, then any later query grounded in the committed response remains answerable; this assumption fails under adversarial multi-turn queries that compose evidence across two separately sufficient commits, in which case the verdict reflects per-commit sufficiency rather than cross-commit composition. The coverage condition and the calibrated thresholds are the concrete operationalization of this assumption: they are tested on a held-out calibration set of (commit, later-query) pairs, and if agreement between the proxy signals and answer-critical evidence is low, the certificate is reported as a provenance/audit log rather than a soundness certificate.

## Contribution

(1) CODECERT, a commit-soundness contract and certificate format that binds each fork-and-commit response to the codec-cost-selected tokens, event-boundary tokens, and value-norm-ranked spans it consumed, together with a bounded query-agnostic sufficiency predicate. (2) A grounding-verdict mechanism that answers later multi-turn queries from committed memory or explicitly flags them as ungrounded with a named failing condition, requiring no retraining and no query knowledge at commit time. (3) A design principle for streaming memory: provenance must be recorded at selection and compression time because post-hoc recomputation cannot recover evicted evidence.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | StreamBench + OmniStar streaming splits | Multi-turn, boundary-rich streaming queries with video streams |
| Calibration set | 512 held-out (commit, later-query) pairs from StreamBench/OmniStar | Sets tau_anchor, tau_boundary, tau_span by agreement with answer-critical evidence |
| Primary metric | Grounding verdict accuracy with soundness rate | Detects whether GROUNDED commits stay answerable |
| Secondary metric | Per-proxy precision/recall vs. human-annotated temporal evidence | Tests whether codec-derived signals track answer-critical tokens |
| Baseline | InfiniPot-V (VaN-only cache compression) | Tests value-norm-only eviction without provenance |
| Baseline | StreamBridge (memory-buffer streaming) | Tests streaming memory without auditable certificates |
| Baseline | LLaVA-OneVision-2.5 fork-and-commit | Tests codec-native streaming without survival tracking |
| Ablation-of-ours | CODECERT without boundary tokens | Isolates boundary-evidence contribution |
| Ablation-of-ours | CODECERT with fixed a-priori thresholds (no calibration) | Isolates calibration contribution |
| Ablation-of-ours | CODECERT without coverage condition (marginal fractions only) | Isolates coverage-set contribution |

### Why this setup validates the claim

The central claim is that CODECERT adds an auditable survival relation between a committed response and the evidence it consumed, which compression-only systems cannot produce. StreamBench and OmniStar supply multi-turn streaming queries where answers depend on earlier committed responses, so a verdict system has something real to certify. The 512-pair calibration set is the concrete test of the load-bearing assumption: we measure precision/recall of each proxy (APC coding-cost anchors, cost-discontinuity boundaries, VaN spans) against human-annotated temporal evidence and answer-critical tokens, and set tau_anchor, tau_boundary, tau_span to the values that maximize verdict accuracy on this set; if agreement is low, the certificate is reported as a provenance/audit log and the GROUNDED claim is dropped. InfiniPot-V tests the sub-claim that value-norm ranking alone loses boundary-defining evidence; StreamBridge tests whether a memory buffer without provenance can distinguish grounded from ungrounded commits; OV2.5 tests whether codec-native fork-and-commit already implicitly preserves what we claim to certify. The boundary-token ablation removes boundary tokens, so if grounding accuracy does not drop where event boundaries are gradual, the boundary mechanism is not doing the claimed work. The fixed-threshold and no-coverage ablations test whether calibration and the coverage condition are doing the work rather than the raw survival counts. Grounding verdict accuracy with a soundness rate is the right metric because it penalizes both false GROUNDED (unsound commits) and false UNGROUNDED (over-conservative flags), directly measuring the contract rather than raw QA accuracy.

### Expected outcome and causal chain

**vs. InfiniPot-V** — On a case where a gradual scene change produces smooth coding costs and a boundary-defining token has low value norm, InfiniPot-V evicts that token because VaN ranking treats it as semantically insignificant. Our method instead records boundary tokens as a separate certificate component and traces their survival through the compression log, so the commit is flagged UNGROUNDED when they are evicted. We expect a noticeable gap on boundary-heavy and gradual-transition subsets, with near parity on static-scene queries where value norm and boundary salience coincide.

**vs. StreamBridge** — On a multi-turn case where a later query composes evidence from an earlier commit whose supporting frames were compressed away, StreamBridge answers from the memory buffer without any signal that the evidence is gone, producing confident but unsupported responses. Our method instead retrieves the earlier certificate, finds the anchor survival fraction below threshold, and returns UNGROUNDED with the failing condition. We expect fewer unsound GROUNDED verdicts on long multi-turn subsets and a modest increase in UNGROUNDED flags that are later confirmed unsupported.

**vs. LLaVA-OneVision-2.5** — On a case where the forked decoder consumes APC tokens but the parent stream's later compression evicts some of those tokens, OV2.5 continues generating from a memory that no longer contains the evidence it read, with no record of the loss. Our method instead hashes the fork-consumed anchor, boundary, and span sets at commit time and traces survival, so the later query sees the eviction. We expect our gain to concentrate on commits followed by heavy compression, with parity on short streams where no eviction occurs.

### What would falsify this idea

If the grounding-accuracy gain over InfiniPot-V and StreamBridge is uniform across boundary-heavy and static-scene subsets rather than concentrated where boundary tokens are evicted, then the certificate is not detecting the predicted failure mode and the central claim is unsupported. Likewise, if removing boundary tokens from the certificate leaves grounding accuracy unchanged on gradual-transition queries, or if the calibration set shows low precision/recall between the three proxies and human-annotated answer-critical evidence, the boundary-evidence mechanism and the soundness claim are not doing the work we claim.

## References

1. LLaVA-OneVision-2.5: Towards Codec-Native Full-Frame-Rate Streaming Intelligence
