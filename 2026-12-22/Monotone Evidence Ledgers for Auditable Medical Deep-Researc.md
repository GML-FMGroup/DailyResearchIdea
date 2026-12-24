# Monotone Evidence Ledgers for Auditable Medical Deep-Research Agents

## Motivation

Medical deep-research agents such as Ichnia maintain a structured research state that an LLM-generated update rewrites at every search step; because the rewrite is a free-form regeneration, a later update can silently drop previously recorded supporting or conflicting evidence, so the agent's belief state is not auditable and cannot be shown to be a refinement of what the evidence actually supported. This is the shared residual gap across the agent-memory tree (MemAgent's overwrite memory has the same lossy-rewrite semantics) and the multi-hop reasoning tree (2WikiMultiHopQA-style evidence paths are consumed rather than tracked), and it is structurally caused by treating state maintenance as a generation problem instead of a logged transition system.

## Key Insight

If every belief-state change is restricted to a typed, logged operation that only appends a new evidence entry or retracts a named prior entry with a recorded reason and pointer, then the active evidence set is mechanically checkable as a superset-preserving refinement of the previous state, so silent evidence loss becomes a detectable invariant violation rather than an invisible compression choice.

## Method

**What it is.** MEDL (Monotone Evidence-Delta Ledger) is a state substrate for medical deep-research agents. Its inputs are the tool outputs returned at each search step (retrieved passages, guideline excerpts, trial records) and the agent's current evidence set; its outputs are a new evidence set plus an append-only transition log, and a candidate answer derived only from the active set. The LLM no longer emits a state; it emits a typed delta over the ledger.

**Load-bearing assumption (stated explicitly).** MEDL's invariant and pointer check certify belief refinement and auditability only if the delta emitter reliably emits typed APPEND/RETRACT operations whose `entry_id` and `source_span` pointers are semantically correct — i.e., the cited span actually contradicts the retracted claim, not merely that the span exists in the tool output. If the emitter is conservative (NOOP/APPEND-only) or points at syntactically valid but semantically unrelated spans, the invariant is trivially satisfied while the active set accumulates unretracted contradictions. We therefore (i) verify every retraction pointer with an independent NLI judge and an expert-graded audit sample, (ii) add an `unretracted-conflict` invariant that penalizes NOOP-only emitters, and (iii) report retraction precision/recall against expert-annotated gold retractions rather than violation counts alone.

**How it works.**

```pseudocode
# Ledger L: append-only list of entries; each entry has
#   id, claim, source_span, polarity in {support, conflict}, status in {active, retracted}
# Active(L) = {e in L : e.status == active}
# NLI judge J: (claim_a, span_b) -> {entail, contradict, neutral}, threshold tau_NLI = 0.80

step(tool_query, tool_output, L):
    # 1. LLM proposes a delta, not a state
    delta = LLM_delta(tool_output, Active(L))   # typed ops only; grammar-constrained decoding
    #    op := APPEND(claim, source_span, polarity)
    #        | RETRACT(entry_id, reason_code, pointer_to_contradicting_span)
    #        | NOOP
    #    reason_code in {DIRECT_CONTRADICTION, SUPERSEDED_GUIDELINE, RETRACTED_TRIAL, SCOPE_MISMATCH}

    # 2. Apply ops one at a time with a transaction log
    L_prev = Active(L)
    for op in delta.ops:
        if op is APPEND:
            L.append(new_entry(op))                      # id assigned by ledger
        elif op is RETRACT:
            assert op.entry_id in L and L[op.entry_id].status == active
            assert op.pointer_to_contradicting_span in tool_output.span_index
            # semantic check: cited span must actually contradict the retracted claim
            verdict = J(L[op.entry_id].claim, tool_output.span(op.pointer))
            assert verdict == contradict and J.confidence >= tau_NLI, "ungrounded retraction"
            L[op.entry_id].status = retracted
            log(op.entry_id, op.reason_code, op.pointer, verdict, J.confidence)
        else:
            log(NOOP)

    # 3. Runtime invariant: superset-preserving refinement except logged retractions
    L_new = Active(L)
    retracted_ids = {op.entry_id for op in delta.ops if op is RETRACT}
    expected = L_prev - retracted_ids
    assert expected.issubset(L_new), "silent evidence loss"
    # every new entry must be grounded in the current tool output
    for e in L_new - L_prev:
        assert e.source_span in tool_output.span_index
    # complementary invariant: no active conflict pair may remain unreconciled
    for (e1, e2) in conflicting_pairs(L_new):   # same claim key, opposite polarity
        assert has_logged_reconciliation(e1, e2), "unretracted conflict"

    # 4. Answer is computed from Active(L) only, never from raw context
    answer = synthesize(Active(L), query)
    return L, log, answer
```

**Why this design.** We chose an append-only ledger with explicit RETRACT operations over Ichnia's LLM-rewritten structured state because a rewrite is a generation that can drop entries without a trace, whereas a typed delta makes every loss an explicit, attributable event; the cost is that the agent must name an entry id and a contradicting span to retract, which is harder to emit than free text. We chose to require a pointer into the current tool output for every retraction rather than accepting a reason string alone because an ungrounded retraction is indistinguishable from a hallucinated one, accepting that some legitimate retractions (e.g., an entry invalidated by a newly retrieved guideline that does not quote the old span) must instead be recorded as a conflict APPEND plus a separate retraction whose pointer is the new guideline span. We chose to keep the original model frozen for state maintenance and only train the delta emitter with supervised fine-tuning on trajectories filtered for grounded deltas, rather than end-to-end RL over the whole research loop, because the invariant is a hard constraint that RL reward shaping would only approximate; the cost is that the delta emitter cannot discover retraction strategies that were never demonstrated. A domain expert would not describe this as a variant of Ichnia's consistency-checked state update: Ichnia checks a rewritten state against tool outputs after the fact, while MEDL forbids the rewrite entirely and makes the check a set-inclusion invariant over a persistent ledger.

**Why it measures what we claim.** The invariant `expected.issubset(L_new)` measures monotone-consistent belief refinement because the assumption that active entries are the complete representation of what the agent currently believes makes set inclusion equivalent to "no previously supported evidence was silently discarded"; this assumption fails when the agent holds a belief that was never written as an entry (e.g., an implicit inference from two entries), in which case the invariant reflects only explicit ledger coverage rather than full belief state. The pointer-grounding check `e.source_span in tool_output.span_index` plus the NLI verdict `J(claim, span) == contradict` measures source traceability because the assumption that tool outputs are the only legitimate evidence source and that the cited span semantically contradicts the retracted claim makes a verified pointer equivalent to an auditable provenance link; this assumption fails when a retraction is justified by domain knowledge external to the retrieved spans or when the NLI judge mislabels a semantically unrelated span as contradicting, in which case the check reflects retrieval coverage and judge accuracy rather than clinical validity. The count of invariant violations per trajectory measures silent-evidence-loss rate because the assumption that any dropped entry would otherwise have been omitted from the answer makes a violation equivalent to a real loss of supporting or conflicting evidence; this assumption fails when a dropped entry was redundant with a retained one, in which case the count overstates the harm — we therefore also report a harm-weighted loss rate computed by counterfactual retention (re-synthesize with each dropped entry restored and record whether the answer changes). The `unretracted-conflict` invariant measures whether the emitter is actually reconciling conflicts rather than emitting NOOP, because the assumption that any active conflict pair requires a logged reconciliation makes its absence equivalent to an unaddressed contradiction; this assumption fails when two entries conflict only superficially (e.g., different patient populations), in which case the invariant over-counts unresolved conflicts. The fraction of retractions with valid, NLI-verified pointers measures auditability because the assumption that a verified pointer identifies the specific contradicting span makes pointer validity equivalent to a reconstructable justification; this assumption fails when the pointer is valid and NLI-verified but the judge is wrong, in which case it reflects judge-level grounding only — we report retraction precision/recall against expert-annotated gold retractions on a 200-trajectory audit sample to bound this.

## Contribution

(1) MEDL, a monotone evidence-delta ledger substrate for medical deep-research agents that replaces LLM state rewrites with typed APPEND/RETRACT/NOOP operations and enforces a runtime superset-preserving refinement invariant with pointer-grounded retractions. (2) The design principle that evidence-state maintenance in safety-critical agents should be a logged transition system whose invariant is checkable independently of the LLM, with the delta emitter trained by supervised fine-tuning on grounded-delta trajectories. (3) An audit log format and invariant-violation instrumentation that yields per-trajectory silent-evidence-loss counts and retraction-grounding rates for medical QA agents.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Ichnia-med medical deep-research tasks (plus a 100-trajectory pilot subset) | Matches target agent task and evidence-synthesis demand |
| Primary metric | Harm-weighted silent-evidence-loss rate per trajectory (counterfactual answer-change) | Directly measures the claimed monotone refinement property |
| Secondary metric | Raw invariant-violation count; unretracted-conflict count; retraction precision/recall vs. expert gold | Separates syntactic grounding from semantic correctness |
| Baseline | Ichnia-med | Tests whether rewrite-based state loses evidence |
| Baseline | ReAct-style search agent | Tests unstructured context accumulation without a ledger |
| Baseline | MemAgent-style memory agent | Tests compression-based memory against explicit retraction |
| Ablation-of-ours | MEDL without pointer-grounding check | Isolates the traceability constraint from the ledger invariant |
| Ablation-of-ours | MEDL without NLI verification (syntactic pointer check only) | Isolates semantic verification from syntactic grounding |
| Ablation-of-ours | MEDL without unretracted-conflict invariant | Tests whether NOOP-biased emitters are penalized |
| Calibration set | 200 expert-annotated trajectories for retraction gold labels | Bounds retraction precision/recall and NLI judge accuracy |

### Why this setup validates the claim

The central claim is that replacing an LLM-rewritten state with a typed, append-only evidence ledger makes evidence loss explicit and attributable, while a grounding check makes retractions auditable. Ichnia-med is the right dataset because it is the closest existing medical deep-research setting and its structured-state design is the direct contrast case: if MEDL's invariant matters, the gap should appear precisely where Ichnia's rewrite drops or silently alters entries. The ReAct-style baseline tests the weaker claim that any persistent evidence representation beats raw context accumulation, and the MemAgent-style baseline tests whether compression-based memory is the real source of loss rather than rewriting per se. The ablation isolates the pointer-grounding constraint: if removing it does not change auditability, the constraint is not doing the work we claim. The NLI-verification ablation isolates the semantic check from the syntactic one, and the unretracted-conflict ablation tests whether a NOOP-biased emitter can trivially satisfy the invariant. Harm-weighted silent-evidence-loss rate is the right primary metric because it is the observable that the invariant is designed to drive to zero while avoiding over-counting redundant entries; answer accuracy alone could improve for reasons unrelated to monotone refinement. The 100-trajectory pilot measures the delta emitter's grounded-retraction accuracy before fine-tuning and reports annotation cost for filtering grounded deltas.

### Expected outcome and causal chain

**vs. Ichnia-med** — On a case where a later guideline excerpt contradicts an earlier retrieved claim, Ichnia-med rewrites its structured research state and can drop the earlier entry without a traceable event because its consistency check runs after the rewrite. Our method instead emits an explicit RETRACT with a pointer to the contradicting span, so the loss is logged and the active set shrinks only by a named entry. We expect a clear gap in harm-weighted silent-evidence-loss rate concentrated on trajectories with mid-search contradictions, with near-parity on single-source questions where no retraction is needed.

**vs. ReAct-style search agent** — On a multi-hop medical question where an early supporting passage is later contradicted, the ReAct-style agent accumulates raw context and its final synthesis can omit the earlier passage without any record because it has no persistent entry identity. Our method keeps the entry in the ledger and either retracts it explicitly or retains it as a conflict, so the active set remains auditable. We expect MEDL to show fewer silent losses specifically on questions requiring reconciliation of conflicting sources, and little difference on straightforward retrieval questions.

**vs. MemAgent-style memory agent** — On a long trajectory where context compression discards an early trial record, the MemAgent-style agent loses the record silently because compression is not tied to entry-level retraction semantics. Our method instead preserves the entry until a grounded RETRACT names it, so compression cannot silently remove evidence. We expect the gap to grow with trajectory length and with the number of retractions, and to be small on short trajectories where compression rarely triggers.

**vs. MEDL without pointer-grounding check** — Removing the pointer check should increase the fraction of retractions with invalid or unverifiable pointers and should increase unretracted-conflict counts, because the emitter can retract without citing a contradicting span. We expect the auditability gap to be largest on trajectories where the emitter must choose among multiple candidate spans.

**vs. MEDL without NLI verification** — Removing the NLI judge should leave the syntactic pointer check intact but increase the rate of semantically unrelated retractions, measured by retraction precision against the 200-trajectory expert gold set. We expect precision to drop while raw violation counts remain near zero, confirming that the syntactic check alone does not certify auditability.

**vs. MEDL without unretracted-conflict invariant** — Removing the conflict invariant should allow a NOOP-biased emitter to achieve zero silent-evidence-loss rate while accumulating active contradictory entries. We expect the unretracted-conflict count to rise sharply and the harm-weighted loss rate to diverge from the raw violation count, confirming that the complementary invariant is what penalizes conservatism.

### What would falsify this idea

If MEDL's harm-weighted silent-evidence-loss rate is uniform across contradiction-heavy and contradiction-free subsets rather than concentrated where the predicted rewrite-loss failure mode occurs, the claimed mechanism is not what produces the gain. Likewise, if removing the pointer-grounding check or the NLI verification leaves auditability and retraction precision unchanged, the traceability claim is unsupported; and if the unretracted-conflict invariant does not penalize a NOOP-only emitter, the invariant is trivially satisfiable and does not certify belief refinement.

## References

1. Ichnia: From General to Medical Deep Research
2. Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning
3. MemAgent: Reshaping Long-Context LLM with Multi-Conv RL-based Memory Agent
4. HybridFlow: A Flexible and Efficient RLHF Framework
5. Active Retrieval Augmented Generation
