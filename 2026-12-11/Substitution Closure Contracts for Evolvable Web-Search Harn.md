# Substitution Closure Contracts for Evolvable Web-Search Harnesses

## Motivation

Across the web-agent literature, harness components are validated only as wholes: SearchEvo (E1, E7) accepts single-layer edits through a three-state gate but never checks that a swapped retrieval tool preserves the evidence-memory schema, loop-control termination conditions, or research-planning preconditions that the other three Evolvable Execution Layers depend on, and AgentOccam (E3, E8, E10) aligns observation and action spaces only at the single LLM-harness boundary. The structural root cause is that 'causal layer ordering' and 'interface alignment' are treated as nominal declarations rather than as obligations that must be re-established after every substitution, so a locally acceptable edit can silently violate a downstream layer's invariants and only surface as an end-task regression that the noisy judge and silent retrieval failures (E1) cannot attribute.

## Key Insight

If each Evolvable Execution Layer publishes a machine-checkable interface contract (typed pre/post-conditions plus a behavioral substitution witness), then a single-layer swap is admissible exactly when the swapped-out and swapped-in components are observationally indistinguishable on the contract's witness set, which converts SearchEvo's nominal causal ordering into a checkable closure property rather than an assumption.

## Method

**What it is.** We introduce **SCC (Substitution Closure Contracts)**, a pre-acceptance filter that sits between SearchEvo's ledger-guided single-layer edit and its three-state acceptance gate. Inputs: the current harness H, a proposed single-layer edit (layer L, candidate component c'), and a witness corpus W of practice tasks with recorded execution traces. Outputs: a three-valued verdict `{accept, reject, escalate}` for the edit plus a minimal violating trace when rejected.

**How it works.**

```pseudocode
# ---- Phase 1: contract extraction (once per harness version) ----
for each layer L in [retrieval_tools, evidence_memory, loop_control, research_planning]:
    C[L] = extract_contract(H, L, W)
    # C[L] = (Pre[L], Post[L], Witness[L], Type[L], Cov[L])
    #   Pre/Post: typed predicates over the layer's I/O record
    #   Witness[L]: subset of W whose traces exercise L's boundary
    #   Type[L]: schema of the record L emits to its successor
    #   Cov[L]: per-clause coverage statistic over successor preconditions
    #           Cov[L][S][clause] = fraction of Witness[L] traces that exercise clause

# ---- Phase 2: substitution-closure check ----
check_edit(H, L, c', W):
    H' = H.replace(L, c')
    # (a) local contract preservation
    for L2 != L:
        assert C[L2].Pre still satisfied on H'  # unchanged layers
    # (b) downstream re-establishment: run L' and L's successors on Witness[L]
    traces_old = run(H,  Witness[L])   # cached
    traces_new = run(H', Witness[L])
    # (c) behavioral equivalence on the successor-facing record
    for each successor S of L:
        diff = record_diff(traces_old, traces_new, S.input_schema)
        if diff violates C[S].Type or C[S].Pre:
            return (reject, minimal_trace(diff))
    # (c') coverage obligation: escalate if any successor precondition clause is unexercised
    for each successor S of L:
        for each clause in C[S].Pre:
            if Cov[L][S][clause] < tau_cov:   # tau_cov = 0.10
                return (escalate, unexercised_clause(S, clause))
    # (d) end-task preservation on the witness set
    delta = task_success(traces_new) - task_success(traces_old)
    if delta < -tau_task:            # tau_task = 0.02 absolute
        return (reject, worst_task(traces_new))
    if |delta| <= tau_task and not invariant_violation_found:
        return (escalate, None)      # defer to SearchEvo's three-state gate
    return (accept, None)

# ---- Phase 3: contract update on acceptance ----
if verdict == accept:
    C[L] = extract_contract(H', L, W)   # re-derive, do not inherit
```

**Assumption A (stated explicitly).** The witness corpus W is a sufficient statistic for the successor layers' precondition set: behavioral equivalence on successor-facing records over W under H and H' implies substitution closure for the full successor-input distribution. This assumption is load-bearing and is not guaranteed by the check itself; it fails when the new component changes behavior only on out-of-witness queries (e.g., a retrieval tool that alters provenance granularity only on long-tail queries that no witness trace reaches). The coverage obligation in step (c') is the operational guard: it measures, per successor precondition clause, the fraction of Witness[L] traces that actually exercise that clause, and escalates any edit whose successor-record diff is empty but whose coverage falls below tau_cov=0.10, so that an unexercised clause cannot be silently treated as preserved. We additionally report a held-out witness split (20% of W withheld from contract extraction) to empirically test Assumption A: if the held-out split reveals successor-record violations that the extraction split did not, the sufficiency assumption is falsified for that layer.

**Why this design.** We chose *contract extraction from recorded traces on a witness corpus* over *hand-authored interface specifications* because hand-authored specs drift the moment any layer is edited, accepting the cost that the witness corpus must be representative of the successor layers' input distribution. We chose *behavioral equivalence on the successor-facing record* over *type-checking alone* because type checks (e.g., 'evidence memory emits a list of passages') cannot detect that a new retrieval tool returns passages with a different provenance granularity that breaks research planning's citation precondition, accepting the cost of running two trace sets per edit. We chose *reject / escalate / accept with a task-success tolerance tau_task=0.02* over SearchEvo's binary gate because a swap that is neutral on the witness set but changes the successor record is exactly the silent-failure case that E1 names, accepting the cost that escalate verdicts require the slower judge-based gate. An expert would not describe this as a variant of AgentOccam's observation/action alignment (E3, E10): AgentOccam aligns the *single* LLM-facing surface once, whereas SCC re-establishes *cross-layer* obligations after every substitution and returns a violating trace, which alignment-as-prompt-design does not produce.

**Why it measures what we claim.** The successor-record diff measures *cross-layer invariant preservation* because we assume the witness corpus W induces the same successor-input distribution under H and H' — formally, that W is a sufficient statistic for the successor's precondition set (Assumption A above); this assumption fails when the new component changes behavior only on out-of-witness queries, in which case the diff reflects witness coverage rather than true closure, and the coverage statistic Cov[L] plus the held-out witness split are the concrete quantities that expose this failure. The end-task delta on W measures *behavioral preservation under substitution* because we assume task success on practice tasks is monotone in end-task success on the target benchmarks; this fails when practice and target distributions diverge (E1's own stated limitation), in which case delta reflects practice-set overfitting. The escalate threshold tau_task measures *neutrality of the edit* because we assume a 0.02 success band is within judge noise for the frozen backbones; this fails when judge variance exceeds the band, in which case escalate reflects judge noise rather than genuine ambiguity. The coverage threshold tau_cov=0.10 measures *whether the witness set exercises a successor precondition clause* because we assume a clause exercised by fewer than 10% of witness traces is not reliably tested; this fails when a clause is rare but critical, in which case escalate reflects coverage sparsity rather than genuine ambiguity.

## Contribution

['A substitution-closure contract framework (SCC) that extracts typed pre/post-conditions and successor-facing record schemas from recorded traces and uses them to admit or reject single-layer harness edits before they reach the acceptance gate.', "A design principle: causal layer ordering in an evolvable harness is only as strong as the contract that re-establishes each downstream layer's invariants after substitution, and neutral-on-witness edits that change the successor record are the dominant silent-failure class.", 'A reusable witness-corpus protocol and minimal-violating-trace output that turns a rejected edit into an attributable, inspectable artifact rather than a scalar gate decision.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | SearchEvo's DRACO, ResearchRubrics, BrowseComp, WideSearch suite | Same open-web benchmarks SearchEvo reports on |
| Primary metric | Silent-failure rate among accepted edits | Directly measures the gate's core promise |
| Secondary metric | Witness-coverage gap: fraction of successor precondition clauses with Cov[L][S][clause] < tau_cov=0.10, reported per layer and per witness-set size (|W| ∈ {50, 100, 200, 400}) | Tests Assumption A directly |
| Baseline | SearchEvo three-state gate alone | Tests whether SCC adds anything beyond existing gate |
| Baseline | Type-check-only substitution filter | Tests whether behavioral equivalence beats schema checking |
| Baseline | Hand-authored interface contract filter | Tests whether trace-derived contracts beat static specs |
| Ablation-of-ours | SCC without successor-record diff (task-delta only) | Isolates the cross-layer invariant component |
| Ablation-of-ours | SCC without coverage obligation (tau_cov=0, i.e., step (c') disabled) | Isolates the coverage guard added to address Assumption A |
| Held-out test | 20% of W withheld from contract extraction; report successor-record violations on held-out split | Empirically tests Assumption A |

### Why this setup validates the claim

The central claim is that SCC catches silent retrieval-layer substitutions that SearchEvo's judge-based gate would accept and that only later surface as degraded research planning. The primary metric — silent-failure rate among accepted edits, measured as the fraction of accepted substitutions whose successor-layer precondition is violated on held-out witness traces — is the right metric because it is the exact quantity SCC is designed to reduce, and it is invisible to end-task success alone. SearchEvo-alone tests the sub-claim that the existing gate misses these; type-check-only tests the sub-claim that schema validation is insufficient; hand-authored contracts test the sub-claim that trace-derived contracts adapt where static specs drift. The ablation isolates whether the successor-record diff, rather than the task-delta tolerance alone, is doing the work. The coverage-gap metric and the held-out witness split directly test Assumption A: if the coverage gap is large and held-out violations exceed extraction-split violations, the sufficiency assumption is falsified and the coverage obligation is doing real work; if the coverage gap is near zero and held-out violations match extraction-split violations, Assumption A holds on this suite. Together these form a falsifiable design: if SCC's advantage appears only on end-task success but not on silent-failure rate, the mechanism claim is unsupported.

### Expected outcome and causal chain

**vs. SearchEvo three-state gate alone** — On a case where a retrieval-tool swap returns passages with coarser provenance granularity, the baseline accepts the edit because end-task success on practice tasks is judge-neutral, then research planning later cites unverifiable spans. Our method instead diffs the successor-facing record against the evidence-memory precondition and rejects with the minimal violating trace, so we expect a concentrated gap in silent-failure rate on retrieval-tool edits with parity on loop-control edits. We further expect the coverage-gap metric to be non-zero on retrieval-tool edits (some research-planning citation clauses unexercised by Witness[retrieval_tools]) and near-zero on loop-control edits, confirming that the coverage obligation is targeting the predicted failure mode.

**vs. Type-check-only substitution filter** — On a case where a new evidence-memory component still emits a list of passages but drops the per-passage source field, the baseline passes because the type schema matches. Our method instead checks research planning's citation precondition against the successor record and rejects, so we expect our advantage to concentrate on evidence-memory and retrieval-tool substitutions where schema-preserving but semantics-altering swaps occur. The held-out witness split is expected to show that type-check-only has a higher silent-failure rate on held-out traces than on extraction traces, whereas SCC's coverage obligation escalates the ambiguous cases.

**vs. Hand-authored interface contract filter** — On a case where a loop-control edit changes retry semantics in a way the original hand-written spec never anticipated, the baseline's stale contract passes the edit silently. Our method instead re-derives the contract from recorded traces on the witness corpus after each acceptance, so we expect a growing gap across successive harness versions as hand-authored specs drift while trace-derived contracts track the current harness. The coverage-gap metric is expected to grow for the hand-authored baseline as versions accumulate, while SCC's re-derived Cov[L] tracks the current successor preconditions.

**vs. SCC without successor-record diff (task-delta only)** — This ablation removes step (c) and relies only on end-task delta. On the same retrieval-tool swap with coarser provenance, the task-delta-only variant accepts because delta is within tau_task=0.02, so its silent-failure rate should match SearchEvo-alone on retrieval-tool and evidence-memory edits. We expect the full SCC to outperform this ablation specifically on those layer types, isolating the successor-record diff as the active component.

**vs. SCC without coverage obligation (tau_cov=0)** — This ablation disables step (c') and tests Assumption A directly. On edits whose successor-record diff is empty but whose successor precondition clauses are unexercised (Cov[L][S][clause] < 0.10), the no-coverage variant accepts while full SCC escalates. We expect the no-coverage variant's silent-failure rate on the held-out witness split to exceed full SCC's, with the gap concentrated on retrieval-tool edits where long-tail provenance changes are invisible to Witness[L]. If the no-coverage variant matches full SCC on held-out silent-failure rate, the coverage obligation is not doing the work we attribute to it and Assumption A is not rescued by the guard.

### What would falsify this idea

If SCC's reduction in silent-failure rate is uniform across all layer types rather than concentrated on retrieval-tool and evidence-memory substitutions where the predicted cross-layer failure mode lives, the mechanism claim is wrong. Likewise, if the ablation without successor-record diff matches full SCC, the behavioral-equivalence component is not doing the work we attribute to it; and if the held-out witness split shows no excess violations over the extraction split and the coverage-gap metric is near zero across all layers, Assumption A holds on this suite and the coverage obligation is unnecessary.

## References

1. Rethinking Search Agents Beyond Weights: Harness Evolution via Recursive Self-Improvement
