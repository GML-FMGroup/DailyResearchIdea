# Versioned Oracle Ledgers for Request-History Coding-Agent Benchmarks

## Motivation

Request-history-driven coding-agent benchmarks such as 3DGameAgentBench derive per-build tests from the request history, but they carry no formal record of how each prior test expectation changed when later requests revised requirements; the abstract reports that 25 of 53 builds passing every final-turn test still failed an earlier test, which shows expectations are being silently added or dropped rather than versioned. Structurally, the framework determines active behaviors per saved build without an invariant tying each saved test expectation to the requirement version under which it was derived, so a stale oracle can be reused after a contradicting request and inflate pass rates. The same structural gap appears in Commit0, where interactive unit tests assume a fixed expected output tied to a static API specification and cannot express expectation revision across a request stream.

## Key Insight

A benchmark score is only valid if every saved test expectation is tied by construction to a requirement-version delta that either retains, re-derives, or explicitly invalidates it, making silent oracle reuse a detectable invariant violation rather than an invisible grading choice.

## Method

## Versioned Oracle Ledger (VOL)

**(A) What it is.** VOL is a benchmark harness component that ingests a request history R = (r_1, ..., r_T), a sequence of saved builds B = (b_1, ..., b_T), and a set of saved test expectations E = (e_1, ..., e_M); it emits, for every build b_t and every saved expectation e_m, a ledger entry (e_m, v_m, status_m, delta_m) with status in {retained, re-derived, invalidated, unresolved}, plus a grading report containing contradiction-tracking metrics alongside pass rates. Each saved expectation e_m carries a provenance link L_m = (clause_id, requirement_version) authored at test-creation time, where clause_id indexes a requirement clause in A_{v_m}; the link is a machine-checkable field on the expectation record, not inferred post hoc.

**(B) How it works.**

```pseudocode
INPUT: requests R[1..T], builds B[1..T], saved expectations E[1..M],
       requirement extractor Phi, contradiction detector Psi, re-derivation oracle Omega,
       provenance links L[1..M] (clause_id, requirement_version) authored at test creation
HYPERPARAMETERS: contradiction_threshold tau = 0.5 (Psi score above which a pair is flagged),
                 max_rederive_attempts = 2,
                 Phi = frozen LLM (temperature 0) with fixed extraction prompt emitting
                       clause_id, clause_text, and normalized behavior signature per clause,
                 Psi = contradiction classifier scoring (e_m.assumed_behavior, D_t) in [0,1],
                 Omega = frozen LLM test-repair oracle (temperature 0) emitting a revised
                         expected outcome given (e_m, A_t),
                 adjudication = human-or-oracle resolution of any delta touching a linked clause

# Phase 1: requirement-version deltas
for t in 1..T:
    A_t   = Phi(R[1..t])                      # active requirement set at version t
    D_t   = diff(A_{t-1}, A_t)                # added, modified, removed requirements
    V[t]  = (A_t, D_t)                        # requirement version t

# Phase 2: expectation provenance tagging
for m in 1..M:
    v_m = L_m.requirement_version             # version under which e_m was first derived
    for t in v_m..T:
        c = Psi(e_m.assumed_behavior, D_t)    # contradiction score in [0,1]
        if c >= tau:
            status_m[t] = "invalidated"
            delta_m[t]  = D_t                 # the delta that contradicts e_m
        elif D_t touches L_m.clause_id:
            # linked clause changed: resolve by adjudication, never default to retained
            outcome = adjudicate(e_m, D_t, A_t)   # human-or-oracle, recorded in ledger
            if outcome == "conflict":
                status_m[t] = "invalidated"; delta_m[t] = D_t
            elif outcome == "revise":
                e_m' = Omega(e_m, A_t)        # re-derive expected outcome under V[t]
                if e_m' != e_m and rederive_attempts < max_rederive_attempts:
                    status_m[t] = "re-derived"; delta_m[t] = (e_m, e_m')
                else:
                    status_m[t] = "unresolved"; delta_m[t] = D_t
            else:
                status_m[t] = "retained"; delta_m[t] = None
        else:
            status_m[t] = "retained"; delta_m[t] = None

# Phase 3: oracle-update consistency invariant
for each grading event (agent a, build b_t, expectation e_m):
    if status_m[t] == "invalidated":
        REJECT grading of e_m on b_t; log INVARIANT_VIOLATION if harness reuses e_m
    if status_m[t] == "re-derived":
        GRADE against delta_m[t].new_expectation, not e_m.old_expectation
    if status_m[t] == "retained":
        GRADE against e_m.expected
    if status_m[t] == "unresolved":
        EXCLUDE (e_m, b_t) from pass-rate denominators; log coverage gap

# Phase 4: contradiction-tracking metrics
contradiction_rate   = |{m,t : status_m[t]=invalidated}| / (M*T)
stale_reuse_rate     = |{grading events using a non-retained expectation without re-derivation}| / total grading events
silent_drop_rate     = |{e_m : invalidated at t, never re-derived by T}| / M
unresolved_rate      = |{m,t : status_m[t]=unresolved}| / (M*T)
ranking_delta        = rank(agents by pass_rate) - rank(agents by pass_rate + stale_reuse_penalty)
```

**(C) Why this design.** We chose explicit requirement-version deltas over re-deriving the entire active requirement set at every build because deltas localize which expectations are affected, accepting the cost that a missed modification in D_t silently propagates. We chose a thresholded contradiction detector Psi over a learned classifier because the invariant must be auditable by a benchmark maintainer, accepting the cost that borderline modifications (score just below tau) are treated as retained. We chose to reject rather than auto-re-derive invalidated expectations because auto-re-derivation would let the harness paper over agent-caused contradictions, accepting the cost that some builds become ungradable. We chose to report contradiction-tracking metrics alongside pass rates rather than fold them into a single score because silent reuse and silent drop are distinct failure modes that a scalar would conflate. We chose to make provenance links L_m authored at test-creation time and to route any delta touching a linked clause through recorded adjudication, because a post-hoc detector alone cannot distinguish 'no conflict' from 'conflict not detected'; the cost is that unresolved pairs are excluded from pass-rate denominators and appear as a visible coverage gap rather than an invisible grading choice. A domain expert would not describe VOL as a variant of Commit0's interactive unit-test suite or of 3DGameAgentBench's per-build test determination: those systems select which behaviors to test at a build, whereas VOL maintains a provenance ledger that makes the expected outcome itself a function of requirement-version history and enforces an invariant against stale reuse — a property neither system establishes.

**(D) Why it measures what we claim.** The contradiction rate (the fraction of expectation-build pairs tagged invalidated) measures requirement-version conflict because Psi's contradiction score is assumed to be monotone in whether a delta actually revises the behavior an expectation encodes; this assumption fails when two requirements are semantically contradictory without sharing surface terms, in which case the metric reflects surface lexical overlap rather than true conflict. The stale-reuse rate (grading events that reuse a non-retained expectation without re-derivation) measures oracle-update consistency because the harness is assumed to be the sole grading path, so any reuse of an invalidated expectation is necessarily a harness or agent violation; this assumption fails when an agent caches its own test outcomes outside the harness, in which case the metric reflects only harness-visible reuse. The silent-drop rate (expectations invalidated but never re-derived by the final build) measures unresolved requirement drift because a well-formed request history is assumed to eventually re-specify any invalidated behavior; this assumption fails when a requirement is intentionally withdrawn, in which case the metric reflects deliberate removal rather than a benchmark defect. The unresolved rate (expectation-build pairs whose linked clause changed but adjudication did not resolve to retained, re-derived, or invalidated) measures detector coverage because provenance links L_m are assumed to correctly identify the clause an expectation encodes; this assumption fails when a test encodes behavior spanning multiple clauses, in which case the metric reflects link granularity rather than requirement conflict. The load-bearing assumption is that Phi and Psi can recover a requirement-version delta D_t that correctly identifies which saved expectations are contradicted, so that ledger statuses reflect true requirement conflict rather than surface lexical overlap; this assumption is made explicit and auditable by (i) authoring L_m at test-creation time, (ii) routing every delta touching a linked clause through recorded adjudication, and (iii) reporting unresolved_rate and excluding unresolved pairs from pass-rate denominators rather than defaulting them to retained.

## Contribution

['A versioned oracle ledger (VOL) harness component that assigns every saved test expectation a requirement-version provenance and a retained/re-derived/invalidated status per build, with an enforced oracle-update consistency invariant that rejects grading against stale expectations.', 'A set of contradiction-tracking metrics (contradiction rate, stale-reuse rate, silent-drop rate, ranking delta) that expose oracle drift that pass rates alone conceal, as a design principle for request-history-driven coding-agent benchmarks.', 'An auditable provenance schema and tagging procedure applicable to any request-history benchmark that derives tests from a changing requirement stream.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | 3DGameAgentBench request histories, fixed subset of 25 builds with ≥1 mid-stream requirement change | Changing requirements across saved builds, tests from history |
| Primary metric | stale_reuse_rate | Directly detects grading against superseded expectations |
| Secondary metrics | contradiction_rate, silent_drop_rate, unresolved_rate, ranking_delta | Separate conflict, drift, coverage gap, and leaderboard impact |
| Baseline | final-turn-only testing | Tests only latest requirements, ignores earlier in-force ones |
| Baseline | Commit0 interactive suite | Static unit tests, no requirement-version provenance |
| Baseline | ConvCodeWorld static benchmark | Pre-generated feedback logs, no requirement drift |
| Ablation-of-ours | VOL without invalidation | Drops rejection invariant, keeps provenance tagging |
| Calibration set | 200 manually annotated requirement-delta pairs from the 25-build subset | Estimate Psi false-negative rate on implicit conflicts |

### Why this setup validates the claim

3DGameAgentBench is the right dataset because it supplies exactly the structure VOL assumes: a sequence of user requests, saved builds at each turn, and tests derived from request history, with earlier requirements explicitly still in force. The 25-build subset is fixed in advance to histories containing at least one mid-stream requirement change, so the stale-reuse gap is measured where the mechanism should fire rather than diluted across stable histories. The two external baselines test different sub-claims. Final-turn-only testing tests whether ignoring earlier in-force requirements creates stale reuse; Commit0's interactive suite tests whether a static test set without provenance can detect requirement-version conflict; ConvCodeWorld's static benchmark tests whether pre-generated feedback without drift tracking can distinguish invalidated expectations. The ablation isolates the rejection invariant: if VOL-without-invalidation still shows low stale_reuse_rate, the provenance ledger alone suffices and the invariant is not doing the work. stale_reuse_rate is the right primary metric because it directly counts grading events that reuse a non-retained expectation without re-derivation, which is the exact failure VOL's invariant forbids; pass rate alone would conflate stale reuse with genuine model weakness. The 200-pair calibration set estimates Psi's false-negative rate on implicit conflicts, so any residual stale_reuse_rate can be attributed to detector error rather than to the invariant, and unresolved_rate makes that detector error visible as a coverage gap instead of an invisible grading choice.

### Expected outcome and causal chain

**vs. final-turn-only testing** — On a case where an early requirement is modified at turn 5 but the build at turn 7 still passes the old test, final-turn-only testing grades against current requirements and reports a pass, because it never tracks which expectation belongs to which requirement version. VOL instead tags the turn-3 expectation as invalidated at turn 5, rejects grading against it, and re-derives under the active set, so stale_reuse_rate stays near zero. We expect a noticeable stale_reuse_rate gap on the 25-build subset with mid-stream requirement changes, but parity on single-request histories.

**vs. Commit0 interactive suite** — On a case where a saved unit test encodes a behavior that a later request explicitly revises, Commit0's suite has no provenance linking the test to a requirement version, so it reuses the test unchanged and grades the new build against the old expectation. VOL's ledger detects the contradiction through Psi and the authored provenance link L_m, marks the expectation invalidated or unresolved, forcing rejection or re-derivation. We expect Commit0 to show elevated stale_reuse_rate concentrated on builds after requirement revisions, while VOL keeps it low, with similar pass rates on builds where no requirement changed.

**vs. ConvCodeWorld static benchmark** — On a case where a pre-generated feedback log assumes a behavior that the current request history has since withdrawn, ConvCodeWorld's static log cannot mark the expectation stale because it has no requirement-version deltas. VOL's Phase 1 diffs active requirement sets, flags the expectation invalidated, and logs a contradiction. We expect ConvCodeWorld to show higher stale_reuse_rate and silent_drop_rate on histories with requirement withdrawals, while VOL shows the same rates on stable histories, confirming the gap is driven by drift tracking rather than general grading quality.

### What would falsify this idea

If VOL's stale_reuse_rate is no lower than the baselines across all subsets, or if the gap appears uniformly on stable histories where no requirement changed rather than concentrated on histories with mid-stream revisions, then the ledger is not detecting requirement-version conflict and the central claim fails. If VOL-without-invalidation matches VOL on stale_reuse_rate, the rejection invariant is not the mechanism doing the work; if unresolved_rate is high on the 25-build subset while Psi's calibration false-negative rate is low, the provenance links rather than the detector are the limiting factor.

## References

1. 3DGameAgentBench: Evaluating Coding Agents under Changing Game Requirements
