# Monotone Requirement Preservation for Agentic Code Revision via Requirement-Delta Auditing

## Motivation

Agentic code generation systems (Agent-as-a-Judge, Commit0, Coding2Anything) evaluate revisions snapshot-wise: each revision is scored on the current requirement set, but no structural property enforces that requirements satisfied in earlier revisions remain satisfied after later edits. This means a revision that silently regresses a previously satisfied hierarchical requirement — e.g., a library API contract from Commit0 or a hierarchical solution requirement from DevAI — is accepted as long as its snapshot score improves, breaking the core promise of interactive multi-stage agentic code generation. The root cause is that the requirement set is used only as an evaluation oracle, never as a stateful invariant over the revision sequence.

## Key Insight

Treating the set of satisfied hierarchical requirements as a monotone non-decreasing state across revisions — enforced by re-checking every previously satisfied requirement before any revision is accepted — converts the evaluation oracle into a revision-sequence invariant that no snapshot-wise scorer can provide.

## Method

**What it is.** Requirement-Delta Auditor (RDA) is a wrapper around an agentic code-generation loop that maintains a persistent *satisfied-requirement ledger* and, before accepting any revision, re-executes all ledgered requirements against the new code; it outputs either an accepted revision with an updated ledger or a rejection plus a structured repair signal. Inputs: a hierarchical requirement set R (from Agent-as-a-Judge/DevAI-style annotations), an execution substrate (Coding2Anything code-as-interface), and a sequence of agent revisions. Output: an accepted revision sequence whose ledger is monotone non-decreasing, or a terminal rejection with a regression report.

**Load-bearing assumption (stated explicitly).** RDA assumes that each requirement check(r, code) is a *stable* executable predicate: for a fixed code artifact, repeated executions yield the same verdict. This assumption is load-bearing because the ledger invariant, the accept/reject decision, the delta-repair signal, and the primary metric all consume the check verdict as ground truth. To make the assumption verifiable rather than assumed, RDA replaces the single-shot boolean check with a *calibrated repeat-k verdict* and quarantines requirements whose measured flake rate exceeds a threshold, as specified below.

**How it works.**

```pseudocode
# R = hierarchical requirements, each r has check(r, code) -> {pass, fail, error}
# L = satisfied-requirement ledger (initially empty)
# Q = quarantined requirements (initially empty)
# tau = max repair attempts per revision (tau = 3)
# k = repeat count per check invocation (k = 5)
# theta = pass threshold for repeat-k verdict (theta = 0.8, i.e., >=4/5 passes)
# phi = flake-rate threshold for quarantine (phi = 0.2)
# flake_rate[r] = measured fraction of non-pass outcomes across calibration runs

# Calibration phase (run once before the revision loop):
for each r in R:
    run check(r, code_0) k_cal = 20 times on a fixed reference artifact code_0
    flake_rate[r] = (# non-pass outcomes) / k_cal
    if flake_rate[r] > phi:
        Q = Q union {r}          # quarantine: excluded from ledger invariant

# Repeat-k verdict used everywhere below:
def verdict(r, code):
    outcomes = [check(r, code) for _ in range(k)]
    return pass if (#pass / k) >= theta else fail

for each revision v_t from agent:
    # Phase 1: full re-check of ledger (the invariant), stable requirements only
    regressions = [r for r in L if verdict(r, v_t) != pass]

    # Phase 2: accept/reject decision
    if regressions is empty:
        newly = [r for r in R \ (L union Q) if verdict(r, v_t) == pass]
        L = L union newly
        accept(v_t); emit ledger_delta(newly)
    else:
        # Phase 3: repair loop, bounded by tau
        for attempt in 1..tau:
            repair_signal = build_delta_report(regressions, v_t)   # per-requirement diff
            v_t = agent.repair(v_t, repair_signal)
            regressions = [r for r in L if verdict(r, v_t) != pass]
            if regressions is empty: break
        if regressions is empty:
            newly = [r for r in R \ (L union Q) if verdict(r, v_t) == pass]
            L = L union newly; accept(v_t); emit ledger_delta(newly)
        else:
            reject(v_t); emit regression_report(regressions)
            # ledger L is unchanged; next revision starts from last accepted code

# Monotonicity audit at sequence end (over stable requirements only):
# for every t, L_t is a superset of L_{t-1}; report any violation as a bug.
# Quarantined requirements Q are reported separately with their measured flake rates;
# the monotonicity claim is stated over R \ Q.
```

Hyperparameters: repair budget tau = 3 (inline above); repeat count k = 5 and pass threshold theta = 0.8 for the repeat-k verdict; calibration repeat count k_cal = 20 and flake-rate threshold phi = 0.2 for quarantine. The ledger is keyed by requirement ID and stores the exact check invocation, the code hash at which it last passed, and the repeat-k outcome vector (not a single boolean), so re-checks are reproducible and flake rates are auditable. Requirements in Q are excluded from the ledger invariant and from the primary metric, and are reported in a separate quarantine table.

**Why this design.** We chose a *full re-check of the entire ledger* over incremental re-checking of only requirements touching edited code because hierarchical requirements in DevAI-style annotations can be transitively coupled through shared library state, so a local edit can regress a distant requirement; the cost is O(|L|) checks per revision, which we accept because it is the only way to make the invariant sound. We chose a *bounded repair loop with a structured per-requirement delta report* over simply rejecting regressive revisions because pure rejection stalls the agent on the same failure, while the delta report gives the agent a localized signal; the cost is up to tau extra agent calls per revision. We chose to *freeze the ledger on rejection and restart from the last accepted code* over accepting-then-rolling-back because rollback requires storing full code snapshots and can mask the causal revision that introduced the regression; the cost is that a productive revision that happens to regress one requirement is discarded rather than partially kept. We chose a *calibrated repeat-k verdict with quarantine* over a single-shot boolean check because the substrate is execution-based unit tests whose verdicts are routinely non-deterministic across runs (ordering, timing, shared state), so a single execution cannot distinguish a genuine code regression from check flakiness; the cost is k times the check executions plus a one-time calibration of k_cal runs per requirement, which we accept because without it the invariant is unsound and the primary metric is uninterpretable. A domain expert would not describe RDA as a variant of Agent-as-a-Judge (E3): Agent-as-a-Judge scores a single snapshot's solution requirements with an agentic evaluator, whereas RDA's load-bearing mechanism is a *stateful ledger invariant across the revision sequence* — the evaluator is reused as a subroutine, but the contribution is the monotonicity enforcement and the delta-repair signal, which snapshot scoring cannot express.

**Why it measures what we claim.** The computational quantity *number of ledgered requirements that pass on revision v_t* measures *monotone requirement preservation* because the ledger records exactly the requirements that passed a repeat-k verdict on some earlier accepted revision and the check is the same executable predicate used at acceptance time; this assumption fails when a requirement's check is non-deterministic beyond the calibrated threshold (e.g., flaky unit tests or time-dependent behavior), in which case the quantity reflects test flakiness rather than true regression — which is why requirements with measured flake rate above phi are quarantined from the ledger and reported separately. The quantity *regression count before and after the repair loop* measures *repairability of regressions* because the delta report is constructed only from requirements that failed the re-check, so any post-repair pass is attributable to the repair signal; this assumption fails when the agent's repair also edits code unrelated to the regressed requirement, in which case the count reflects incidental edits rather than targeted repair — we therefore record a diff-locality statistic (fraction of repair-diff lines falling inside the regressed requirement's code region) alongside the count. The quantity *ledger size at sequence end* measures *cumulative requirement coverage* because the ledger only grows through accepted revisions whose full re-check passed; this assumption fails when a requirement is vacuously satisfied (e.g., a test that passes because the feature is absent), in which case the ledger overstates genuine coverage.

## Contribution

['A revision-sequence invariant — the satisfied-requirement ledger — that upgrades agentic code evaluation from snapshot-wise scoring to a monotone non-decreasing state, together with a Requirement-Delta Auditor that enforces it via full ledger re-check and a structured per-requirement repair signal.', 'A design principle: bounded-regression repair (tau = 3) with ledger-freezing on rejection is more effective than pure rejection for multi-stage agentic code generation, because the delta report localizes the causal requirement regression to the agent.', 'An open-source auditor harness compatible with Agent-as-a-Judge/DevAI requirement annotations and Commit0-style interactive unit-test environments, including a monotonicity audit report over the full revision sequence.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | DevAI (55 tasks, 365 hierarchical requirements) | Hierarchical requirements enable ledger keying and regression checks |
| Secondary dataset | Commit0 (library generation from scratch, unit-test suite) | Tests whether the monotonicity gap generalizes beyond DevAI |
| Primary metric | Ledgered-requirement pass rate at sequence end (over stable requirements R \ Q) | Directly measures monotone requirement preservation across revisions |
| Secondary metrics | Accepted-but-regressive revision rate; post-repair regression-recovery rate; diff-locality of repair edits; quarantine rate | Operationalize the repairability and soundness sub-claims |
| Baseline 1 | Snapshot-plus-acceptance-gate Agent-as-a-Judge scoring (rejects on any final-score drop) | Tests whether stateful ledger beats snapshot-only evaluation with a non-strawman gate |
| Baseline 2 | Reject-only loop (no delta repair) | Isolates whether structured delta signal aids repair |
| Baseline 3 | Incremental re-check (edited-code-touching requirements only) | Tests whether full re-check is necessary for soundness |
| Ablation-of-ours | RDA with unbounded repair budget (tau large) | Tests whether bounded repair and rejection matter |
| Ablation-of-ours | RDA with single-shot check (k=1, no quarantine) | Tests whether calibrated repeat-k verdict and quarantine are necessary for soundness |

### Why this setup validates the claim

The central claim is that a persistent satisfied-requirement ledger with full re-check plus a structured delta-repair loop preserves hierarchical requirements across an agent's revision sequence better than snapshot scoring or shallow repair. DevAI is the right substrate because its 365 hierarchical requirements give each ledger entry a stable executable check, and its multi-stage nature exposes regressions that one-shot benchmarks hide; Commit0 provides a second substrate with execution-based unit tests to test whether the monotonicity gap generalizes. The snapshot-plus-acceptance-gate baseline tests the sub-claim that statefulness (not evaluator quality or a trivial score gate) drives the gain: if RDA only matches a gated snapshot scorer, the ledger invariant adds nothing. The reject-only baseline tests the sub-claim that the delta report, not mere rejection, enables repair. The incremental re-check baseline tests the soundness argument that transitively coupled requirements require full re-check; if incremental re-check matches RDA, the expensive full re-check is unjustified. The bounded-repair ablation tests whether the rejection/freeze policy contributes or whether unbounded repair trivially recovers everything. The single-shot-check ablation tests whether the calibrated repeat-k verdict and quarantine are necessary for the invariant to be sound. Ledgered-requirement pass rate at sequence end is the right primary metric because it is exactly the quantity the mechanism manipulates: it counts only requirements that passed an accepted full re-check, so it cannot be inflated by transient passes or by snapshot scores that ignore sequence history.

### Expected outcome and causal chain

**vs. Snapshot-plus-acceptance-gate Agent-as-a-Judge scoring** — On a case where an agent fixes a late-stage requirement but silently breaks an earlier library-level requirement, the gated snapshot baseline scores the final code highly because it evaluates requirements on that snapshot alone, with no memory of prior passes; its acceptance gate only rejects on a final-score drop, which a net-improving revision does not trigger. Our method instead re-checks the entire ledger against the new revision and flags the earlier requirement as a regression, rejecting or repairing before acceptance. We expect a noticeable gap on tasks with transitively coupled requirements and near-parity on tasks whose requirements are independent, since the baseline's mechanism gap only manifests under coupling.

**vs. Reject-only loop (no delta repair)** — On a case where a revision regresses two requirements, the reject-only baseline discards the revision and restarts from the last accepted code with no localized signal, so the agent tends to reproduce the same regression and stalls. Our method instead builds a per-requirement delta report and feeds it into a bounded repair loop, giving the agent a targeted signal that names the failing checks. We expect a higher post-repair regression-recovery rate and more accepted revisions per task, with the gap concentrated on multi-requirement regressions rather than single-requirement ones; we also report diff-locality of repair edits to check that recovery is attributable to targeted repair rather than incidental edits.

**vs. Incremental re-check (edited-code-touching requirements only)** — On a case where an agent edits a shared utility that a distant requirement depends on, the incremental baseline re-checks only requirements whose code regions were touched, so it misses the distant regression and accepts a revision that silently violates the ledger. Our method instead re-executes the full ledger, catching the coupled regression regardless of edit locality. We expect the incremental baseline to show a higher rate of accepted-but-regressive revisions and a lower end-of-sequence ledger size, with the gap widening as requirement coupling density increases.

**vs. RDA with single-shot check (k=1, no quarantine)** — On a case where a flaky requirement passes once and then fails on a later re-execution, the single-shot variant records a permanent false regression that blocks every subsequent revision and reports monotonicity violations that are artifacts of the checker. Our calibrated variant uses a repeat-k verdict (k=5, theta=0.8) and quarantines requirements with measured flake rate above phi=0.2, so the monotonicity claim is stated over stable requirements only. We expect the single-shot variant to show a higher false-regression rate and a lower accepted-revision count, with the gap concentrated on requirements with non-trivial measured flake rates.

### What would falsify this idea

If RDA's gain over the gated snapshot and reject-only baselines is uniform across coupled and independent requirement subsets rather than concentrated where transitive coupling and multi-requirement regressions occur, the claimed causal mechanism (stateful full re-check plus delta repair) would be wrong. Equivalently, if incremental re-check matches full re-check on ledger size and accepted-regression rate, the soundness argument for full re-check fails; and if the single-shot-check ablation matches the calibrated variant on false-regression rate, the calibration story is unnecessary.

## References

1. Coding2Anything
