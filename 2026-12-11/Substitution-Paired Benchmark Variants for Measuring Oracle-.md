# Substitution-Paired Benchmark Variants for Measuring Oracle-Closure of Coding Agent Scores

## Motivation

Current coding-agent benchmarks score each task under one fixed oracle: Search-Engine Bench evaluates agents on 47 tasks with a single held-out query distribution and one phrasing of each requirement, RSD-Bench scores requirement correctness against one fixed requirement set, and SetUpAgent/SWEE-Bench score patches against one historically frozen test suite. Because success is defined per fixed task, none of these benchmarks can distinguish an agent that genuinely satisfies the requirement from one that merely overfits the specific query distribution, requirement wording, or test suite that happens to be instantiated — the measured ranking is only guaranteed meaningful for the exact instance drawn. This is a structural property of the oracle (a single-point evaluation with no substitution operator), not a limitation any one benchmark can fix by adding tasks, so the field currently reports capability scores that are undefined under the substitutions that real deployment continuously performs.

## Key Insight

A capability score is only well-defined if the task-success oracle is invariant under substitutions that preserve the task's requirement semantics, so measuring the rank-inversion rate across requirement- and distribution-substituted twins turns an untestable assumption of every current benchmark into a directly observable, reportable statistic.

## Method

**What it is.** ORACLE-CLOSURE is an audit layer over a coding-agent benchmark (instantiated on Search-Engine Bench) that, for each task, emits a *twin set* of substituted variants plus a per-agent closure-violation statistic. Inputs: the original task spec (requirement text, validation/held-out split, resource budget) and a candidate agent's per-task outcomes. Outputs: for each task, a paired success vector across twins; for each agent pair, a rank-inversion rate and a substitution-invariant capability score.

**Load-bearing assumption (stated explicitly).** The entire measurement rests on the assumption that the semantic-equivalence gate can certify that a paraphrase/reweighting/budget-scaled twin preserves the task's requirement semantics. We operationalize this certificate NOT as a single reference-solution pass/fail flip on the original binary oracle (which is underdetermined: a paraphrase that drops an implicit latency constraint will still pass a reference solution that happens to meet the tighter constraint), but as a *multi-solution agreement gate*: a twin is admitted only if m=5 independently written reference solutions all agree on pass/fail between the twin and the original, AND a spec-level constraint inventory (including implicit constraints such as latency and resource limits) shows no constraint added, dropped, or altered. We report the gate's own acceptance uncertainty (inter-solution agreement rate and human-validated precision/recall) as part of the statistic. If the gate cannot certify a twin, the twin is rejected and logged; the rejection rate is a reported diagnostic.

**How it works.**

```pseudocode
# Phase 1: twin construction (per task t)
for each task t in Search-Engine Bench:
    R_t   = requirement text of t
    D_t   = (public_val, private_heldout) query distribution of t
    B_t   = (latency_budget, resource_budget) of t

    # 1a. Requirement substitution: semantics-preserving paraphrase
    R_t'  = paraphrase(R_t, constraints_kept=ALL, n=K_req=3)
    # 1b. Distribution substitution: reweight held-out queries, same support
    D_t'  = reweight(D_t, weights=w, support_unchanged=TRUE, n=K_dist=3)
    # 1c. Budget substitution: scale latency/resource budget by factor s in {0.5, 2}
    B_t'  = scale(B_t, s)
    twin_set(t) = {(R_t', D_t, B_t), (R_t, D_t', B_t), (R_t, D_t, B_t')}

    # Multi-solution semantic-equivalence gate (replaces single reference-solution flip)
    for each candidate twin tau in twin_set(t):
        # (i) spec-level constraint inventory diff
        constraints_orig = extract_constraints(R_t)   # explicit + implicit (latency, resource)
        constraints_twin = extract_constraints(R_tau)
        spec_ok = (constraints_orig == constraints_twin)  # no add/drop/alter
        # (ii) multi-solution agreement: m=5 independently written reference solutions
        agree = 0
        for sol in {sol_1,...,sol_5}:
            pass_orig = oracle(sol.run(t))
            pass_twin = oracle(sol.run(tau))
            agree += (pass_orig == pass_twin)
        multi_ok = (agree == 5)
        if spec_ok and multi_ok:
            admit tau; log gate_confidence = agree/5
        else:
            reject tau; log rejection_reason

# Phase 2: agent evaluation
for each agent a in {proprietary, open-weight} x {harness}:
    for each task t and twin tau in admitted_twin_set(t) U {t}:
        s[a, t, tau] = oracle(a.run(tau))   # binary success

# Phase 3: closure statistics
for each agent pair (a, b):
    rank_inv[a,b] = mean over t of [ 1 if sign(s[a,t]-s[b,t]) != sign(s[a,t,tau]-s[b,t,tau]) for any tau ]
    closure_score[a] = mean over t of min_tau s[a,t,tau]   # worst-case over twins
report closure_score and rank_inv as first-class benchmark outputs
report gate acceptance rate, inter-solution agreement distribution, and human-validated gate precision/recall
```

**Why this design.** We chose *paired semantic-preserving twins over independently generated new tasks* because independently generated tasks confound substitution effects with task-difficulty variation, accepting the cost that twin construction requires a semantic-equivalence gate that can reject many candidate twins. We chose a *reweighting operator that preserves query support over a resampling operator that changes support* because support change would make the substitution a different task, accepting the cost that reweighting cannot probe generalization to genuinely unseen query types (a limitation we state explicitly). We chose *worst-case-over-twins (min) as the closure score over mean-over-twins* because a benchmark score should reflect the guarantee an agent provides, not its average luck, accepting the cost that a single brittle twin can dominate an agent's score. We chose a *binary oracle inherited unchanged from Search-Engine Bench over a new graded oracle* because changing the oracle would make results incomparable to the original benchmark and would reintroduce the very oracle-design problem we are auditing. This is not a variant of SetUpAgent's automated benchmark *generation*: SetUpAgent generates new fixed tasks to reduce distributional mismatch, whereas ORACLE-CLOSURE holds the task fixed and varies only the substitution operator, measuring a property (invariance) that generation cannot produce because generation has no paired-twin structure.

**Why this measures what we claim.** The rank-inversion rate measures *oracle closure under substitution* because it is computed on twins that a multi-solution semantic-equivalence gate (m=5 independent solutions plus spec-level constraint inventory) has certified to preserve requirement satisfaction; this assumption fails when the five solutions are not diverse enough to exercise different constraint paths (e.g., all five happen to meet the tighter latency constraint), in which case the gate accepts a genuinely different task and the rank inversion reflects a task change rather than oracle brittleness. The worst-case-over-twins score measures *substitution-invariant capability* because it reports the minimum success an agent achieves across all certified-equivalent instantiations of the same task; this assumption fails when the twin set is too small to cover the substitution space, in which case the score reflects capability on the sampled substitutions only. The gate's rejection rate and inter-solution agreement measure *twin validity* because they count candidates whose five reference solutions disagree or whose constraint inventory changes; this assumption fails when the reference solutions are themselves underspecified, in which case the rejection rate reflects reference-solution ambiguity rather than twin invalidity. The reweighting operator measures *distribution substitution* because it preserves query support; this assumption fails when the held-out set is small enough that reweighting produces high-variance estimates, in which case the measured inversion reflects sampling noise.

**(D) Variance and coverage assumptions.** For the reweighting operator (1b), we assume the held-out query set is large enough that reweighted success estimates have variance below the inversion threshold. We estimate this variance per task via bootstrap (B=1000 resamples of the held-out set) and discard any task whose reweighted-estimate standard deviation exceeds 0.1 (on the 0-1 success scale). We report the number of discarded tasks and the bootstrap variance distribution. For the twin set, we assume the three operators (requirement, distribution, budget) span the substitution space; we report coverage as the fraction of tasks for which at least one twin per operator is admitted by the gate.

## Contribution

(1) ORACLE-CLOSURE, an audit layer and twin-construction protocol that emits substitution-paired task variants with a semantic-equivalence gate, turning a fixed per-task oracle into a substitution-invariant capability score with a rank-inversion statistic as a first-class benchmark output. (2) The design principle that a coding-agent benchmark's validity claim is only as strong as its measured closure under requirement- and distribution-substitution, together with the empirical finding of how large rank inversions are across representative proprietary and open-weight agents on Search-Engine Bench. (3) A reusable twin-set and closure-report artifact released alongside the audit protocol so that other benchmarks (RSD-Bench, SWEE-Bench) can be retrofitted.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | Search-Engine Bench (47 tasks), stratified subset of 20 tasks spanning the three substitution operators | Realistic search-stack tasks with val/held-out split; subset size chosen via power analysis (see below) |
| Primary metric | Worst-case-over-twins closure score | Measures guaranteed capability, not average luck |
| Baseline | Raw Search-Engine Bench success | Tests whether substitution changes rankings at all |
| Baseline | SetUpAgent-style regenerated tasks | Tests generation vs. paired-substitution distinction |
| Baseline | Mean-over-twins score | Tests whether worst-case vs. mean matters |
| Ablation-of-ours | Ungated twins (no equivalence gate) | Tests whether the gate is what makes twins valid |
| Ablation-of-ours | Single-reference-solution gate (original gate) | Tests whether multi-solution agreement is load-bearing vs. single-solution flip |
| Gate validation | Human-annotated set of 50 twin pairs (expert semantic-equivalence judgments) | Measures gate precision/recall against expert labels |
| Agent set | 4 agents (2 proprietary, 2 open-weight) x 2 harnesses = 8 configurations | Pre-registered; power analysis shows 20 tasks x 3 twins x 8 agents detects rank inversion of magnitude 0.15 with 80% power at alpha=0.05 |

### Why this setup validates the claim

The central claim is that a benchmark score is only meaningful if it is *closed* under semantics-preserving substitution, and that ORACLE-CLOSURE measures this closure where existing benchmarks cannot. The raw Search-Engine Bench baseline tests the sub-claim that substitution actually destabilizes rankings: if agents' success vectors never change under certified-equivalent twins, then closure is trivially satisfied and the audit layer has nothing to measure. The SetUpAgent-style regenerated-task baseline tests the sub-claim that paired-twin structure is essential — generation produces new tasks whose difficulty varies independently, so any score change there is confounded with difficulty, whereas twin substitution holds the task fixed. The mean-over-twins baseline tests the sub-claim that the worst-case (guarantee) semantics is the right aggregation: if mean and min produce identical rankings, the guarantee framing adds nothing. The ungated ablation tests the sub-claim that the semantic-equivalence gate is load-bearing: without it, twins that genuinely alter requirements would inflate apparent oracle brittleness, so if the ungated variant shows the same inversion pattern as the gated one, the gate is doing no work and the measured inversions are task changes, not oracle failures. The single-reference-solution gate ablation tests the sub-claim that multi-solution agreement is necessary: if a single reference solution produces the same admitted twin set and inversion pattern as the m=5 gate, then the multi-solution certificate adds no information and the simpler gate suffices. The human-annotated validation set of 50 twin pairs measures gate precision and recall against expert semantic-equivalence judgments, directly testing whether the gate's certificate is valid. The primary metric — worst-case-over-twins closure score — is the right detector because the predicted effect is a *drop* concentrated on brittle agents, and only a min-aggregation surfaces brittleness that averages would mask. The stratified 20-task subset with pre-registered agent set and power analysis ensures the core claim is testable without the full 47-task x twin x agent grid.

### Expected outcome and causal chain

**vs. Raw Search-Engine Bench success** — On a case where an agent's solution hard-codes the public validation query distribution (e.g., a retrieval pipeline tuned to the visible query mix), the baseline reports high success because its single fixed instantiation matches that mix. Our method instead reweights the held-out queries within the same support, exposing that the agent's quality collapses when query mass shifts, because reweighting is a certified-equivalent substitution the agent never optimized against. We expect a noticeable rank inversion between agents whose raw scores are close but whose robustness to query reweighting differs, with parity on tasks whose solutions are distribution-agnostic.

**vs. SetUpAgent-style regenerated tasks** — On a case where an agent fails a regenerated task, the baseline attributes the failure to task difficulty because the new task has no paired counterpart, so difficulty and substitution effects are confounded. Our method instead holds the task fixed and varies only one operator at a time, so a success flip on a twin is attributable to that operator alone. We expect the regenerated-task baseline to show uniform score depression across all agents (difficulty shift) while our twin set shows *differential* inversion concentrated in agents that overfit a specific budget or paraphrase, giving a cleaner separation of brittleness from difficulty.

**vs. Mean-over-twins score** — On a case where an agent succeeds on two of three twins but fails badly on the budget-scaled twin, the mean baseline reports a moderate score that hides the failure, while our worst-case score reports the failure directly. This is because the mean treats a guarantee-violating instantiation as partial credit, whereas the min encodes the guarantee semantics we claim a benchmark score should carry. We expect the two aggregations to agree on robust agents and diverge sharply on agents with a single brittle operator, producing a rank change between the two orderings on the brittle subset only.

**vs. Ungated twins (ablation)** — On a case where a paraphrase drops an implicit latency constraint, the ungated variant accepts the twin as equivalent, so the agent's subsequent failure looks like oracle brittleness when it is actually a requirement change. Our gated method instead rejects that twin at construction time because the spec-level constraint inventory detects the dropped latency constraint and/or the five reference solutions disagree on pass/fail, so the surviving twin set contains only genuine substitutions. We expect the ungated variant to report inflated inversion rates and a lower closure score across the board, with the gap largest on tasks whose requirements contain implicit constraints, confirming the gate is load-bearing.

**vs. Single-reference-solution gate (ablation)** — On a case where a paraphrase drops an implicit latency constraint but the single reference solution happens to meet the tighter constraint anyway, the single-solution gate accepts the twin as equivalent, so the agent's failure on that twin is misattributed to oracle brittleness. Our multi-solution gate instead rejects that twin because the spec-level constraint inventory detects the dropped constraint and/or at least one of the five reference solutions flips pass/fail, so the surviving twin set contains only genuine substitutions. We expect the single-solution gate to admit more twins (higher acceptance rate) and to report inflated inversion rates relative to the multi-solution gate, with the gap largest on tasks whose requirements contain implicit constraints, confirming that multi-solution agreement is load-bearing.

### What would falsify this idea

The idea would be falsified if rank inversions under certified-equivalent twins were uniform across all agents and all substitution operators — i.e., if closure violations tracked task identity rather than agent identity — because then the audit layer would be measuring task fragility, not agent brittleness, and the worst-case closure score would carry no information beyond the raw benchmark. A second falsifying pattern: if the ungated ablation produced the same inversion pattern as the gated method, or if the single-reference-solution gate produced the same admitted twin set and inversion pattern as the multi-solution gate, then the semantic-equivalence gate would be doing no work and the claimed measurement target would not exist.

## References

1. Can Coding Agents Build Search Engines?
