# Failure-Closure Wrappers: Treating Agent Substitution as a Verified Task-Automaton Transition

## Motivation

Existing modular multi-agent frameworks such as CAMEL expose plug-and-play agent interfaces and MetaAgent compiles orchestration into a finite-state machine, yet both define transitions only over successful agent actions, so a mid-execution allocation or invocation failure has no legal transition and is handled by out-of-band retries that leave the global task state unverified. The root cause is structural rather than incidental: agent invocation is treated as an atomic action with a single success successor, so the task automaton has no representation of partial local state, no declared ownership of the failed sub-task's obligations, and therefore no rule under which a fallback agent could be entered without violating global invariants.

## Key Insight

If every agent invocation is wrapped in a transactional contract that exports the failed sub-task's obligation set and a declared partial-state projection, then substitution becomes a legality question over a fixed finite set of pre/postcondition guards, and a fallback transition is admissible exactly when the failed agent's exported obligations are a subset of the fallback agent's declared capability contract and the global invariant predicate is preserved by the projection.

## Method

## What it is
**FCW (Failure-Closure Wrapper)** is an orchestration-layer wrapper for CAMEL-style modular agents that turns each agent invocation into a transactional step of a global task automaton. Its inputs are (i) a task automaton whose states carry a global invariant predicate `I(s)`, (ii) per-agent capability contracts `(Pre_a, Post_a, Cap_a)` where `Cap_a` is the set of sub-task obligation tags the agent can discharge, and (iii) a runtime trace of an invocation; its outputs are either a committed state transition `s -> s'` with `I(s')` checked, or a `SUBSTITUTE(failed_agent, fallback_agent, projection)` transition that is admitted only when the substitution guard holds, otherwise `ABORT` with a machine-readable obligation diff.

**Load-bearing assumption (stated explicitly).** FCW assumes agent capability contracts are *sound and compositional*: an agent's declared `Post_a`/`Cap_a` tags truthfully certify which obligations it discharged, and partial state can be projected onto residual obligation tags without losing cross-obligation dependencies that `I(s)` depends on. This assumption is not asserted silently — it is checked by the three audit procedures below (`verify_discharge`, `dependency_closure`, `check_subgraph_acyclic`), and every place it can fail is reported as a measurable audit outcome rather than hidden.

## How it works

```pseudocode
# ---- Static layer (compiled once per task automaton) ----
compile_contracts(agents, automaton):
    for a in agents:
        Pre[a]  = required input obligations      # set of tags
        Post[a] = guaranteed output obligations   # set of tags
        Cap[a]  = obligations a can discharge     # superset of Post[a]
        assert Post[a] subset Cap[a]              # contract-consistency check
    # Substitution adjacency: b may replace a on obligation set O iff
    #   O subset Cap[b]  AND  Post[b] superset Post[a]  AND  Pre[b] subset Pre[a]
    SubGraph[a] = { b : Pre[b] subset Pre[a] and Post[b] superset Post[a] }
    check_subgraph_acyclic(SubGraph)              # compile-time DAG check on tag lattice;
                                                  # mutually substitutable pairs (a<->b) rejected
    return Pre, Post, Cap, SubGraph

# ---- Runtime layer: one wrapped invocation ----
invoke_with_closure(a, sub_task, s, partial_state, budget):
    assert I(s) and sub_task.obligations subset Pre[a]        # entry guard
    txn = begin_transaction(s, partial_state)
    result = run_agent(a, sub_task, partial_state, budget)
    # Verified discharge: each obligation tag carries a machine-checkable predicate
    # (test / schema / verifier call) executed on result before commit.
    discharged = verify_discharge(a, result, sub_task.obligations)
    if result.status == SUCCESS and Post[a] subset discharged:
        s_prime = apply(result.delta, s)
        if I(s_prime): commit(txn); return COMMIT(s_prime)
        else: rollback(txn); return ABORT(invariant_violation=s_prime)
    # ---- failure is a first-class transition, not a retry ----
    O_fail   = sub_task.obligations \ discharged
    # Dependency closure: keep every state variable transitively read by residual
    # obligations, so proj is not lossy on the invariant surface.
    keep     = dependency_closure(O_fail, partial_state)
    proj     = project_partial_state(partial_state, keep=keep)
    candidates = [b for b in SubGraph[a] if O_fail subset Cap[b]]
    if candidates is empty: rollback(txn); return ABORT(obligation_diff=O_fail)
    b = argmin_{b in candidates} cost_estimate(b, O_fail)          # deterministic: fewest new obligations
    if not substitution_guard(a, b, O_fail, proj, s):
        rollback(txn); return ABORT(obligation_diff=O_fail)
    s_sub = s with ownership[O_fail] := b                          # legal automaton transition
    assert I(s_sub)                                                # invariant preserved by reassignment
    commit(txn)
    return SUBSTITUTE(a -> b, state=s_sub, projection=proj, residual=O_fail)

substitution_guard(a, b, O_fail, proj, s):
    return (O_fail subset Cap[b]
            and Pre[b] subset obligations(proj)
            and I(merge(s, proj))            # global invariant survives the projection
            and no_cycle(a, b, s.ownership)) # substitution graph is a DAG per episode

# ---- Audit procedures (operationalize the load-bearing assumption) ----
verify_discharge(a, result, obligations):
    # replaces self-reported Post check with externally evaluated postcondition
    return { o in obligations : predicate[o](result.output) == True }

dependency_closure(O_fail, partial_state):
    # transitive read-set of residual obligations; proj keeps this closed set
    return transitive_reads(O_fail, partial_state)

check_subgraph_acyclic(SubGraph):
    # compile-time check on obligation-tag lattice; rejects a<->b mutual pairs
    return is_acyclic(SubGraph)
```

A run is therefore a path in an automaton whose alphabet is `{COMMIT, SUBSTITUTE, ABORT}`; every edge carries the obligation set it transfers, and the invariant checker is evaluated on both endpoints of every edge. Substitution depth is bounded by the DAG property, so a pathological fallback chain terminates in `ABORT` rather than looping.

## Why this design

We chose to make the obligation set the currency of substitution rather than the agent identity, because identity-based fallback ("retry with agent B") cannot express that only part of a sub-task failed and would force discarding correct partial work; the cost is that every agent must declare `Cap`/`Pre`/`Post` tags, which is annotation burden the framework must amortize across tasks. We chose a static substitution graph computed at compile time over a runtime capability check, because a static graph makes the set of legal transitions auditable and lets the invariant checker be evaluated before any fallback agent is invoked; the cost is that dynamically discovered capabilities are not exploitable within an episode. We chose a transactional rollback-and-reproject model over checkpoint-and-resume, because reprojection keeps only obligations still owed and discards state owned by already-discharged obligations, which is what preserves `I` across the transition; the cost is that `project_partial_state` must be written per agent and can be lossy. This is not a variant of MetaAgent's FSM controller or CAMEL's modular interfaces: those define transitions over successful actions and would represent our `SUBSTITUTE` edge as an unmodeled exception, whereas FCW makes the failed agent's residual obligation set the label of a legal edge and gates it on an invariant predicate that MetaAgent's controller never evaluates.

## Why it measures what we claim

The computational quantity `O_fail = obligations \ discharged` measures residual task obligation because the obligation tags are the same objects that appear in `Pre`/`Post` contracts and in the automaton's state, so set difference is exactly the work still owed under the assumption that contracts are sound (an agent's `Post` is a true guarantee); this assumption fails when an agent silently discharges an obligation incorrectly, in which case `O_fail` under-counts residual work and substitution is skipped for work that is actually undone. The guard predicate `I(merge(s, proj))` measures global-invariant preservation across substitution because the automaton's invariant is defined over the same state surface that `proj` writes into, under the assumption that `project_partial_state` is a projection onto the obligation tags it keeps; this assumption fails when partial state carries cross-obligation dependencies (e.g., a variable written for a discharged obligation but read by a residual one), in which case the guard admits a substitution that later violates `I`. The DAG condition `no_cycle(a, b, s.ownership)` measures termination of failure closure because per-episode ownership reassignment is acyclic, under the assumption that the static `SubGraph` is acyclic on the obligations actually reachable; this assumption fails when two agents each cover the other's residual set, in which case the guard reflects only bounded depth rather than genuine closure. Each of these three assumptions is now audited explicitly (`verify_discharge`, `dependency_closure`, `check_subgraph_acyclic`), and the audit pass rate is reported alongside substitution errors.

## Contribution

(1) FCW, an orchestration-layer failure-closure wrapper that represents mid-execution agent failure as a verified automaton transition labeled by the failed agent's residual obligation set, with pre/postcondition guards and a rollback-or-reassign rule. (2) A design principle for modular agent frameworks: substitution legality is decidable from static capability contracts plus a runtime invariant predicate, so failure handling can be audited as a finite set of legal edges rather than as out-of-band retries. (3) An obligation-tag contract schema and a transactional partial-state projection interface that let CAMEL-style plug-and-play agents participate in verified substitution without changing their internal implementations.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | CAMEL benchmark suite, curated subset of 8–10 tasks with decomposable obligation structures | Broad multi-agent coverage matches framework scope |
| Dataset | AgentBench and GAIA (prevalence study only) | Tests whether failure prevalence generalizes beyond CAMEL |
| Primary metric | Task success under injected mid-task agent failure | Directly tests failure-closure claim |
| Secondary metric | Residual-obligation prevalence rate (fraction of injected failures with nonempty `O_fail`) | Quantifies how often the mechanism is exercised |
| Secondary metric | Audit pass rate for `verify_discharge`, `dependency_closure`, `check_subgraph_acyclic` | Operationalizes the load-bearing assumption |
| Secondary metric | Annotation time per task (minutes) | Bounds feasibility empirically |
| Baseline | MetaAgent FSM controller | Tests whether explicit failure edges matter |
| Baseline | AgentOriented Planning (AOP) | Tests meta-agent replanning vs. obligation transfer |
| Baseline | AgentPrune communication pipeline | Tests cost/robustness tradeoff baseline |
| Ablation-of-ours | FCW without invariant guard | Isolates contribution of `I(s')` checking |
| Ablation-of-ours | FCW with self-reported `Post` check (no `verify_discharge`) | Isolates contribution of verified discharge |
| Ablation-of-ours | FCW with lossy projection (no `dependency_closure`) | Isolates contribution of dependency-closed projection |

### Why this setup validates the claim

The central claim is that treating agent failure as a first-class labeled transition—carrying the residual obligation set and gated by a global invariant—recovers task completion that success-only controllers lose. CAMEL's benchmark suite is the right substrate because it spans text and practical tasks with modular agents, so injected failures hit genuinely different obligation structures rather than one synthetic template; we scope to 8–10 tasks with clearly decomposable obligation structures so that contract annotation is feasible and reported as annotation time per task. MetaAgent's FSM controller is the sharpest baseline: it also has explicit states, so any gap between it and FCW isolates the missing failure edge and invariant check rather than generic orchestration quality. AOP tests the alternative repair strategy—meta-agent replanning—so we can distinguish obligation-level substitution from whole-task re-decomposition. AgentPrune tests whether gains are merely a token-cost artifact. The ablations are the falsifiability levers: dropping the invariant guard, replacing verified discharge with self-reported `Post`, and replacing dependency-closed projection with a lossy projection each isolate one component of the load-bearing assumption. The prevalence study on CAMEL, AgentBench, and GAIA measures how often mid-task failures produce nonempty residual obligation sets and how often MetaAgent/AOP lose correct partial work, justifying significance beyond a single framework. Success under injected failure is the right primary metric because it directly measures whether residual work was closed, not proxy fluency.

### Expected outcome and causal chain

**vs. MetaAgent FSM controller** — On a case where an agent returns partial output—discharging two of three obligation tags before failing—the FSM controller has no edge labeled by the residual tag, so it either retries the same agent or halts the branch, discarding the two correct obligations. Our method computes `O_fail` as the set difference over *verified* discharge, projects partial state onto the dependency-closed residual tag set, and takes a legal `SUBSTITUTE` edge to a capability-matched agent. We expect a noticeable success gap concentrated on tasks with multi-obligation sub-tasks, with near-parity on single-obligation tasks where failure is all-or-nothing.

**vs. Agent-Oriented Planning (AOP)** — On a case where failure occurs after decomposition, AOP's meta-agent must re-plan the sub-task schedule, which re-invokes already-satisfied obligations and can violate cross-sub-task constraints it does not track as a predicate. Our method instead keeps discharged obligations fixed and transfers only the residual set, checking `I(merge(s, proj))` on the dependency-closed projection before committing. We expect FCW to show fewer redundant re-invocations and higher completion on tasks with tight inter-sub-task dependencies, while AOP remains competitive on loosely coupled tasks where re-planning is cheap.

**vs. AgentPrune communication pipeline** — On a case where a failed agent's message is pruned as redundant, AgentPrune loses the signal that an obligation is still owed, so downstream agents proceed on an incomplete state. Our method treats failure as a committed state transition carrying the obligation diff, so pruning cannot erase the residual label. We expect FCW to retain its success advantage under failure injection while AgentPrune's token savings shrink, indicating the gain is closure-driven rather than cost-driven.

**Ablation expectations** — FCW without the invariant guard should admit substitutions that later violate `I`, lowering success on tightly coupled tasks; FCW with self-reported `Post` should under-count `O_fail` when agents silently mis-discharge, lowering success relative to verified discharge; FCW with lossy projection should admit substitutions that break cross-obligation dependencies, lowering success relative to dependency-closed projection. Audit pass rates for `verify_discharge`, `dependency_closure`, and `check_subgraph_acyclic` are reported per task, with annotation time per task bounding feasibility.

### What would falsify this idea

If FCW's advantage over MetaAgent and AOP is uniform across single-obligation and multi-obligation tasks—rather than concentrated where partial failure leaves a nonempty residual set—then the obligation-diff mechanism is not what produces the effect. Likewise, if the no-invariant-guard, self-reported-`Post`, or lossy-projection ablations match full FCW, the corresponding component of the load-bearing assumption is not doing the claimed work.

## References

1. CAMEL Framework: A Comprehensive Framework for Scaling Agent Systems and Applications
