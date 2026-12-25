# Transactional Shared Memory with Task-Consistent Serialization for Persistent Multi-Agent Organizations

## Motivation

Persistent multi-agent organizations—such as the four-module architecture in Organizational AGI—maintain shared memory across sessions, but the abstract introduces that module without a compositional correctness condition for concurrent writes. Planning and coordination frameworks inherit a single-authority serialization assumption: Agent-Oriented Planning centralizes decomposition and adjustment in a meta-agent feedback loop, and MetaAgent lets a finite-state-machine controller decide agent actions and state transitions, so neither defines an invariant under which concurrent edits to shared organizational state preserve task-level consistency. Structurally, this fails because task consistency is a global property of the composed writes, while each agent can only validate its own local precondition; without a shared serialization order and a task-level invariant, interleaved writes can each be locally valid yet jointly violate the task.

## Key Insight

Task-level consistency is preserved exactly when every committed transaction carries a precondition that is checked against the same linearization order and every task-scoped invariant is a function of the serialized write set, so a write that would break the invariant is rejected at commit rather than repaired afterward.

## Method

## TSM-Org: Transactional Shared Memory for Persistent Agent Organizations

**(A) What it is.** TSM-Org is a serializable transaction layer placed inside the shared-memory module of a persistent multi-agent organization. Its inputs are agent-proposed memory operations (reads and writes tagged with the task ID, the agent's declared local precondition, and the intended post-state), and its outputs are either a committed transaction appended to a single global serialization log or an explicit rejection carrying the conflicting transaction ID and the violated invariant clause.

**Load-bearing assumption (stated explicitly).** TSM-Org assumes that every task-level consistency requirement of the organization can be written as a static predicate over the task's declared memory slice, so that satisfying all declared clauses on the serialized post-state is equivalent to a task-consistent state. This assumption is not taken on faith: it is audited by the clause-calibration step in Phase 3b and by the uncovered-state escape hatch in Phase 3c, and the audit result is reported as a measured coverage rate rather than asserted.

**(B) How it works.**

```pseudocode
# Shared state: append-only log L of committed transactions; per-task invariant set I_t
# Each transaction tx = (tx_id, agent, task_id, reads R, writes W, precond P, postcond Q)
# Each clause c in I_t = (clause_id, predicate over the task's memory slice, declaration_order)
# Clause provenance: declared at task creation, or discovered (see Phase 3b)

PHASE 1 - LOCAL PREPARE (agent side)
  agent reads snapshot at version v, computes W and postcondition Q
  agent asserts P holds on snapshot v          # local precondition
  agent submits tx with (task_id, v, R, W, P, Q)

PHASE 2 - SERIALIZE (single sequencer, optimistic)
  assign tx a candidate position k = len(L)
  re-read every address in R at version k
  if any value in R changed since v:  ABORT(tx, reason=read_conflict, conflicting_tx)
  else:  ACCEPT into candidate batch B at position k

PHASE 3 - COMPOSE AND CHECK TASK INVARIANT
  for each task_id appearing in B:
      S_after = apply(L, B_task)             # deterministic replay of task's writes
      for each clause c in I_task (in declaration_order):
          if not c(S_after):  ABORT(all tx in B_task that touch c, reason=invariant_violation)
  # Invariant clauses are declared per task as predicates over the task's memory slice,
  # e.g. 'sum(budget_alloc) <= budget_total', 'no agent holds two exclusive leases',
  # 'plan_version is monotone non-decreasing'.

PHASE 3b - CLAUSE CALIBRATION (completeness audit of the load-bearing assumption)
  # Runs offline before a clause set is trusted, and again whenever the adaptation
  # log accumulates 50 new rejection records for a task.
  # Held-out calibration set: 256 known joint-violation cases per task (concurrent
  # write sets that are individually valid but jointly violate the task requirement),
  # disjoint from the evaluation suite.
  # For each candidate clause c (declared or discovered):
  #   coverage(c) = fraction of calibration cases where c(S_after) is false
  #   false_positive(c) = fraction of calibration cases where c(S_after) is false
  #                       but the case is known to be task-consistent
  # A clause is TRUSTED iff coverage(c) >= 0.95 and false_positive(c) <= 0.05.
  # Candidate clauses are derived from the adaptation log: for each rejection record
  # (task_id, clause, conflicting_tx), the write set of conflicting_tx and the
  # post-state of the aborted batch are replayed, and the smallest predicate over
  # the task slice that separates the violating post-state from the committed
  # prefix is proposed as a candidate clause.
  # Report per task: clause_coverage = fraction of the 256 calibration cases caught
  # by the trusted clause set. This number is the measured completeness of I_task.

PHASE 3c - UNCOVERED-STATE ESCAPE HATCH
  # Before Phase 3, check whether every address in W is covered by at least one
  # trusted clause in I_task (i.e., appears in the clause's declared slice).
  # If any address in W is uncovered:
  #   route tx to the single-authority check: the organization's meta-agent
  #   (or FSM controller, if the organization uses one) decides accept/reject.
  #   Record the decision in the adaptation log with reason=uncovered_state.
  # This is the runtime fallback for the case where the static predicate set is
  # incomplete; it does not replace Phase 3, it bounds the exposure.

PHASE 4 - CONFLICT RESOLUTION (deterministic, no retry loop)
  if B has multiple tx touching the same address or the same invariant clause:
      order them by (task_id, agent_priority, tx_id)   # fixed total order
      replay in that order; abort the first tx whose P or Q fails on the replayed state
      keep the remainder; re-check I_task on the surviving set

PHASE 5 - COMMIT
  append surviving B to L atomically at position k
  return COMMITTED(tx_id, k) or REJECTED(tx_id, clause, conflicting_tx)

PHASE 6 - FEEDBACK TO ORGANIZATION
  rejection record (task_id, clause, conflicting_tx, reason) is written to the
  organization's adaptation log so role/rule updates can see which invariants bind;
  records with reason=uncovered_state and reason=invariant_violation feed Phase 3b.
```

The layer is invoked by any agent in the organization (meta-agent, worker, or FSM-controlled agent) before its write becomes visible; reads outside a transaction see only committed prefixes of `L`.

**(C) Why this design.** We chose optimistic validation with a single sequencer over pessimistic per-address locking because organizational tasks touch overlapping memory slices only intermittently, so locking would serialize agents that never conflict, accepting the cost that conflicting transactions are aborted and must be resubmitted by the agent. We chose a deterministic total order `(task_id, agent_priority, tx_id)` for conflict resolution over letting agents negotiate or retry until success because a fixed order makes the committed log reproducible and prevents livelock, accepting the cost that a low-priority agent may be repeatedly aborted on hot addresses. We chose to check task-level invariant clauses on the composed post-state over checking each write in isolation because the motivating failure is precisely that individually valid writes jointly violate consistency, accepting the cost that invariant evaluation requires replaying the task's write set. We chose explicit rejection with a structured conflict record over silent last-writer-wins because the organization's adaptation loop needs to learn which rules bind, accepting the cost of extra bookkeeping. We chose to audit the clause set against a held-out calibration set and to escalate uncovered writes to a single authority rather than assume the clause set is complete, because the load-bearing assumption is that the declared predicates capture every task-level requirement, and that assumption is exactly what the audit measures; the cost is 256 calibration cases per task and an escalation path for writes outside the declared slice. A domain expert would not describe this as a variant of Agent-Oriented Planning's meta-agent feedback loop or MetaAgent's FSM controller: those serialize work by routing it through a single authority that decides what happens next, whereas TSM-Org leaves concurrent agents free to propose writes and enforces a compositional invariant on the serialized result, so the single authority is replaced by a checkable predicate over the write set rather than a scheduler — with the single authority retained only as the Phase 3c fallback for state the predicate set does not cover.

**(D) Why it measures what we claim.** The commit position `k` and the replay of `B_task` measure serializability because the assumption that all reads in `R` are re-validated at `k` makes the accepted transaction equivalent to one executed atomically at `k`; this assumption fails when an agent's precondition `P` depends on state outside `R` (an unrecorded read), in which case the check reflects a stale local view rather than the serialized state. The invariant-clause evaluation `c(S_after)` measures task-level consistency because the assumption that `I_task` is a complete predicate over the task's memory slice makes satisfaction of all clauses equivalent to a task-consistent state; this assumption fails when a consistency requirement is not expressible as a predicate over the memory slice (e.g., it depends on an external side effect), in which case the check reflects only the declared slice — which is why `clause_coverage` on the 256-case calibration set is reported as the measured completeness of `I_task`, and why writes to uncovered addresses are routed to Phase 3c instead of being silently accepted. The rejection record `(clause, conflicting_tx)` measures the binding constraint on the organization because the assumption that aborts are caused by the first failing clause in the fixed order makes the recorded clause the operative conflict; this assumption fails when multiple clauses fail simultaneously, in which case the record reflects the first clause in declaration order rather than the sole cause.

**(E) Hyperparameters.** Validation is optimistic with zero waiting; the total order is `(task_id, agent_priority, tx_id)`; invariant clauses are declared per task at task creation; abort budget per agent per task is capped at 3 resubmissions before escalation to the organization's adaptation log; clause calibration uses 256 held-out joint-violation cases per task, a trust threshold of coverage >= 0.95 and false-positive <= 0.05, and re-calibration every 50 new rejection records per task; the Phase 3c escape hatch triggers on any write address not covered by a trusted clause.

## Contribution

(1) TSM-Org, a serializable shared-memory transaction layer for persistent multi-agent organizations that composes agent-local preconditions into a task-level invariant checked at commit and returns explicit rejections with structured conflict records. (2) A design principle for organizational shared memory: task consistency is enforced as a predicate over the serialized write set under a fixed total order, replacing single-authority serialization with a checkable compositional invariant. (3) A conflict-record format that exposes binding invariants to the organization's adaptation loop.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Concurrent shared-memory task suite: 40 tasks, each with 4–8 agents, 20–60 concurrent transactions per task, and a declared invariant set `I_task`; 256 held-out calibration cases per task for Phase 3b | Overlapping writes and task-level invariants are the target regime |
| Primary metric | Joint-invariant violation rate: fraction of task episodes whose committed log `L` ends in a state where a declared clause `c(S_after)` is false | Directly measures the compositional consistency claim |
| Secondary metric | `clause_coverage`: fraction of the 256 held-out joint-violation cases caught by the trusted clause set, reported per task | Measures the completeness assumption rather than asserting it |
| Secondary metric | Stale-view commit rate and share of rejections carrying a usable clause ID | Separates serializability failures from consistency failures |
| Baseline 1 | Last-writer-wins shared memory | Tests whether silent overwrites cause joint violations |
| Baseline 2 | Per-address pessimistic locking | Tests whether locking without invariant checks suffices |
| Baseline 3 | Meta-agent serialized routing | Tests whether a single scheduler authority is needed |
| Baseline 4 | Generic serializable transaction processing (read-set re-validation at commit, no task-invariant clause check) | Tests whether generic serializability alone suffices |
| Ablation-of-ours | TSM-Org without invariant-clause check | Isolates the compositional invariant mechanism |
| Ablation-of-ours | TSM-Org without Phase 3b calibration and Phase 3c escape hatch | Isolates the completeness-audit contribution |

### Why this setup validates the claim

The central claim is that compositional task constraints can be enforced by a checkable predicate over a serialized write set, rather than by routing all work through a single scheduling authority. The task suite must therefore contain concurrent agents whose individually valid writes jointly violate a declared task invariant; without such cases the claim is untestable, so each of the 40 tasks is constructed with at least 8 such joint-violation cases among its 20–60 transactions. Last-writer-wins tests whether silent overwrites are the failure source, pessimistic locking tests whether per-address exclusion alone prevents joint violations, meta-agent routing tests whether a single scheduler is the necessary mechanism, and generic serializable transaction processing tests whether serializability without task-aware predicates already suffices — the case where generic serializability fails but task-consistent serialization succeeds is the direct evidence for the task-aware conflict model. The ablation removes only the invariant-clause check, so any remaining gap is attributable to composition rather than to serialization; the second ablation removes the calibration and escape hatch, so any gap there is attributable to the completeness audit rather than to the predicate check itself. Joint-invariant violation rate is the right primary metric because it is the observable the mechanism is designed to drive down, and it separates serializability failures from consistency failures. `clause_coverage` is reported alongside it because the load-bearing assumption is that `I_task` is complete; if coverage is below 0.95 on a task, that task's violation rate is reported separately as an uncovered-state result rather than pooled.

### Expected outcome and causal chain

**vs. Last-writer-wins shared memory** — On a case where two agents each write a budget allocation that is individually within bounds but jointly exceed the total, the baseline commits both writes silently because it has no predicate over the composed post-state. Our method replays the task write set, evaluates the budget clause, and rejects the later transaction with the violated clause and conflicting transaction ID. We expect a large gap on invariant-violating subsets and parity on non-overlapping subsets.

**vs. Per-address pessimistic locking** — On a case where two agents write disjoint addresses that together violate a task invariant, the baseline grants both locks because no address conflicts, so the joint violation passes unnoticed. Our method serializes the batch and checks the composed post-state, catching the violation that locking cannot see. We expect the gap to concentrate on disjoint-write invariant cases, with near-parity where violations are address-local.

**vs. Meta-agent serialized routing** — On a case where a worker's write depends on a precondition over state outside its read set, the baseline's single scheduler still commits because routing is not validation, so the stale view propagates. Our method re-validates reads at the commit position and rejects the transaction with an explicit conflict record. We expect fewer stale-view commits and a higher share of rejections carrying a usable clause identifier.

**vs. Generic serializable transaction processing** — On a case where two transactions touch disjoint read and write sets, so both are serializable in the generic sense, but their composed writes violate a task clause, the baseline commits both because it checks only read-set conflicts. Our method evaluates `c(S_after)` on the composed post-state and rejects the later transaction. We expect the gap to concentrate on disjoint-write invariant cases and to be near zero on cases where the violation is also a read-write conflict, which is the evidence that task-aware serialization is doing work beyond generic serializability.

**vs. TSM-Org without invariant-clause check (ablation)** — Removing Phase 3 leaves read-set re-validation and the deterministic total order intact, so serializability failures are still caught but composed-post-state violations are not. We expect the ablation to match our method on read-conflict cases and to show a violation rate close to generic serializable transaction processing on disjoint-write invariant cases, isolating the compositional predicate as the source of the gap.

**vs. TSM-Org without calibration and escape hatch (ablation)** — Removing Phase 3b and Phase 3c leaves the declared clause set unchecked for completeness and leaves writes to uncovered addresses silently accepted. We expect this ablation to match our method on tasks where `clause_coverage` is at or above 0.95 and to show a higher violation rate on tasks where coverage is below 0.95, with the difference attributable to uncovered-state transactions that the escape hatch would have routed to the single authority.

### What would falsify this idea

If the joint-invariant violation rate is uniform across overlapping and non-overlapping subsets, or if removing the invariant-clause check produces no increase in violations, then the compositional predicate is not doing the work and the central claim is wrong. If `clause_coverage` on the 256-case calibration set is below 0.95 for most tasks and the escape hatch absorbs most transactions, then the static-predicate assumption is not met and the contribution reduces to the single-authority fallback rather than replacing it.

## References

1. Organizational AGI: From Autonomous Agents to Self-Evolving Organizations
