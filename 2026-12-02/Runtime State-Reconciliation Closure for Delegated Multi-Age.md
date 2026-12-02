# Runtime State-Reconciliation Closure for Delegated Multi-Agent Dialogue

## Motivation

Across multi-agent dialogue systems, delegated execution is treated as an external input rather than a first-class dialogue state: Sage-Interaction's frontend merely 'incorporates returned results into the ongoing conversation' after asynchronous backend completion, and MetaAgent's finite state machine fixes the state space at design time so runtime-created states cannot be admitted at all. Structurally, neither branch defines what it means for a backend-created state to be consistently merged into the live dialogue control loop, so the state space under delegation is not closed and the conversational state can diverge from the delegated-task state. This recurring closure gap — not any single system's local bug — is what the proposed reconciliation layer targets.

## Key Insight

If every backend-created state is admitted through a registry entry carrying a reconciliation precondition and merged by a closure operator whose postcondition is a commuting square between the dialogue transition and the delegated-task transition, then the dialogue state space remains closed under delegation by construction rather than by post-hoc repair.

## Method

## (A) What it is
**DELTA-RC** (Delegation-Enabled Layered Transition Admission with Reconciliation Closure) is a runtime layer wrapping a Sage-Interaction-style frontend dialogue controller. Its inputs are (i) the live dialogue state `s_t`, (ii) a stream of frontend dialogue events, and (iii) backend delegation callbacks carrying a task-state `q_k` and a claimed result payload. Its outputs are an admitted, reconciled dialogue state `s_{t+1}` plus a typed delegation-registry entry recording the closure witness.

**Load-bearing assumption (explicit):** The commuting-square obligation is checked on a declared symbolic abstraction `alpha` of the dialogue state, not on the raw stochastic LLM state. We assume that `alpha` is a deterministic projection from concrete dialogue state to a finite symbolic state (e.g., a tuple of named fields: `pending_delegations`, `beliefs`, `interrupt_flag`, `task_status`), and that the frontend transition `frontend.transition` is deterministic *on that abstraction* (i.e., `alpha(frontend.transition(s, e))` is a function of `alpha(s)` and `e`). This assumption fails when the frontend's sampling-based generation changes the symbolic fields in a way not captured by `alpha` (e.g., a user utterance that semantically contradicts a belief but does not update any tracked field). In that case the witness reflects closure of the symbolic skeleton only, not of the full dialogue state.

## (B) How it works
```pseudocode
# Abstraction map (declared once per frontend)
alpha: ConcreteState -> SymbolicState   # deterministic projection to named fields

# Registry entry schema (created at delegation time, t_del)
RegistryEntry = {
  did: str,                 # delegation id
  s_at_delegation: SymbolicState,   # alpha(s_t) at delegation time
  q_pending: TaskState,     # backend task state handle
  precond: Predicate,       # admission precondition over (s_at_delegation, q_pending)
  postcond: Predicate,      # reconciliation postcondition over (alpha(s_t), q_k)
  closure_rule: RuleId,     # named rule from the fixed closure-rule set
  alpha: AbstractionMap     # recorded abstraction map for witness checkability
}

# Closure-rule set (fixed, 6 rules; chosen by delegation KIND, not learned)
RULES = {
  INFORM_ONLY:     merge result as new belief; no dialogue-control change,
  REFINE_PENDING:  update q_pending fields; dialogue state unchanged,
  RESOLVE_AND_EMIT: add result as belief AND queue one emit event,
  RESOLVE_AND_INTERRUPT: add result as belief AND set interrupt flag,
  FAIL_SOFT:       add failure marker; keep task open with retry budget r=2,
  FAIL_HARD:       add failure marker; close task; emit apology template
}

# Main loop
for event in (dialogue_events + backend_callbacks):
    if event is DELEGATE(task_spec):
        did = new_id()
        entry = RegistryEntry(did, alpha(s_t), open_task(task_spec),
                              precond=check_precond(task_spec, alpha(s_t)),
                              postcond=check_postcond(task_spec),
                              closure_rule=rule_for(task_spec.kind),
                              alpha=alpha)
        registry.add(entry)                       # ADMISSION
        s_t = s_t.with_pending(did)               # first-class state

    elif event is BACKEND_DONE(did, q_k, payload):
        entry = registry[did]
        # 1. Admission check: precondition must hold in CURRENT symbolic state
        if not entry.precond(alpha(s_t), q_k):
            s_t = s_t.with_stale(did)             # quarantine, not merge
            continue
        # 2. Reconciliation: apply closure rule, then verify postcondition
        s_cand = entry.closure_rule.apply(s_t, q_k, payload)
        if not entry.postcond(alpha(s_cand), q_k):
            s_t = s_t.with_conflict(did)          # explicit conflict state
            continue
        # 3. Closure witness recorded; state admitted
        s_t = s_cand
        registry.close(did, witness=(entry, alpha(s_t), q_k))

    else:  # ordinary dialogue event
        s_t = frontend.transition(s_t, event)     # unchanged Sage frontend
        registry.revalidate(alpha(s_t))           # re-check open entries' preconds
```

*Diagram of the commuting-square obligation.* Each admitted callback must satisfy `alpha(frontend.transition(closure_rule(s_t, q_k), e)) == closure_rule(alpha(frontend.transition(s_t, e)), q_k)` for all dialogue events `e` between delegation and completion; the postcondition predicate is a decidable check on the recorded witness (including the recorded `alpha`), not a learned score. This is an alpha-commutation check, not an equality over the full concrete state.

**Concrete pre/postcondition pairs for two delegation kinds** (first-order formulas over named symbolic fields):

| Delegation kind | Precondition `precond(alpha(s), q)` | Postcondition `postcond(alpha(s'), q)` |
| --- | --- | --- |
| Travel planning | `q.destination == s.beliefs.destination` AND `q.status == 'pending'` | `s'.beliefs.destination == q.destination` AND `s'.pending_delegations` does not contain `q.did` |
| Scientific calculation | `q.expression` is well-formed AND `s.beliefs` contains all variables in `q.expression` | `s'.beliefs.result == q.result` AND `s'.task_status[q.did] == 'closed'` |

## (C) Why this design
We chose a **fixed six-rule closure set keyed by delegation kind** over a learned reconciliation policy because the reconciliation must be auditable and the rule set is small enough to enumerate exhaustively, accepting the cost that unseen delegation kinds fall back to FAIL_SOFT and lose expressiveness. We chose a **registry with per-entry preconditions re-validated on every dialogue event** over a single global merge at callback time because the dialogue state may have drifted between delegation and completion (the exact failure Sage-Interaction's 'incorporate returned results' step leaves unaddressed), accepting the cost of O(|open delegations|) revalidation per event. We chose **quarantine/conflict states as first-class dialogue states** over silent dropping or silent merging because silent handling is precisely what makes the closure property unverifiable, accepting the cost of extra dialogue states the frontend must render. A domain expert would not describe this as a variant of MetaAgent's FSM auto-design or of standard tool-router/controller patterns (e.g., a ReAct-style router or a Toolformer-style selector): those either fix the state space at design time or decide *which* module to call, whereas DELTA-RC specifies *how a runtime-created state is admitted and merged* and makes that merge checkable by a postcondition on a recorded witness.

## (D) Why it measures what we claim
`precond(alpha(s_t), q_k)` measures **admission safety** because we assume the delegation kind determines a small, enumerable set of state predicates under which a result is meaningful; this assumption fails when the backend returns a result whose relevance depends on dialogue content not captured in the predicate (e.g., a user changed destination mid-task), in which case the precondition reflects only syntactic state compatibility, not semantic relevance. `postcond(alpha(s_cand), q_k)` measures **reconciliation consistency** because we assume the alpha-commutation obligation on the recorded witness is equivalent to 'dialogue state and delegated-task state agree'; this assumption fails when the frontend transition is non-deterministic (e.g., sampling-based generation), in which case the postcondition reflects agreement on the deterministic symbolic skeleton only. `closure_rule` selection by delegation kind measures **closure coverage** because we assume the six kinds partition realistic delegations; this assumption fails for compound delegations that straddle two kinds, in which case the rule reflects the dominant kind and under-reports coverage. **Missing equivalence:** closure-witness validity rate measures dialogue-state consistency only under the assumption that the deterministic symbolic skeleton is a sufficient proxy for semantic agreement; this fails when sampling-based frontend transitions produce a valid witness alongside an inconsistent utterance (e.g., the symbolic belief is updated but the generated response contradicts it), in which case the metric reflects skeleton-level closure, not semantic consistency.

## Contribution

['A runtime delegation-state registry and reconciliation-closure operator (DELTA-RC) that admits backend-created states into a live dialogue control loop as first-class states, with an explicit postcondition and recorded closure witness per admission.', 'A fixed six-rule closure set keyed by delegation kind, with quarantine and conflict as first-class dialogue states, giving an auditable and exhaustively enumerable reconciliation surface rather than a learned merge policy.', "A design principle — reconciliation closure as a checkable postcondition on a commuting square between dialogue transitions and delegated-task transitions — that converts the previously implicit 'incorporate returned results' step into an explicit, testable contract."]

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Sage-Interaction agentic delegation scenarios | Realistic long-running delegations from the same frontend family |
| Dataset (fallback) | Synthetic drift/multi-open/unseen-kind subsets built by scripted mid-delegation user turns over MultiWOZ | Public corpus, no privileged Sage-Interaction access |
| Primary metric | Closure-witness validity rate (relative to declared alpha) | Directly measures admitted-and-reconciled merges, our central claim |
| Secondary metric | Human/LLM-judged dialogue-state consistency on drift subset | Independent check that skeleton closure implies semantic agreement |
| Baseline | Sage-Interaction incorporate-returned-results | Tests drift-blind silent merge failure mode |
| Baseline | ReAct-style tool router | Tests design-time-fixed state space against runtime admission |
| Baseline | MetaAgent FSM auto-design | Tests static FSM control against runtime-created state closure |
| Ablation-of-ours | DELTA-RC minus precondition revalidation | Isolates drift-detection contribution from closure machinery |
| Ablation-of-ours | DELTA-RC with alpha = identity (no abstraction) | Tests whether skeleton abstraction is necessary for witness validity |

### Why this setup validates the claim

The central claim is that runtime-created delegated states need explicit admission and reconciliation with a checkable closure witness, and that omitting this yields unverifiable or inconsistent dialogue state. The dataset supplies realistic long-running delegations where dialogue state drifts between delegation and callback, which is the exact condition under which the claim bites. The primary metric, closure-witness validity rate (computed against the declared abstraction `alpha`), is chosen because it is the one quantity that distinguishes a verified merge from a silent one: a system that silently merges cannot produce a valid witness, while a system that admits only when preconditions and postconditions hold produces one by construction. Because the witness is relative to `alpha`, we pair it with an independent human/LLM-judged consistency measure on the drift subset to test the missing equivalence that skeleton closure implies semantic agreement. The Sage-Interaction incorporate-results baseline tests the drift-blind sub-claim; the ReAct router tests the design-time-fixed-state-space sub-claim; MetaAgent tests the static-FSM sub-claim. The ablation removes precondition revalidation while keeping the registry and closure rules, so any gap between it and full DELTA-RC is attributable specifically to drift detection rather than to the mere presence of a registry. The identity-alpha ablation tests whether the symbolic abstraction is doing work or whether the witness is trivially satisfiable.

### Expected outcome and causal chain

**vs. Sage-Interaction incorporate-returned-results** — On a case where the user changes destination mid-delegation, the baseline produces a merged result that contradicts the current dialogue state because its incorporate step has no precondition over the drifted state. Our method instead quarantines the callback as stale because the recorded precondition fails in the current state, so we expect a concentrated gap on the drift subset and near-parity on the no-drift subset. The independent consistency judge should show the same gap, confirming that the witness gap corresponds to a semantic inconsistency.

**vs. ReAct-style tool router** — On a case where a delegation returns while a second delegation is still open, the baseline produces a routing decision that assumes a single fixed state space and cannot represent the pending second task, because its state space is fixed at design time. Our method instead admits the callback through the registry while the other entry remains open, so we expect higher witness validity on multi-open-delegation cases and parity on single-delegation cases.

**vs. MetaAgent FSM auto-design** — On a case where a delegation kind is unseen at design time, the baseline produces a control transition that does not cover the runtime-created state because its FSM was fixed before deployment. Our method instead falls back to FAIL_SOFT and records a failure marker rather than silently merging, so we expect fewer silent inconsistencies on unseen-kind cases, at the cost of more explicit failure states.

### What would falsify this idea

If the gain in closure-witness validity were uniform across the drift, multi-open-delegation, and unseen-kind subsets rather than concentrated where the predicted failure modes occur, the central claim that explicit admission and reconciliation is what fixes these cases would be wrong. Likewise, if the ablation minus precondition revalidation matched full DELTA-RC on the drift subset, drift detection would not be the operative mechanism; and if the identity-alpha ablation matched full DELTA-RC, the symbolic abstraction would not be necessary for witness validity.

## References

1. Sage-Interaction, an Omni Interaction Model with Agentic Task Delegation
