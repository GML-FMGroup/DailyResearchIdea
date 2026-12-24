# Rate-Aware Intent Contracts for Embodied Agent Harnesses

## Motivation

Existing embodied-agent pipelines bind high-level deliberative intent to low-level control through ad hoc interfaces that assume planning and control advance in lockstep. Where Thought Meets the World: Anatomy of Embodied Agent Harnesses (arXiv:2612.33998) identifies grounding, continuity, and experience gaps in the harness but treats the planning-control boundary descriptively, so when an asynchronous planner issues a new intent while the controller is mid-execution of an older one, no mechanism detects or re-establishes the intended action-perception contract; the root cause is the absence of a temporal interface invariant that makes intent preservation an explicit, checkable obligation at every layer handoff rather than an implicit assumption of synchronous execution.

## Key Insight

Intent preservation across mismatched planning and control rates is a temporal refinement obligation—every control tick must be a bounded-latency, contract-consistent refinement of the currently active deliberative intent—and this obligation can be made checkable by attaching a timed interface contract with explicit carry, check, and re-establishment clauses to each layer handoff rather than relying on synchronized execution.

## Method

**What it is.** Rate-Aware Intent Contracts (RAIC) is a timed-interface specification and runtime monitor for embodied agent harnesses. Its inputs are a stream of deliberative intents from the planner (rate f_p), a stream of control commands from the controller (rate f_c), and the current action-perception state; its outputs are a per-tick contract verdict (satisfied / violated / re-established), a latched active-intent record, and a re-establishment request routed to the planner when a violation is detected.

**Load-bearing assumption (stated explicitly).** RAIC assumes that a per-intent allowed-action set plus a reachability predicate over the controller's realizable action set is a sufficient, checkable proxy for 'the action refines the planner's deliberative intent' at every control tick, so that a SATISFIED verdict certifies intent preservation rather than mere contract coverage. To keep this assumption checkable rather than implicit, the contract is not written by hand: the planner emits the admissible action set as part of the handoff, the monitor projects it onto the controller's realizable action set, and the monitor reports contract coverage (fraction of ticks where the contract is non-vacuous) alongside the verdicts so that under-specification is visible rather than silently rewarded.

**How it works.**

```pseudocode
# State held by the harness monitor
active_intent := None          # (intent_id, goal_predicate, deadline_ticks, allowed_action_set, issued_at)
intent_epoch   := 0
carry_buffer   := deque(maxlen=K)   # K = ceil(f_c / f_p) + 2
T_max          := 2.0 s             # max tolerated staleness; deadline_ticks = ceil(T_max * f_c)

# Planner side (rate f_p, asynchronous)
on new_deliberative_intent(I):
    I.deadline_ticks := ceil(T_max * f_c)
    I.allowed_action_set := contract_actions(I)   # emitted BY the planner as part of the handoff
    intent_epoch += 1
    emit IntentHandoff(epoch=intent_epoch, intent=I, issued_at=t_now)

# contract_actions(I): the planner emits the admissible action set as part of the handoff;
# the monitor then projects it onto the controller's realizable action set:
#   contract_actions(I) = { a in A_controller : a satisfies I.goal_predicate's preconditions }
# where A_controller is the controller's actually realizable action set (not a nominal one).

# Harness handoff monitor (runs every control tick, rate f_c)
on control_tick(t, state, action):
    # 1. CARRY: absorb any pending planner intent into the carry buffer
    for H in pending_handoffs():
        carry_buffer.append(H)
    # 2. CHECK: verify the action is a refinement of the active intent
    if active_intent is None or t - active_intent.issued_at > active_intent.deadline_ticks:
        verdict := VIOLATED_STALE
        request_reestablishment(active_intent)
    elif action not in active_intent.allowed_action_set(state):
        verdict := VIOLATED_CONTRACT
        request_reestablishment(active_intent)
    else:
        verdict := SATISFIED
    # 3. RE-ESTABLISH: promote the newest buffered intent that is contract-consistent
    for H in reversed(carry_buffer):
        if H.epoch > intent_epoch_of(active_intent) and contract_consistent(H.intent, state):
            active_intent := H.intent
            intent_epoch := H.epoch
            verdict := REESTABLISHED
            break
    log_tick(t, verdict, active_intent, action, contract_coverage(active_intent, state))
    return verdict

# Contract-consistency check (used in step 3 and by planner)
def contract_consistent(I, state):
    # intent is admissible iff its goal predicate is reachable within
    # deadline_ticks under the controller's realizable action set from state
    return reachable_within(I.goal_predicate, state, I.deadline_ticks)

# reachable_within(goal, state, budget_ticks): bounded-depth search over A_controller
# with depth limit = budget_ticks and a wall-clock time budget of 50 ms per call;
# returns True iff a goal-satisfying state is found within the depth/time budget.
```

The monitor is a timed automaton with three locations (CARRY, CHECK, RE-ESTABLISH) and a single clock; the invariant is that at every control tick either the emitted action lies in the active intent's allowed action set or a re-establishment request is outstanding. The carry buffer decouples planner and controller rates without blocking either side. Contract coverage is logged per tick as the fraction of the active intent's allowed-action set that is non-vacuous under the current state, so that a contract that admits every action is reported as coverage 1.0 with a warning rather than as a silent SATISFIED.

**Why this design.** We chose a timed-automaton monitor over a learned consistency classifier because intent preservation is a specification obligation, not a statistical regularity, and a classifier would silently absorb violations into its decision boundary, accepting the cost that the contract must be written per task family. We chose a bounded carry buffer of K = ceil(f_c/f_p)+2 over unbounded queuing because unbounded queues let stale intents accumulate and mask rate mismatch, accepting the cost that a planner slower than K control ticks will trigger explicit re-establishment rather than silent buffering. We chose re-establishment by promoting the newest contract-consistent buffered intent over restarting the planner from scratch because restarting discards deliberative progress and violates the continuity goal, accepting the cost that a promoted intent may be a partial refinement of the planner's latest intent. Unlike a synchronous planning-control loop, which forces the controller to wait on the planner and is what prior harness descriptions implicitly assume, RAIC keeps both rates independent and makes the interface obligation explicit; a domain expert would not describe RAIC as a variant of a synchronous pipeline because the invariant is enforced at the handoff, not by rate matching.

**Why it measures what we claim.** The per-tick verdict `SATISFIED`/`VIOLATED_STALE`/`VIOLATED_CONTRACT`/`REESTABLISHED` measures intent preservation because the timed-automaton invariant equates a satisfied tick with the action being a refinement of the active deliberative intent; this assumption fails when the contract's allowed-action set is under-specified (e.g., a goal predicate that admits actions the planner did not intend), in which case the verdict reflects contract coverage rather than true intent preservation — which is why contract coverage is logged alongside the verdict. The staleness clock `t - issued_at > deadline_ticks` measures temporal consistency between planning cycles and control ticks because it assumes the planner's intent remains valid for T_max seconds; this assumption fails when the environment changes faster than T_max (e.g., a moving obstacle invalidates the intent within one control tick), in which case the clock reflects nominal rather than actual validity. The carry-buffer promotion rule `contract_consistent(H.intent, state)` measures re-establishment fidelity because it assumes reachability within deadline_ticks is a sufficient proxy for the intent being re-establishable; this assumption fails when reachability holds only under an action set the controller cannot realize, in which case promotion reflects geometric rather than executable re-establishment — which is why reachability is evaluated over A_controller rather than a nominal action set.

## Contribution

(1) RAIC, a timed-interface contract formalism for embodied agent harnesses that makes intent preservation an explicit carry/check/re-establishment obligation at every planning-to-control handoff under mismatched rates. (2) A runtime monitor that operationalizes the contract as a three-location timed automaton with a bounded carry buffer and contract-consistency promotion rule, yielding per-tick verdicts and re-establishment requests. (3) A design principle: intent preservation across asynchronous planning and control is enforceable at the interface rather than by rate synchronization, which decouples planner and controller design.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | EmbodiedBench (low-level manipulation subset first; then all four environments) | Vision-driven tasks spanning planning and manipulation |
| Primary metric | Contract-consistent tick rate | Directly measures invariant enforcement per control tick |
| Secondary metric | Contract coverage (fraction of non-vacuous ticks) | Prevents gaming by under-specifying the contract |
| Secondary metric | Downstream task success, safety violations, recovery time | Checks whether verdicts track real outcomes |
| Baseline | Synchronous planning-control loop | Prior implicit harness assumption; no rate decoupling |
| Baseline | Unbounded intent queue | Tests whether buffering masks rate mismatch |
| Baseline | Learned consistency classifier | Tests specification obligation versus statistical regularity |
| Baseline | Standard timed-automaton monitor without carry-buffer promotion | Isolates the novel promotion component |
| Ablation-of-ours | RAIC without carry-buffer promotion | Isolates re-establishment contribution |
| Ablation-of-ours | RAIC with nominal (non-realizable) action set in reachability | Tests the realizable-action-set assumption |

### Why this setup validates the claim

The claim is that an explicit timed-interface contract, enforced at the handoff, preserves deliberative intent across asynchronous planner and controller rates better than either rate-matching or statistical checking. EmbodiedBench supplies the needed stress: tasks where planner cycles are slow relative to control ticks and where low-level manipulation invalidates intents quickly, which is exactly where the staleness and contract clauses should bite. The synchronous baseline tests the sub-claim that rate decoupling matters; the unbounded-queue baseline tests the sub-claim that bounded carry plus explicit re-establishment beats silent buffering; the learned classifier tests the sub-claim that a specification obligation cannot be replaced by a decision boundary; the standard timed-automaton monitor without promotion isolates the novel carry-buffer promotion rule from generic runtime monitoring. Contract-consistent tick rate is the right primary metric because the invariant is defined per control tick, so it detects exactly the violation events the method claims to eliminate, rather than aggregate task success that could hide intent drift behind lucky completions. Contract coverage is reported alongside it because the primary metric is tautologically maximized by loosening the contract; a method that reports high tick rate only at high coverage is not demonstrating intent preservation. Downstream task success, safety violations, and recovery time are reported to check that the verdicts are not merely internal bookkeeping. A unit-test suite of hand-labeled traces on 2–3 tasks verifies that the monitor's verdicts match ground-truth labels before any benchmark run.

### Expected outcome and causal chain

**vs. Synchronous planning-control loop** — On a case where the planner emits a new intent every several control ticks while the controller must act continuously, the synchronous baseline stalls the controller or executes the last intent without an explicit staleness check, producing actions that no longer refine any current deliberative intent. Our method instead keeps both rates independent, latches the active intent with a deadline, and flags staleness at the tick it occurs. We expect a clear gap concentrated on long-horizon, slow-planner subsets, with near parity on short tasks where planning and control rates nearly coincide; we also expect the synchronous baseline to show higher recovery time and more safety violations on the long-horizon subset.

**vs. Unbounded intent queue** — On a case where the planner falls behind by more than a few control ticks, the unbounded queue accumulates stale intents and the controller consumes them in order, masking the rate mismatch and emitting actions tied to superseded goals. Our method instead bounds the carry buffer to K = ceil(f_c/f_p)+2 and forces explicit re-establishment when the planner is slower than K ticks. We expect the baseline to show stale-intent violations that grow with planner lag, while our method converts those into visible re-establishment events and keeps contract-consistent ticks high.

**vs. Learned consistency classifier** — On a case where an action is admissible under the goal predicate but outside the planner's intended action set, the classifier absorbs the discrepancy into its decision boundary and labels the tick consistent, silently accepting a violation. Our method instead checks membership in the contract's allowed action set and emits VIOLATED_CONTRACT. We expect our method to surface violations the classifier misses, with the gap largest on under-specified-goal subsets and parity where contracts are tight; we report contract coverage for both so the comparison is not confounded by the contract being looser than the classifier's implicit boundary.

**vs. Standard timed-automaton monitor without carry-buffer promotion** — On a case where a new intent arrives while the controller is mid-execution, the standard monitor detects the handoff but has no promotion rule, so it either restarts the planner or waits for the next synchronous cycle. Our method promotes the newest contract-consistent buffered intent and emits REESTABLISHED. We expect the gap to appear specifically in re-establishment latency and in recovery time after a violation, with parity on ticks where no handoff occurs.

### What would falsify this idea

If the gain over the learned classifier is uniform across subsets rather than concentrated where contract under-specification occurs, or if re-establishment requests fire without reducing stale-tick violations, or if contract-consistent tick rate is high only when contract coverage is near 1.0 (i.e., the contract is vacuous), then the timed-automaton invariant is not doing the causal work claimed and the central claim is wrong.

## References

1. Where Thought Meets the World: Anatomy of Embodied Agent Harnesses
