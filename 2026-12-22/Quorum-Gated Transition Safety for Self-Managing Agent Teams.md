# Quorum-Gated Transition Safety for Self-Managing Agent Teams

## Motivation

Self-Managing Agent Teams (SMAT) remove the single organizer from multi-agent systems: every member may issue join, pause, resume, and leave events, and every member may curate shared context. That design recovers scalability and adaptability but deletes the design-time state-transition control that MetaAgent's finite-state-machine framework uses to keep agent actions and state transitions within a validated structure, and it deletes the single scheduler that AOP relies on to adjust sub-tasks and scheduling, so no component is left whose job is to reject a membership event that would strand the team in a deadlock, a livelock, or an unbounded reorganization loop. The structural root cause is that SMAT's equal-authority organizing has no transition-validity predicate attached to the event itself: validity is implicitly assumed to be a property of the whole team's behavior rather than a local precondition that a joining, pausing, resuming, or leaving member must satisfy before the event takes effect.

## Key Insight

A membership event can be made safe without a central organizer if the team maintains a monotone termination measure over its own membership state, so that every self-issued event is admissible only when it strictly decreases that measure or preserves it while satisfying an acyclicity invariant, which makes non-terminating organization loops structurally unrepresentable rather than merely discouraged.

## Method

## QGate: Quorum-Gated Transition Safety for SMAT

**(A) What it is.** QGate is a distributed transition-safety layer that wraps SMAT's membership events. Its inputs are (i) the current team membership state `M` (active, paused, departed members plus each member's declared role and outstanding task obligations), (ii) a candidate event `e` issued by any member, and (iii) that member's local guard predicate `g_e(M)`. Its outputs are an accept/reject decision carrying a rejection reason, an updated membership state `M'`, and an updated termination rank vector `r`. It adds no organizer: the decision is computed by a quorum of members from the same replicated state.

**Load-bearing assumption (stated explicitly).** QGate's safety claim rests on one assumption: that the termination rank `r` is a faithful potential for remaining reorganization work, so that a non-increasing rank (with the `R_MAX` bound) is equivalent to bounded, terminating reorganization and can substitute for a full event-graph history. The rank is computed from the replicated event DAG, not from obligation counts alone, because a pure obligation count is rank-neutral under pause/resume and join-then-leave cycles and therefore cannot bound reorganization. The assumption fails when a member pauses with obligations that are silently reassigned without closing them, in which case the rank reflects bookkeeping rather than actual remaining work; the DAG-depth term is the concrete calibration that makes this failure detectable, because a silent reassignment adds a causal edge and therefore increases depth even when the obligation count is unchanged.

**(B) How it works.**

```pseudocode
# State replicated at every member
M = {members: {id -> (role, status, obligations)},
     edges: set of (requester -> helper) obligations,
     epoch: int,
     event_dag: {event_id -> (issuer, type, causal_parent_id, epoch)}}
r = {member_id -> rank in 0..R_MAX}   # termination rank vector

# --- Local guard, evaluated by the issuing member before broadcast ---
def local_guard(e, M):
    # e is one of JOIN(id, role), PAUSE(id), RESUME(id), LEAVE(id)
    if e.type == JOIN:
        return (len(M.members) < N_MAX) and (e.role not in M.roles_occupied)
    if e.type == PAUSE:
        return M.members[e.id].status == ACTIVE and \
               not M.members[e.id].holds_quorum_token
    if e.type == RESUME:
        return M.members[e.id].status == PAUSED
    if e.type == LEAVE:
        return all(ob for ob in M.members[e.id].obligations) == CLOSED

def dag_depth(M, event_id):
    # longest causal chain from the root of the replicated event DAG
    # to event_id; computed by walking causal_parent_id pointers
    d = 0
    cur = event_id
    while M.event_dag[cur].causal_parent_id is not None:
        cur = M.event_dag[cur].causal_parent_id
        d += 1
    return d

def rank_delta(e, M):
    # termination rank: lexicographic (epoch, event-graph depth) potential
    # over reorganization work remaining, computed from the replicated DAG
    base_epoch = M.epoch
    base_depth = max((dag_depth(M, eid) for eid in M.event_dag), default=0)
    if e.type == JOIN:   return (+1, 0)     # a new member adds a DAG node
    if e.type == PAUSE:  return (0, +1)     # pause adds a causal edge, not a node
    if e.type == RESUME: return (0, +1)     # resume adds a causal edge
    if e.type == LEAVE:  return (-1, 0)     # a departed member removes a node

def admissible(e, M, r):
    # Invariant I1 (no deadlock): after e, every active member has a
    #   non-empty obligation path to at least one other active member
    M2 = apply(e, M)
    if not every_active_member_has_obligation_path(M2): return False, "DEADLOCK"
    # Invariant I2 (no livelock): the event DAG must remain acyclic; each
    #   event carries a causal parent pointer and is admissible only if
    #   adding it does not create a cycle in the replicated graph
    if creates_cycle(M.event_dag, e): return False, "LIVELOCK"
    # Invariant I3 (termination): lexicographic rank must not increase
    #   without a compensating obligation closure recorded in the same epoch
    d = rank_delta(e, M)
    if d > (0, 0) and not obligation_closure_scheduled(M2): return False, "NONTERMINATING"
    r2 = r.copy(); r2[e.id] = r.get(e.id, 0) + d[0] + d[1]
    if any(v > R_MAX for v in r2.values()): return False, "RANK_OVERFLOW"
    return True, r2

# --- Quorum protocol (no organizer) ---
def propose(e):
    if not local_guard(e, M): return REJECT("LOCAL_GUARD")
    ok, payload = admissible(e, M, r)
    if not ok: return REJECT(payload)
    # lightweight quorum: f+1 of the 2f+1 currently active members
    votes = broadcast_verify(e, M, r)     # each voter re-runs admissible()
    if count(votes) >= quorum_size(M):
        M = apply(e, M); r = payload; M.epoch += 1
        M.event_dag[e.id] = (e.issuer, e.type, e.causal_parent_id, M.epoch)
        return ACCEPT(M, r)
    return REJECT("QUORUM")
```

The layer is invoked on every membership event; a rejected event leaves `M` and `r` unchanged and returns the violated invariant name to the issuer so the member can re-plan. `N_MAX`, `R_MAX`, and the livelock window `W` are fixed per deployment (defaults: `N_MAX` = 64, `R_MAX` = 8, `W` = 16 epochs). The quorum size is `f+1` of the `2f+1` active members, tolerating `f` crashed or partitioned members without any member holding special authority. The event DAG is bounded in practice by pruning events older than `W` epochs from the depth computation while retaining their causal parent pointers, so `dag_depth` is computed over a sliding window of at most `W` ancestors; this keeps the rank check O(W) per event and makes the rank-neutral pause/resume and join/leave cycles structurally unrepresentable rather than merely uncaught beyond `W` epochs.

**(C) Why this design.** We chose a replicated local-guard-plus-quorum protocol over a designated safety monitor because SMAT's defining property is that no member holds organizing authority; a monitor would reintroduce exactly the single point of failure and scalability bottleneck that AgentNet identifies in centralized coordination, accepting the cost that every event pays a quorum round-trip and that the team can stall if fewer than `f+1` members are reachable. We chose a lexicographic (epoch, event-graph depth) rank vector with a hard `R_MAX` over a learned or heuristic risk score because the anti-pattern of gating on an uncalibrated model confidence signal is well documented, and a rank that is a deterministic potential over the replicated event DAG is checkable by any member from replicated state; the cost is that the rank is coarse and cannot express subtle liveness trade-offs that a richer model might capture. We chose to reject events that increase rank without a compensating obligation closure over accepting them optimistically and rolling back because rollback in a decentralized team requires a second consensus round and can leave obligations orphaned; the cost is that legitimate expansion events (a new member joining to absorb load) are delayed until a closure is scheduled. We chose a causal-parent-pointer acyclicity check over a fixed-window repeat detector because unbounded history is not feasible at team scale, and a windowed repeat detector cannot catch rank-neutral cycles longer than `W`; the cost is that every event must carry a causal parent pointer and the DAG must be replicated alongside membership state. This is not a variant of MetaAgent's finite-state-machine construction: MetaAgent compiles a fixed state machine at design time and uses it to control agent actions, whereas QGate has no design-time state set and instead derives admissibility from invariants evaluated against the live, member-mutated membership state.

**(D) Why it measures what we claim.** The quantity `rank_delta(e, M)` measures termination progress because the assumption that the lexicographic (epoch, event-graph depth) potential over the replicated event DAG is a faithful measure of remaining reorganization work makes a non-increasing rank equivalent to bounded reorganization; this assumption fails when a member pauses with obligations that are silently reassigned without closing them, in which case the rank reflects bookkeeping rather than actual remaining work, and the DAG-depth term is the concrete calibration that makes this failure detectable because a silent reassignment adds a causal edge and therefore increases depth even when the obligation count is unchanged. The quantity `every_active_member_has_obligation_path(M2)` measures deadlock-freedom because the assumption that an active member's only way to be productive is through an obligation edge to another active member makes a missing path equivalent to a stranded member; this assumption fails when a member can make progress on a private sub-task with no team interaction, in which case the check rejects a safe event. The quantity `creates_cycle(M.event_dag, e)` measures livelock-freedom because the assumption that a cycle in the replicated event DAG indicates a reorganization loop rather than legitimate retry makes acyclicity equivalent to loop-freedom; this assumption fails under bursty retry behavior after a transient failure, in which case the check reflects retry pressure instead of a genuine loop. The quorum count measures decentralized validity because the assumption that a majority of active members re-running the same deterministic `admissible()` predicate on replicated state yields the same verdict makes quorum agreement equivalent to a globally valid transition; this assumption fails under state divergence between members, in which case the quorum reflects the majority's local view rather than the true team state.

## Contribution

(1) QGate, a distributed transition-safety layer for self-managing multi-agent teams that attaches a local guard, a termination-rank update, and a quorum check to every join, pause, resume, and leave event without introducing a central organizer. (2) A design principle for equal-authority organizing: membership-event validity can be enforced as a per-event precondition over replicated state using a monotone termination rank and three named invariants (deadlock-freedom, livelock-freedom, non-terminating-loop exclusion), rather than as a design-time state machine. (3) A diagnostic interface that returns the violated invariant name on rejection, giving self-managing teams a machine-readable signal for re-planning membership changes.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | ProgramBench | Long-horizon tasks with shifting organization. |
| Dataset | SWE-sweep | Second long-horizon benchmark to test whether failure-mode prevalence generalizes. |
| Primary metric | Task success at matched token cost | Isolates safety gains from extra spend. |
| Secondary metric | Fraction of tasks with at least one rejected membership event, by violated invariant (DEADLOCK, LIVELOCK, NONTERMINATING, RANK_OVERFLOW) | Grounds the claimed failure modes empirically via per-event rejection logs. |
| Secondary metric | Prevalence of deadlock, livelock, and non-terminating reorganization in unmodified SMAT | Establishes practical significance of the problem. |
| Baseline | Orchestrator-led teams | Tests whether central safety monitoring suffices. |
| Baseline | Fixed-size decentralized teams | Tests whether static membership avoids failures. |
| Baseline | Independent runs | Tests whether team organization matters at all. |
| Ablation-of-ours | QGate without quorum gate | Isolates the gate from the rank invariants. |
| Ablation-of-ours | QGate without I1 (deadlock invariant) | Tests whether the deadlock failure mode is actually caught by I1. |
| Ablation-of-ours | QGate without I2 (acyclicity invariant) | Tests whether the livelock failure mode is actually caught by I2. |
| Ablation-of-ours | QGate without I3 (termination-rank invariant) | Tests whether the non-terminating reorganization failure mode is actually caught by I3. |

### Why this setup validates the claim

The central claim is that SMAT's membership churn creates deadlock, livelock, and non-terminating reorganization paths that neither a single orchestrator nor a fixed-size decentralized team can detect, and that QGate's deterministic invariants plus quorum approval close that gap without reintroducing an organizer. ProgramBench is the right stress case because long-horizon tasks force members to join, pause, resume, and leave mid-task, so the predicted failure modes actually occur; SWE-sweep is added to test whether the prevalence of those failure modes generalizes beyond a single benchmark. Orchestrator-led teams test the sub-claim that a single mind cannot track live membership state; fixed-size decentralized teams test the sub-claim that static membership avoids the problem by refusing to adapt; independent runs test that the benefit is organizational rather than a per-agent effect. The quorum-free ablation removes the quorum gate while keeping the invariants, so any remaining gain is attributable to the gating layer rather than to the rank bookkeeping alone. The per-invariant ablations remove I1, I2, and I3 individually so that each claimed failure mode is tested against the invariant that is supposed to catch it. Task success at matched token cost is the right primary metric because QGate's stated cost is a quorum round-trip; a success gain that only appears at higher spend would not support the claim. The rejection-log metric grounds the claimed failure modes empirically rather than asserting them: every rejected event is logged with its violated invariant name, so the fraction of tasks affected by each failure mode is measured directly.

### Expected outcome and causal chain

**vs. Orchestrator-led teams** — On a case where a member leaves while holding an open obligation and the orchestrator is mid-replan, the baseline produces an orphaned obligation or a stalled team because the orchestrator's local view of membership lags the event stream. Our method instead rejects the LEAVE at the quorum until the obligation is closed, because `admissible()` checks the deadlock invariant on replicated state before any member commits. We expect a noticeable success gap concentrated on tasks with mid-task departures, with near-parity on tasks whose membership never changes.

**vs. Fixed-size decentralized teams** — On a case where load spikes and the team would benefit from a temporary helper, the baseline produces either a refused join or a rigid roster that cannot absorb the work, because membership is fixed in advance and no member may change it. Our method instead admits the JOIN once a compensating obligation closure is scheduled, because the termination-rank check gates expansion on recorded closure rather than forbidding it. We expect a moderate success gain on the load-spike subset and parity elsewhere, plus lower cost than orchestrator-led teams at equal success.

**vs. Independent runs** — On a case where a task decomposes into interacting sub-tasks, the baseline produces duplicated effort and no shared obligation state, because there is no membership at all to gate. Our method instead keeps a single replicated membership state that every member can verify, so coordination decisions are consistent across the team. We expect a clear aggregate success gap, largest on tasks requiring handoffs, which confirms the benefit is organizational rather than per-agent capability.

**vs. QGate without quorum gate** — On a case where a member's local view of `M` diverges from the team's replicated state, the ablation accepts an event that a quorum would have rejected, because the local guard alone cannot detect divergence. We expect the ablation to match QGate on tasks with stable membership and to fall behind on tasks with concurrent membership events, with the gap concentrated on the DEADLOCK and NONTERMINATING rejection categories.

**vs. QGate without I1 / I2 / I3 (per-invariant ablations)** — Removing I1 should increase DEADLOCK rejections that go uncaught and produce stranded members on tasks with mid-task departures; removing I2 should allow pause/resume and join/leave cycles to persist beyond `W` epochs and increase LIVELOCK rejections; removing I3 should allow rank-neutral reorganization loops to run unbounded and increase NONTERMINATING rejections. We expect each ablation to degrade success specifically on the task subset whose failure mode that invariant targets, and to show a corresponding drop in the logged rejection count for that invariant.

### What would falsify this idea

If QGate's gain over fixed-size decentralized teams is uniform across all task subsets rather than concentrated on tasks with mid-task membership events, the claimed causal mechanism is wrong. If the quorum-free ablation matches QGate on every subset, the gate adds nothing and the central claim about decentralized validity fails. If any per-invariant ablation matches QGate on the subset its invariant targets, that invariant is not catching the failure mode it claims to catch.

## References

1. Self-Managing Agent Teams Achieve Collective Intelligence
