# Substitution-Closed Primitive Hierarchies for Mobile Manipulation with SLAM-Grounded Feasibility Oracles

## Motivation

Two-tier primitive hierarchies for mobile manipulation, exemplified by MobileRUA (arxiv:2612.14377), reduce M-LLM query cost by committing to goal-level primitives and relying on offline language priors for decomposition, but the primitive set is treated as total: when a goal-level call becomes infeasible mid-execution (stance unreachable in the egocentric reachability mask, or the target region inconsistent with the online TSDF-SLAM map), the framework has no formalized rule for substituting a motion-level primitive while preserving the decomposition invariant the offline prior assumed. Because the efficiency gain comes precisely from removing per-step re-validation, the hierarchy converts query savings into an unguarded liability whenever the world diverges from the prior's assumptions — a structural gap that recurs across query-reduction architectures (AC-DiT, OWMM-Agent) that also front-load reasoning and defer low-level validation.

## Key Insight

If the offline language prior's decomposition is encoded as a set of pre/post-condition invariants over TSDF-SLAM state, then motion-level primitives can be substituted for a failed goal-level call exactly when the substitute's invariant signature is a refinement of the failed call's signature, making the action set closed under failure without any M-LLM re-query.

## Method

**What it is.** We introduce SCPH (Substitution-Closed Primitive Hierarchy), a layer that sits between MobileRUA's goal-level primitive generator and its motion-level executor. Its inputs are (i) the current goal-level primitive call g with its associated decomposition invariant I_g extracted from the offline language prior, (ii) the live TSDF-SLAM map M and egocentric reachability mask R, and (iii) the motion-level primitive library P_motion with each p annotated by a pre/post-condition signature σ(p) = (Pre_p, Post_p, Eff_p). Its output is either a validated primitive call or a substituted motion-level primitive sequence whose composition preserves I_g.

**Signature language.** Signatures are conjunctions of literals drawn from a first-order fragment over three sorts: (a) TSDF occupancy predicates `occ(region, {free, occupied, unknown})` and `dist(region, region) ≤ d` for d ∈ {0.05, 0.10, 0.20} m; (b) reachability-mask predicates `reachable(stance, region)` and `stance_ok(stance)`; (c) grasp-state fluents `grasped(obj)`, `in_hand(obj)`, `contact(link, obj)`. Each literal is evaluated against the live (M, R, robot state) tuple by a deterministic checker with the following decision procedure: `REFINES(Post_p, I_g.post)` returns true iff every conjunct of I_g.post is entailed by Post_p under the TSDF semantics (checked by substituting the region/object constants and evaluating each literal; unknown regions evaluate to false); `IMPLIES(I_g.pre, Pre_p)` returns true iff every conjunct of Pre_p is entailed by I_g.pre. Both checks are O(|I_g| · |σ(p)|) literal evaluations, i.e., linear in signature size, and are run over the finite P_motion (|P_motion| = 14 primitives in MobileRUA's two-tier set: 6 motion-level, 8 goal-level).

**Load-bearing assumption (stated explicitly).** SCPH assumes that the offline language prior's goal-level decomposition can be faithfully encoded as a conjunction of TSDF-checkable pre/post-condition signatures, such that symbolic refinement over those signatures is a sound proxy for preserving the true decomposition contract. This assumption fails for invariants that are purely temporal or social (e.g., 'do not disturb the occupant', 'keep the object grasped during re-stance' when grasp is not in the signature fragment), in which case refinement checks pass while the true decomposition contract is violated. To make closure sound with respect to observed state rather than asserted signatures, every substituted chain is executed under a runtime invariant monitor (below); a monitor violation is treated as a substitution failure and escalates to the M-LLM, so the query-savings contribution survives even if the hand-annotated signatures are incomplete.

**How it works.**

```pseudocode
# Feasibility oracle over the live map
FEASIBLE(g, M, R):
    stance_ok  = exists s in STANCES(R): reachable(s, g.target_region, R)
    slam_ok    = M.query(g.target_region) != UNKNOWN and not M.contradicts(g.precondition)
    return stance_ok and slam_ok, (stance_ok, slam_ok)

# Substitution-closure rule
SUBSTITUTE(g, I_g, P_motion, M, R):
    candidates = [p for p in P_motion if REFINES(σ(p).Post, I_g.post)
                                       and IMPLIES(I_g.pre, σ(p).Pre)]
    # REFINES: Post_p entails I_g.post under TSDF semantics
    # IMPLIES: I_g.pre entails Pre_p  (substitute is applicable)
    chain = SHORTEST_COMPOSITION(candidates, I_g, max_depth=3)
    if chain is None: return ESCALATE_TO_MLLM(g)
    return chain

# Runtime invariant monitor (executed after each primitive in a substituted chain)
MONITOR(p, I_g, M, R, state):
    # re-verify the post-condition literals of I_g that are in the signature fragment
    for lit in I_g.post:
        if not EVAL(lit, M, R, state): return VIOLATION(lit)
    # re-verify grasp/contact fluents if present in I_g
    for lit in I_g.post where sort(lit) == grasp:
        if not EVAL(lit, state): return VIOLATION(lit)
    return OK

# Main loop (replaces per-step M-LLM re-validation)
for step in episode:
    g = current_goal_primitive_from_prior()
    ok, why = FEASIBLE(g, M, R)
    if ok:
        execute(g); continue
    chain = SUBSTITUTE(g, I_g, P_motion, M, R)
    if chain is None:
        # only here do we pay an M-LLM query
        g = M_LLM.replan(g, why); continue
    for p in chain:
        if not FEASIBLE(p, M, R): chain = None; break
        execute(p)
        if MONITOR(p, I_g, M, R, state) == VIOLATION:
            chain = None; break   # substitution failure -> escalate
    if chain is None: g = M_LLM.replan(g, why)
```

Hyperparameters: max composition depth = 3 (keeps substitution cheaper than an M-LLM query); TSDF resolution inherited from MobileRUA's SLAM (voxel size 0.02 m); reachability mask inherited from MobileRUA's spatial prompts; monitor check frequency = after every primitive in a substituted chain (not after goal-level primitives, which are already validated by FEASIBLE).

**Why this design.** We chose a signature-refinement rule over a learned substitution policy because the offline language prior already supplies the decomposition invariant I_g, so refinement is checkable symbolically rather than learned — accepting the cost that primitives must be hand-annotated with pre/post signatures, which is tractable for MobileRUA's finite two-tier set (14 primitives) but not for open-ended primitive libraries. We chose a shortest-composition search bounded at depth 3 over a single-primitive substitution because substitution must remain cheaper than the M-LLM query it replaces; a depth-1-only rule would miss the common case where the failed goal call decomposes into two motion primitives (e.g., re-stance then reach), while unbounded depth would erase the efficiency contract. We chose to gate substitution on the live TSDF-SLAM map rather than on the M-LLM's self-reported confidence because map-grounded feasibility is a geometric predicate, whereas LLM confidence for task correctness is known to be poorly calibrated (Kadavath et al.); accepting the cost that substitutions cannot fire on purely semantic failures the map cannot see. We added the runtime invariant monitor because the symbolic refinement gate is only as sound as the hand-annotated signatures, and the monitor makes closure sound with respect to observed state rather than asserted signatures; accepting the cost of one extra predicate evaluation per substituted primitive (negligible relative to an M-LLM query). A domain expert comparing this to Gorilla-style retrieval-based tool selection would note that SCPH does not retrieve the nearest primitive to a description — it computes a refinement relation between invariant signatures that retrieval has no access to, and it certifies closure of the action set under failure, which retrieval cannot.

**Why it measures what we claim.** The feasibility oracle's `stance_ok ∧ slam_ok` measures *executability of the goal-level call* because we assume the egocentric reachability mask and TSDF map are faithful to the physical scene within sensor noise; this assumption fails when SLAM drifts or the mask under-reports reachability behind occlusion, in which case the oracle reports false infeasibility and triggers unnecessary substitution. The refinement predicate `REFINES(σ(p).Post, I_g.post)` measures *preservation of the offline prior's decomposition invariant* because we assume the prior's invariant is exactly expressible in the TSDF-checkable signature fragment (no temporal, social, or grasp-dynamics conjuncts omitted); this assumption fails for invariants that are purely temporal or social (e.g., 'do not disturb the occupant'), in which case refinement checks pass while the true decomposition contract is violated — the runtime monitor catches violations of the conjuncts that are in the fragment, but cannot catch omitted conjuncts, so the monitor reduces but does not eliminate silent violations. The shortest-composition search measures *substitution closure* because we assume the motion library is rich enough that any feasible refinement has a witness within depth 3; this assumption fails on tasks requiring long re-stance sequences, in which case closure is reported as unavailable and the system escalates, reflecting library poverty rather than a genuine absence of a substitute.

## Contribution

(1) A substitution-closure rule over primitive pre/post-condition signatures that makes a two-tier mobile-manipulation primitive hierarchy closed under goal-level failure without per-step M-LLM re-query. (2) A design principle — invariant-carrying primitive annotations coupled to a TSDF-SLAM feasibility oracle — that converts query-reduction hierarchies from unguarded liabilities into contracts whose failure modes are certified or escalated. (3) An annotation protocol and substitution trace format for MobileRUA-style primitive sets that supports auditing which substitutions fired and which invariants were preserved.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | BEHAVIOR-1K 20-task subset (pre-registered; 10 tasks with cross-room search + bimanual manipulation, 10 single-room manipulation) | Cross-room tasks stress substitution loop; single-room tasks provide a parity control |
| Primary metric | Task success rate | Directly detects closure failures the method claims to prevent |
| Secondary metric | M-LLM query count per episode | Tests the efficiency contract |
| Secondary metric | Silent-violation rate (monitor-flagged vs. true contract violation on a 50-episode audit) | Tests the load-bearing assumption |
| Baseline | MobileRUA (GPT-6.2-sol) | Tests whether per-step M-LLM re-validation is the real bottleneck |
| Baseline | RoboHarness V2 | Tests whether symbolic substitution beats generic agent harness |
| Baseline | Codex / Astra 6.2 (secondary study, deferred) | Tests whether refinement closure beats retrieval-style tool selection |
| Ablation-of-ours | SCPH with depth-1 substitution only | Isolates the contribution of bounded multi-primitive composition |
| Ablation-of-ours | SCPH without runtime monitor | Isolates the contribution of the monitor to soundness |
| Ablation-of-ours | SCPH with a temporal invariant injected into 5 tasks | Measures silent-violation rate under the stated failure mode |

Annotation budget: 14 primitives × 2 annotators × 1.5 h = 42 annotator-hours; inter-annotator agreement on signatures reported as Cohen's κ over literal sets (target κ ≥ 0.7).

### Why this setup validates the claim

The central claim is that gating goal-level primitive execution on a map-grounded feasibility oracle plus a symbolically-checked substitution closure reduces the number of M-LLM replan queries while preserving task success, and that the gain concentrates on episodes where a goal-level primitive is infeasible under the live TSDF/reachability state. The 20-task BEHAVIOR-1K subset is the right dataset because its household tasks alternate cross-room search with bimanual manipulation, so infeasible goal calls (occluded reachability, drifted map regions, stale stances) occur naturally rather than being injected, while the 10 single-room tasks provide a parity control where no substitution should fire. MobileRUA as a baseline tests the sub-claim that per-step M-LLM re-validation is the efficiency bottleneck: if SCPH beats it on success while issuing far fewer M-LLM queries, the substitution layer is doing real work. RoboHarness V2 tests whether a generic agent harness already captures the same closure, and Codex/Astra (deferred to a secondary study) tests whether retrieval-style tool selection can match refinement-based substitution, which it should not because retrieval cannot see the invariant signature. The depth-1 ablation is the load-bearing control: it isolates whether the depth-3 composition bound, not merely the feasibility oracle, is responsible for the gain. The no-monitor ablation and the temporal-invariant injection directly test the load-bearing assumption: if the monitor reduces silent violations relative to no-monitor, the symbolic gate is incomplete as stated; if the temporal-invariant injection produces silent violations even with the monitor, the assumption is falsified for that conjunct class. Success rate is the right primary metric because the method's failure mode is escalation to the M-LLM, which either recovers the task (success, but with query cost) or does not (failure); a query-count metric alone would be gamed by never substituting, and success alone would hide the efficiency contract. Together the comparisons form a falsifiable test: success must rise relative to MobileRUA and the depth-1 ablation specifically on the infeasible-goal subset, not uniformly, and silent-violation rate must fall relative to no-monitor.

### Expected outcome and causal chain

**vs. MobileRUA (GPT-6.2-sol)** — On an episode where the goal primitive is 'grasp mug' but the egocentric reachability mask shows no feasible stance at the current pose and the TSDF map marks the mug region as behind an occluding cabinet, MobileRUA's per-step M-LLM re-validation must issue a fresh query, and because the M-LLM sees only local frames it frequently re-proposes the same stance or a semantically plausible but geometrically infeasible reach, consuming queries and sometimes failing. Our method instead fires the feasibility oracle, finds `stance_ok` false, and substitutes a two-primitive chain (re-stance, then reach) drawn from the signature-refined library without any M-LLM call; the runtime monitor re-verifies the target-region and grasp predicates after each primitive. We expect a visible success-rate gap concentrated on episodes containing at least one infeasible goal call, with near-parity on episodes whose goal calls are all feasible from the start, and a query-count reduction of at least 40% on the infeasible-goal subset.

**vs. RoboHarness V2** — On a task requiring a mid-episode stance change after the robot has moved rooms (e.g., carrying an object to a counter then needing to reorient), RoboHarness V2's generic harness re-derives the plan from scene context and has no notion of a decomposition invariant, so it can produce a locally reasonable but contract-violating sequence that drops the pre-condition that the object stay grasped during re-stance. Our method checks `IMPLIES(I_g.pre, σ(p).Pre)` and `REFINES(σ(p).Post, I_g.post)` on each candidate, rejecting chains that fail the invariant even when they look plausible to a language model, and the runtime monitor re-verifies the grasp fluent after each primitive. We expect a moderate success gap on multi-room, multi-stage tasks and parity on single-stage manipulation tasks where no re-stance is needed.

**vs. Codex / Astra 6.2 (secondary study)** — On a case where the failed goal call decomposes into two motion primitives that neither individually resembles the goal description (re-stance toward a doorway, then reach around a corner), a retrieval-based tool selector matches on description similarity and picks the single primitive closest to 'reach around corner,' which is inapplicable because its pre-condition requires a stance the robot does not hold. Our method never retrieves by description; it computes the refinement relation over pre/post signatures and composes the two-step chain that satisfies the invariant. We expect the gap to be largest on tasks whose correct substitute is a composition rather than a single primitive, and small on tasks where one primitive suffices. This comparison is deferred to a secondary study so the core closure claim is testable within the timeline.

**vs. SCPH depth-1 ablation** — On a case where no single motion primitive refines the goal invariant but a two-step chain does, the depth-1 ablation exhausts its candidate set, returns ESCALATE, and pays an M-LLM replan query that may or may not recover the task. Our depth-3 version finds the chain directly. We expect the full method to show higher success and fewer M-LLM queries than the ablation specifically on episodes whose resolution requires a multi-primitive composition, with the two matching on episodes resolvable by a single primitive.

**vs. SCPH without runtime monitor** — On a task where the hand-annotated signature omits a grasp-dynamics conjunct (e.g., 'object stays grasped during re-stance'), the no-monitor variant passes refinement and executes a chain that drops the object, producing a silent contract violation. The monitored variant re-verifies the grasp fluent after each primitive and escalates to the M-LLM on violation. We expect the monitor to reduce silent-violation rate on the 50-episode audit by at least 50% relative to no-monitor, with a small increase in M-LLM queries (bounded by the number of monitor violations).

**vs. SCPH with temporal invariant injected** — On 5 tasks where we inject a purely temporal invariant ('do not enter room B before room A is cleared'), the signature fragment cannot express the conjunct, so both monitored and unmonitored variants pass refinement while the true contract is violated. We expect this ablation to produce silent violations in both variants, quantifying the residual failure mode the monitor cannot catch and bounding the load-bearing assumption empirically.

### What would falsify this idea

If the success-rate gain over MobileRUA and over the depth-1 ablation is uniform across all 20 BEHAVIOR-1K tasks rather than concentrated on the subset containing infeasible goal calls or multi-primitive resolutions, then the substitution layer is not doing what we claim and the improvement must be attributed to something else. A second falsifier: if the monitored variant does not reduce silent-violation rate relative to no-monitor on the audit, the runtime monitor is not closing the signature-incompleteness gap and the load-bearing assumption is unsupported.

## References

1. MobileRUA: An Agent Framework for Household Mobile Manipulation
