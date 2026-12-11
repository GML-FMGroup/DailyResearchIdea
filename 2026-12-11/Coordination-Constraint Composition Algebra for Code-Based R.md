# Coordination-Constraint Composition Algebra for Code-Based Robot Manipulation

## Motivation

Existing code-generating manipulation systems decompose long-horizon tasks into code fragments but provide no rule that guarantees coordination invariants survive composition. InstructFlow (E1) builds a hierarchical instruction graph and regenerates code on failure, yet its graph edges carry no typed coordination contract; HumanoidGen (E4) emits chains of spatial constraints for bimanual dexterous manipulation but never specifies how those chains compose when fragments are merged; PyRUA-Coder (E3) unifies EEF control and high-level function calls in one code surface but treats residual contextual annotations as per-line context, not as composable certificates. Structurally, each system's fragment boundary is semantic (subtask, constraint chain, line annotation) rather than algebraic, so cross-fragment invariants such as dual-arm relative pose constraints or mutual-exclusion zones are neither checked nor preserved at merge time.

## Key Insight

Coordination invariants form a commutative monoid under a typed composition operator with an explicit incompatibility witness, so any executable program assembled from certified fragments carries a machine-checkable certificate that its coordination constraints hold globally, not merely per fragment.

## Method

**What it is.** We introduce C3A (Coordination-Constraint Composition Algebra), a typed fragment algebra layered onto the PyRUA-Coder code representation. Its input is a set of code fragments, each annotated with a *coordination contract*: a set of typed invariants over shared state (dual-arm relative pose, mutual-exclusion zones, resource locks, temporal precedence). Its output is either a composed program plus a *coordination certificate* (a proof term recording how each invariant was discharged, together with the set of unmodeled invariant classes carried as open obligations), or a typed incompatibility witness naming the fragment pair and the violated invariant.

**Load-bearing assumption (stated explicitly).** C3A's static certificate is sound only under two conditions: (i) the shared-frame dependency graph of the fragments being composed is acyclic, and (ii) each fragment declares its error sources as independent of every other fragment it shares a frame with. When either condition fails, COMPOSE does not issue a closed certificate; instead it emits a *conditional certificate* whose residual obligations (dynamic contact, calibration drift, correlated frame error) are named and must be discharged by a runtime monitor before execution. The commutative-monoid claim is therefore conditional: COMPOSE is a commutative monoid on the sub-algebra of fragments satisfying (i) and (ii), and a partial operation with explicit residuals elsewhere.

**How it works.**

```pseudocode
# Fragment contract types
# Invariant kinds: REL_POSE(arm_pair, frame, tol), EXCL_ZONE(region, holders),
#                  LOCK(resource), PRECEDE(frag_a, frag_b)
# Residual classes: DYNAMIC_CONTACT, CALIB_DRIFT, CORRELATED_FRAME

function CERTIFY(fragment f) -> Contract:
    # static extraction from residual annotations + code AST
    invs = EXTRACT_INVARIANTS(f.annotations, f.ast)   # tol from annotation, default 1e-3 m
    deps = FRAME_DEPENDENCY_GRAPH(f.ast)              # edges: shared frame -> fragment ids
    indep = DECLARED_INDEPENDENT(f.annotations)       # bool per shared frame
    return Contract(f.id, invs, f.eef_trajectory, f.resource_set, deps, indep)

function COMPOSE(c1: Contract, c2: Contract) -> Contract | Witness:
    # 0. precondition: acyclic shared-frame dependency graph and declared independence
    if not ACYCLIC(c1.deps ∪ c2.deps) or not (c1.indep ∧ c2.indep):
        return CONDITIONAL_COMPOSE(c1, c2)   # emits open obligations, see below
    # 1. unify shared frames; fail if frame maps disagree
    sigma = UNIFY_FRAMES(c1, c2)
    if sigma is FAIL: return Witness(c1.id, c2.id, FRAME_MISMATCH)
    # 2. check invariant compatibility under sigma
    for i1 in c1.invs, i2 in c2.invs:
        if CONFLICTS(i1, i2, sigma):
            return Witness(c1.id, c2.id, (i1, i2), sigma)
    # 3. discharge: REL_POSE tolerances add linearly (worst-case);
    #    EXCL_ZONE holders must be disjoint; LOCK sets must be disjoint
    merged = DISCHARGE(c1.invs ∪ c2.invs, sigma)   # tol sum, set union
    if merged.tol > TOL_BUDGET:                     # TOL_BUDGET = 5e-3 m
        return Witness(c1.id, c2.id, TOLERANCE_OVERFLOW)
    # 4. associativity: COMPOSE is commutative-monoid under sigma on the acyclic-independent sub-algebra
    return Contract(c1.id ⊕ c2.id, merged.invs,
                    CONCAT_TRAJ(c1.traj, c2.traj, sigma),
                    c1.resources ∪ c2.resources,
                    c1.deps ∪ c2.deps, c1.indep ∧ c2.indep)

function CONDITIONAL_COMPOSE(c1: Contract, c2: Contract) -> Contract:
    # shared-frame graph cyclic or independence not declared: do not close the certificate
    merged = DISCHARGE(c1.invs ∪ c2.invs, UNIFY_FRAMES(c1, c2))
    residuals = {DYNAMIC_CONTACT, CALIB_DRIFT, CORRELATED_FRAME} ∩ UNMODELED(c1, c2)
    return Contract(c1.id ⊕ c2.id, merged.invs,
                    CONCAT_TRAJ(c1.traj, c2.traj, sigma),
                    c1.resources ∪ c2.resources,
                    c1.deps ∪ c2.deps, c1.indep ∧ c2.indep,
                    open_obligations=residuals)

function PLAN(fragments: list[Fragment]) -> Program | Witness:
    acc = fragments[0].contract
    for f in fragments[1:]:
        r = COMPOSE(acc, f.contract)
        if r is Witness: return r          # surface to planner for repair
        acc = r
    # runtime monitor discharges open obligations before execution
    if acc.open_obligations ≠ ∅:
        MONITOR_CHECK(acc.open_obligations, acc.traj)   # abort or flag if violated
    return Program(acc.traj, acc.certificate())
```

A residual annotation such as `# dual-arm: left@(x,y,z) right@(x',y',z') tol=2e-3` is parsed by `EXTRACT_INVARIANTS` into a `REL_POSE` term; the certificate is the derivation tree of `COMPOSE` applications, so the planner (PyRUA-Coder's code agent) can inspect *which* merge step failed and regenerate only the offending fragment pair. The certificate additionally lists any open obligations from `CONDITIONAL_COMPOSE`, which the runtime monitor checks against the executed trajectory.

**Why this design.** We chose a *typed contract algebra* over InstructFlow's regenerate-on-failure loop because InstructFlow (E1) has no merge-time check, so a failure in fragment k can only be repaired by regenerating the whole graph; the algebra localizes the failure to a fragment pair, accepting the cost that every fragment must be annotated with its invariants (annotation overhead). We chose *linear worst-case tolerance accumulation* over probabilistic error propagation because robot pose tolerances are not independent across fragments that share a frame; the cost is conservatism, but the alternative (assume independence) would emit certificates that do not hold in the physical world. We chose *commutative-monoid composition* over a sequential pipeline because dual-arm fragments are often order-independent and the planner should be free to reorder them; the cost is that precedence constraints must be encoded explicitly as `PRECEDE` terms rather than implied by order. We chose *PyRUA-Coder's code surface* (E3) as the carrier rather than a new DSL because its residual annotations already encode spatial relations per line; the cost is that annotations must be lifted from line-level to fragment-level contracts, which we do by AST-scoped extraction. A domain expert would not describe C3A as a variant of InstructFlow or HumanoidGen because neither has a composition operator with an incompatibility witness — their failure handling is regeneration, not algebraic repair.

**Why it measures what we claim.** The certificate size (number of discharged invariants) measures *coordination coverage* because we assume every coordination constraint in the task is expressible as one of the four invariant kinds; this assumption fails when a constraint is non-local in a way not captured by frame unification (e.g., a dynamic contact constraint), in which case the certificate reflects only the statically checkable subset and the open obligations list the unmodeled classes. The incompatibility-witness rate measures *fragment composability* because we assume a witness implies the composed program would violate an invariant at execution; this assumption fails when the static tolerance model is more conservative than execution (false-positive witnesses), in which case the rate reflects static conservatism rather than true infeasibility. The tolerance-budget overflow flag measures *physical feasibility margin* because we assume worst-case linear accumulation upper-bounds executed pose error; this assumption fails when calibration error dominates, in which case the flag reflects nominal rather than calibrated margin. The conditional-certificate rate measures *soundness coverage* because we assume acyclic shared-frame graphs with declared independence are the common case; this assumption fails when most fragments share frames cyclically, in which case the certificate reflects only the conditional sub-algebra and the runtime monitor carries the load.

## Contribution

['C3A: a typed fragment algebra with a commutative-monoid composition operator, four invariant kinds (REL_POSE, EXCL_ZONE, LOCK, PRECEDE), and an incompatibility witness that localizes coordination failures to fragment pairs.', "A lifting procedure that converts PyRUA-Coder's line-level residual contextual annotations into fragment-level coordination contracts, turning residual context into composable certificates rather than per-line comments.", 'A design principle: coordination invariants should be checked at composition time rather than at execution time, because execution-time failure recovery (as in InstructFlow) cannot localize the violating fragment pair.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | Dual-arm manipulation benchmark (RoboTwin-style) | Provides coordinated fragments with shared-frame constraints |
| Dataset (long-horizon subset) | RoboTwin dual-arm long-horizon subset | Tests repair-iteration and wall-clock planner cost versus InstructFlow |
| Dataset (calibration) | 20 hand-annotated fragments on COBOT Magic platform | Minimal viable scope for REL_POSE and EXCL_ZONE validation |
| Primary metric | Task success rate on constraint-sensitive subset | Directly reflects coordination feasibility, not raw motion |
| Secondary metric | Repair-iteration count and wall-clock planner cost | Anchors significance to planning compute, not just success |
| Secondary metric | Fraction of cases where linear worst-case tolerance bound is violated | Empirically grounds the tolerance model |
| Secondary metric | False-positive witness rate on manually verified feasible fragment pairs | Audits the witness-to-infeasibility assumption |
| Baseline | PyRUA-Coder 1.0 | Tests whether algebra adds value over residual-annotation code agent |
| Baseline | InstructFlow | Tests localize-and-repair vs regenerate-whole-graph failure handling |
| Baseline | Unguarded fragment concatenation | Tests whether contract checking, not just composition, matters |
| Ablation-of-ours | C3A without tolerance-budget check | Tests whether worst-case accumulation drives the gain |
| Ablation-of-ours | C3A without conditional-certificate residuals (unconditional monoid) | Tests whether the conditional restriction is necessary for soundness |

### Why this setup validates the claim

The central claim is that a typed contract algebra with merge-time incompatibility witnesses localizes coordination failures and thus improves success on constraint-sensitive dual-arm tasks. The dataset must contain fragments that share frames and mutual-exclusion zones, otherwise composition is trivially safe and no method can differentiate; a RoboTwin-style dual-arm benchmark supplies exactly this. The primary metric is constrained-subset success rate rather than aggregate success, because the predicted effect is concentrated where invariants interact; aggregate success would dilute the signal. PyRUA-Coder tests the sub-claim that contracts add something beyond per-line residual annotations, since it already carries the same code surface. InstructFlow tests the sub-claim that pair-localized repair beats graph-wide regeneration when a single fragment pair conflicts. Unguarded concatenation tests whether the checking machinery itself, not merely composing fragments, produces the gain. The no-tolerance-budget ablation isolates whether worst-case accumulation is doing the work or whether frame unification alone suffices. The calibration experiment on 20 hand-annotated fragments measures executed pose error versus statically accumulated tolerance, reporting the fraction of cases where the linear worst-case bound is violated, so the tolerance model is empirically grounded rather than assumed. The false-positive audit on manually verified feasible fragment pairs measures whether static conservatism generates witnesses for pairs that are actually feasible, directly testing the witness-to-infeasibility assumption. The long-horizon subset reports repair-iteration counts and wall-clock planner cost versus InstructFlow, anchoring the significance claim to measurable planning compute. Together these form a falsifiable test: if C3A's advantage appears uniformly across all subsets and all baselines, the mechanism claim is unsupported.

### Expected outcome and causal chain

**vs. PyRUA-Coder 1.0** — On a case where two arm fragments share a frame but their residual annotations imply conflicting relative poses, PyRUA-Coder emits code that executes both motions because it has no cross-fragment invariant check, producing a collision or a missed grasp. Our method instead returns a witness naming the fragment pair and the violated REL_POSE term before execution, because COMPOSE checks invariant compatibility under frame unification, so we expect a clear gap on the constraint-sensitive subset and near-parity on unconstrained single-arm fragments. On the calibration set, we expect the linear worst-case bound to hold in the majority of composed chains, with violations concentrated where calibration error dominates; the false-positive audit should show a low witness rate on manually verified feasible pairs, confirming that static conservatism does not dominate.

**vs. InstructFlow** — On a case where fragment k of a long-horizon plan violates a mutual-exclusion zone with fragment k-1, InstructFlow regenerates the entire instruction graph and often reintroduces the same conflict elsewhere. Our method instead localizes the failure to that fragment pair via the witness and the planner regenerates only those two fragments, because the certificate records which merge step failed, so we expect higher success and fewer repair iterations on long-horizon constraint-sensitive tasks, with parity on short horizons. On the long-horizon subset, we expect C3A to require fewer repair iterations and lower wall-clock planner cost than InstructFlow, because regeneration is scoped to the offending fragment pair rather than the whole graph.

**vs. Unguarded fragment concatenation** — On a case where two fragments both acquire the same resource lock or occupy overlapping exclusion zones, concatenation produces a program that silently double-books the resource because nothing checks disjointness. Our method instead rejects the merge with a LOCK or EXCL_ZONE witness, because DISCHARGE enforces disjoint holder sets, so we expect the gap to concentrate on tasks with resource contention and mutual-exclusion structure, and to vanish on tasks without shared resources.

**vs. C3A without conditional-certificate residuals** — On a case where the shared-frame dependency graph is cyclic or independence is not declared, the unconditional monoid issues a closed certificate that may be unsound because correlated frame errors are not modeled. Our method instead emits a conditional certificate with named open obligations and a runtime monitor, because CONDITIONAL_COMPOSE does not close the certificate when the acyclic-independent precondition fails, so we expect the unconditional ablation to show higher false-negative rates (certificates issued for programs that violate invariants at execution) on cyclic-frame tasks, with parity on acyclic-independent tasks.

### What would falsify this idea

If C3A's gain over PyRUA-Coder and InstructFlow is uniform across constrained and unconstrained subsets rather than concentrated on tasks with shared frames, resource locks, and exclusion zones, then the contract algebra is not the causal mechanism and the central claim is wrong. Likewise, if the no-tolerance-budget ablation matches full C3A on the constrained subset, worst-case accumulation is not doing the work we claim; and if the false-positive witness rate on manually verified feasible pairs is high, the witness-to-infeasibility assumption is broken and the certificate reflects static conservatism rather than true infeasibility.

## References

1. PyRUA-Coder 1.0: Towards a Real-Time Open-World Robot-Use Agent
