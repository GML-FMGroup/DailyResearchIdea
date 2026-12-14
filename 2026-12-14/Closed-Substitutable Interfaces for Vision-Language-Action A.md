# Closed-Substitutable Interfaces for Vision-Language-Action Agents

## Motivation

Across the vision-language-action lineage, action interfaces have been simplified or insulated without a rule tying primitive expressivity to failure recovery: Lento 1.0 constrains its primitive/feedback set by an expressivity-saturation heuristic but gives no formal closure rule guaranteeing sufficiency under execution failure, novel object geometry, or distribution shift, so its bias-variance inverted-U is an empirical sweep rather than a structural property of the interface. The same residual gap recurs in ancestors that changed the interface for other reasons — OTTER freezes vision-language encoders and passes only text-aligned visual features to the policy, and Knowledge Insulation protects the VLM backbone during action-expert training — but neither specifies when the resulting action surface can still execute a recovery after a failed primitive. The root cause is structural: no prior interface defines a failure-substitution operator or a closure condition, so interface sufficiency is asserted by benchmark performance instead of determined by the interface itself.

## Key Insight

Interface sufficiency is a closure property of a typed primitive/feedback algebra — every primitive carries a recovery substitute and a feedback predicate, and closure requires that any failure or novel-geometry perturbation term rewrites to an executable substitute inside the same interface — so the inverted-U in bias and variance follows from where the closed term algebra saturates expressivity rather than from empirical tuning.

## Method

## Closed-Substitutable Interface (CSI)

**(A) What it is.** CSI is a typed algebra over an agent-robot interface that takes a primitive/feedback set P (as exposed by a VLA such as Lento 1.0's Min ARI), a set of failure modes F, and a set of geometry perturbations G, and returns a closed interface (P*, δ, φ) together with a closure certificate: for every reachable execution state, every failure or perturbation maps to an executable substitute primitive within P* whose feedback predicate is satisfiable. It is an interface-construction and audit procedure, not a new policy network; the VLA backbone and its training are unchanged.

**Load-bearing assumption (stated explicitly).** CSI assumes that the interface's primitive/feedback algebra is closed under failure substitution and geometry perturbation — i.e., that every reachable failed or perturbed state admits an executable substitute primitive with a satisfiable typed precondition inside the same finite primitive set P*, so that closure is a property of the interface definition rather than of the sampled failure/geometry distribution. This assumption is only checkable relative to the finite failure set F and the sampled perturbation set G; the certificate therefore reports a coverage bound over (F, G) and a held-out false-negative rate on failures and geometries not used to construct δ or γ, rather than asserting closure over the deployment distribution.

**(B) How it works.**

```pseudocode
# Types
tau(p)        in {Ground, Move3D, Grasp, Release, Verify, Recover}   # primitive type
tau(f)        in {PoseErr, ContactFail, Occlusion, Slip, Timeout}    # feedback predicate type

# Phase 1: Typed signature (done once per interface)
for p in P:
    require tau(p) assigned; reject untyped or overloaded primitives
    require pre(p) and post(p) as typed state predicates
    # pre/post are checked on a finite state sample: 500 states per primitive drawn from
    # 50 closed-loop rollouts; a predicate is accepted if it is satisfied on >=95% of
    # states labelled positive by the rollout annotator and <=5% of states labelled negative.

# Phase 2: Failure-substitution operator delta (done once per interface)
# F = 5 failure types x 4 severity bins = 20 failure modes; 100 sampled failed states per mode.
for (p, f) in P x F:
    if f in applicable_failures(p):
        delta(p, f) = argmin_{q in P}  cost(q)  s.t.  tau(q) in compat(tau(p), f)
                                     and pre(q) <= post_fail(p, f)   # q's precondition holds in the failed state
                                     and q != p
        require delta(p, f) defined and executable   # else interface is incomplete

# Phase 3: Geometry perturbation operator gamma (done once per interface)
# G = 200 sampled novel-object shapes (100 convex, 100 non-convex), 5 scales each = 1000 perturbations.
for g in G:                      # sampled novel-object geometries, e.g. 200 shapes
    for p in P:
        s' = perturb(state, g)
        require exists q in P with pre(q) <= s' and tau(q) in compat(tau(p), none)
        gamma(p, g) = that q

# Phase 4: Closure fixpoint (the load-bearing computation)
# Iterate to a true fixed point, not a first closed prefix: adding a primitive can
# introduce new failure modes, so the loop continues until no state requires a new primitive.
P* = P
repeat:
    for each reachable state s in forward_closure(P*, delta, gamma):
        for each (p, f) applicable at s:
            if delta(p, f) undefined or not executable at s:
                add minimal primitive q to P* that satisfies pre(q) <= s
                and tau(q) in compat(tau(p), f); record delta(p, f) = q
until no state requires a new primitive
# Report: |P*| - |P| primitives added, and the fraction of reachable states in
# forward_closure that lack an executable substitute (coverage gap).

# Phase 5: Expressivity saturation and the inverted-U
for k = 1..|P*|:
    P_k = k cheapest-cost primitives of P*   # cost = interface complexity (API count + arg arity)
    bias_k  = expected residual of best policy over P_k on held-out tasks (closed-loop rollouts)
    var_k   = finite-data policy variance over P_k (5 seeds x 3 demo budgets)
    closure_k = (P_k is closed under delta and gamma)   # boolean, not a score
    coverage_k = fraction of reachable states in forward_closure(P_k) with an executable substitute
report k* = smallest k with closure_k = true and coverage_k >= 0.95
# prediction: bias_k decreases to k*, var_k increases after k*, so total error is minimized at k*
# Held-out check: false-negative rate of closure_k on 50 failure modes and 100 geometries
# not used to construct delta or gamma.
```

**(C) Why this design.** We chose a typed primitive algebra over a learned interface scorer because sufficiency must be checkable from the interface definition itself, accepting the cost that CSI only applies to interfaces whose primitives have explicit pre/post predicates (Lento 1.0's Min ARI does; an unconstrained code API does not). We chose a deterministic failure-substitution operator δ over a learned recovery policy because recovery must be guaranteed to stay inside the same interface, accepting that δ can only substitute among already-typed primitives and therefore forces Phase 4 to add primitives rather than learn new behaviors. We chose a fixpoint closure over an empirical primitive sweep because the inverted-U claim is about the interface's term algebra saturating, accepting that the fixpoint may add primitives the designer considered redundant — precisely the redundancy Lento 1.0's Min ARI heuristic removes. A domain expert would not describe CSI as a variant of Lento 1.0's Min ARI selection: Lento 1.0 picks a primitive set by an expressivity-saturation heuristic and validates it by zero-shot transfer, whereas CSI computes a closure certificate and derives the saturation point k* as the smallest closed subset, so the two disagree whenever the heuristic's set is not closed under δ and γ. Nor is CSI a variant of OTTER's text-aware visual feature extraction or Knowledge Insulation's backbone protection: those change what the VLA sees or how it trains, while CSI leaves the VLA untouched and changes only the interface contract it must satisfy.

**(D) Why it measures what we claim.** The closure-certificate boolean closure_k measures interface sufficiency because the assumption that reachable-state enumeration under δ and γ covers the deployment failure and geometry distribution makes a missing substitute equivalent to an incomplete interface; this assumption fails when novel geometry lies outside the sampled perturbation set G, in which case closure_k reflects sufficiency only on the sampled manifold rather than in deployment. The residual bias_k measures approximation bias because the assumption that the best policy over P_k is limited by primitive expressivity rather than by the VLA backbone makes residual error attributable to the interface; this assumption fails when the backbone is the bottleneck, in which case bias_k reflects backbone capacity instead of interface expressivity. The finite-data variance var_k measures learning variance because the assumption that demo budgets are the only source of variance across seeds makes seed spread attributable to interface size; this assumption fails when task sampling differs across seeds, in which case var_k reflects task-draw variance. The saturation index k* measures the inverted-U's turning point because the assumption that closure is monotone in k (adding primitives cannot break closure) makes the smallest closed subset the expressivity-saturation point; this assumption fails when added primitives introduce new failure modes that require further substitutes, in which case k* reflects the first closed prefix rather than the global saturation point. The coverage_k and held-out false-negative rate measure the gap between sampled-manifold closure and deployment sufficiency because the assumption that (F, G) is representative of the deployment distribution makes the sampled coverage bound transfer; this assumption fails when held-out failure modes or geometries are outside (F, G), in which case coverage_k reflects only the sampled manifold and the false-negative rate quantifies the shortfall.

## Contribution

(1) A typed primitive/feedback algebra with an explicit failure-substitution operator δ and geometry-perturbation operator γ, plus a closure fixpoint that constructs a closed interface (P*, δ, φ) and emits a closure certificate for any VLA action interface with typed pre/post predicates. (2) A design principle that the bias-variance inverted-U of minimal-complete interfaces is located by the smallest closed subset k* rather than by an empirical primitive sweep, making interface sufficiency a checkable property of the interface contract. (3) A fault-injection and geometry-shift audit protocol that tests whether a minimal interface remains complete under injected execution failures and novel object geometry, applicable to any VLA agent exposing a primitive API.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | Held-out manipulation + geometry-perturbation suite (200 shapes, 1000 perturbations) | Tests closure and saturation under novel shapes |
| Primary metric | Closed-loop task success vs interface size k | Directly detects inverted-U turning point |
| Secondary metric | Coverage gap and held-out false-negative rate of closure_k | Measures sampled-manifold vs deployment sufficiency |
| Baseline | Lento 1.0 Min ARI | Tests whether heuristic selection misses closure |
| Baseline | OTTER | Tests interface-only gain over VLA-side changes |
| Baseline | Knowledge Insulation VLA | Tests backbone-side vs interface-side attribution |
| Ablation | CSI without δ/γ closure fixpoint | Isolates the closure certificate's contribution |
| Ablation | Fixed-backbone, vary only P_k (8–12 primitives, 3 seeds) | Isolates interface expressivity from backbone capacity |

### Why this setup validates the claim

The design isolates the interface as the causal variable. Lento 1.0's Min ARI is the direct competitor on primitive-set selection, so any gain there tests whether CSI's closure certificate finds a better saturation point than a heuristic. OTTER and Knowledge Insulation change what the VLA sees or how it trains, so parity against them on unperturbed tasks while CSI wins on failure- and geometry-perturbed subsets would show the benefit is interface-side, not backbone-side. The ablation removes the closure fixpoint, testing whether the certificate itself—not merely a larger primitive set—drives the effect. Closed-loop success as a function of k is the right metric because the central claim is an inverted-U turning point: bias should fall to k* and variance should rise after it, a pattern only visible by sweeping interface size rather than reporting a single number. The fixed-backbone ablation holds the VLA and training fixed while varying only P_k, so any change in success is attributable to interface expressivity rather than backbone capacity. The coverage gap and held-out false-negative rate make the load-bearing assumption explicit: closure_k is reported as a coverage bound over the sampled (F, G) manifold, and the false-negative rate on 50 held-out failure modes and 100 held-out geometries quantifies how far that bound is from deployment sufficiency.

### Expected outcome and causal chain

**vs. Lento 1.0 Min ARI** — On a case where a grasp slips and the failed state violates the next primitive's precondition, Min ARI's heuristic primitive set offers no typed substitute, so the agent stalls or retries the same failing primitive because selection was validated by zero-shot transfer, not closure. Our method instead has δ defined over that failed state and Phase 4 adds the minimal satisfying primitive, so the execution continues inside the same interface. We expect a noticeable success gap concentrated on slip/contact-failure subsets, with parity on clean unperturbed tasks.

**vs. OTTER** — On a case where a novel object geometry occludes the task-relevant region, OTTER's text-aware feature extraction still feeds a policy whose primitive set was never checked against that perturbation, so it selects an inapplicable primitive and fails because the interface gap is invisible to its feature mechanism. Our method's γ maps the perturbed state to a primitive whose precondition holds, so the same geometry is handled without touching the VLA. We expect a gap on geometry-perturbed subsets only, and parity on standard objects.

**vs. Knowledge Insulation VLA** — On a case where a timeout occurs mid-sequence, the insulated backbone preserves semantic knowledge but the action expert has no typed substitute for the timed-out primitive, so it emits a continuous action that cannot recover because insulation protects training dynamics, not interface completeness. Our method substitutes via δ and records the closure requirement, so recovery stays executable. We expect the gap to appear on timeout/recovery subsets while both match on clean tasks.

### What would falsify this idea

If CSI's gain over Lento 1.0 is uniform across clean and perturbed subsets rather than concentrated where δ and γ are exercised, the closure mechanism is not the cause. If success rises monotonically with k with no variance increase after k*, the inverted-U saturation claim is wrong. If the held-out false-negative rate on failures and geometries outside (F, G) is high, closure_k reflects only the sampled manifold rather than deployment sufficiency.

## References

1. Lento 1.0: Unlocking Real-time Generalist Robot-Use Agents via Minimal-Complete Interfaces
