# Constraint-Equivalence Closure for Code-Action Repair in Robot Manipulation

## Motivation

Across the code-generating manipulation literature, repair is ad hoc: InstructFlow re-propagates induced symbolic constraints into an instruction graph to refine code (E1), RoboTwin generates movement code from spatial annotations (E2), and HumanoidGen emits constraint chains for data collection (E4), yet none defines a relation on code fragments that guarantees a repaired fragment preserves the original segment's spatial/temporal/physical constraints. PyRUA-Coder 1.0 goes further in the opposite direction, replacing symbolic constraint propagation with line-level residual contextual annotations and RL (E3, E8), so the closure property is not merely unestablished but structurally unavailable: annotations describe context, they do not certify equivalence. The recurring failure is that the field treats repair as regeneration conditioned on feedback rather than as substitution within a defined equivalence class, so success depends on the generator re-deriving constraints it has no obligation to preserve.

## Key Insight

A repair is constraint-equivalent iff the failed fragment and its replacement share a canonical symbolic pre/post-condition normal form over spatial and temporal variables, and this normal form is checkable syntactically on residual-annotated code, making substitution closure a decidable side-condition on repair rather than a hope about generation quality.

## Method

**What it is.** We introduce CEC (Constraint-Equivalence Closure), an operator that takes a failed executable code segment, a two-source symbolic constraint set (annotations lifted from the segment plus constraints induced from its execution trace), and a candidate replacement fragment, and returns either `closed` with a certified constraint-equivalent replacement (over the declared constraint set) or `rejected` with a violated constraint witness. Inputs: residual-annotated code (PyRUA-Coder format, E3), a symbolic constraint set C = C_annotated ∪ C_induced, and a repair candidate. Output: a substitution decision plus, when closed, the substituted program and an explicit open-obligation list of constraints not covered by the declared grammar.

**Load-bearing assumption (stated explicitly).** CEC's soundness rests on the assumption that the residual annotation grammar, together with trace-induced constraints, forms a complete and sound encoding of every spatial, temporal, and physical constraint a code segment enforces, so that LIFT(segment) ∪ C_induced recovers the full constraint set and NORMALIZE yields a canonical normal form whose syntactic equality certifies true constraint-equivalence. This assumption is known to fail for constraints not expressible in the spatial/temporal annotation grammar (e.g., contact-force bounds, friction cones, compliance limits). CEC therefore treats the certificate as partial: a `closed` verdict certifies equivalence only over C_annotated ∪ C_induced, and any constraint outside the declared grammar is reported as an open obligation rather than silently assumed preserved. A simulator contact/physics check is required before a `closed` verdict is treated as full constraint-equivalence.

**How it works.**

```pseudocode
# Phase 0: build the two-source constraint set
function BUILD_CONSTRAINTS(segment, trace):
    C_annotated = LIFT(segment)                       # from residual annotations
    C_induced   = INDUCE_FROM_TRACE(trace)            # as in InstructFlow Constraint Generator (E1)
    return C_annotated ∪ C_induced, OPEN_OBLIGATIONS(segment, trace)

# Phase 1: lift residual annotations to symbolic pre/post-conditions
function LIFT(segment):
    # each line carries a residual annotation a_i (PyRUA-Coder RCR)
    # map annotation tokens to typed spatial vars S and temporal vars T
    pre, post = {}, {}
    for line, a_i in segment:
        pre[line]  = PARSE_PRECOND(a_i, vars=S ∪ T)   # e.g. gripper_open, t_before(t1,t2)
        post[line] = PARSE_POSTCOND(a_i, vars=S ∪ T)  # e.g. at(obj, p), dist(p,q) < eps
    return COMPOSE(pre, post)   # sequential composition of pre/post pairs

# Phase 2: canonical normal form (the equivalence certificate)
function NORMALIZE(phi):
    phi = eliminate_implications(phi)            # to conjunction of literals
    phi = sort_literals_by(var_order)            # deterministic total order
    phi = drop_entailed_literals(phi)            # remove literals implied by others
    phi = quantifier_elim_spatial(phi, eps=1e-3) # interval arithmetic over S
    return phi                                    # canonical conjunction

# Phase 3: closure check + repair synthesis
function CEC(failed_seg, trace, candidate, max_iters=4):
    C, open_oblig = BUILD_CONSTRAINTS(failed_seg, trace)
    nf_failed = NORMALIZE(LIFT(failed_seg) ∧ C)
    for i in 1..max_iters:
        nf_cand = NORMALIZE(LIFT(candidate))
        diff = SYMDIFF(nf_failed, nf_cand)
        if diff == ∅:
            return CLOSED(candidate, open_oblig)   # constraint-equivalent over C
        # repair rule: patch only the violated literals, keep the rest
        candidate = PATCH(candidate, diff, residual_annotations)
    return REJECTED(witness=diff, open_oblig=open_oblig)

# Phase 4: fallback — if REJECTED, hand diff to the base generator
#          (PyRUA-Coder) as a targeted constraint, not as free-form feedback
```

The operator is layered on PyRUA-Coder's residual contextual annotations: annotations supply typed variables for `LIFT` and localize them to lines, while `C_induced` supplies constraints the annotations omit; the equivalence check is performed by `NORMALIZE` + `SYMDIFF` over the union, not by the annotations alone. Hyperparameters: `eps=1e-3` (spatial tolerance, matched to simulator contact tolerance), `max_iters=4` (repair iterations before fallback), `var_order` fixed lexicographically for determinism.

**Why this design.** We chose a *canonical normal form with syntactic diff* over a learned equivalence classifier because a classifier can only approximate equivalence and gives no witness, accepting the cost that `NORMALIZE` must be sound for the annotation grammar (unparseable annotations route to fallback). We chose *targeted literal patching* over full regeneration because regeneration can silently drop constraints the failed segment satisfied, accepting the cost that patching is local and cannot fix a structurally wrong decomposition (that case routes to fallback). We chose *residual annotations as the variable substrate* over re-deriving constraints from raw perception because PyRUA-Coder already emits them at line level (E3, E8), accepting the cost that annotation parse errors propagate into the equivalence check. We chose to *augment annotations with trace-induced constraints* rather than trust annotations alone because the annotation grammar is lossy for physical constraints (E3 frames RCR as context-supplementing, not constraint-specifying), accepting the cost that trace induction adds a second source of parse error and that the certificate remains partial over the declared grammar. A domain expert would not describe CEC as a variant of InstructFlow's constraint-feedback loop (E1): InstructFlow *propagates* constraints into a graph to guide regeneration, whereas CEC *certifies* a substitution against a normal form and rejects non-equivalent candidates outright — the load-bearing object is the equivalence certificate, which InstructFlow does not construct.

**Why it measures what we claim.** `NORMALIZE(LIFT(seg) ∧ C_annotated ∪ C_induced)` measures *constraint-equivalence of a repair over the declared constraint set* because it assumes the residual annotation grammar plus trace induction is a complete encoding of the spatial and temporal constraints the segment enforces; this assumption fails when a constraint is not expressible in the grammar (e.g., a contact-force bound), in which case the normal form reflects only the covered constraint subset and two fragments could be certified equivalent while differing on the uncovered constraint — which is why `CLOSED` carries an explicit open-obligation list and requires a simulator contact/physics check before being treated as full equivalence. `SYMDIFF(nf_failed, nf_cand) = ∅` measures *closure of the substitution operator* because it assumes the literal-sorting and entailment-dropping steps yield a unique normal form per equivalence class; this assumption fails when two logically equivalent conjunctions normalize differently due to interval-arithmetic rounding at `eps`, in which case the diff reports a spurious violation and the operator rejects a genuinely equivalent repair (a false negative, not a false positive). `PATCH` on the diff measures *targeted repair* because it assumes each violated literal is locally repairable by adjusting the annotated line; this assumption fails when a violation requires reordering two lines, in which case `PATCH` cannot close and the iteration budget exhausts into fallback.

## Contribution

(1) A constraint-equivalence closure operator (CEC) that defines a decidable equivalence relation on residual-annotated code fragments via canonical symbolic pre/post-condition normal forms and a literal-targeted repair rule, providing a side-condition on code-action substitution that prior code-generating manipulation systems do not define. (2) A design principle: residual contextual annotations can serve as the typed variable substrate for symbolic equivalence checking without being conflated with the check itself, separating the semantic-description role from the certification role. (3) A repair-fallback protocol that converts a rejected equivalence check into a targeted constraint for the base generator rather than free-form feedback.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | PyRUA-Coder simulation benchmark suite | Residual annotations already emitted line-level |
| Dataset (generalization) | InstructFlow constraint sets and RoboTwin spatial-annotation code | Tests closure operator across annotation substrates |
| Primary metric | Repair closure rate on constraint-sensitive tasks | Directly measures certified substitution success |
| Secondary metric | Annotation coverage rate (trace-induced constraints absent from LIFT) | Bounds CEC soundness over declared grammar |
| Secondary metric | False-positive certification rate under injected unannotated constraint | Measures open-obligation leakage |
| Baseline | Equally sized reasoning agent (PyRUA-Coder paper) | Tests whether certification beats free-form reasoning |
| Baseline | InstructFlow-style graph regeneration | Tests certification vs. constraint-propagated regeneration |
| Baseline | Unguarded PyRUA-Coder repair (no CEC) | Tests whether the certificate itself adds value |
| Baseline | Z3 SMT equivalence checker over lifted pre/post-conditions | Tests whether syntactic normal form matches SMT at lower cost |
| Ablation-of-ours | CEC without NORMALIZE (raw annotation diff) | Isolates the normal-form certificate's contribution |
| Ablation-of-ours | CEC with annotations only (no C_induced) | Isolates the trace-induced constraint source |

### Why this setup validates the claim

The central claim is that a canonical normal form plus syntactic diff can *certify* a code substitution as constraint-equivalent over a declared constraint set and thereby reject silent constraint-dropping repairs that free-form generators accept. The dataset matters because PyRUA-Coder's residual annotations are the substrate `LIFT` consumes, so evaluating on its benchmarks means the annotation grammar is the native one, not a retrofit. The equally sized reasoning agent baseline tests the sub-claim that explicit certification beats implicit chain-of-thought reasoning about constraints; if reasoning alone suffices, CEC adds nothing. The InstructFlow-style regeneration baseline tests the sharper sub-claim that *certifying* a substitution differs from *propagating* constraints into a regenerator: regeneration may produce a valid but non-equivalent program, and only the certificate catches that. The unguarded PyRUA-Coder repair baseline tests whether the certificate is load-bearing at all versus the base model's own repair competence. The Z3 SMT baseline tests whether the syntactic normal form is reducible to prior equivalence checking: if Z3 yields the same closure decisions at comparable cost, the normal form adds no mechanism; if Z3 cannot express interval-tolerance spatial literals or costs more, the normal form is doing work. The annotation-coverage measurement study quantifies the load-bearing assumption directly: for a sample of segments, we compare the constraint set recovered by `LIFT` against constraints independently induced from execution traces (as in InstructFlow's Constraint Generator) and report the fraction of trace-induced constraints absent from the lifted normal form as a coverage rate that bounds CEC's soundness. The injected-unannotated-constraint ablation measures the false-positive certification rate: we inject a known constraint outside the declared grammar (e.g., a contact-force bound) and count how often CEC returns `CLOSED` without flagging it as an open obligation. The ablation — raw annotation diff without `NORMALIZE` — isolates the normal form: if dropping entailment and interval elimination does not change outcomes, the canonicalization step is doing no work and the claim reduces to trivial string matching. The annotations-only ablation isolates the contribution of `C_induced`: if adding trace-induced constraints does not change closure decisions or coverage, the two-source substrate is not load-bearing. Closure rate on constraint-sensitive tasks is the right primary metric because the predicted effect is specifically about constraint preservation under repair; a task-success metric would conflate repair quality with policy execution, and a generic success metric would not localize the failure mode the certificate is meant to catch.

### Expected outcome and causal chain

**vs. equally sized reasoning agent** — On a case where a failed segment's repair requires preserving an implicit temporal ordering (`t_before(t1,t2)`) that the reasoning agent's chain-of-thought never explicitly tracks, the baseline produces a regenerated fragment that satisfies the visible spatial goal but silently drops the ordering, because its reasoning is free-form and unverified. Our method instead lifts the ordering into `nf_failed` and diffs against the candidate, rejecting the substitution with the ordering as a witness. We expect a noticeable closure-rate gap concentrated on constraint-sensitive long-horizon subsets and rough parity on short single-constraint tasks.

**vs. InstructFlow-style graph regeneration** — On a case where the constraint generator induces a spatial constraint and propagates it into the instruction graph, the baseline regenerates a program that satisfies the propagated constraint but violates an *unpropagated* constraint the original segment enforced, because propagation only carries constraints that were explicitly induced, not the full annotated pre/post set. Our method instead normalizes the complete lifted constraint set (annotations plus trace-induced) and diffs, catching the unpropagated violation. We expect a gap that widens with the number of constraints per segment, since more constraints mean more that propagation can miss.

**vs. unguarded PyRUA-Coder repair** — On a case where a local repair is structurally correct but drops a contact-proximity literal (`dist(p,q) < eps`), the baseline accepts the repair because it has no equivalence check, producing a program that executes and fails at contact. Our method instead reports the proximity literal in the diff and patches it, or rejects into fallback. We expect a closure-rate advantage on contact-sensitive manipulation subsets and near-parity where repairs are single-literal.

**vs. Z3 SMT equivalence checker** — On a case where the lifted pre/post-conditions contain interval-tolerance spatial literals (`dist(p,q) < eps` with `eps=1e-3`), the Z3 encoding must either over-approximate the tolerance (accepting non-equivalent fragments) or under-approximate it (rejecting equivalent ones), because real-valued interval arithmetic is not natively expressible without an explicit discretization. Our method's `quantifier_elim_spatial` handles the interval directly and yields the same closure decisions as Z3 on exact-arithmetic literals at lower per-candidate cost. We expect parity on exact literals and a decision-quality gap on tolerance literals, with CEC's runtime lower by a constant factor on the benchmark suite.

**vs. CEC with annotations only (no C_induced)** — On a case where the failed segment enforces a constraint that the annotation grammar omits (e.g., a pre-condition on gripper state implied by the trace but not annotated), the annotations-only variant normalizes an incomplete `nf_failed` and accepts a candidate that violates the omitted constraint. Full CEC includes the trace-induced constraint and rejects the candidate. We expect the annotations-only variant's closure rate to drop on subsets where trace induction contributes constraints, and its false-positive certification rate to rise, with the gap proportional to the annotation coverage deficit measured in the coverage study.

### What would falsify this idea

If CEC's gain over the unguarded PyRUA-Coder repair baseline is uniform across all subsets rather than concentrated on constraint-sensitive and multi-constraint tasks, the certificate is not doing the work we claim and the effect is attributable to something else. If the no-`NORMALIZE` ablation matches full CEC, the canonical normal form is not load-bearing and the central mechanism claim is wrong. If the annotation coverage rate is near zero (trace induction adds no constraints beyond annotations) and the injected-unannotated-constraint false-positive rate is near zero, the load-bearing assumption holds on this benchmark and the open-obligation machinery is unnecessary; if coverage is low but the false-positive rate is high, the certificate is unsound over the declared grammar and the `CLOSED` verdict must be treated as partial by construction.

## References

1. PyRUA-Coder 1.0: Towards a Real-Time Open-World Robot-Use Agent
