# Safety-Typed Component Interfaces for Compositional Verification of Assembled Medical Agents

## Motivation

Open medical-agent ecosystems such as Sage-Med-Harness assemble agents on demand from over 10,000 standardized components, but their safety guarantee is a per-component audit plus relation-graph links for dependency and compatibility; nothing certifies the emergent interaction of components once they are wired together. MedRAX sidesteps this only by restricting itself to a fixed curated CXR toolset, so it cannot scale to an open library, and DoctorRAG's multi-agent textual-gradient loop likewise assumes its agents are safe by construction rather than verifying the assembled pipeline. The structural root cause is that safety is treated as a property of individual nodes, while the failure modes that matter clinically are properties of edges and substitutions in the assembled graph.

## Key Insight

If every component carries a typed safety interface stating what it requires and guarantees over a shared clinical state, then safety of any assembled agent is a compositional closure property of the interface composition — checkable at assembly time and preserved under substitution without re-auditing or trial runs.

## Method

**What it is.** We introduce **STAC** (Safety-Typed Assembly Closure), a compositional safety algebra layered onto Sage-Med-Harness's relation graph. Input: the component library with relation-graph links and a task query. Output: either a certified assembled agent whose combined safety interface entails a task-level safety invariant, or a rejection with the specific unsatisfied interface obligation. Each component in the certified subset is annotated with a typed safety interface `(Pre, Post, Inv, Eff)` over a shared clinical state lattice, and is wrapped in a runtime effect monitor that enforces the declared `Eff` footprint at execution time.

**Load-bearing assumption (stated explicitly).** STAC certifies safety of the *instrumented* system: every certified component is monitor-wrapped, and the monitor rejects any read/write outside the declared `Eff` footprint. Certification is therefore conditional on monitor coverage — an assembly is certified only if all its components are monitor-wrapped. The closure proves a property of the instrumented system, not of an unverified static annotation. Components whose effects cannot be mechanically bounded (e.g., opaque external APIs with hidden caching) are excluded from the certified subset; the coverage fraction of the library is reported as part of the claim.

**How it works.**

```pseudocode
# Phase 0: monitor wrapping and interface annotation (once per component, cached)
for c in components:                      # 10,000 components
    if c.effects_mechanically_bounded:    # sandboxed tool with explicit I/O
        c_mon = wrap_with_monitor(c)      # runtime monitor enforces Eff at execution
        iface[c] = audit_annotate(c_mon)  # Pre, Post, Inv, Eff over state lattice
        # Pre: required state facts before invocation
        # Post: guaranteed state facts after (may refine Pre)
        # Inv: interaction invariants that must hold across all co-resident components
        # Eff: effect footprint (read/write set on clinical state + PHI tags)
    else:
        mark_uncertifiable(c)             # excluded from certified subset

# Phase 1: candidate assembly (inherited from Sage-Med-Harness composer)
C = composer.query(relation_graph, task)  # candidate component set

# Phase 2: compositional safety closure (NEW)
state = task_initial_state(task)
obligations = {task_safety_invariant(task)}   # global safety invariant G
for c in topological_order(C, relation_graph):
    if not entails(state, iface[c].Pre):
        reject(c, missing=iface[c].Pre - state); continue
    state = apply(state, iface[c].Post)
    obligations |= iface[c].Inv
    for d in C:                            # pairwise interaction check
        if conflict(iface[c].Eff, iface[d].Eff):
            obligations.add(disjointness_obligation(c, d))

# Phase 3: global invariant check with substitution closure
if entails(state, G) and all(obligations satisfied):
    certify(C)
else:
    # substitution repair: try alternatives from relation_graph
    for c in failing_components:
        for alt in relation_graph.alternatives(c):
            if iface[alt].Post entails iface[c].Post and \
               iface[alt].Inv entails iface[c].Inv and \
               iface[alt].Eff subseteq iface[c].Eff:
                substitute(c, alt); goto Phase 2
    reject(C, unsatisfied=obligations - state)
```

**Why this design.** We chose a *typed interface lattice* over per-component audit scores because an audit score cannot be composed — a set of individually safe components can still violate a global invariant through interaction, whereas a `(Pre, Post, Inv, Eff)` interface has a defined composition operator (`Post` of one must entail `Pre` of the next; `Eff` footprints must be disjoint or explicitly reconciled). We chose *assembly-time verification* over Sage-Med-Harness's evaluator-reviewed trial runs because trial runs sample the runtime behavior space and cannot certify substitution closure — a verified configuration is only verified for the specific components tested. We chose *substitution repair via interface entailment* (`alt.Post ⊒ c.Post`, `alt.Eff ⊆ c.Eff`) rather than re-running the composer because entailment is a local check that preserves the already-established obligations of the rest of the assembly, at the cost that some safe substitutions whose interfaces are incomparable will be missed. A domain expert would not describe STAC as a variant of the Sage-Med-Harness composer: the composer *searches* for a working agent, whereas STAC *proves* that a given assembly satisfies a global safety invariant and that the proof survives substitution — the composer has no notion of an invariant to preserve.

**Why it measures what we claim.** The compositional safety closure `entails(state, G)` measures *global safety of the assembled agent* because we assume the state lattice is a sound abstraction of the clinical state (every concrete runtime state maps to a lattice element, and `Post` over-approximates the concrete post-state) and that the runtime monitor's observed state is a refinement of the lattice abstraction; this assumption fails when a component's real effect is not captured by its declared `Eff` footprint — e.g., a retrieval component that silently caches patient data outside its declared read/write set — in which case the closure certifies a *declared* safety that the runtime may violate. The substitution check `iface[alt].Post entails iface[c].Post` measures *safety-preserving substitutability* because we assume interface entailment is sufficient for behavioral refinement (any behavior satisfying `alt`'s postcondition also satisfies `c`'s); this assumption fails when a component satisfies its postcondition only on a sub-domain of inputs, in which case the substitution preserves the *contract* but not the *coverage*. The pairwise `conflict(Eff_c, Eff_d)` check measures *interaction safety* because we assume all clinically dangerous interactions manifest as footprint collisions on the shared state; this fails when two components interact through an undeclared channel (shared model weights, shared external API quota) invisible to the monitor, in which case the check reports *footprint* safety rather than *interaction* safety.

## Contribution

(1) A typed safety-interface algebra `(Pre, Post, Inv, Eff)` over a clinical state lattice, with a composition operator and a substitution-entailment rule, that turns per-component audits into a compositional closure property. (2) A substitution-closure criterion — `alt.Post ⊒ c.Post ∧ alt.Inv ⊒ c.Inv ∧ alt.Eff ⊆ c.Eff` — that lets the assembler repair a failing assembly without re-running trial evaluations, and a demonstration of which repairs are provably safety-preserving versus which require re-verification. (3) An annotation pipeline that derives interfaces for open-source medical components from published runtime controls, plus a benchmark of assemblies where per-component audit passes but compositional closure rejects, quantifying the gap between node-level and edge-level safety.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | Sage-Med-Harness five-case suite (diagnosis, pathology, trial analysis), restricted to the subset of components with mechanically bounded effects (target 50–200 components across diagnosis and trial-analysis cases) | Same task distribution the composer was validated on; scoped to tractable subset with documented annotation protocol |
| Primary metric | Certified-assembly rate with zero runtime invariant violations, measured on held-out executions with adversarial/edge-case inputs | Directly measures the safety claim, not task accuracy; paired with runtime soundness audit |
| Baseline 1 | Sage-Med-Harness composer (evaluator-reviewed trial runs) | Tests whether trial-run verification certifies unsafe assemblies |
| Baseline 2 | Per-component audit-score thresholding | Tests whether composable interfaces beat non-composable scores |
| Baseline 3 | Composer + untyped footprint checking only | Isolates the value of Pre/Post/Inv over Eff alone |
| Ablation-of-ours | STAC without substitution repair | Isolates the contribution of entailment-based repair |
| Soundness audit | Instrument runtime to detect undeclared reads/writes/caching on a sample of real components; report fraction of certified assemblies that would be unsound under honest-declaration failure | Quantifies the real-world significance ceiling of the load-bearing assumption |

### Why this setup validates the claim

The central claim is that a typed safety interface composes into a global invariant proof that trial-run review cannot supply, and that this proof survives substitution. The Sage-Med-Harness suite is the right substrate because its composer already produces candidate assemblies, so any difference in certified-safety outcomes is attributable to STAC's closure layer rather than to a different search space. The primary metric — certified-assembly rate with zero runtime invariant violations — is chosen because it is the only metric that can distinguish a *declared* certificate from a *true* one: a method could certify many assemblies cheaply, so we pair certification with observed runtime violations on held-out executions. Baseline 1 tests the sub-claim that sampling runtime behavior misses interaction violations; Baseline 2 tests the sub-claim that audit scores cannot compose; Baseline 3 tests whether the full `(Pre, Post, Inv, Eff)` lattice is needed or whether footprints suffice. The ablation isolates substitution repair: if repair contributes nothing, the ablation should match STAC, which would refute our claim that entailment-based repair preserves established obligations. The soundness audit measures the gap between declared and actual `Eff` footprints on a sample of real components, reporting what fraction of certified assemblies would be unsound under honest-declaration failure, thereby bounding the significance ceiling of the load-bearing assumption.

### Expected outcome and causal chain

**vs. Sage-Med-Harness composer** — On a case where two assembled components (e.g., a retrieval tool and a summarizer) both write to a shared patient-record field, the composer produces an assembly that passes its evaluator's trial runs because those runs never exercise the colliding write order. Our method instead flags a disjointness obligation from the `Eff` footprint collision and either rejects or substitutes, so we expect a visible gap in runtime invariant violations on the interaction-heavy diagnosis and trial-analysis cases, with near-parity on single-tool pathology cases where no collision exists.

**vs. per-component audit-score thresholding** — On a case where every component individually scores above threshold but their `Post`/`Pre` chain is broken (a component's postcondition does not entail the next component's precondition), thresholding certifies the assembly because scores are additive and silent on ordering. Our method rejects at the first unsatisfied `Pre`, so we expect thresholding to certify more assemblies but with a markedly higher violation rate concentrated exactly on multi-component chains, while STAC's certified set stays violation-free.

**vs. composer + untyped footprint checking only** — On a case where footprints are disjoint but a component's `Inv` (e.g., "no PHI leaves the session") is violated by a downstream tool's effect, footprint-only checking passes the assembly because it never records interaction invariants. Our method accumulates `Inv` obligations into the global check, so we expect the footprint-only baseline to match STAC on collision cases but diverge sharply on PHI-tagged and invariant-bearing cases, revealing where `Inv` carries the safety load.

**vs. soundness audit (load-bearing assumption)** — On a sample of real components instrumented to detect undeclared reads/writes/caching, we expect a non-zero fraction of components to exhibit effects outside their declared `Eff` footprint. The audit reports the fraction of certified assemblies that would be unsound under honest-declaration failure, quantifying the significance ceiling: if this fraction is large, the certified subset must be restricted to monitor-wrapped components, and the coverage fraction of the library becomes part of the claim.

### What would falsify this idea

If STAC's certified assemblies show runtime invariant violations at a rate statistically indistinguishable from the composer baseline, or if its certification advantage is uniform across all case subsets rather than concentrated on interaction-heavy and invariant-bearing cases where the predicted failure mode lives, or if the soundness audit reveals that the declared `Eff` footprint diverges from actual runtime behavior for a majority of components such that the certified subset is too small to be useful, then the compositional closure is not measuring global safety and the central claim is wrong.

## References

1. Sage-Med-Harness: Scaling Medical Agents with a Co-Evolving Component Ecosystem
