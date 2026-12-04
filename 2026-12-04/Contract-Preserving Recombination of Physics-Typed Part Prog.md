# Contract-Preserving Recombination of Physics-Typed Part Programs for Simulation Asset Generation

## Motivation

Simulation asset generation now produces per-part physical models (USDCraft v2) and per-asset physical predictions (PhysX-3D), but neither provides a compositional guarantee that physical-typed part programs remain simulation-stable when parts are recombined or when a fix learned on one object is transferred to a structurally different object. The root cause is structural: stability is validated per object in isolation, so the harness accumulates fixes without any representation of the interface conditions under which a fix is valid, and the dual-branch predictor outputs physical properties without any part-level composition contract. Consequently, recombination and fix transfer are unverified operations whose stability is discovered only after simulation, not before.

## Key Insight

If every part-level physical model carries an explicit typed stability contract over its interface quantities (contact normals, mass ratios, friction cones, support polygons), then whole-object stability under recombination and fix transfer becomes a contract-composition check that can be decided statically before any simulation, because stability of a composed assembly is implied by the conjunction of part contracts plus interface compatibility conditions rather than by re-simulating the whole.

## Method

**What it is.** We introduce **CPC** (Compositional Physics Contracts), a layer that sits between a physics-typed part program and the simulation harness. Its input is a part program (as emitted by a USDCraft-v2-style coding agent) plus a library of accumulated harness fixes; its output is either a *certified* whole-object asset whose composed contract is satisfied, or a *localized contract violation* naming the part pair and interface quantity that fails, which is routed back as a fix target.

**Load-bearing assumption (stated explicitly).** CPC assumes that whole-assembly simulation stability is implied by the conjunction of per-part typed contracts plus pairwise interface compatibility predicates over adjacent parts (normal-cone intersection, bounded mass-ratio difference, friction-cone containment, support-polygon centroid coverage), so a static pairwise check can certify an assembly without simulating it. This assumption is a conservative over-approximation of the pairwise support relation but an under-approximation of global equilibrium: it can certify assemblies that are globally unbalanced when a part is supported by a non-adjacent part through a long kinematic chain. CPC therefore treats pairwise predicates as necessary-but-not-sufficient pre-filters and conditions certification on a global support-graph closure plus an empirically calibrated soundness bound (certified-but-failed rate measured against simulation), so the contribution is a static pre-filter that prunes candidates plus a calibrated residual simulation budget, not static certification replacing simulation.

**How it works.**

```pseudocode
# Phase 1: contract extraction (per part, static)
for part p in program.parts:
    C[p] = TypedContract(
        mass_ratio   = m(p) / m(parent(p)),          # from geometry+material
        friction     = mu(p),                         # material table
        support_poly = convex_hull(contact_patches(p)),
        normal_cone  = cone(normals(contact_patches(p)), half_angle=15deg),
        solver_params= stability_rules(material(p), geometry(p))  # USDCraft v2 rules
    )

# Phase 2: interface compatibility (per adjacent pair) — necessary-but-not-sufficient pre-filter
for (p, q) in program.adjacency:
    I[p,q] = InterfaceConstraint(
        normal_cone(p) ∩ normal_cone(q) != ∅,
        |mass_ratio(p) - mass_ratio(q)| < tau_mass,     # tau_mass = 0.5
        friction_cone(p,q) ⊇ gravity_projection(p,q),
        support_poly(p) ∩ support_poly(q) covers centroid(q)
    )

# Phase 2b: global support-graph closure (transitive support relation)
G = build_contact_graph(program.parts, program.adjacency)
S = transitive_support_closure(G, ground_set=parts_touching_ground(program))
# S is the set of parts reachable from ground through the support relation
C_global = GlobalMomentBalance(
    support_union = union_{p in S} support_poly(p),
    com_whole     = center_of_mass(program.parts),
    predicate     = support_union covers com_whole
)

# Phase 3: composed contract check (static, no simulation)
C_whole = Compose({C[p]}, {I[p,q]}, C_global)
if C_whole.satisfied:
    emit CERTIFIED(program, C_whole)
else:
    violation = argmin_{(p,q), quantity} margin(I[p,q])
    emit VIOLATION(violation) -> fix_target

# Phase 4: fix transfer under contract preservation
for fix f in harness.fixes:
    # f was learned on object O_src with contract C_src
    if C_src.interface_signature ⊆ C_target.interface_signature:
        apply f to target with C_target
        re-check Phase 3 on affected part pairs only
    else:
        mark f as non-transferable; record missing interface predicate
```

**Why this design.** We chose typed interface contracts over re-simulating every recombined whole because simulation-based validation (the USDCraft v2 default) scales with the number of recombination candidates, whereas contract composition is linear in the number of adjacent part pairs; we accept the cost that the contract is a conservative over-approximation and may reject some assemblies that would in fact simulate stably. We chose *interface-local* fix transfer (Phase 4 re-checks only affected pairs) over global re-validation because a fix learned for a friction-cone violation on a mug handle does not logically depend on the mug's base geometry; we accept the cost that a fix whose validity secretly depends on a global property (e.g., total mass) will be mis-transferred unless that property is promoted into the interface signature. We chose convex-hull support polygons and a fixed 15° normal cone over learned contact predictors because the contract must be checkable without a network at composition time; we accept the cost of losing fine-grained contact geometry. A domain expert would not describe CPC as a variant of USDCraft v2's harness: the harness stores fixes as unstructured patches applied per object, whereas CPC makes the *validity condition of each fix* an explicit typed predicate over interface quantities, so fix transfer becomes a set-inclusion check on interface signatures rather than a similarity lookup.

**Why it measures what we claim.** The composed-contract satisfaction flag measures *compositional stability* because the named assumption is that part-level stability plus interface compatibility (nonempty normal-cone intersection, bounded mass-ratio difference, friction-cone containment, support-polygon centroid coverage) is sufficient for whole-assembly static equilibrium; this assumption fails when a part is supported by a non-adjacent part through a long kinematic chain, in which case the flag reflects only pairwise feasibility and not global equilibrium. The interface-signature inclusion test measures *fix transferability* because the assumption is that a fix's validity depends only on the interface predicates it was derived from; this assumption fails when a fix implicitly encodes a global mass or inertia condition, in which case the test reflects syntactic predicate matching rather than semantic applicability. The margin to the nearest violated interface quantity measures *where to target the next fix* because the assumption is that the binding constraint at the margin is the one whose relaxation would most improve stability; this assumption fails when two constraints are coupled (e.g., friction and mass ratio trade off), in which case the margin reflects a single-constraint sensitivity rather than the joint improvement direction.

## Contribution

['A typed stability-contract layer (CPC) for physics-typed part programs that makes whole-object stability under recombination a static contract-composition check, with interface constraints over normal cones, mass ratios, friction cones, and support polygons.', "A contract-preserving fix-transfer operation that replaces USDCraft v2's per-object fix accumulation with an interface-signature inclusion test, localizing re-validation to affected part pairs.", 'A violation-localization signal (margin to nearest violated interface quantity) that converts a failed composed contract into a concrete fix target for the coding agent.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Recombined everyday-object assemblies from USDCraft v2 harness | Exercises part-pair interfaces where contracts bind |
| Primary metric | Compositional stability rate under the everyday-action library | Directly tests whole-assembly static equilibrium claim |
| Secondary metric | False-certification rate (certified-but-failed-in-simulation) | Directly measures soundness bound of pairwise pre-filter |
| Baseline | USDCraft v2 per-object simulation repair | Tests whether interface contracts beat per-object repair |
| Baseline | Global re-validation of every recombination candidate | Tests whether interface-local transfer matches full re-sim |
| Baseline | Rule-based stability rules without composed contracts | Tests whether typed composition adds over solver-param rules |
| Ablation-of-ours | CPC without Phase 4 fix transfer (contracts only) | Isolates whether transfer, not just checking, drives gains |
| Ablation-of-ours | CPC without Phase 2b global support-graph closure (pairwise only) | Isolates whether global closure reduces false certifications |

### Why this setup validates the claim

The central claim is that a composed typed contract over adjacent part pairs predicts whole-assembly stability well enough to certify assets without simulating every recombination, and that interface-local fix transfer preserves validity. The dataset of recombined assemblies is the right substrate because it forces the interface predicates—normal-cone intersection, mass-ratio difference, friction-cone containment, support-polygon coverage—to actually bind; a single-object dataset would never exercise composition. The per-object-repair baseline tests the sub-claim that composition beats isolated repair; the global-re-validation baseline tests whether interface-local transfer loses anything versus full simulation; the rule-based baseline tests whether typed composition adds information beyond USDCraft v2's stability rules. The ablation isolates fix transfer from contract checking, so a gain attributable to transfer is separable from a gain attributable to rejection of bad assemblies. Compositional stability rate under the everyday-action library is the right metric because it is the property the contract claims to predict; a contract that certifies but then fails in simulation is a direct counterexample, and a contract that rejects but would have simulated stably shows up as lost coverage, not as false confidence. The false-certification rate is reported separately because the pairwise pre-filter is necessary-but-not-sufficient; the global support-graph closure (Phase 2b) is expected to reduce false certifications on non-adjacent support paths, and the ablation without Phase 2b isolates that effect.

### Expected outcome and causal chain

**vs. USDCraft v2 per-object simulation repair** — On a case where a mug handle is recombined onto a base with a different mass ratio, the baseline repairs each object in isolation and never notices that the handle's friction cone no longer contains the gravity projection at the new interface, so it emits a whole that topples under the everyday-action library. Our method instead computes the interface constraint for the (handle, base) pair and rejects or routes a targeted fix because the friction-cone predicate is checked at composition. We expect a noticeable gap on recombined-assembly subsets with mixed-material interfaces and near-parity on single-material assemblies where the baseline's per-object fixes happen to suffice.

**vs. Global re-validation of every recombination candidate** — On a case where an assembly has many adjacent pairs but only one binding interface, the baseline simulates every candidate and pays per-candidate simulation cost, so it either exhausts the harness budget or samples few candidates and misses stable ones. Our method instead composes contracts linearly in adjacent pairs and certifies or localizes without simulation, so it explores more candidates at equal budget. We expect comparable stability rates on certified assets but a larger fraction of stable recombinations discovered, with the gap widening as the number of adjacent pairs grows.

**vs. Rule-based stability rules without composed contracts** — On a case where two parts are individually stable under their solver parameters but their support polygons do not jointly cover the upper part's centroid, the baseline's per-part rules pass both parts and emit an assembly that tips. Our method instead checks support-polygon centroid coverage at the interface and flags the pair. We expect the gap concentrated on assemblies with overhanging or cantilevered parts, with parity on compact stacked assemblies where per-part rules already imply coverage.

### What would falsify this idea

If certified assemblies fail in simulation at the same rate as uncertified ones, or if interface-local fix transfer matches global re-validation only on the exact interface signatures seen in training rather than on novel recombinations, then the composed contract is not measuring compositional stability and the central claim is wrong. A uniform gain across subsets—rather than concentration where the predicted interface failure modes occur—would also indicate the contract is not doing the work we attribute to it.

## References

1. USDCraft v2: Self-Improving Physics-Typed Programmatic Modeling of Everyday Objects for Simulation
