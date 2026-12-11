# Closure-Verified Composition of Programmatic 3D Representations

## Motivation

The 3D Coding formulation (arxiv:2612.17181) proposes a counterfactual protocol that tests whether generated programs preserve intended structure, but treats library learning and part-composition as generation targets rather than as operators that must themselves preserve counterfactual validity. Consequently, a program assembled from individually verified semantic parts (as produced by MeshCoder-style part-decomposed code) can silently violate the protocol because no composition operator carries a validity-preservation obligation, and backend portability claims (e.g., Blender Python scripts lowering to other geometry backends) are asserted without a check that composed programs remain counterfactually valid after lowering.

## Key Insight

Counterfactual validity is preserved under part-composition iff the composition operator commutes with the protocol's intervention map, which reduces to a checkable local condition on the sub-program interfaces rather than a global re-evaluation of the assembled program.

## Method

**A. What it is.** We introduce CVCO (Closure-Verified Composition Operator), a typed composition operator for programmatic 3D representations that takes as input a set of sub-programs each carrying a counterfactual-validity certificate and a declared interface signature, and outputs either a composed program with a composed certificate or a typed rejection identifying which interface obligation failed. The certificate is a small witness record, not a proof object.

**B. How it works.**

```pseudocode
# Inputs: parts P1..Pn, each = (code, interface_sig, cf_certificate)
# cf_certificate = {(intervention_k, observed_structural_delta_k)} for k in 1..K
# interface_sig = (reads: set of geometric handles, writes: set, invariants: set of predicates)
# handle = (part_id, face_id) pair as emitted by the part's Blender API calls

1. INTERFACE_UNIFY(P1..Pn):
     for each pair (Pi, Pj):
        require Pi.writes ∩ Pj.writes = ∅            # write-disjointness
        require Pi.reads ∩ Pj.writes == Pi.reads ∩ Pj.writes  # reads are satisfied
        require Pi.invariants ∧ Pj.invariants is consistent
     return merged interface I* or FAIL(obligation_id)

2. HANDLE_REFINEMENT_CHECK(compose_op, Pi.interface_sig):
     # For operators in {boolean_union, array_repeat}, require the operator to
     # emit a handle-refinement map R: old_handle -> set of new_handles.
     # For operators in {attach, mirror}, R is the identity map by construction.
     if compose_op in {boolean_union, array_repeat}:
        R = compose_op.refinement_map(Pi.interface_sig.writes)
        if not TOTAL(R):   # some old_handle has empty image (destroyed)
           mark Pi.cf_certificate as UNVERIFIED
           route Pi to RESIDUAL_PROBE only (skip step 3 for Pi)
     else:
        R = identity

3. INTERVENTION_PUSHTHROUGH(compose_op, Pi.cf_certificate, R):
     # compose_op is a fixed set of operators: {attach, mirror, boolean_union, array_repeat}
     for each (intervention_k, delta_k) in Pi.cf_certificate:
        if Pi.cf_certificate is UNVERIFIED: skip
        delta_k' = compose_op.push(intervention_k, delta_k, R)   # operator-specific rule
        record (intervention_k, delta_k')
     return pushed certificates

4. RESIDUAL_PROBE(composed_code, pushed_certs, budget B=32 probes):
     # sample B interventions NOT covered by push-through, drawn from the
     # protocol's intervention distribution restricted to I*
     for each sampled intervention m:
        run composed_code under m; record structural_delta
     return residual_violations list

5. EMIT:
     if residual_violations == ∅ and no UNVERIFIED parts remain: return (composed_code, composed_certificate)
     else: return FAIL(residual_violations or UNVERIFIED_part_ids)   # never silently accept
```

The push-through rules are per-operator and finite: `attach` pushes an intervention on part i to the same intervention on the composed program (interventions on part j are unchanged); `mirror` maps a left-part intervention to its mirror image; `boolean_union` pushes to whichever operand contains the affected handle, and is only applied when the handle-refinement map R is total (otherwise the part is downgraded to UNVERIFIED and routed to residual probing); `array_repeat` replicates the intervention across indices, and is only applied when R is total. Hyperparameters: K (certificate size per part, default 8), B (residual probe budget, default 32), and the write-disjointness strictness (strict by default; relaxed mode requires explicit aliasing declarations).

**C. Why this design.** We chose a *local interface obligation* (write-disjointness plus read-satisfaction) over a global re-verification of the composed program because global re-verification makes composition cost grow with program size, whereas the local obligation is checkable in time linear in the number of parts and matches how MeshCoder's part-decomposed Blender scripts are actually structured; the cost we accept is that write-disjointness is too strict for parts that intentionally share a handle (e.g., a fillet that modifies a face another part created), which is why we expose a relaxed aliasing mode. We chose *operator-specific push-through rules* over learning a composition model because the four operators we support have closed-form action on geometric handles, and a learned model would reintroduce exactly the unverified composition the 3D Coding paper flags; the cost is that operators outside the four are not covered and must fall back to residual probing alone. We chose a *bounded residual probe* (B=32) over exhaustive re-evaluation because exhaustive re-evaluation is what makes the original counterfactual protocol expensive at scale; the cost is that residual violations outside the sampled intervention distribution can escape, which we report as a coverage statistic rather than hide. We chose *typed rejection* over best-effort composition because a silently invalid composed program is worse than no program for the downstream editing and manufacturing use cases the 3D Coding taxonomy targets. A domain expert would not describe this as retrieval over a program library (the closest named prior shape, e.g., library-learning retrieval in the 3D Coding taxonomy) because CVCO never selects among stored programs — it *intervenes on the composition operator itself* and checks whether the intervention map commutes, which is a property of the operator, not of any stored item.

**D. Why it measures what we claim.** The interface write-disjointness predicate measures *compositional independence* because the assumption is that a geometric handle written by exactly one part is a sufficient statistic for that part's contribution to structure, so interventions on one part cannot leak into another; this assumption fails when two parts write overlapping handles through aliasing (e.g., a shared vertex buffer), in which case write-disjointness reports independence that the underlying geometry does not have. The push-through certificate measures *counterfactual validity preservation* because the assumption is that each operator's action on geometric handles commutes with the protocol's intervention map for the intervention family it was defined on; this assumption fails for interventions that change topology (e.g., a boolean that splits a face), in which case the pushed certificate reflects the operator's declared action rather than the realized structural delta. The handle-refinement check measures *commutation soundness* because the assumption is that a total handle-refinement map R is a sufficient condition for the pushed delta to be expressible over the composed program's handles; this assumption fails when R is total but the refined handles are not the ones the intervention actually touches (e.g., a boolean that merges two faces into one handle that the intervention then splits), in which case the refinement check passes while the pushed certificate is still approximate. The residual probe count of zero violations measures *closure* because the assumption is that the sampled intervention distribution restricted to the merged interface is representative of the protocol's full distribution; this assumption fails when the protocol's intervention distribution is heavy-tailed over rare handles, in which case zero residual violations reflects sampling coverage rather than genuine closure, which is why we report the coverage statistic alongside the verdict.

## Contribution

['A typed composition operator (CVCO) for programmatic 3D representations that carries per-part counterfactual-validity certificates through four composition operators (attach, mirror, boolean_union, array_repeat) via operator-specific push-through rules and a bounded residual probe.', 'A design principle — local interface obligations (write-disjointness plus read-satisfaction) as the sufficient condition for compositional closure of the counterfactual protocol — that turns the 3D Coding protocol from a per-program test into a per-composition test.', 'A certificate format and rejection taxonomy (interface violation vs. residual violation vs. coverage shortfall) that makes composition failures attributable to a specific obligation rather than to the assembled program as a whole.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | Part-decomposed Blender-script shapes (MeshCoder-style object-code pairs), split into 1,200 train / 300 validation / 500 test compositions; each composition has 3–12 parts | Native part structure matches CVCO's interface assumption; part-count range exercises the linear-cost claim |
| Primary metric | Closure verdict accuracy against held-out counterfactual structural deltas, computed over 200 interventions per test composition (100 sampled from the protocol's intervention distribution, 100 targeted at rare handles in the top 5% tail) | Directly measures whether composition preserves intended structure; the tail split makes the coverage assumption testable |
| Baseline 1 | Global re-verification composition | Tests whether local obligations suffice vs full re-checking |
| Baseline 2 | Best-effort composition without certificates | Tests value of typed rejection over silent acceptance |
| Baseline 3 | Library-retrieval composition (3D Coding taxonomy shape) | Tests operator-intervention claim vs stored-program selection |
| Ablation-of-ours | CVCO with push-through disabled (residual probes only) | Isolates contribution of operator-specific push-through rules |
| Ablation-of-ours | CVCO with handle-refinement check disabled (push-through applied unconditionally) | Isolates contribution of the refinement precondition on boolean_union and array_repeat |

### Why this setup validates the claim

The central claim is that a local, typed composition operator with operator-specific push-through certificates plus bounded residual probing yields closure verdicts that agree with held-out ground-truth counterfactual behavior, at cost linear in part count rather than program size. The dataset choice is load-bearing: part-decomposed object-code pairs give us both the interface signatures CVCO consumes and an independent way to realize true structural deltas under interventions, so the metric is not self-referential. The held-out ground-truth deltas are generated by executing each test composition under the 200 interventions and recording the realized structural delta via the Blender dependency graph; interventions that change topology (boolean splits/merges) are labeled as such and reported as a separate subset. Global re-verification is the baseline that tests the cost/accuracy tradeoff sub-claim: if local obligations are sufficient, CVCO should match it on verdict accuracy while avoiding its size-scaling cost. Best-effort composition tests the typed-rejection sub-claim: it should accept invalid compositions that CVCO rejects, showing up as false-accepts. Library-retrieval tests the operator-intervention sub-claim: it should fail specifically on compositions whose parts are individually valid but whose interaction is novel, since it can only select stored programs. The two ablations isolate whether push-through rules and the handle-refinement precondition, rather than probing alone, carry the accuracy. Closure verdict accuracy is the right metric because it is the exact object CVCO emits; a method that is cheaper but wrong on verdicts is not a win, and a method that is accurate only where push-through applies but not elsewhere would reveal the mechanism gap directly. The tail-sensitivity experiment varies B in {8, 16, 32, 64, 128} and reports verdict accuracy on the rare-handle subset as a function of B, so the B=32 default is justified by a measured accuracy-coverage curve rather than stipulated.

### Expected outcome and causal chain

**vs. Global re-verification composition** — On a case where a composed program has many parts and a deep nesting of array_repeat and boolean_union, the baseline produces correct verdicts but its cost grows with composed program size because it re-evaluates the whole program per intervention. Our method instead checks write-disjointness and read-satisfaction locally and pushes each part's certificate through the operator, so cost grows with part count. We expect near-parity on verdict accuracy overall, with our method's advantage concentrated on the large-part-count subset and a small accuracy dip on topology-changing interventions where push-through is approximate; the handle-refinement check should convert most of that dip into typed UNVERIFIED verdicts rather than false-accepts.

**vs. Best-effort composition without certificates** — On a case where two parts intentionally share a handle (a fillet modifying a face another part created), the baseline produces a silently accepted composed program that is structurally invalid under interventions touching the shared face, because it has no obligation check and no certificate to propagate. Our method instead either rejects with a typed aliasing obligation failure or, in relaxed mode, requires explicit aliasing declarations and then probes the aliased handle. We expect the baseline to show a cluster of false-accepts on shared-handle cases while our method converts most of these into typed rejections, so the gap should be large on the aliasing subset and near zero elsewhere.

**vs. Library-retrieval composition** — On a case where each part matches a stored program but the required composition (say, a mirrored array of boolean-unioned subassemblies) is not present in the library, the baseline produces a nearest stored composition whose structure diverges under interventions on the novel interaction, because it selects among stored items rather than reasoning about the operator. Our method instead intervenes on the operator itself and checks whether the intervention map commutes, so it can certify or reject the novel composition. We expect a clear gap on novel-composition subsets and parity on compositions that happen to be in the library, which is the diagnostic signature of the operator-intervention claim.

**vs. CVCO with push-through disabled** — On a case where a part's certificate covers an intervention family that the operator's push-through rule handles exactly (attach, mirror), the ablation must spend residual probes on interventions that push-through would have covered, so its verdict accuracy should drop on the attach/mirror subset while remaining comparable on boolean_union/array_repeat where push-through is conditional. We expect the gap to be concentrated on attach/mirror compositions, confirming that push-through rules carry accuracy where they are sound.

**vs. CVCO with handle-refinement check disabled** — On a boolean_union that splits a face, the disabled-check variant pushes the certificate through unconditionally and emits a composed certificate whose delta is defined on a destroyed handle, producing false-accepts on topology-changing interventions. We expect the enabled variant to downgrade these parts to UNVERIFIED and route them to residual probing, converting false-accepts into typed rejections; the gap should be concentrated on the topology-changing subset and near zero on attach/mirror.

### What would falsify this idea

If CVCO's verdict accuracy gain is uniform across subsets rather than concentrated on the aliasing, novel-composition, large-part-count, and topology-changing subsets where the predicted failure modes live, then the mechanism story is wrong and the gain is coming from something other than local obligations plus push-through. Likewise, if the push-through-disabled ablation matches full CVCO on verdict accuracy, or if the handle-refinement-disabled ablation matches full CVCO on the topology-changing subset, the operator-specific push-through rules and the refinement precondition are not doing the work we claim.

## References

1. 3D Coding: Foundations, Representations, Methods, Benchmarks, and Applications
