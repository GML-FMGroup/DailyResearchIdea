# Compositional Control Programs with Machine-Checked Semantic Invariants for Controllable Video Generation

## Motivation

Program2Video's DSL compiler treats combination of heterogeneous controls (object motion, camera movement) as mere concatenation of per-control motion fields, with no invariant guaranteeing that the rasterized control video remains a faithful, non-conflicting specification of the joint program. As a result, compositional semantic consistency of the shared vocabulary is unestablished: two individually valid programs can produce overlapping trajectories or contradictory depth/stacking orders when combined, and the frontier's abstract reports no evaluation of combined-program fidelity. This structural gap recurs across controllable video generation systems that unify heterogeneous controls (e.g., FloVD's two-stage flow pipeline, AnimateAnything's motion-flow conversion) without a composition operator whose semantics are preserved under combination.

## Key Insight

A compositional denotational semantics for the DSL, where each program denotes a partial motion field and composition is defined as a guarded merge whose conflict predicate is decidable, makes every combined program either compile to a faithful non-conflicting control video or be rejected with a certified witness — a property concatenation-based rasterization cannot provide because it has no denotation against which to check faithfulness.

## Method

```pseudocode
INPUT: DSL programs P1, P2 (each denoting a partial motion field M_i: Grid -> R^2 x Depth x Order)
OUTPUT: combined control video V_12 or a rejected witness (conflict certificate)

Phase 1 — Denotational interpretation
  For each program P_i, interpret under semantics [[P_i]] -> (M_i, Dom_i, Ord_i)
  where Dom_i is the set of pixels claimed, Ord_i the stacking depth/order map,
  M_i the per-pixel motion vector. (Compiler already computes M_i; we expose
  Dom_i and Ord_i as first-class denotations.)

Phase 2 — Composition operator  (guarded merge)
  Dom_12 = Dom_1 ∪ Dom_2
  For each pixel p in Dom_1 ∩ Dom_2:
    conflict if ||M_1(p) - M_2(p)|| > tau_motion (=1 px/frame)
             or |Ord_1(p) - Ord_2(p)| > tau_order (=0, strict stacking)
  If any conflict: emit ConflictCertificate C = {(p, M_1(p), M_2(p), Ord_1(p), Ord_2(p))}
  Else: M_12(p) = M_1(p) if p in Dom_1\Dom_2 else M_2(p) if p in Dom_2\Dom_1
        else (M_1(p)+M_2(p))/2 with Ord_12(p) = Ord_1(p)  (tie broken by program order)

Phase 3 — Faithfulness proof obligation (ground-truth anchored)
  Rasterize M_12 -> control video V_12 (existing rasterizer).
  Load the template's exact rendered control video V_gt (deterministic execution
  provides V_gt and its analytic per-pixel field M_gt).
  Compute an occlusion/coverage mask Occ(p,t) = 1 if p is within 1 pixel of a
  motion discontinuity in M_12 or M_gt, else 0.
  Discharge obligation: for every pixel p and frame t with Occ(p,t)=0,
    ||V_12[p,t] - V_gt[p,t]||_2 <= tau_raster (=0.5 px)
    and coverage(V_12)[p,t] == 1 iff p in Dom_12.
  Boundary pixels (Occ=1) are excluded from the tolerance check and reported
  separately as a boundary-error distribution; a program is rejected with
  RasterWitness only if the non-boundary mismatch rate exceeds 1% of claimed pixels.

Phase 4 — Joint motion field + video model
  Feed V_12 to the video generator (unchanged from Program2Video).
  Record whether generator output preserves the joint field (fidelity eval).

(D) Linking assumptions (stated explicitly)
  D1. The faithfulness obligation measures faithful rasterization because it is
      equivalent to the assumption that the rasterizer's output agrees with the
      template's ground-truth control video on non-boundary pixels; this assumption
      fails when the rasterizer interpolates at object boundaries, in which case the
      obligation reports a boundary mismatch that reflects interpolation rather than
      semantic infidelity. We handle this by excluding Occ=1 pixels from the tolerance
      check and reporting their error distribution separately.
  D2. Joint-field fidelity (extract_flow(output) vs M_12) measures compositional
      semantic consistency because it is equivalent to the assumption that the
      generator's output flow is a sufficient statistic of the joint program
      denotation (i.e., no prior-driven motion outside M_12); this assumption fails
      when the generator hallucinates motion on low-texture regions, in which case
      the metric reflects generator prior rather than program faithfulness. We
      quantify this failure mode by measuring output-flow mass outside Dom_12.
```

**Why this design.** We chose a denotational (partial-motion-field) semantics over an operational concatenation because only a denotation gives a surface against which faithfulness can be checked pixel-by-pixel, accepting the cost that every DSL construct must be given a total interpretation (we restrict to constructs with decidable denotations and reject non-denotable ones at authoring time). We chose a guarded merge with explicit conflict predicates (tau_motion, tau_order) over silent overwrite because concatenation cannot distinguish benign overlap from contradictory motion, accepting the cost that some legitimate artistic overlaps (e.g., intentional motion blur blends) are rejected and must be authored as a single program. We chose to discharge the faithfulness obligation by comparing the rasterized video V_12 against the template's exact rendered control video V_gt (with boundary pixels handled by an explicit occlusion mask) rather than trusting the rasterizer or re-extracting flow from V_12, because the rasterizer is exactly the component whose fidelity is in question and a self-referential extract_flow(V_12) check would only detect self-inconsistency; the cost is loading V_gt per program (cheap relative to video generation) and defining an occlusion mask. A domain expert would not describe this as a variant of Program2Video's compiler because Program2Video has no composition operator with a conflict predicate and no proof obligation over rasterization — its combination is concatenation. Nor is it a variant of FloVD or AnimateAnything, which convert controls to flow fields but provide no compositional invariant or conflict certificate.

**Why this measures what we claim.** The conflict predicate `||M_1(p)-M_2(p)|| > tau_motion` measures *non-conflicting specification* because it is equivalent to the assumption that the two programs' denotations agree on overlapping support up to one pixel per frame, which is the physical resolution of the control video; this assumption fails when the two controls legitimately encode different temporal frequencies on the same pixel (e.g., a fast object on a slowly panning background), in which case the predicate reports a conflict that is actually a resolution artifact rather than a semantic contradiction. The faithfulness obligation `||V_12[p,t] - V_gt[p,t]||_2 <= tau_raster` on non-boundary pixels measures *faithful rasterization* because it is equivalent to the assumption that the rasterizer's output matches the template's ground-truth control video away from motion discontinuities; this assumption fails when the rasterizer interpolates at object boundaries, in which case the obligation reports a boundary mismatch that reflects interpolation rather than a semantic infidelity (we exclude Occ=1 pixels and report their error separately). Combined-program fidelity (evaluated by comparing generator output flow to M_12) measures *compositional semantic consistency* because it is equivalent to the assumption that the video model's output flow is a sufficient statistic of the joint program's denotation; this assumption fails when the generator hallucinates motion not specified by M_12, in which case the metric reflects generator prior rather than program faithfulness (we quantify this by measuring output-flow mass outside Dom_12).

## Contribution

["A compositional denotational semantics for Program2Video's DSL with a guarded-merge composition operator, a decidable conflict predicate over overlapping motion/depth fields, and a machine-checkable faithfulness proof obligation that either certifies a combined control video or emits a conflict/raster witness.", 'A design principle: combined-program fidelity (joint object + camera motion) must be evaluated separately from single-control fidelity, because concatenation-based compilers can pass single-control tests while violating joint faithfulness — demonstrated by a combined-program benchmark.', 'A conflict-certificate dataset and evaluation protocol over augmented motion-graphics templates, enabling reproducible measurement of compositional semantic consistency in controllable video generation.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | Augmented motion-graphics templates (Program2Video) | Deterministic execution yields exact ground-truth motion fields and exact rendered control videos V_gt |
| Primary metric | Joint-field fidelity: extract_flow(output) vs M_12, restricted to pixels in Dom_12 | Directly tests compositional semantic consistency; out-of-support flow mass reported separately to quantify generator prior |
| Secondary metric | Non-boundary rasterization error: ||V_12 - V_gt||_2 on Occ=0 pixels; boundary-error distribution on Occ=1 pixels | Ground-truth-anchored check of rasterizer fidelity, avoiding self-referential extract_flow(V_12) |
| Baseline | Program2Video concatenation | Tests whether guarded merge beats silent overwrite |
| Baseline | FloVD-style flow conditioning | Tests whether denotational merge adds conflict handling |
| Baseline | AnimateAnything two-stage flow guidance | Tests whether proof obligation improves fidelity |
| Ablation-of-ours | Guarded merge without faithfulness obligation | Isolates rasterization-check contribution |
| Ablation-of-ours | Guarded merge with self-referential extract_flow(V_12) check (original Phase 3) | Quantifies the tautology risk of the original obligation |
| Control experiment | Output-flow mass outside Dom_12 | Quantifies failure mode F (generator hallucination on low-texture regions) |

### Why this setup validates the claim

The central claim is that a denotational partial-motion-field semantics with a guarded merge yields compositional invariants that concatenation-based combination cannot provide. The dataset choice matters because deterministic motion-graphics templates give exact ground-truth motion fields and exact rendered control videos V_gt, so the joint field M_12 and the rasterization target are known rather than estimated — this makes both the fidelity metric and the faithfulness obligation genuine tests rather than noisy proxies. Program2Video concatenation is the critical baseline: it is the closest existing mechanism, and if our guarded merge does not beat it on overlapping-support cases, the conflict-predicate sub-claim fails. FloVD and AnimateAnything test a different sub-claim — that exposing Dom and Ord as first-class denotations matters beyond merely conditioning on flow — since both convert controls to flow but neither composes partial fields with conflict certificates. The ablation isolates the faithfulness obligation: if removing the ground-truth-anchored rasterization check leaves fidelity unchanged, the proof obligation is not doing work and the design's stated justification is wrong. The self-referential ablation directly tests the adversarial alert by comparing the original extract_flow(V_12) check against the ground-truth-anchored check, measuring how often the former rejects boundary-heavy programs or becomes vacuous. The control experiment measures output-flow mass outside Dom_12 to quantify the generator-prior failure mode F, ensuring that fidelity gains are not merely artifacts of the generator ignoring the control video. The primary metric, extract_flow(output) versus M_12 restricted to Dom_12, is the right detector because it measures exactly the compositional semantic consistency the method claims, and it is sensitive to the predicted failure mode (generator drift on merged fields) rather than to generic video quality.

### Expected outcome and causal chain

**vs. Program2Video concatenation** — On a case where two programs claim the same pixel with contradictory motion (e.g., a foreground object trajectory overlapping a background pan), concatenation silently overwrites, producing a control video whose flow is one program's field on the overlap, so the generator receives an internally inconsistent specification and output flow diverges from either intended field. Our method instead detects the overlap via the conflict predicate and either emits a certificate or averages under a tie-break, so the generator receives a single consistent M_12. We expect a noticeable fidelity gap concentrated on overlapping-support subsets, with near-parity on disjoint-support subsets.

**vs. FloVD-style flow conditioning** — On a case where two controls encode different temporal frequencies on the same pixel (fast object over slow pan), FloVD-style conditioning accepts the combined flow without a notion of claimed support, so boundary interpolation blends the two motions and the output shows ghosting at the overlap. Our method instead marks Dom_1 ∩ Dom_2 explicitly and applies the guarded merge, so the overlap is either rejected or resolved before rasterization. We expect our method to show lower boundary-flow error specifically on high-temporal-frequency overlap cases, with parity on single-program cases.

**vs. AnimateAnything two-stage flow guidance** — On a case where the rasterizer interpolates at object boundaries, the two-stage flow guidance inherits the rasterized field without checking it against the intended denotation, so a rasterization artifact propagates into the generated video and appears as flicker or object disappearance. Our method instead discharges the faithfulness obligation by comparing V_12 against the template's exact rendered control video V_gt on non-boundary pixels, rejecting mismatches with a RasterWitness. We expect our method to reject a small fraction of boundary-heavy programs and, on accepted programs, to show reduced flicker relative to the baseline.

**vs. self-referential extract_flow(V_12) check (ablation)** — On boundary-heavy programs, the self-referential check compares the rasterizer's output to its own inverse, so it either rejects nearly all such programs (if tau_raster=0.5 px is enforced globally) or becomes vacuous (if loosened). Our ground-truth-anchored check with explicit occlusion masking avoids both failure modes. We expect the self-referential ablation to show either a high rejection rate on boundary-heavy programs or a near-zero mismatch rate that does not correlate with actual V_12 vs V_gt error, while our check shows a calibrated boundary-error distribution and a non-boundary mismatch rate below 1%.

**Control experiment (output-flow mass outside Dom_12)** — On low-texture regions, the generator may hallucinate motion not specified by M_12. We measure the fraction of output-flow mass outside Dom_12 and expect it to be small (e.g., <5%) on textured scenes but larger on low-texture scenes, quantifying failure mode F and confirming that fidelity gains are not merely artifacts of the generator ignoring the control video.

### What would falsify this idea

If our fidelity gain over Program2Video concatenation is uniform across overlapping and disjoint-support subsets rather than concentrated on overlaps, the conflict-predicate mechanism is not the cause and the central claim is wrong. Likewise, if removing the faithfulness obligation (the ablation) leaves joint-field fidelity unchanged, the proof obligation is inert and the denotational design's stated justification fails; and if the self-referential check shows the same rejection behavior as the ground-truth-anchored check, the adversarial alert's tautology concern is confirmed and the obligation must be redesigned.

## References

1. Program2Video: Visual Programs as a Unified Vocabulary for Controllable Video Generation
