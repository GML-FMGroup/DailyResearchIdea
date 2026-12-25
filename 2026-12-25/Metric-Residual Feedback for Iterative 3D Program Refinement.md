# Metric-Residual Feedback for Iterative 3D Program Refinement in Vision-Language Models

## Motivation

Existing spatial coding evaluations treat a VLM's executable 3D program as a single forward-pass artifact: Spatial Coding First Exam scores one-shot reconstruction via macro-average AbsRel and delta_1 and never re-queries the model after exposing its errors, while SpatialReasoner likewise assumes a one-shot perception-to-reasoning handoff with explicit 3D representations that are never revised. The root cause is structural rather than a data or scale gap: the benchmark's interface returns only a scalar score after generation ends, so no mechanism exists to convert metric residuals into a revisable state that the generator can act on, making it impossible to distinguish a model whose first program happens to be self-consistent from one that can actually correct geometric error.

## Key Insight

Because the depth/geometry residual of an executable 3D program is a deterministic, differentiable-in-input function of the program itself, returning it as a structured, scene- and object-indexed error map rather than a scalar score creates a closed feedback loop in which iterative error reduction is a directly observable property separable from one-shot self-consistency.

## Method

## MIRROR: Metric-Residual Refinement of Executable 3D Programs

### (A) What it is
MIRROR is an evaluation-and-inference protocol in which a vision-language model receives an uncalibrated RGB image, emits an executable 3D scene program, and then iteratively re-emits a revised program conditioned on a structured **metric residual packet** computed by executing the previous program against available ground-truth geometry. Its outputs are a sequence of programs P_0, P_1, ..., P_K and a per-iteration refinement score that separates one-shot self-consistency from residual-driven correction.

**Load-bearing assumption (stated explicitly):** MIRROR assumes that a frozen VLM can convert a signed, object-indexed metric residual packet (per-object depth bias, log-scale error, centroid offset, ranked worst regions) into a program revision that reduces AbsRel — i.e., that the residual is both a sufficient statistic of the geometric error and an actionable instruction the model can execute without a learned corrector. This assumption is tested, not presumed: we add an explicit actionability gate and a residual-attribution check (below), and we restrict the primary metric to scenes where the residual is provably sufficient (metric/placement errors), reporting topological/index-matching failure modes separately.

### (B) How it works

```pseudocode
# Inputs: image I, ground-truth geometry G (depth map + camera intrinsics/pose),
#         max iterations K = 5, convergence tolerance tau = 1e-3
P_0 = VLM.generate_program(I)                      # one-shot, no feedback
for k in 0..K-1:
    D_k, S_k, V_k = execute(P_k, G.intrinsics)     # depth render, semantic mask, RGB render
    R_k = residual_packet(D_k, S_k, V_k, G)        # structured, indexed residual
    if R_k.global_absrel < tau: break
    P_{k+1} = VLM.revise_program(I, P_k, R_k)      # same model, residual-conditioned
    # actionability gate: verify the emitted diff targets the top-m ranked regions
    A_k = residual_attribution(P_k, P_{k+1}, R_k)  # fraction of changed regions in top-m

# residual_packet returns, per object index o and per image region r:
#   depth_absrel[o], depth_bias[o] (signed), scale_error (global log-scale),
#   bbox_iou[o], centroid_offset_px[o], normal_error_deg[o],
#   plus a top-m ranked list of worst regions with their signed residuals.
# The packet is rendered as a compact JSON + a residual heatmap image overlay.
```

The residual packet is **signed and indexed**, not scalar: it reports per-object signed depth bias, global log-scale error, centroid offsets, and surface-normal error, with the m worst regions ranked by contribution to AbsRel. The VLM sees the residual heatmap overlaid on the input image alongside the JSON, and must emit a program diff or full revised program. Refinement score per iteration is `RS_k = (AbsRel(P_0) - AbsRel(P_k)) / (AbsRel(P_0) - AbsRel(P_oracle))`, where `P_oracle` is a ground-truth-program reference (operationalized as a program generated from ground-truth geometry by a deterministic parser); we also report raw per-iteration delta-AbsRel and delta-delta_1.

**Actionability gate and sufficiency diagnostics (concrete):** Before claiming `RS_k` measures refinement, we verify per iteration that the model's emitted diff actually targets the top-m ranked regions: `A_k = |changed_regions(P_k, P_{k+1}) ∩ top_m(R_k)| / |changed_regions(P_k, P_{k+1})|`, and we require `A_k ≥ 0.5` for a revision to count as residual-attributed. We also compute a packet-to-error correlation diagnostic on a held-out set: Spearman correlation between packet-reported per-object residuals and actual program-vs-ground-truth geometric error, and we flag scenes where the packet's top-m regions do not cover the actual dominant error source (topological misparses, index permutation, merged instances, missing objects, occlusion). The primary metric is restricted to scenes where the residual is provably sufficient (metric/placement errors); index-matching failure rate is reported separately. As a separate reported condition (not the primary method), we allow a small trained residual-to-parameter update head (2-layer MLP, hidden=256, GeLU) to test whether the residual interface is actionable when a learned corrector is permitted; this condition is reported alongside, not substituted for, the frozen-VLM condition.

### (C) Why this design
We chose a **signed, object-indexed residual packet over a scalar AbsRel score** because a scalar cannot tell the generator which object is misplaced or whether the error is a global scale error versus a local depth bias, accepting the cost that the packet requires per-object ground-truth segmentation and camera intrinsics that a purely scalar benchmark does not need. We chose **in-context revision of the same frozen VLM over fine-tuning a refinement head** because the goal is to measure the model's native capacity to act on metric feedback rather than to add a learned corrector that could mask the generator's weakness, accepting the cost that refinement quality is bounded by the base model's instruction-following and that no gradient signal is exploited. We chose **rendered residual heatmap plus JSON over text-only residuals** because spatial errors are themselves spatial and a text list of numbers forces the model to re-localize them from scratch, accepting the cost of a multimodal feedback channel and additional prompt tokens per iteration. This is not a variant of the feed-forward Spatial Coding First Exam protocol (E6) nor of SpatialReasoner's one-shot explicit-representation handoff (E3, E11): those pipelines terminate at the first generated program and expose only post-hoc scores, whereas MIRROR makes the 3D representation a revisable state with a structured error interface that did not previously exist.

### (D) Why it measures what we claim
The quantity `RS_k`, the normalized per-iteration AbsRel reduction, measures **residual-driven refinement capability** because it conditions on the model's own P_0 and divides by the gap to an oracle program, under the assumption that the residual packet is a sufficient statistic of the geometric error between P_k and G; this assumption fails when the error is a structural/topological misparse (e.g., a missing object or wrong room connectivity) that no per-object depth residual can express, in which case `RS_k` reflects only local metric correction and understates the model's true failure. The quantity `depth_bias[o]` (signed per-object residual) measures **localizable geometric error** because it is computed by executing the program and comparing rendered depth to G under the assumption that object indices in the program align with ground-truth instance masks; this assumption fails under index-permutation or merged-instance errors, in which case the bias reflects a matching artifact rather than a placement error. The quantity `scale_error` (global log-scale) measures **metric calibration** because log-depth differences are invariant to per-object placement under the assumption that the camera intrinsics used at execution match G's; this assumption fails for uncalibrated inputs with unknown focal length, in which case scale error conflates focal-length error with program error. The quantity `delta_AbsRel_k = AbsRel(P_k) - AbsRel(P_{k-1})` measures **genuine error correction rather than stochastic resampling** because we additionally require that the corrected regions coincide with the top-m regions named in R_{k-1} (actionability gate `A_k ≥ 0.5`), under the assumption that the ranked residual list is faithful to the dominant error source; this assumption fails when the dominant error is unranked (e.g., occlusion), in which case the delta reflects incidental improvement.

## Contribution

(1) MIRROR, a closed-loop refinement protocol and structured metric-residual interface that turns an executable 3D program into a revisable state, together with a normalized refinement score that separates one-shot self-consistency from residual-driven correction. (2) A signed, object-indexed residual packet design (per-object depth bias, global log-scale error, centroid offset, normal error, ranked worst regions, plus a rendered residual heatmap) and an empirical design principle for which residual channels a VLM can actually act on versus ignore. (3) A diagnostic analysis protocol that attributes per-iteration error reduction to the specific residual channels named in the previous packet, enabling falsification of the claim that improvement is residual-driven.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | Spatial Coding First Exam (E6) | Uncalibrated RGB, ground-truth geometry, multi-domain scenes. |
| Dataset (transfer) | SpatialRGPT-Bench and 3DSRBench | Tests whether residual-driven refinement transfers across domains. |
| Primary metric | AbsRel reduction under residual feedback | Directly measures metric correction, not one-shot accuracy. |
| Baseline | One-shot Spatial Coding First Exam protocol | Tests whether feedback adds anything beyond first emission. |
| Baseline | Scalar-AbsRel feedback variant | Tests whether signed, object-indexed residuals matter. |
| Baseline | Permuted-index signed-residual variant | Tests whether indexing itself, not just feedback, drives gains. |
| Baseline | SpatialReasoner explicit-representation handoff | Tests whether a revisable state beats one-shot handoff. |
| Ablation-of-ours | Text-only residual packet, no heatmap | Tests whether spatial residual rendering is necessary. |
| Diagnostic | Packet-to-error correlation + actionability gate | Validates sufficiency assumption and flags failure modes. |

### Why this setup validates the claim

The central claim is that making the executable 3D program a revisable state with a signed, object-indexed metric residual interface yields correction that one-shot generation cannot reach. Spatial Coding First Exam is the right substrate because it already provides uncalibrated RGB images, ground-truth depth and intrinsics, and executable-program outputs, so the only manipulated variable is whether and how residual feedback is delivered. The one-shot baseline isolates the value of any feedback at all; the scalar-AbsRel variant isolates the value of the packet's signed, indexed structure over a single number; the permuted-index variant isolates the value of the indexing itself over mere extra feedback; the SpatialReasoner handoff isolates the value of iterated revision over a single explicit-representation pass; and the text-only ablation isolates the value of the rendered residual heatmap. AbsRel reduction conditioned on the model's own P_0 is the right primary metric because it normalizes out base-model competence and directly detects residual-driven refinement rather than stochastic resampling. The packet-to-error correlation diagnostic and actionability gate validate the load-bearing sufficiency assumption: if the packet is not a sufficient statistic or the model's diff does not target the top-m regions, the claimed refinement capability is not supported. We scope the first experiment to a single domain (tabletop scenes) with a pre-existing executable program format and pre-computed instance masks, and report a pilot run on 50 scenes with K=3 iterations before scaling to all domains and K=5.

### Expected outcome and causal chain

**vs. One-shot Spatial Coding First Exam protocol** — On a case where a tabletop scene has a plausible but globally mis-scaled object layout, the one-shot baseline emits a program with a consistent log-scale error and terminates because it has no error signal. Our method instead receives the global log-scale residual and the ranked worst regions, re-emits a rescaled program, and converges within a few iterations. We expect a clear gap in mean AbsRel on scenes with systematic scale or placement bias, but near-parity on scenes where the first program is already geometrically sound.

**vs. Scalar-AbsRel feedback variant** — On a case where three objects are present and only one is misplaced, the scalar variant reports a single AbsRel number, so the model cannot tell which object to move and tends to perturb all three or none. Our method instead reports per-object signed depth bias and centroid offset, letting the model localize the single misplaced object and leave the others fixed. We expect the signed-packet variant to show higher per-iteration AbsRel reduction and fewer collateral regressions on correctly placed objects than the scalar variant.

**vs. Permuted-index signed-residual variant** — On the same three-object case, the permuted variant delivers the same signed residuals but with object indices randomly permuted, so the model receives structured feedback that is misaligned with the scene. We expect the structured variant to beat the permuted variant on per-iteration AbsRel reduction and actionability gate `A_k`, demonstrating that the indexing itself, not just additional feedback, drives gains.

**vs. SpatialReasoner explicit-representation handoff** — On a case where a multi-step 3D question requires correcting an early perception error, the handoff baseline commits to its explicit 3D representation once and propagates the error through reasoning. Our method instead treats the program as a revisable state and feeds back the rendered-versus-ground-truth residual, so the early error is corrected before later steps. We expect the largest gains on multi-step questions whose first program has a detectable metric residual, with smaller gains on questions where the initial representation is already accurate.

### What would falsify this idea

If the residual-driven gain is uniform across scenes rather than concentrated on cases with large signed or scale residuals in the packet, or if the actionability gate `A_k` is low (the model's diff does not target the top-m regions), the refinement is likely stochastic resampling rather than genuine residual-conditioned correction. Likewise, if the signed-packet variant matches the scalar variant, the permuted-index variant matches the structured variant, and the text-only ablation matches the heatmap variant, the claimed value of the structured spatial residual interface is unsupported.

## References

1. Spatial Coding First Exam: Evaluating Native Spatial Coding of VLMs in Metric Space
