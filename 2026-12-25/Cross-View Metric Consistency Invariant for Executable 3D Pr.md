# Cross-View Metric Consistency Invariant for Executable 3D Program Reconstruction from VLMs

## Motivation

Existing VLM spatial-reconstruction benchmarks evaluate each image independently: Spatial Coding First Exam scores executable 3D programs from a single uncalibrated RGB image using macro-average AbsRel and δ_1, and SpatialReasoner evaluates explicit 3D representations per question, so neither detects whether the same physical scene reconstructed from a second camera pose yields a metrically compatible 3D program. The root cause is structural: no shared invariant links independently generated programs across viewpoints, so view-dependent depth/scale biases can pass single-view fidelity checks while the underlying 3D scene representation is inconsistent under viewpoint change.

## Key Insight

If two independently generated executable 3D programs are truly reconstructions of one physical scene, their camera-pose-normalized geometry must agree within a tolerance fixed by the metric scale of the scene; the residual disagreement is therefore a direct, view-invariant signal of view-dependent spatial coding errors rather than a proxy for them.

## Method

## Cross-View Metric Consistency Invariant (CV-MCI)

**(A) What it is.** CV-MCI is a benchmark-level invariant and scoring protocol that takes a set of RGB images of the same scene captured from different camera poses, asks a VLM to emit an executable 3D program per view, aligns the programs into a shared world frame using the known relative camera poses, and outputs a per-scene consistency score that penalizes view-dependent metric discrepancies beyond a stated geometric tolerance.

**(B) How it works.**

```pseudocode
INPUT: views I_1..I_K of one scene; relative camera poses T_1..T_K (from benchmark metadata);
       tolerance tau (e.g. 5 cm at 1 m scale, or 5% of scene diameter)

PHASE 1 — Independent program generation (no cross-view leakage)
  for k in 1..K:
      P_k = VLM(I_k)                    # executable 3D program: primitives, poses, metric scale
      execute(P_k) -> point cloud S_k, object set O_k, metric scale s_k

PHASE 2 — Shared-frame alignment (closed-form, no learning)
  for k in 1..K:
      S_k^W = T_k^{-1} * S_k             # transform into world frame using known pose
      normalize scale: S_k^W <- S_k^W / median_depth(S_k^W)

PHASE 3 — Pairwise consistency residual
  for each pair (j,k):
      R_jk = Chamfer(S_j^W, S_k^W) + lambda * |s_j - s_k| / max(s_j, s_k)
             + mu * object_pose_disagreement(O_j^W, O_k^W)
      C_jk = 1 - clip(R_jk / tau, 0, 1)

PHASE 4 — Scene consistency score
  C_scene = mean_{j<k} C_jk
  flag view-dependent failure if any C_jk < 0.5
  OUTPUT: C_scene, per-pair residuals R_jk, failure localization (which object/region disagrees)
```

**(C) Why this design.** We chose to align programs using the benchmark's known relative camera poses rather than estimating alignment from the reconstructions themselves, because self-estimated alignment would let a VLM hide view-dependent errors inside a compensating transform, accepting the cost that the protocol requires pose metadata and cannot be applied to truly unposed in-the-wild image sets. We chose a fixed geometric tolerance tau expressed in scene-diameter units rather than a learned discriminator, because a stated tolerance makes the invariant auditable and reproducible across models, accepting the cost that tau must be calibrated per environment type (driving vs. tabletop). We chose to decompose the residual into Chamfer distance, scale ratio, and object-pose disagreement rather than a single scalar, because different VLM failure modes (depth bias vs. object placement drift) produce different residual signatures, accepting the cost of three hyperparameters (lambda, mu, tau) that must be reported. This is not a variant of single-view reconstruction benchmarks such as Spatial Coding First Exam, which score each program against ground truth independently and therefore cannot observe cross-view disagreement at all; CV-MCI's load-bearing quantity is the inter-program residual under a shared world frame, which no per-view metric computes.

**(D) Why it measures what we claim.** The Chamfer residual R_jk measures view-dependent spatial coding error because the assumption that known relative poses T_k are exact makes any residual after world-frame alignment attributable to the VLM's program rather than to pose estimation; this assumption fails when benchmark pose metadata has calibration drift, in which case R_jk reflects pose error rather than model inconsistency. The scale ratio |s_j - s_k|/max(s_j,s_k) measures metric-scale inconsistency across views because the assumption that both programs reconstruct the same physical scene implies equal true scale; this assumption fails when one view is heavily occluded and the VLM legitimately infers a different visible extent, in which case the term reflects occlusion-induced ambiguity rather than a view-dependent bias. The object-pose disagreement term measures semantic-geometric consistency because the assumption that object identities are matched across views by the benchmark's instance labels holds; this assumption fails under label noise, in which case the term reflects annotation error rather than model inconsistency. The thresholded score C_scene operationalizes the motivation-level concept of cross-viewpoint metric consistency because the assumption that a consistent 3D representation yields residuals below tau holds for correctly reconstructed scenes; this assumption fails for scenes with genuinely ambiguous geometry (e.g., textureless walls), in which case C_scene reflects irreducible scene ambiguity rather than a model defect.

**Hyperparameters.** tau: 5% of scene diameter (default), lambda=0.5, mu=0.3; K=3 views per scene minimum.

## Contribution

(1) A cross-view metric consistency invariant and scoring protocol (CV-MCI) that aligns independently generated executable 3D programs into a shared world frame via known camera poses and penalizes view-dependent geometric, scale, and object-pose discrepancies beyond a stated tolerance. (2) A design principle showing that inter-program residuals under pose-normalized world frames localize view-dependent VLM spatial coding failures that single-view fidelity metrics cannot detect. (3) A diagnostic breakdown of consistency failures by residual component (depth geometry, metric scale, object placement) across driving, indoor, and tabletop scenes.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Multi-view posed RGB scenes (driving, indoor, tabletop) | Provides exact relative poses and shared world frame. |
| Primary metric | Cross-view consistency score C_scene | Directly measures inter-program residual under shared frame. |
| Baseline | Spatial Coding First Exam per-view reconstruction | Tests whether single-view scoring misses cross-view disagreement. |
| Baseline | Depth-assisted RGB reconstruction | Tests whether added depth removes view-dependent metric drift. |
| Baseline | GPT-6.3 Astra RGB-only program generation | Tests strongest native spatial coder without cross-view invariant. |
| Ablation-of-ours | CV-MCI without scale-ratio term | Isolates metric-scale inconsistency contribution. |

### Why this setup validates the claim

The design creates a falsifiable test of the central claim that cross-view metric consistency is an observable, model-attributable property that per-view benchmarks cannot see. The multi-view posed dataset supplies exact relative camera poses, so after closed-form world-frame alignment any residual Chamfer, scale-ratio, or object-pose disagreement is attributable to the VLM's independent programs rather than to pose estimation. The per-view Spatial Coding First Exam baseline tests the sub-claim that single-view scoring is blind to view-dependent disagreement: if it ranks models similarly to CV-MCI, the claimed diagnostic value collapses. The depth-assisted baseline tests whether adding depth removes metric-scale drift; if it achieves parity with CV-MCI, the invariant adds nothing beyond depth. The GPT-6.3 Astra RGB-only baseline tests whether the strongest native spatial coder already satisfies cross-view consistency without an explicit invariant. The ablation without the scale-ratio term isolates whether the metric-scale component, rather than Chamfer or object-pose terms alone, drives the predicted failure signature. C_scene is the right primary metric because it is the only quantity that aggregates pairwise residuals after shared-frame alignment and flags view-dependent failures; per-view AbsRel or delta_1 cannot detect inter-program disagreement by construction.

### Expected outcome and causal chain

**vs. Spatial Coding First Exam per-view reconstruction** — On a case where a VLM reconstructs a tabletop scene correctly from one view but shifts a chair by 20 cm in a second view, the per-view baseline produces low per-view error because each program is scored against ground truth independently and never compared to the other. Our method instead aligns both programs into the shared world frame using known poses and computes Chamfer plus object-pose disagreement, exposing the 20 cm inter-program residual. We expect a noticeable gap on multi-view scenes with view-dependent object drift but parity on single-view or texture-rich scenes where per-view accuracy already implies consistency.

**vs. Depth-assisted RGB reconstruction** — On a case where a depth model supplies plausible per-view depth but the VLM assigns different metric scales to the same room from two viewpoints, the depth-assisted baseline produces individually reasonable point clouds whose scales disagree because depth is fused per view without a cross-view scale constraint. Our method instead compares the normalized scale ratio |s_j - s_k|/max(s_j, s_k) across views and penalizes the disagreement beyond tau. We expect CV-MCI to flag scale-inconsistent scenes that depth assistance alone leaves unflagged, with the gap concentrated on scenes where depth is locally accurate but globally uncalibrated.

**vs. GPT-6.3 Astra RGB-only program generation** — On a case where the strongest native spatial coder produces a geometrically accurate program from one view but a rotated object layout from a second view, the RGB-only baseline produces high per-view fidelity yet fails the shared-frame residual because nothing in its generation objective enforces cross-view agreement. Our method instead treats the inter-program residual as the load-bearing quantity and localizes the disagreeing object region. We expect GPT-6.3 Astra to show strong per-view scores but a measurable C_scene drop on multi-view scenes with object-placement drift, while CV-MCI's failure localization identifies the specific object and view pair.

### What would falsify this idea

If CV-MCI's gains over per-view and depth-assisted baselines are uniform across all scene subsets rather than concentrated on scenes with predicted view-dependent drift, scale disagreement, or object-placement inconsistency, then the invariant is not measuring the claimed failure mode. If the ablation without the scale-ratio term matches full CV-MCI on every subset, the metric-scale component is not load-bearing and the central decomposition claim is wrong.

## References

1. Spatial Coding First Exam: Evaluating Native Spatial Coding of VLMs in Metric Space
