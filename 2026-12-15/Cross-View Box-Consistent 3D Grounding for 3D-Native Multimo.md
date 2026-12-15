# Cross-View Box-Consistent 3D Grounding for 3D-Native Multimodal LLMs

## Motivation

Existing instruction-to-3D-box systems such as ArcheOne-3D supervise a 3D-native multimodal LLM with large-scale image–instruction–box triples, but each prediction is optimized only against a single annotated view, leaving the geometry of the predicted box unconstrained across viewpoints and depth perturbations. The structural cause is that the formulation inherits a 2D-centric single-image input assumption while substituting large-scale box supervision for an explicit scene-level geometric constraint, so a model can fit each view independently without ever being required to produce a box that is physically coherent with the same object seen from elsewhere. This cross-view coherence gap recurs across 3D visual grounding pipelines (e.g., SeeGround and SPAZER also reason over rendered or retrieved views without enforcing that the resulting 3D localization is invariant to the viewpoint used to produce it).

## Key Insight

A 3D bounding box is a viewpoint-independent physical object, so requiring the same queried object to regress to a consistent box under rendered-view and depth perturbations turns the model's own multi-view predictions into a geometry-derived supervision signal that single-view box labels cannot provide.

## Method

**What it is.** Cross-View Box-Consistent Grounding (CVBC-3D) augments ArcheOne-3D's instruction-to-structured-3D-box pipeline with a multi-view box-consistency objective at training time and a consistency-voting decoder at test time. Inputs are an image (plus optional depth), a natural-language instruction, and a set of K rendered viewpoints/depth perturbations of the same scene; outputs are a single 3D bounding box for the referred object plus, during training, a consistency loss over the K predicted boxes.

**Load-bearing assumption (stated explicitly).** L_cons is a valid supervision signal for view-invariant box geometry only if the world-frame transforms T_k (camera extrinsics plus depth scale) are accurate enough that the residual d_3d between view-mapped boxes is dominated by the model's view-dependent geometric error rather than by calibration or depth-scale error. This assumption is not free: monocular depth from 2D-centric MLLMs is scale-ambiguous, so the injected depth-scale perturbations {0.9, 1.0, 1.1} would, if included in the consistency term, map the same physical box to different world coordinates and make L_cons penalize correct predictions. CVBC-3D therefore treats the assumption as a design constraint rather than a given: (i) L_cons is computed only over views whose extrinsics are verified (the canonical view plus the two azimuth-offset views at {-30, +30} deg, which are rendered from the known scene camera rig), and the depth-scale-perturbed views are used only as augmentation for L_box; (ii) before computing the residual, a per-view scalar depth-scale correction s_k is estimated in closed form as the least-squares ratio of predicted to reference box extents along the camera depth axis, and the residual is evaluated on the component orthogonal to that estimated scale error; (iii) yaw is predicted in a canonical object frame (yaw measured relative to the world x-axis after applying T_k^{-1}) before the angular residual is computed, so the (1 - cos(yaw_diff)) term is well-defined under azimuth rotation. The assumption fails when extrinsics are noisy or depth scale is mis-estimated beyond what s_k can absorb, in which case L_cons reflects calibration error rather than model inconsistency; the calibration-noise experiment in the evaluation setup measures exactly this degradation.

**How it works.**

```pseudocode
# Training step for one (scene, instruction, ground-truth box B*)
1. Sample K=4 views: 1 canonical view + 3 rendered views at azimuth offsets
   {-30, +30, +60} deg and depth scale perturbations {0.9, 1.0, 1.1}.
   Mark views as consistency-eligible iff extrinsics are verified:
   eligible = {canonical, -30, +30}; the +60 view and all depth-scale-
   perturbed views are box-loss-only augmentation.
2. For each view k: B_k = ArcheOne3D(image_k, depth_k, instruction)
   # B_k = (cx, cy, cz, dx, dy, dz, yaw), predicted by the 3D-native MLLM head.
3. Single-view box loss: L_box = (1/K) * sum_k SmoothL1(B_k, B*_k)
   where B*_k is B* transformed into view k's camera frame.
4. Cross-view consistency loss (eligible views only, K_c = 3):
   a. Map each eligible prediction to world frame: W_k = T_k^{-1}(B_k).
   b. Estimate per-view depth-scale correction s_k in closed form as the
      least-squares ratio of predicted to reference extent along the camera
      depth axis; apply s_k to the depth component of W_k.
   c. Compute the residual on the component orthogonal to the estimated
      scale error: d_3d = Huber(cx,cy,cz) + Huber(dx,dy,dz)
      + (1 - cos(yaw_diff)), with yaw_diff computed in the canonical
      object frame (yaw relative to world x-axis after T_k^{-1}).
   d. L_cons = (1 / (K_c*(K_c-1))) * sum_{j != k, eligible} d_3d(W_k, W_j).
5. Total loss: L = L_box + lambda_cons * L_cons, lambda_cons = 0.5.
6. Update the MLLM head; no extra parameters are introduced.

# Test-time consistency voting
1. Render K=6 views (canonical + 5 azimuth offsets, depth unperturbed).
2. Predict B_k for each view and map each to world frame: W_k = T_k^{-1}(B_k).
3. Compute pairwise world-frame distances; discard the view whose median
   distance to the others exceeds 2x the median (outlier removal).
   Report the fraction of views discarded per scene.
4. Output the coordinate-wise median of the retained W_k as the final box.
```

**Why this design.** We chose a differentiable world-frame box-distance consistency loss over a learned consistency discriminator because the target property — that the same physical object maps to the same 3D box regardless of view — is a geometric invariant that can be written in closed form, so a learned head would only add parameters without adding information, at the cost of a harder optimization landscape; the trade-off is that the closed-form loss assumes accurate camera extrinsics T_k, which the discriminator would not require. We chose to apply the consistency loss jointly with the single-view box loss rather than as a post-hoc fine-tuning stage because joint optimization lets the consistency gradient reshape the MLLM's box head while it is still learning the instruction-to-box mapping, accepting the cost that lambda_cons must be tuned against L_box. We chose coordinate-wise median voting at test time over mean or learned aggregation because the median is robust to a single badly rendered or occluded view, accepting the cost that it cannot exploit view-quality estimates. A domain expert would not describe this as a variant of standard multi-view ensembling or of SeeGround's rendered-view VLM pipeline, because those methods treat each view's prediction as an independent estimate to be combined, whereas CVBC-3D makes cross-view agreement an explicit training constraint on the 3D-native box head itself, so the model is optimized to produce view-invariant geometry rather than to be ensembled after the fact.

**Why it measures what we claim.** The quantity L_cons measures cross-view geometric consistency of the predicted 3D localization because, under the assumption that the camera extrinsics T_k and depth scale are accurate (or absorbed by the closed-form s_k correction) and that yaw is expressed in the canonical object frame, mapping each view's box into the shared world frame makes the residual d_3d zero exactly when the model predicts the same physical box from every view; this assumption fails when depth perturbation is mis-estimated or extrinsics are noisy, in which case L_cons reflects camera-calibration error rather than model inconsistency. The single-view term L_box measures instruction-to-box correctness because, under the assumption that the annotated ground-truth box B*_k is correctly transformed into each view frame, minimizing it aligns the predicted box with the human-annotated object; this assumption fails when the annotation itself is ambiguous across views, in which case L_box measures annotation noise. The test-time median vote measures robustness of the final localization because, under the assumption that at most a minority of rendered views are occluded or badly posed, the coordinate-wise median is dominated by the consistent majority; this assumption fails in heavily occluded scenes where most views are unreliable, in which case the vote reflects the majority of noisy predictions rather than the true object. The fraction of views discarded by the 2x-median rule operationalizes the majority-reliability assumption: a high discard fraction indicates the assumption is violated on that scene.

## Contribution

["A cross-view box-consistency objective (CVBC-3D) that adds a differentiable world-frame 3D-box agreement loss and a test-time median-voting decoder to a 3D-native multimodal LLM's instruction-to-box pipeline without introducing new parameters.", 'A design principle showing that viewpoint-and-depth-perturbation consistency can serve as a geometry-derived supervision signal that complements single-view box labels in instruction-based 3D grounding.', 'A consistency-voting inference procedure that aggregates multi-view box predictions into a single robust 3D localization.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | ScanRefer + Nr3D multi-view splits | Standard 3DVG benchmarks with view variation |
| Primary metric | Acc@0.25 | Direct localization correctness under standard IoU |
| Secondary metric | Acc@0.5, mean IoU, per-scene view-discard fraction | Separates drift from coarse correctness |
| Baseline | ArcheOne-3D single-view | Tests whether consistency adds over base pipeline |
| Baseline | Post-hoc multi-view ensemble (same K=6 views, median vote) | Isolates training-time constraint from voting |
| Baseline | SeeGround zero-shot | Tests against rendered-view VLM ensemble paradigm |
| Baseline | SPAZER zero-shot agent | Tests against spatial-semantic reasoning alternative |
| Ablation-of-ours | CVBC-3D without L_cons | Isolates training-time consistency contribution |
| Ablation-of-ours | L_cons over all K views incl. depth-scale perturbations | Tests the load-bearing calibration assumption |
| Ablation-of-ours | L_cons with ground-truth vs. estimated extrinsics | Separates model inconsistency from calibration error |
| Calibration-noise experiment | Inject known extrinsic/depth-scale perturbations into T_k; sweep 0–10% | Measures L_cons and Acc@0.25 degradation |
| Compute budget | K=3 views during training, offline-cached renders; report GPU-hours | Demonstrates feasibility under fixed budget |

### Why this setup validates the claim

The central claim is that making cross-view agreement an explicit training constraint on ArcheOne-3D's 3D-native box head yields view-invariant geometry that single-view prediction and post-hoc multi-view ensembling cannot achieve. ArcheOne-3D single-view is the direct base pipeline, so any gain over it isolates the effect of multi-view consistency rather than architecture. The post-hoc multi-view ensemble baseline uses the identical K=6 views and median voting as our test-time decoder, so the difference between it and CVBC-3D is exactly the training-time L_cons term — this is the control that separates the claimed contribution from standard ensembling. SeeGround and SPAZER represent the two competing paradigms the proposal explicitly distinguishes itself from: rendered-view VLM pipelines and spatial-semantic agents, both of which combine views after the fact or avoid 3D-labeled training. The ablation without L_cons is the decisive control: if removing the consistency loss collapses the gain back to single-view performance, the mechanism is confirmed rather than incidental. The calibration-noise experiment and the ground-truth-vs-estimated-extrinsics ablation operationalize the load-bearing assumption: if L_cons degrades sharply under injected extrinsic/depth-scale noise, the residual reflects calibration error rather than model inconsistency, and the gain must be read against that baseline. Acc@0.25 is the right primary metric because the predicted effect is a reduction in view-dependent box drift, which manifests as boxes falling inside the correctness threshold on views where single-view prediction misses; a looser metric would mask exactly the geometric error the method targets, while Acc@0.5 and mean IoU expose extent and yaw drift that Acc@0.25 can hide.

### Expected outcome and causal chain

**vs. ArcheOne-3D single-view** — On a case where the canonical view is partially occluded or the instruction references a spatially ambiguous object, the single-view baseline produces a box shifted toward the visible fragment because its head never receives a signal that the same object must map to one world-frame box from other viewpoints. Our method instead trains the head with L_cons so that predictions from azimuth-offset views are pulled into world-frame agreement, and at test time the median vote discards the occluded view's outlier. We expect a noticeable Acc@0.25 gap concentrated on occluded and multi-object scenes, with near-parity on clean canonical views.

**vs. Post-hoc multi-view ensemble (same K=6 views, median vote)** — On a case where the box head is view-dependent, the ensemble baseline inherits the same view-dependent errors and its median vote can only average them, because no training signal ever required the per-view predictions to agree. Our method instead optimizes the head with L_cons so that world-frame agreement is enforced before voting, and the median vote then operates on already-consistent predictions. We expect the gap between CVBC-3D and this baseline to be the cleanest measure of the training-time constraint, concentrated on orientation- and extent-sensitive subsets.

**vs. SeeGround zero-shot** — On a case requiring precise 3D extent rather than coarse semantic identification, SeeGround produces a box whose center is plausible but whose dimensions and yaw drift across rendered views because it treats each view's VLM output as an independent estimate and never constrains cross-view geometric agreement. Our method instead makes world-frame box agreement a differentiable training objective on the 3D-native head, so dimensions and orientation are regularized to be view-invariant before any voting occurs. We expect our advantage to be largest on orientation- and extent-sensitive subsets, with smaller gaps on semantic-only queries.

**vs. SPAZER zero-shot agent** — On a case where the instruction hinges on fine spatial relations among nearby objects, SPAZER's progressive anchor screening can select a plausible candidate region but its final 3D-2D joint decision lacks a training signal tying boxes across viewpoints, so its localization is sensitive to which camera images are retrieved. Our method instead optimizes the box head for cross-view consistency directly, and the median vote over six views suppresses any single bad retrieval. We expect a moderate but consistent Acc@0.25 gain on relational queries, and parity on simple single-object references.

### What would falsify this idea

If the gain over ArcheOne-3D single-view is uniform across clean and occluded subsets rather than concentrated where view-dependent drift is predicted, or if removing L_cons leaves performance unchanged, then cross-view consistency is not the causal mechanism and the central claim is wrong. Likewise, if CVBC-3D trails SeeGround on orientation-sensitive subsets, or if the calibration-noise experiment shows L_cons and Acc@0.25 degrade together under injected extrinsic/depth-scale noise (indicating the residual reflects calibration error rather than model inconsistency), the claim that training-time consistency beats post-hoc view combination is falsified.

## References

1. ArcheOne-3D: Grounding Any 3D Object in the Wild
