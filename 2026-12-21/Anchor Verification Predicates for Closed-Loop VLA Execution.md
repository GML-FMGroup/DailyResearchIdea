# Anchor Verification Predicates for Closed-Loop VLA Execution

## Motivation

Across both robot-use VLAs and reasoning-augmented manipulation VLAs, the field treats a VLM-produced target as sufficient once it is localized: Native-RUA lifts a 2D detection to a 3D anchor and, after a scene change, marks the old observation for refresh, but the refreshed anchor is never checked against the pre-execution anchor, so a re-detection of the wrong object or a stale pose silently redirects the next subgoal; CoT-VLA and OTTER likewise assume predicted visual goals or text-aligned visual features are valid proxies for the physical target. The root cause is structural: the anchor is an untested hypothesis about a task-relevant spatial relation, yet the execution loop has no predicate that can falsify it, so partial observability converts localization error into silent target drift rather than into re-planning.

## Key Insight

A lifted 3D anchor is only trustworthy if it satisfies an explicit, task-parameterized spatial predicate that is invariant to the viewpoint change between the pre-execution and post-execution observations, so verification must be posed as a consistency test between two independently localized anchors in a calibrated frame rather than as a confidence score on a single localization.

## Method

**What it is.** We introduce **AVP-VLA** (Anchor Verification Predicates for VLA execution), a wrapper around a VLM subgoal generator (Native-RUA-style Python subgoals) that converts every 2D localization into a 3D anchor hypothesis and admits the next subgoal only after a closed-loop verification predicate over the refreshed anchor succeeds. Inputs: RGB view, robot state, calibrated camera intrinsics/extrinsics, the current subgoal's target descriptor and spatial relation, the pre-execution anchor with its state version, and the execution receipt (end-effector pose, contact flag, grasp geometry). Outputs: a boolean admission decision, a verified anchor, and either an execution receipt or a structured re-plan request naming the failed predicate.

**Load-bearing assumption (stated explicitly).** The drift predicate assumes that the world-frame SE(3) delta between the pre-execution anchor and the refreshed anchor is dominated by localization error, i.e. that the target is rigid and stationary between the two observations. This assumption is false whenever the executed action moves the target (grasp-induced slip, push, or another agent). We therefore do not compare `A1` against `A0` directly: we compare `A1` against the *motion-attributed* anchor `A0' = T_exec · A0`, where `T_exec` is the rigid transform of the target implied by the receipt's end-effector pose and the grasp/contact geometry, and we gate the drift predicate on whether contact occurred. When no contact occurred, `T_exec = I` and the test reduces to the original stationary-target test. When contact occurred, `A0'` is the anchor the target is expected to occupy if it moved rigidly with the gripper, so the residual `D = A0'^{-1} · A1` measures mis-localization rather than legitimate motion.

**How it works.**

```pseudocode
# Pre-execution: form the hypothesis
1. (u, v, target_desc, relation) <- VLM.subgoal(obs_t, robot_state_t, task)
2. A0 <- lift(u, v, depth(obs_t), K, T_cam_world)      # 3D anchor, version v_t
3. P  <- compile_predicate(relation, target_desc)      # e.g. ON_TOP_OF, LEFT_OF, VISIBLE, GOAL_ALIGNED
4. execute_guarded(subgoal, A0) -> receipt, anomaly
   # receipt carries: end_effector_pose T_ee, contact_flag, grasp_geometry

# Closed loop: verify before admitting the next subgoal
5. if receipt.completed or anomaly:
6.     obs_{t+1} <- reobserve()
7.     # refreshed anchor from an independent cue, not the same VLM prompt:
8.     A1 <- lift_from_scene_graph(obs_{t+1}, target_desc, K, T_cam_world)
   #   scene-graph node identity + depth segmentation; VLM.relocalize only as fallback
9.     T_exec <- motion_model(receipt)   # I if not contact_flag; else rigid transform
   #   implied by T_ee delta and grasp_geometry (target rigidly attached to gripper)
10.    A0' <- T_exec · A0              # motion-attributed expected anchor
11.    D   <- A0'^{-1} · A1            # SE(3) residual in world frame
12.    C   <- task_relation_consistency(P, A1, scene_graph(obs_{t+1}))
13.    V   <- visibility_and_goal_alignment(A1, task_goal)
14.    if ||D.translation|| > tau_t (0.03 m) or angle(D.rotation) > tau_r (10 deg):
15.        return REPLAN(failed='anchor_drift', D, contact_flag)
16.    if not C:
17.        return REPLAN(failed='relation_violation', P, A1)
18.    if not V:
19.        return REPLAN(failed='visibility_or_goal', A1)
20.    memory.commit(A1, version=v_{t+1})   # only verified anchors persist
21.    admit_next_subgoal(A1)
```

**Predicate compiler and scene graph (concrete).** `compile_predicate(relation, target_desc)` maps a fixed library of 12 relations to closed-form geometric predicates over the calibrated world frame: `ON_TOP_OF` (target z within 2 cm of support surface z, xy-projection inside support footprint), `LEFT_OF` / `RIGHT_OF` / `ABOVE` / `BELOW` / `IN_FRONT_OF` / `BEHIND` (signed axis separation > 5 cm in the world frame), `INSIDE` (point-in-convex-hull of container node), `NEAR` (distance < 15 cm), `VISIBLE` (anchor projects inside image bounds and depth agrees with rendered depth within 3 cm), `GOAL_ALIGNED` (anchor within 5 cm of the task goal region). The scene graph is obtained from the refreshed observation by depth-segmentation into object nodes with 3D centroids and bounding boxes; each node is matched to `target_desc` by CLIP-style embedding similarity with a 0.25 margin over the runner-up, and the matched node's centroid is the refreshed anchor `A1`. If no node matches above margin, `A1` falls back to `VLM.relocalize` and the predicate is marked `low_independence`.

**Why this design.** We chose an explicit SE(3) residual threshold in the world frame over a learned verifier because the calibrated camera geometry already fixes the frame in which two independent localizations of the same rigid target must agree, accepting the cost that the predicate cannot certify targets that legitimately moved; we mitigate that cost by conditioning the expected anchor on the executed action (`A0' = T_exec · A0`) and gating on contact, rather than by loosening the threshold. We chose to make predicate failure a hard re-plan request rather than a soft memory refresh because Native-RUA's versioned memory already marks stale observations but does not distinguish a moved object from a mis-localized one, accepting extra re-planning latency; and we chose to commit only verified anchors to memory rather than overwriting, because a silent overwrite removes exactly the pre-execution anchor the consistency test depends on. Unlike a confidence-gated fallback or a two-module router, AVP-VLA has no learned gate: the admission rule is a closed-form predicate over two anchors, so the hard problem is not delegated to a controller.

**Why it measures what we claim.** The quantity `||D.translation||` and `angle(D.rotation)` measure *silent target drift* because the assumption that the target is rigid and moves only as predicted by the executed action (`A0' = T_exec · A0`) makes the world-frame residual between the motion-attributed anchor and the independently refreshed anchor equal to localization error; this assumption fails when the target is moved by an unpredicted external agent or when the grasp geometry is wrong, in which case the residual reflects legitimate motion and the predicate triggers a spurious re-plan. The predicate `C` (task-relation consistency) measures *task-relevance* because the assumption that the compiled spatial relation is a sufficient descriptor of the goal makes satisfaction of the relation equivalent to goal alignment; this assumption fails when the task goal depends on relations not expressible in the 12-relation predicate library, in which case `C` reflects only the compiled subset. The visibility check `V` measures *observability* because the assumption that the re-observation viewpoint is calibrated and unoccluded makes visibility equivalent to a valid anchor; this assumption fails under occlusion, in which case `V` reflects the camera's line of sight rather than target validity.

## Contribution

(1) A closed-loop anchor verification mechanism that treats every VLM-localized 2D point and its camera-lifted 3D anchor as a hypothesis requiring an explicit, task-parameterized spatial predicate before the next subgoal is admitted, with predicate failure routed to re-planning rather than silent anchor refresh. (2) A design principle that verified-anchor-only memory commitment preserves the pre-execution anchor needed for consistency testing, distinguishing genuine object motion from mis-localization. (3) A predicate library and structured failure taxonomy (anchor drift, relation violation, visibility/goal) for diagnosing silent target drift in guarded VLA execution.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | RoboDojo and randomized manipulation benchmark | Matches Native-RUA evaluation and stress-tests anchoring |
| Dataset subset | Static vs. contact-perturbed vs. externally-perturbed splits | Separates legitimate motion from mis-localization |
| Primary metric | Task success rate | Directly captures whether verified anchors improve execution |
| Secondary metric | Silent-drift rate (wrong anchor committed without re-plan) | Directly measures the claimed failure mode |
| Secondary metric | Spurious re-plan rate on contact-perturbed split | Tests whether motion attribution removes false alarms |
| Baseline | Native-RUA-9B | Tests whether anchor verification adds value over versioned memory |
| Baseline | CoT-VLA | Tests whether explicit verification beats visual chain-of-thought planning |
| Baseline | OTTER | Tests whether closed-form anchor checks beat text-aware feature extraction |
| Baseline | Confidence-threshold gate on the same anchors | Tests whether SE(3) test is more than a reparameterized confidence score |
| Baseline | Motion-aware baseline (A0' = T_exec · A0, no predicate) | Isolates verification from motion attribution |
| Ablation-of-ours | AVP-VLA without anchor consistency check | Isolates the contribution of the SE(3) drift predicate |
| Ablation-of-ours | AVP-VLA with A0 instead of A0' (no motion attribution) | Tests the load-bearing assumption directly |
| Ablation-of-ours | AVP-VLA with VLM.relocalize instead of scene-graph anchor | Tests whether independent cue matters |
| Ablation-of-ours | AVP-VLA with predicate library reduced to 6 relations | Measures predicate-library coverage effect |

### Why this setup validates the claim

The central claim is that closed-loop verification of 3D anchor hypotheses prevents silent localization drift and relation violations from being committed to memory and propagated into subsequent subgoals. RoboDojo and the randomized manipulation benchmark are the right testbed because Native-RUA already reports success there, so the comparison is against a strong, directly comparable VLM-based robot-use agent rather than a straw man. Native-RUA tests the sub-claim that versioned memory alone is insufficient: it marks stale observations but does not distinguish a moved object from a mis-localized one. CoT-VLA tests the sub-claim that explicit geometric verification adds something beyond visual chain-of-thought planning, which predicts future images but does not check whether an anchor is consistent with a refreshed observation. OTTER tests the sub-claim that a closed-form predicate over two anchors is preferable to relying on text-aware visual feature extraction for task relevance. The confidence-threshold baseline tests whether the SE(3) residual is merely a reparameterized confidence score; the motion-aware baseline tests whether gains come from verification or from predicting where the target should be; the A0-vs-A0' ablation tests the load-bearing assumption that the target is rigid and stationary; and the scene-graph-vs-relocalize ablation tests whether agreement between two anchors is evidence rather than self-consistency of a shared VLM bias. The ablation removing the SE(3) check keeps the rest of the wrapper, so any gain that survives only when the check is present is attributable to the verification mechanism rather than to the subgoal generator. Task success rate is the right primary metric because the predicted effect is an execution-level improvement on tasks where silent drift or relation violation would otherwise cause a wrong action; silent-drift rate and spurious re-plan rate decompose the mechanism, and the static/contact-perturbed/externally-perturbed splits ensure the effect is concentrated where the failure mode is predicted.

### Expected outcome and causal chain

**vs. Native-RUA-9B** — On a case where the robot's grasp slightly displaces the target and the VLM relocalizes it in the next observation, Native-RUA commits the refreshed anchor to versioned memory without distinguishing legitimate motion from mis-localization, so a stale or inconsistent anchor can be carried into the next subgoal. Our method instead predicts the motion-attributed anchor `A0' = T_exec · A0` from the receipt's end-effector pose and grasp geometry, compares it against the independently refreshed anchor `A1`, and issues a structured re-plan request when the SE(3) residual exceeds the threshold. We expect a noticeable success-rate gap on the contact-perturbed and externally-perturbed subsets, with near parity on static scenes, and a lower spurious re-plan rate than the no-motion-attribution ablation on the contact-perturbed split.

**vs. CoT-VLA** — On a case where the visual chain-of-thought predicts a plausible future frame but the predicted goal region is inconsistent with the actual refreshed observation, CoT-VLA proceeds to generate an action sequence toward the imagined goal because it has no explicit anchor-consistency predicate. Our method instead lifts the relocalized target to a 3D anchor and checks relation consistency and goal alignment before admitting the next subgoal, so it rejects the inconsistent goal and re-plans. We expect a moderate gap on manipulation tasks requiring precise placement, with the largest difference on cases where the visual prediction and the refreshed observation diverge.

**vs. OTTER** — On a case where the language instruction names a spatial relation such as left-of or on-top-of and the text-aware feature extractor selects task-relevant visual features but does not verify that the selected anchor satisfies the compiled relation after execution, OTTER can admit a subgoal whose anchor violates the relation. Our method instead compiles the relation into a predicate and checks it against the refreshed scene graph, issuing a relation-violation re-plan when it fails. We expect a gap concentrated on relation-heavy tasks, with smaller differences on single-object reaching where the compiled predicate is trivially satisfied.

**vs. confidence-threshold gate** — On a case where the VLM relocalizer is confidently wrong (systematic snap to the wrong object), a confidence gate admits the anchor while the SE(3) residual against the independently refreshed scene-graph anchor is large. We expect the confidence baseline to match AVP-VLA on easy scenes but to show a higher silent-drift rate on the perturbed splits.

**vs. motion-aware baseline (A0' = T_exec · A0, no predicate)** — This baseline predicts where the target should be but never rejects an anchor. We expect it to reduce spurious re-plans relative to the no-motion-attribution ablation but to admit mis-localized anchors at the same rate as Native-RUA, so the gap between it and AVP-VLA isolates the verification predicate itself.

### What would falsify this idea

If AVP-VLA's gain over Native-RUA-9B is uniform across static and perturbed subsets rather than concentrated on cases where anchor drift or relation violation is the predicted failure mode, then the verification predicate is not the cause of the improvement. If the ablation without the SE(3) check matches the full method on the perturbed subset, or if the A0-vs-A0' ablation shows no difference on the contact-perturbed split, the central claim that closed-form anchor consistency is the active ingredient is wrong.

## References

1. Native-RUA: Learning to Use Robots Beyond Action Policies
