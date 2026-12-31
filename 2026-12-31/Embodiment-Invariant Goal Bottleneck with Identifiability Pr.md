# Embodiment-Invariant Goal Bottleneck with Identifiability Probing for Human-Video Robot Learning

## Motivation

WeaveWAM separates self-generated visual goals from action-conditioned dynamics via asymmetric block-causal attention, but never establishes that the latent goal remains identifiable under the head-camera-to-fixed-camera and articulated-hand-to-gripper shifts present in its mixed human/robot corpus; camera-jump filtering and 3D hand-camera reconstruction only partially normalize these shifts. This structural gap recurs across human-video robot learning: LAPA (E3) learns latent actions from unlabeled human videos without any constraint tying the latent to embodiment-invariant semantics, and the human-robot domain discrepancy work (E2) shows that morphological differences between humans and robots degrade transfer unless explicitly aligned. Object-centric 3D motion fields (E1) offer an embodiment-agnostic action representation, but no existing method couples such a representation to a closed-loop identifiability probe that detects when the goal latent has drifted.

## Key Insight

If the self-generated goal is routed through an object-centric 3D motion-field bottleneck trained with a human-to-robot contrastive alignment loss over paired clips, then the goal embedding is forced onto a manifold where viewpoint and hand-to-gripper shifts are nuisance directions, making goal identifiability measurable as probe stability rather than assumed.

## Method

**What it is.** We introduce **GIB-WAM** (Goal-Identifiability Bottleneck for World Action Models), which augments WeaveWAM's sparse video backbone with an embodiment-invariant goal-embedding bottleneck. Inputs are paired egocentric human clips and fixed-camera robot clips plus the self-generated visual goal; outputs are a goal embedding constrained to an object-centric 3D motion-field manifold, a scalar identifiability probe score, and a binary refresh gate that triggers goal re-anchoring.

**Load-bearing assumption (stated explicitly).** The method assumes that the object-centric 3D motion field extracted from noisy monocular depth is *approximately* embodiment-invariant, so that a human-robot InfoNCE alignment over task-matched pairs plus a cosine-similarity probe on the resulting goal embedding measures true goal identifiability rather than residual camera-geometry and hand-morphology nuisance. This invariance is **not** assumed to hold by construction: E1's estimator is empirically denoised (reports >50% 3D motion estimation error reduction) rather than provably invariant, and monocular depth is scale- and focal-length-ambiguous, so a head-mounted egocentric camera and a fixed robot camera induce different depth-scale and perspective distortions that survive per-object pooling. We therefore treat the residual nuisance as a measured quantity: we estimate a low-rank camera/morphology nuisance subspace from paired clips and project the goal embedding orthogonal to it, and we calibrate the probe against ground-truth goal-change events rather than trusting a hand-set threshold. If the residual nuisance subspace cannot be estimated from available paired data, the closed-loop probe claim is dropped and the contribution is reduced to the static alignment loss.

**How it works.**

```pseudocode
# Phase 1: Object-centric 3D motion-field extraction (per clip)
for clip in {human_egocentric, robot_fixed}:
    depth = monocular_depth_estimator(clip)          # noisy depth
    motion_field = denoising_3d_motion_estimator(clip, depth)  # E1-style
    obj_masks = segment_objects(clip)                 # SAM-style
    oc_motion = pool_motion_per_object(motion_field, obj_masks)  # [N_obj, D]

# Phase 2: Goal-embedding bottleneck in WeaveWAM backbone
goal_visual = self_generated_goal(clip)               # from asymmetric block-causal attention
goal_embed = MLP_bottleneck(goal_visual)              # 2-layer MLP, hidden=256, GeLU, tanh output, dim=256
oc_goal = object_centric_motion_head(goal_embed)      # 2-layer MLP, hidden=256, predicts oc_motion of goal

# Phase 2b: Residual nuisance-subspace projection (measured, not assumed)
# Fit low-rank camera/morphology subspace from paired clips:
#   U = top-r left singular vectors of [oc_goal(human_i) - oc_goal(robot_i)]_i, r=16
# Project goal embedding orthogonal to U:
goal_embed_inv = goal_embed - U @ (U.T @ goal_embed)   # dim=256, r=16

# Phase 3: Human-to-robot contrastive alignment loss
# paired clips: same task, human egocentric + robot fixed camera
L_align = InfoNCE(
    anchor   = oc_goal(human_clip),
    positive = oc_goal(robot_clip),
    negatives= oc_goal(other_task_clips),              # task-disjoint negatives
    temperature=0.07)
L_recon = MSE(oc_goal, oc_motion_target)              # motion-field reconstruction
L_total = L_WAM + 0.5*L_align + 0.3*L_recon

# Phase 4: Closed-loop identifiability probe (at each control step)
probe_score = cosine_sim(
    goal_embed_inv_t,
    goal_embed_inv_t_minus_k)                         # k=5 steps
# viewpoint-shift probe: compare against empirical camera-pose difference distribution
# (two-sample test between synthetic jitter and empirical human-robot camera-pose differences)
probe_vp = cosine_sim(goal_embed_inv_t, goal_embed_under_camera_jitter)
identifiability = min(probe_score, probe_vp)

# Phase 4b: Task-phase-change conditioning
# phase_change = 1 if subgoal boundary detected from task annotations / hindsight labels
# if phase_change: do not score legitimate goal evolution as drift

# Phase 5: Goal-refresh gating (calibrated threshold)
# tau fitted on calibration set of 512 paired clips with ground-truth goal-change events
# (subgoal boundaries from task annotations or hindsight labels); report precision/recall
if identifiability < tau and not phase_change:        # tau fitted, not hand-set 0.85
    re_anchor_goal()                                  # regenerate self-generated goal
    reset_probe_buffer()
```

**Why this design.** We chose an object-centric 3D motion-field bottleneck over a raw visual goal embedding because the motion field is invariant to appearance and camera pose by construction (E1), accepting the cost that motion estimation from noisy monocular depth introduces estimation error that must be regularized by L_recon. We chose a human-to-robot contrastive alignment loss over a direct regression loss because paired clips do not share a common action label space, so contrastive alignment over task-matched pairs is the only signal that does not require teleoperated action labels, accepting the cost that negative sampling must be task-disjoint to avoid false negatives. We chose a closed-form cosine-similarity threshold for the refresh gate over a learned gating classifier because the probe score is directly interpretable as manifold stability and requires no calibration data, accepting the cost that the threshold tau must be set per embodiment pair. We chose to estimate a low-rank nuisance subspace from paired clips and project orthogonal to it rather than trusting the motion field to be invariant, because E1's estimator is empirically denoised rather than provably invariant and E2 shows human-robot morphological gaps degrade transfer unless explicitly aligned; we accept the cost that the subspace rank r=16 must be validated and that the projection can remove some task-relevant signal. This is structurally distinct from WeaveWAM's noisy/dropout goal robustness training, which perturbs the goal but never constrains its representation to an embodiment-invariant manifold, and from LAPA's latent action quantization, which learns discrete latent actions without any invariance constraint or closed-loop identifiability probe.

**Why this measures what we claim.** The cosine similarity between consecutive goal embeddings (`probe_score`) measures goal identifiability under temporal dynamics because the assumption that the self-generated goal is stationary over a k-step window holds when the task phase has not changed; this assumption fails when the policy is mid-transition between subgoals, in which case the probe reflects legitimate goal evolution rather than drift — which is why the refresh gate is conditioned on a task-phase-change detector. The viewpoint-shift probe (`probe_vp`) measures embodiment invariance because the assumption that synthetic camera jitter approximates the head-camera-to-fixed-camera shift holds when the jitter distribution matches the empirical camera-pose difference between human and robot clips; this assumption fails when the robot camera has a fundamentally different focal geometry, in which case the probe reflects camera-model mismatch rather than embodiment drift — which is why we report probe_vp against the empirical camera-pose difference distribution via a two-sample test rather than synthetic jitter alone. The contrastive alignment loss measures semantic consistency between human and robot goal embeddings because the assumption that task-matched pairs share object-centric motion semantics holds when the task decomposition is correct; this assumption fails when the same task has different object affordances across embodiments, in which case the loss reflects task-label noise rather than embodiment alignment. The nuisance-subspace projection measures embodiment invariance because the assumption that the top-r singular directions of paired human-robot embedding differences span the camera/morphology nuisance holds when paired data cover the embodiment shift; this assumption fails when paired data are too few or too narrow, in which case the projection removes task signal rather than nuisance — which is why the closed-loop probe claim is dropped if the subspace cannot be estimated.

## Contribution

["GIB-WAM, a goal-embedding bottleneck that routes WeaveWAM's self-generated goal through an object-centric 3D motion-field representation trained with a human-to-robot contrastive alignment loss over paired egocentric and fixed-camera clips.", 'A closed-loop identifiability probe combining temporal stability and viewpoint-shift cosine similarity, paired with a closed-form goal-refresh gate that re-anchors when the probe detects drift below a threshold.', 'A paired-clip contrastive alignment protocol that requires no teleoperated action labels, enabling alignment from publicly available human and robot video pairs.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | Paired egocentric-human and fixed-camera robot manipulation suites (subset of Ego4D and RoboSet, plus paired human-robot clips) | Supplies matched human-robot pairs and cross-embodiment camera shift |
| Primary metric | Goal-refresh precision and task success rate | Detects false re-anchoring and downstream control benefit |
| Baseline | WeaveWAM | Tests whether bottleneck adds value beyond noisy-goal robustness |
| Baseline | LAPA | Tests whether explicit invariance beats latent action quantization |
| Baseline | Human-robot contrastive visual pretraining | Tests whether closed-loop identifiability probe is necessary |
| Ablation-of-ours | GIB-WAM without identifiability refresh gate | Isolates closed-loop gating from embedding bottleneck |
| Calibration set | 512 paired clips with ground-truth goal-change events (subgoal boundaries from task annotations / hindsight labels) | Fits tau and reports probe precision/recall |
| Calibration check | Two-sample test between synthetic camera jitter and empirical human-robot camera-pose difference distribution | Verifies probe_vp jitter assumption |
| Diagnostic metric | Motion-field estimation error under realistic noisy depth | Grounds the invariance claim empirically |

### Why this setup validates the claim

The paired human-robot manipulation suite is the right substrate because it exposes both the camera-pose and object-affordance discrepancies that the method claims to bridge, while preserving task-matched pairs for contrastive alignment. The primary metric combines goal-refresh precision with task success rate, so it can distinguish a method that merely stabilizes embeddings from one that actually improves control: refresh precision catches false re-anchoring, and success rate catches missed re-anchoring. WeaveWAM tests whether the object-centric bottleneck adds anything beyond noisy/dropout goal robustness; LAPA tests whether explicit embodiment-invariant alignment is better than unsupervised latent action quantization; the human-robot contrastive pretraining baseline tests whether the closed-loop identifiability probe contributes beyond static alignment. The ablation removes only the refresh gate, so any gap between it and full GIB-WAM isolates the closed-loop component. The calibration set of 512 paired clips with ground-truth goal-change events fits tau and reports probe precision/recall, so the threshold is a fitted decision threshold rather than a hand-set 0.85. The two-sample test between synthetic camera jitter and the empirical human-robot camera-pose difference distribution verifies the probe_vp jitter assumption, and the motion-field estimation error under realistic noisy depth grounds the invariance claim empirically. Together these comparisons form a falsifiable test: if the bottleneck and probe are doing what we claim, gains should concentrate on cases with large human-robot camera shift and mid-episode goal drift, not appear uniformly.

### Expected outcome and causal chain

**vs. WeaveWAM** — On a case where the self-generated goal is visually plausible but drifts after a subgoal transition, WeaveWAM produces a stale goal because its noisy/dropout training perturbs goals without constraining them to an embodiment-invariant manifold or detecting drift at control time. Our method instead maps the goal through the object-centric 3D motion-field bottleneck, projects orthogonal to the estimated nuisance subspace, and re-anchors when the identifiability probe drops below the calibrated threshold, because the probe directly measures manifold stability under temporal and viewpoint perturbation. We expect a noticeable gap on mid-episode drift and large camera-shift subsets, with near parity on short, static-goal episodes.

**vs. LAPA** — On a case where human and robot clips share task semantics but differ in camera pose and hand morphology, LAPA produces discrete latent actions that absorb embodiment-specific appearance because its VQ-VAE objective has no invariance constraint and no closed-loop probe. Our method instead aligns object-centric motion embeddings across paired clips, projects orthogonal to the nuisance subspace, and refreshes the goal when identifiability degrades, because the contrastive loss and probe operate on the motion manifold rather than raw latent codes. We expect LAPA to degrade mainly on cross-embodiment transfer and long-horizon tasks, while our method preserves success on those subsets and shows only modest gains on single-embodiment short tasks.

**vs. Human-robot contrastive visual pretraining** — On a case where the goal embedding is stable under static alignment but becomes ambiguous after a camera jump or object occlusion, the contrastive pretraining baseline produces a confidently wrong goal because its alignment loss is static and has no control-time identifiability signal. Our method instead computes the temporal and viewpoint-shift probes at each step and triggers re-anchoring, because the refresh gate turns embedding stability into an actionable closed-loop decision. We expect the baseline to match our reconstruction error but trail on goal-refresh precision and success rate specifically on episodes containing camera jumps or occlusion, with parity on clean fixed-camera episodes.

### What would falsify this idea

If the gain over WeaveWAM and the contrastive pretraining baseline is uniform across camera-shift and goal-drift subsets rather than concentrated where those predicted failure modes occur, the central claim that the bottleneck and probe address embodiment and drift ambiguity would be wrong. Likewise, if removing the refresh gate leaves refresh precision and success unchanged, the closed-loop identifiability component is not doing the work claimed; and if the two-sample test shows synthetic jitter does not match the empirical camera-pose difference distribution, the probe_vp claim is unsupported.

## References

1. WeaveWAM: Weaving Public Human and Robotic Data into a Causal World Action Model
