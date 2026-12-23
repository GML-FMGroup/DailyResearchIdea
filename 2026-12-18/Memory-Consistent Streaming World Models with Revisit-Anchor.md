# Memory-Consistent Streaming World Models with Revisit-Anchored Distillation

## Motivation

Streaming action-conditioned generators such as RoboForcing optimize block-causal rollouts and consistency distillation against a bidirectional target, so they can produce locally smooth futures while silently disagreeing with any external spatial or global-state memory when the camera or agent revisits a region. External-memory world models (VRAG, persistent 3D embodied maps, geometry-grounded long-term spatial memory) show that storing a map or global state improves long-horizon consistency, but they treat memory as a conditioning input and never establish that the autoregressively generated observation is consistent with the stored representation after revisits. The root cause is structural: the streaming generator's distillation target is a bidirectional video model that has no access to the persistent memory, so the training signal never penalizes memory-observation disagreement at the moment a revisit occurs.

## Key Insight

A revisit is the only moment where the same world location is observed twice under different action histories, so anchoring the streaming generator's output to the persistent memory representation at revisit frames creates a training signal that no bidirectional target model can provide and that conditioning alone cannot enforce.

## Method

**What it is.** Revisit-Anchored Memory-Consistent Distillation (RAMCD) augments a streaming action-conditioned video generator with a persistent memory bank and a memory-consistency objective applied only at revisit-identified frames. Inputs: action stream (2D projected trajectories and camera poses), text/control prompts, and a persistent memory bank M updated from generated RGB-D frames. Outputs: streaming future frames whose revisited regions are constrained to agree with M, plus a scalar memory-consistency residual per frame used during distillation.

**Load-bearing assumption (stated explicitly).** The revisit-consistency loss is load-bearing only if the persistent map M is an independent, faithful reference for revisited geometry — i.e., the depth and pose used to build M are accurate enough that the rendered anchor I_hat_t is not itself a corrupted, self-referential target that the generator can satisfy by collapsing toward its own biased predictions. RAMCD therefore builds M from an externally grounded, frozen, non-differentiable metric depth estimator and ground-truth camera poses (not the generator's own depth head), and weights L_mem_t by a per-voxel confidence estimate so that low-confidence, self-fused regions are down-weighted rather than enforced. If neither external geometry nor a calibrated confidence signal is available, the revisit-anchored loss is a consistency regularizer with an explicit self-consistency-drift analysis, not a claim of memory grounding.

**How it works.**

```pseudocode
# Phase 1: streaming rollout with persistent memory
for block b = 1..B:
    a_b = project_actions(actions[b], camera_poses[b])      # 2D trajectory, as in RoboForcing
    x_b = block_causal_denoise(G_theta, a_b, context=K_prev, cond=M)   # K_prev = last K blocks
    # external, frozen, non-differentiable geometry (anchor cannot be gamed by G_theta)
    d_b = metric_depth_estimator(x_b)                       # frozen off-the-shelf metric depth, no grad
    for frame t in block b:
        p_t = pose_t_from(camera_poses[b][t])               # ground-truth camera pose
        # project frame into persistent 3D map using external depth + pose
        M = fuse(M, unproject(x_b[t], d_b[t], p_t))         # voxel/point map, resolution r=2cm
        # per-voxel confidence: multi-view reprojection consistency + depth variance
        c_t = confidence(x_b[t], d_b[t], p_t, M)            # c_t in [0,1], down-weights self-fused regions

# Phase 2: revisit detection (geometric, closed-form, no learned gate)
for frame t:
    V_t = visible_voxels(x_b[t], d_b[t], p_t)
    overlap_t = |V_t intersect M_before_t| / |V_t|            # fraction of already-mapped voxels
    revisit_t = (overlap_t > tau_revisit)                     # tau_revisit = 0.35

# Phase 3: memory-consistency loss at revisit frames only
for revisit frame t:
    # render stored memory from the same camera pose
    I_hat_t = render_map(M_before_t, p_t)                     # differentiable point-splat render
    # agreement in both RGB and geometry, weighted by per-voxel confidence
    L_rgb_t   = || x_b[t] - I_hat_t ||_1
    L_geom_t  = || unproject(x_b[t], d_b[t], p_t) - unproject(I_hat_t, d_hat_t, p_t) ||_2
    L_mem_t   = c_t * (L_rgb_t + lambda_g * L_geom_t)         # lambda_g = 0.5

L_total = L_distill(G_theta, G_bidir) + lambda_m * mean_{t in revisits} L_mem_t   # lambda_m = 0.2

# Phase 4: rollout optimization with memory anchor
# generator rolled out on its own outputs; bidirectional target provides fidelity,
# memory anchor provides revisit consistency; both gradients flow into G_theta
```

**Why this design.** We chose geometric revisit detection over a learned gating head because the revisit condition is a closed-form function of camera pose and map occupancy, so no calibration of a learned signal is needed and the training signal cannot be gamed by the generator; the cost is that revisit detection depends on depth accuracy, which we mitigate by using the frozen external metric depth estimator consistently in both mapping and rendering. We chose a differentiable point-splat render of the stored map over a learned memory encoder because it makes the consistency loss directly comparable to the generated pixels and geometry in the same coordinate frame, accepting the cost of a fixed map resolution (2 cm voxels) that limits fine-texture agreement. We chose to apply the memory loss only at revisit frames rather than at every frame because non-revisit frames have no stored observation to agree with, and applying a memory loss everywhere would push the generator toward the map's blurry render and degrade novel-view fidelity; the cost is that revisit frames must be correctly identified, which the overlap threshold handles. This is not a variant of RoboForcing: RoboForcing's distillation target is a bidirectional video model with no persistent memory, so its rollout optimization can never penalize memory-observation disagreement; RAMCD adds a memory-anchored term that is structurally unavailable to that target, and it is not a variant of VRAG or persistent-map conditioning because those methods only supply memory as an input and never enforce agreement between the generated observation and the stored representation.

**Why this measures what we claim.** The quantity `overlap_t` measures revisit occurrence because a frame's visible voxels intersecting the already-fused map is equivalent to the camera re-observing previously mapped geometry, assuming the external metric depth estimator and ground-truth camera poses are accurate; this assumption fails when depth is systematically biased (e.g., reflective or textureless surfaces), in which case `overlap_t` reflects depth error rather than true revisits. The quantity `L_mem_t` measures memory-to-observation consistency because the rendered map `I_hat_t` is the stored memory's prediction of what the camera should see at pose `p_t`, so minimizing the distance between the generated frame and this render is equivalent to the generated observation agreeing with the stored memory, assuming the map fusion is faithful to previously generated content and the per-voxel confidence `c_t` correctly down-weights self-fused regions; this assumption fails when earlier frames were themselves inconsistent, in which case `L_mem_t` reflects agreement with a corrupted map rather than with the true world. The quantity `L_distill` measures rollout fidelity to the bidirectional target because consistency distillation matches the streaming generator's distribution to the bidirectional model's distribution, assuming the bidirectional target is a valid fidelity reference; this assumption fails on revisit frames where the bidirectional target has no memory access, in which case `L_distill` reflects local smoothness rather than long-horizon consistency. The combined `L_total` measures memory-grounded temporal consistency because it couples the fidelity signal with the memory anchor only where revisits occur, assuming revisit frames are the locus where memory disagreement manifests; this assumption fails when memory disagreement accumulates gradually in non-revisit frames, in which case `L_total` reflects only discrete revisit errors.

## Contribution

(1) RAMCD, a training framework that adds a geometric revisit-detection operator and a differentiable memory-consistency loss to block-causal streaming distillation, enforcing agreement between generated observations and a persistent 3D map at revisit frames. (2) The design principle that memory-to-observation consistency must be enforced as a training-time invariant at revisit frames rather than supplied as conditioning, because the bidirectional distillation target cannot provide this signal. (3) A revisit-annotated evaluation protocol that measures memory-observation disagreement separately from general rollout fidelity.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Revisit-heavy action-conditioned video benchmark | Provides repeated-view frames needed to test memory agreement |
| Primary metric | Revisit-region consistency error | Directly measures generated-vs-memory agreement at revisited geometry |
| Baseline 1 | RoboForcing | Tests whether memory-anchored loss adds beyond streaming distillation |
| Baseline 2 | RoboForcing + VRAG-style memory conditioning | Tests whether conditioning alone suffices without agreement loss |
| Baseline 3 | RoboForcing + persistent 3D map conditioning | Tests whether explicit map input alone enforces revisit consistency |
| Ablation-of-ours | RAMCD without revisit-only memory loss | Isolates the contribution of the revisit-anchored objective |
| Ablation (all-frames) | RAMCD with memory loss applied to all frames | Tests whether non-revisit frames also contribute to memory disagreement |
| Ablation (self-depth) | RAMCD with generator's own depth head instead of frozen external depth | Tests the load-bearing assumption that the anchor must be externally grounded |
| Calibration | Correlation of overlap_t with human-annotated revisit frames; synthetic depth-noise sweep | Verifies revisit-detection proxy and depth-error sensitivity |
| Downstream | Planning success rate / policy learning in a simulated embodied environment | Shows consistency improvement translates into practical gains |

### Why this setup validates the claim

The central claim is that adding a memory-consistency objective only at geometrically detected revisit frames improves long-horizon spatial consistency beyond what streaming distillation or memory conditioning alone can achieve. The revisit-heavy benchmark is chosen because it concentrates the predicted failure mode: camera paths that leave and later return to previously observed geometry, where a memoryless streaming model must rely on its finite context window and therefore forget. RoboForcing tests the sub-claim that distillation alone is insufficient; the two conditioning baselines test whether merely supplying memory as an input, without enforcing agreement between the generated observation and the stored representation, is enough. The revisit-only ablation tests whether the gain comes from the memory loss itself rather than from extra capacity or conditioning, and the all-frames ablation tests whether non-revisit frames also contribute to memory disagreement. The self-depth ablation directly tests the load-bearing assumption: if the anchor is built from the generator's own depth head, the loss can be satisfied by collapsing toward its own biased predictions, so the external-depth variant must be the one that shows the gain. The calibration experiment measures the correlation between the geometric overlap threshold and human-annotated revisit frames and reports the sensitivity of the method to depth errors by injecting synthetic depth noise and measuring degradation in revisit detection accuracy. Revisit-region consistency error is the right primary metric because it directly operationalizes the quantity the method claims to control, and it is computed only where a stored observation exists, avoiding the confound of penalizing novel-view fidelity. The downstream planning/policy-learning evaluation shows whether the consistency improvement translates into practical gains rather than only a metric improvement.

### Expected outcome and causal chain

**vs. RoboForcing** — On a case where the camera leaves a room and returns after more than the context window, RoboForcing produces a revisited region with drifted object layout and texture because its bidirectional distillation target has no persistent memory and its streaming context has expired. Our method instead renders the stored map at the return pose and penalizes disagreement, because the revisit detector fires on high voxel overlap and the memory loss anchors the generator to previously fused geometry. We expect a noticeable gap in revisit-region consistency error concentrated on long-gap revisits, with near-parity on first-visit frames.

**vs. RoboForcing + VRAG-style memory conditioning** — On a case where retrieved memory is supplied as conditioning but the generator's output drifts from it, this baseline produces plausible but memory-inconsistent frames because conditioning is only an input and nothing penalizes disagreement between the generated observation and the retrieved representation. Our method instead applies an explicit RGB and geometry agreement loss at the same revisit frames, so the generator is optimized to match the stored map rather than merely to see it. We expect lower revisit-region consistency error, with the largest gains where retrieved memory and generated content initially diverge.

**vs. RoboForcing + persistent 3D map conditioning** — On a case where the camera revisits a partially observed region, this baseline produces frames that are conditioned on the map but still drift in fine geometry because map conditioning does not enforce pixel- or voxel-level agreement. Our method instead renders the map from the same pose and penalizes both RGB and unprojected-geometry distance, closing the loop between stored memory and generated observation. We expect a moderate consistency improvement over conditioning alone, concentrated on revisited regions with previously fused depth, and parity on novel views.

### What would falsify this idea

If the revisit-only memory loss produces a uniform improvement across revisit and non-revisit frames rather than a gain concentrated on geometrically detected revisits, or if the ablation without the memory loss matches RAMCD on revisit-region consistency error, then the central claim that memory-anchored revisit supervision is the causal driver would be wrong. Additionally, if the self-depth ablation matches the external-depth variant, the load-bearing assumption that the anchor must be externally grounded would be false.

## References

1. RoboForcing: Streaming Action-Conditioned World Models across Embodiments
