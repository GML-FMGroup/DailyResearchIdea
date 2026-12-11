# Anchor-Closure Regularized Generative Video Rendering

## Motivation

Existing instance-centric generative rendering methods such as Object Anchor (arxiv:2612.14777) encode object identity through InstRoPE but treat cross-revisit consistency as a soft attention objective, so the learned anchor-to-camera mapping can drift between first observation and later revisits without any penalty. TC-Light (d7946168) similarly optimizes temporal coherence rather than enforcing it as a structural rule. The root cause is that no explicit closure condition ties the composed transform at revisit time to the transform at first observation, leaving the anchor mechanism free to absorb drift into its coordinate frame.

## Key Insight

Enforcing a bounded cycle-consistency closure on the composed anchor-to-camera transform across same-identity revisits removes the degree of freedom that lets InstRoPE drift, because the anchor frame is then pinned to a single observation-consistent mapping rather than re-estimated per visit.

## Method

**What it is.** Anchor-Closure Regularized Generative Video Rendering (ACR-GVR) augments an InstRoPE-based generative video renderer with a hard closure rule: for any pair of frames (t_first, t_revisit) where the same instance identity is detected, the composed anchor-to-camera transform must satisfy T_anchor→cam(t_first) ≈ T_anchor→cam(t_revisit) up to a bounded tolerance ε. Inputs are the rendered frame sequence, per-frame instance identity maps, and a per-instance anchor-pose head that regresses a world-frame SE(3) pose from the model's features; outputs are the re-rendered video plus a closure residual per identity pair used as a training loss and an inference-time rejection signal.

**Load-bearing assumption (stated explicitly).** The closure rule is applied to the output of an explicit, supervised anchor-pose head, not to raw InstRoPE arguments. InstRoPE's per-token rotary arguments are positional-encoding inputs to attention and are defined only up to a per-frame gauge; they are not guaranteed to be metric or closed under composition. We therefore add a 2-layer MLP head (hidden=256, GeLU) that takes the mean-pooled per-instance token features at frame t and regresses a 6-DoF world-frame pose p_id(t) ∈ SE(3). This head is supervised against the HyperScene instance meshes and camera poses with an L2 loss on translation (meters) and geodesic loss on rotation (radians), weight 1.0, so the anchor frame is gauge-fixed to the world frame. The closure residual is computed on p_id(t), not on InstRoPE's raw transforms. We additionally log per-step InstRoPE transform variance on HyperScene long clips as a preliminary measurement (see experiment) to document the drift magnitude before the fix.

**How it works.**

```pseudocode
# Training phase (per video clip)
for each training clip V with instance annotations I:
    for each denoising step s = 1..S:
        z_s = diffusion_forward(V, s)
        # InstRoPE produces per-token transforms (used only as attention input)
        T_cam2anchor = InstRoPE(z_s, I, camera_poses)   # shape [N_tokens, 6]
        # Anchor-pose head regresses a gauge-fixed world-frame pose per instance
        for each instance id in I:
            f_id = mean_pool(features[z_s, tokens_of(id)])   # [D]
            p_id = AnchorPoseHead(f_id)                       # 2-layer MLP, hidden=256, GeLU, output 6-DoF
        # Supervise head to world frame (HyperScene meshes/camera poses)
        L_pose = sum_id [ ||p_id.trans - p_id_gt.trans||^2 + geodesic(p_id.rot, p_id_gt.rot) ]
        # Detect same-identity revisit pairs
        pairs = detect_revisits(I, min_gap=5)            # (t_first, t_revisit, id)
        # Compose anchor→camera transforms from the calibrated head
        for (t1, t2, id) in pairs:
            A1 = compose(p_id(t1))
            A2 = compose(p_id(t2))
            r = log_map(A2 @ inv(A1))                    # SE(3) residual
            L_closure += huber(r, delta=0.05)            # ε-tolerance inside huber
        L_total = L_diffusion + lambda_c * L_closure + lambda_p * L_pose   # lambda_c = 0.1, lambda_p = 1.0
        update parameters via L_total

# Inference phase (closure-gated resampling)
for each denoising step s:
    z_s = denoise(z_{s-1})
    for each instance id in I:
        p_id = AnchorPoseHead(mean_pool(features[z_s, tokens_of(id)]))
    for (t1, t2, id) in detect_revisits(I):
        r = log_map(compose(p_id(t2)) @ inv(compose(p_id(t1))))
        if ||r|| > epsilon_max:                          # epsilon_max = 0.1 rad / 0.05 m
            resample z_s for frame t2 from the diffusion prior
    output re-rendered video
```

**Why this design.** We chose a hard SE(3) cycle-consistency residual over a soft perceptual consistency loss because the anchor frame is a geometric object whose drift is exactly a rigid-body deviation, accepting the cost that the loss ignores non-rigid appearance drift that perceptual losses would catch. We chose to apply the closure at every denoising step rather than only at the final output because the anchor-pose head is recomputed per step and early-step drift compounds, accepting the cost of roughly S× the closure computation. We chose inference-time rejection-resampling over post-hoc warping correction because warping would decouple the anchor from the generative model's own coordinate reasoning, accepting the cost of extra denoising passes only on frames that violate closure. We chose to regress the anchor pose from a supervised head rather than read it off InstRoPE's rotary arguments because rotary embeddings are defined only up to a per-frame gauge and are not constrained to be closed under composition; the head provides a metric, gauge-fixed SE(3) quantity on which a hard closure constraint is well-posed. This is not a variant of Object Anchor's soft attention objective: Object Anchor (arxiv:2612.14777) treats identity consistency as something attention learns to approximate, whereas ACR-GVR adds a rigid-body closure constraint that the calibrated anchor head must satisfy exactly up to ε, which is a different mathematical object (a constraint on the composed transform, not a penalty on rendered features). Nor is it TC-Light's post-optimization of a canonical video tensor, since TC-Light refines appearance embeddings after generation while ACR-GVR constrains the geometric transform during generation.

**Why this measures what we claim.** The SE(3) residual ||log(A2 A1^{-1})|| measures cross-revisit anchor consistency because the assumption that the same instance identity corresponds to a single world-fixed anchor makes the composed transform invariant across revisits; this assumption fails when instance detection mislabels two distinct objects as the same identity, in which case the residual reflects identity-assignment error rather than anchor drift. The anchor-pose head measures a metric world-frame pose because the assumption that the head is supervised to the HyperScene world frame makes its output gauge-fixed; this assumption fails when the head overfits to training clips, in which case the residual reflects head regression error rather than anchor drift. The revisit-pair detector measures revisit coverage because the assumption that detected same-identity pairs span all meaningful scene revisits makes the pair set representative; this assumption fails when the video contains no revisits, in which case the closure loss is vacuous and the metric reflects only first-observation stability. The inference-time rejection threshold ε_max measures the hard closure guarantee because the assumption that resampling from the diffusion prior preserves scene content makes rejection a content-preserving correction; this assumption fails when the prior cannot regenerate the occluded region, in which case rejection reflects content loss rather than closure enforcement.

## Contribution

["A hard SE(3) cycle-consistency closure constraint on InstRoPE's composed anchor-to-camera transforms, enforced as a per-denoising-step training loss and an inference-time rejection-resampling rule, which converts temporal coherence from a soft attention objective into a geometric closure rule.", 'A design principle that instance-identity consistency in generative video rendering is best operationalized as a rigid-body invariance of the anchor frame rather than as a feature-space penalty, with the closure residual serving simultaneously as training signal and inference-time quality gate.', 'A closure-residual diagnostic per identity pair that localizes which instances and which revisit intervals violate anchor consistency, enabling targeted analysis of drift in instance-centric renderers.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | HyperScene long-video split (1–2 min) | Long revisits stress anchor drift over time |
| Primary metric | Revisit SE(3) closure residual (rad/m) on calibrated anchor-pose head | Directly measures the constrained quantity |
| Baseline | Object Anchor (InstRoPE, no closure) | Tests whether hard closure beats soft attention |
| Baseline | TC-Light re-render | Tests geometric constraint vs post-hoc appearance refine |
| Baseline | ReCapture | Tests anchor closure vs masked fine-tuning re-angle |
| Ablation-of-ours | ACR-GVR w/o inference rejection gate | Isolates training loss from resampling correction |
| Ablation-of-ours | ACR-GVR with closure on raw InstRoPE transforms (no calibrated head) | Tests whether gauge-fixing is necessary |
| Ablation-of-ours | ACR-GVR with closure on non-anchor camera-to-world tokens (no instance identity) | Isolates instance-anchored composition |
| Preliminary measurement | Per-step InstRoPE transform variance on HyperScene long clips | Documents drift magnitude before fix |

### Why this setup validates the claim

The central claim is that a hard SE(3) closure constraint on a calibrated per-instance anchor-pose head, applied per denoising step and enforced at inference by rejection-resampling, reduces cross-revisit anchor drift beyond what attention-learned consistency achieves. HyperScene's long 1–2 min videos are the right substrate because they contain genuine scene revisits and instance-level meshes, so same-identity revisit pairs actually exist and the residual is non-vacuous. The primary metric is the exact quantity the method constrains, computed on the supervised anchor-pose head so it is gauge-fixed to the world frame. Object Anchor isolates the sub-claim that soft attention is insufficient; TC-Light isolates geometric-during-generation from appearance-after-generation; ReCapture isolates anchor closure from re-angle fine-tuning. The no-rejection ablation tests whether the training loss alone carries the gain or whether inference gating is doing the work. The raw-InstRoPE ablation tests whether the calibrated head is necessary, and the non-anchor ablation tests whether instance identity is the novel ingredient. The preliminary measurement logs per-step InstRoPE transform variance to document the claimed failure mode rather than assume it.

### Expected outcome and causal chain

**vs. Object Anchor (InstRoPE, no closure)** — On a long indoor clip that revisits a room after ~60 s, the baseline's attention must re-infer the object's world position from context at each revisit, so accumulated per-step transform drift surfaces as a visible anchor offset and warped object appearance. Our method instead penalizes the composed transform deviation at every denoising step, keeping the anchor geometrically pinned. We expect a clear residual gap concentrated on long-gap revisit pairs, with near-parity on short-gap pairs where drift has not yet compounded.

**vs. TC-Light re-render** — On a clip with complex dynamics and a late revisit, TC-Light's post-hoc appearance optimization aligns texture and lighting but leaves the underlying geometric transform unconstrained, so the object can appear photometrically consistent yet spatially displaced on return. Our method constrains the transform during generation, so the displacement never forms. We expect TC-Light to score well on appearance metrics but poorly on closure residual, and our method to invert that pattern.

**vs. ReCapture** — On a user-provided video with a large camera re-angle, ReCapture's masked fine-tuning regenerates the reangled video from a noisy anchor but has no explicit per-identity transform invariant, so occluded regions re-hallucinated at revisit can drift in position across the sequence. Our method's closure rule rejects and resamples frames whose anchor residual exceeds ε_max. We expect our gain to concentrate on frames containing heavy occlusion at first observation, with parity on fully-observed instances.

**vs. ACR-GVR with closure on raw InstRoPE transforms (no calibrated head)** — If the raw InstRoPE arguments are not metric or composable, the closure residual on them will either collapse the representation or be trivially satisfiable by gauge choice, so we expect this ablation to show high residual variance and poor visual quality, confirming the need for the supervised anchor-pose head.

**vs. ACR-GVR with closure on non-anchor camera-to-world tokens (no instance identity)** — If the gain is due to instance-anchored composition rather than a generic pose-graph loss, applying the identical SE(3) residual to non-anchor tokens should not reduce the closure residual on the calibrated head, isolating the instance-anchored composition as the novel ingredient.

### What would falsify this idea

If the closure-residual improvement over Object Anchor is uniform across short-gap and long-gap revisit pairs rather than concentrated on long-gap pairs where drift compounds, the mechanism is not anchor-drift correction. If the no-rejection ablation matches full ACR-GVR, the inference-time guarantee is not doing the work the claim attributes to it. If the raw-InstRoPE ablation matches the calibrated-head variant, the gauge-fixing story is unnecessary.

## References

1. Object Anchor:Scaling Instance-Centric Generative Video Rendering
