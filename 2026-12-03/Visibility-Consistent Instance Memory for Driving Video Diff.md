# Visibility-Consistent Instance Memory for Driving Video Diffusion

## Motivation

Instance-level KV caching in driving video diffusion (DriveBlox) assumes an instance's identity is stable under projection: cached tokens are re-embedded wherever the instance's block projects, with no check that the instance is actually visible or that its projected footprint is consistent. Under full occlusion, an instance can reappear with a different projected footprint and be mis-assigned to the wrong cached tokens, producing identity drift that compounds across long rollouts. This is a structural failure of treating instance identity as a projection-invariant, not a data-scarcity problem — DriveDreamer4D similarly treats traffic-element conditions as spatially fixed, so neither work models the visibility lifecycle that governs when re-embedding is valid.

## Key Insight

Instance identity in driving video is only recoverable when a re-embedding passes a visibility-consistency check against the cached instance's most complete observation — i.e., the cached token is a valid memory only while the instance's projected footprint remains consistent with its visibility state, making occlusion a first-class invalidation event rather than a silent re-assignment.

## Method

**What it is.** We introduce VIM-Diff (Visibility-Consistent Instance Memory for Driving Video Diffusion), a drop-in extension to instance-level KV caching in a driving video diffusion model. Inputs: per-frame blocks-world instance states (3D box pose and velocity, projected 2D footprint, instance id) from the code-defined blocks world, the per-instance KV cache, and the current denoising latent. Outputs: a per-instance cache read/write decision (re-embed, invalidate, or re-identify) and the attended token set for the current denoising step.

**How it works.**

```pseudocode
# Per instance i at frame t, given blocks-world state B_i(t) and cache C_i
# Hyperparameters: tau_foot = 0.15 (IoU threshold), tau_vis = 0.5 (visibility ratio),
#                 K_reid = 4 (frames of footprint history for re-identification)

for each instance i visible in B_i(t):
    foot_t   = project(B_i(t))                      # 2D projected footprint
    vis_t    = visible_fraction(B_i(t), scene)      # 0..1, occlusion-aware
    state_i  = lifecycle_state(C_i)                 # {visible, occluded, reappearing}

    if vis_t < tau_vis:                             # instance is occluded this frame
        C_i.occlusion_buffer.append(foot_t)
        set_lifecycle(C_i, "occluded")
        continue                                    # do NOT re-embed; skip attention

    if state_i == "occluded":                       # transition: reappearing
        # Motion-compensated consistency check:
        # propagate the cached last-visible footprint forward through the blocks-world
        # instance state (3D box pose/velocity) to the current frame, then test IoU
        # against the predicted footprint rather than the stale one.
        foot_pred = propagate(C_i.last_visible_state, B_i(t))  # predicted footprint at t
        iou       = footprint_iou(foot_t, foot_pred)
        vis_ok    = visibility_consistent(B_i(t), C_i.last_visible_state, tau_vis)
        if iou >= tau_foot and vis_ok:
            reembed(C_i, foot_t)                    # accept cached tokens
            set_lifecycle(C_i, "visible")
        else:
            # residual, motion-unexplained mismatch: identity drift detected
            match = reidentify(foot_t, C_i.occlusion_buffer[-K_reid:])
            if match is not None:
                C_i = merge_cache(C_i, match)       # re-key tokens to matched instance
                reembed(C_i, foot_t)
            else:
                invalidate(C_i)                     # drop stale tokens, re-init from current obs
            set_lifecycle(C_i, "visible")
    else:                                           # already visible
        reembed(C_i, foot_t)                        # standard instance-level caching
        C_i.last_visible_footprint = foot_t
        C_i.last_visible_state     = B_i(t)
```

Each cached instance token therefore carries a three-valued occlusion state, a motion-compensated footprint consistency score (IoU against the motion-predicted footprint from the last-visible state), and a visibility ratio. Re-embedding is gated on both the motion-compensated footprint check and the visibility check; failures trigger re-identification against the occlusion buffer or full invalidation.

**Why this design.** We chose an explicit three-state lifecycle (visible/occluded/reappearing) over a continuous learned visibility score because the blocks world already exposes occlusion geometry, so a thresholded geometric state is exact rather than estimated, accepting the cost that hard thresholds can flicker at the tau_vis boundary. We chose motion-compensated footprint IoU against the last-visible observation over a learned identity classifier because DriveBlox's re-embedding already commits to the projected block position, so the minimal additional signal that can falsify that commitment is the geometric consistency of the footprint itself after explaining away maneuver-induced change with the blocks-world motion model, accepting the cost that two instances with near-identical footprints at different depths are not disambiguated by IoU alone (hence the visibility-ratio check). We chose re-identification over K_reid buffered footprints over immediate invalidation because invalidation discards the token-efficiency benefit that motivated instance-level caching, accepting the cost of a small per-instance buffer. A domain expert would not describe this as a variant of DriveBlox's instance-level caching: DriveBlox re-embeds unconditionally at the projected position, whereas VIM-Diff treats re-embedding as a hypothesis that must pass a visibility-consistency test, so the mechanism is an invalidation protocol layered on the cache rather than a caching policy.

**Why it measures what we claim.** The motion-compensated projected-footprint IoU measures identity persistence across occlusion because the named assumption is that an instance's projected footprint is approximately invariant between its last-visible observation and its reappearance after propagating the blocks-world motion model forward; this assumption fails when the instance maneuvers in a way not captured by the motion model (e.g., a spin-out changes its footprint orientation beyond the predicted pose/velocity), in which case IoU reflects residual maneuver magnitude rather than identity drift. The visibility ratio measures occlusion state because the assumption is that blocks-world geometry gives an exact occlusion mask; this assumption fails at soft boundaries (partial occlusion, motion blur), in which case the ratio reflects boundary noise rather than true visibility. The re-identification match over K_reid buffered footprints measures re-identification confidence because the assumption is that a reappearing instance's footprint trajectory is closer to its own history than to other instances' histories; this assumption fails in dense traffic with overlapping footprints, in which case the match reflects nearest-footprint retrieval rather than identity. The lifecycle state machine measures the visibility lifecycle because the assumption is that occlusion transitions are monotone between observations; this assumption fails under rapid flicker, in which case the state reflects threshold crossings rather than physical occlusion.

## Contribution

['A visibility-lifecycle-aware instance memory (VIM-Diff) that augments instance-level KV caching with a three-state occlusion lifecycle, a projected-footprint consistency score, and a re-embedding gate that invalidates or re-identifies tokens failing visibility-consistency checks.', 'A design principle for driving video diffusion: instance identity under occlusion is a testable hypothesis rather than a projection-invariant, and the minimal test is geometric footprint consistency against the cached last-visible observation.', 'An occlusion-buffer re-identification procedure that recovers cached tokens for reappearing instances without discarding the token-efficiency benefit of instance-level caching.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | nuScenes driving scenes with blocks-world instance states | Provides occlusion and reappearance cases with instance geometry |
| Primary metric | Instance placement accuracy on reappearing/occluded instances | Directly tests identity persistence under occlusion |
| Baseline | DriveBlox unconditional re-embedding | Tests whether gating re-embedding improves identity persistence |
| Baseline | Frame-level KV caching | Tests whether instance-level granularity is necessary |
| Baseline | Immediate-invalidation caching | Tests whether re-identification preserves token efficiency |
| Ablation-of-ours | VIM-Diff without visibility-ratio check (IoU only) | Isolates contribution of the visibility-consistency gate |
| Ablation-of-ours | VIM-Diff without motion compensation (stale-footprint IoU) | Isolates contribution of motion-compensated consistency check |

### Why this setup validates the claim

The central claim is that treating re-embedding as a hypothesis gated by visibility consistency, rather than an unconditional commit at the projected position, improves instance identity persistence across occlusion while retaining the token-efficiency benefit of instance-level caching. DriveBlox's unconditional re-embedding is the exact mechanism our method modifies, so it is the primary test: if gating helps, the gain must appear precisely on occluded-then-reappearing instances where DriveBlox's projection is most likely to drift. Frame-level caching tests a different sub-claim — that instance granularity is what makes the gating meaningful — since frame-level caches have no per-instance state to invalidate. Immediate-invalidation caching tests whether re-identification actually recovers tokens rather than discarding them, so a win there isolates the K_reid buffer's value. The IoU-only ablation isolates the visibility-ratio gate, so any gain attributable to it must vanish when it is removed. The stale-footprint ablation isolates the motion-compensation step, so any gain attributable to explaining away maneuver-induced change must vanish when it is removed. Instance placement accuracy is the right metric because it is the observable that the causal chain predicts will shift: degraded placement on reappearance is the signature of identity drift, and it is measured on exactly the subset where the mechanism acts. To separate identity drift from maneuver magnitude, we stratify the reappearance subset by maneuver magnitude (estimated from the blocks-world pose/velocity change during occlusion) and report placement accuracy per stratum; the claim predicts the gain over DriveBlox concentrates in the low-to-moderate maneuver stratum where identity drift is the dominant error, and shrinks in the high-maneuver stratum where residual motion dominates.

### Expected outcome and causal chain

**vs. DriveBlox unconditional re-embedding** — On a case where a vehicle is occluded for several frames by a passing truck and then reappears after a lane change, DriveBlox re-embeds unconditionally at the projected block position, so its cached tokens are re-attached to a footprint that has rotated and shifted, producing identity drift and misplaced appearance. Our method instead propagates the cached last-visible state through the blocks-world motion model, detects the residual footprint-IoU drop against the motion-predicted footprint, runs re-identification over the buffered history, and either re-keys or invalidates, so we expect a noticeable placement-accuracy gap concentrated on occluded-then-reappearing instances in the low-to-moderate maneuver stratum, with parity on continuously visible instances and a smaller gap in the high-maneuver stratum.

**vs. Frame-level KV caching** — On a case where a distant vehicle is briefly occluded and then reappears, frame-level caching retains no per-instance state, so it cannot distinguish a reappearing instance from a newly entering one and must rebuild context from scratch, producing either a duplicated instance or a delayed, low-fidelity rendering. Our method's per-instance lifecycle state and occlusion buffer preserve the identity across the gap, so we expect our advantage to be largest on reappearance subsets and to shrink toward parity on scenes with no occlusion, where instance granularity buys little.

**vs. Immediate-invalidation caching** — On a case where an instance is occluded for one or two frames and reappears at a nearly identical footprint, immediate invalidation discards the cached tokens and re-initializes from the current observation, so it pays the token cost repeatedly and loses the far-observation detail captured before occlusion. Our method's re-identification over K_reid buffered footprints accepts the cached tokens when the motion-compensated footprint matches, so we expect a token-efficiency gap that grows with occlusion frequency, alongside a smaller visual-quality gap on long-occlusion cases where invalidation is genuinely warranted.

### What would falsify this idea

If the placement-accuracy gain over DriveBlox were uniform across occluded and continuously visible instances rather than concentrated on the occluded-then-reappearing subset in the low-to-moderate maneuver stratum where the predicted failure mode occurs, the visibility-consistency gating would not be doing the causal work we claim. Likewise, if removing the visibility-ratio check or the motion-compensation step left the gain unchanged, the corresponding ablation would show the gate is inert and the central mechanism claim would be wrong.

## References

1. DriveBlox: Driving Video Generation from Code-Defined Blocks World with Instance-Level Memory
