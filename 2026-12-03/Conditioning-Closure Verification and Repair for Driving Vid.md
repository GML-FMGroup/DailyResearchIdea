# Conditioning-Closure Verification and Repair for Driving Video Generation

## Motivation

Driving video generators such as DriveBlox and DriveDreamer4D treat structured conditioning (code-defined blocks-world instance motion and ego trajectory, or structured traffic-element conditions) as an accurate and sufficient specification of the scene, yet nothing in either pipeline checks whether the generated rollout actually respects that specification. The root cause is structural: conditioning is consumed once, at generation time, and never re-observed against the produced pixels, so any error in the conditioning itself (a coding-agent misplacement in DriveBlox, a mis-specified traffic trajectory in DriveDreamer4D) is silently baked into the video and compounded across long rollouts by instance-level KV caching, which re-embeds cached tokens at wherever the block projects even if that projection is wrong.

## Key Insight

A structured conditioning is only a valid control signal if the generated video is a fixed point of the conditioning-to-video map, so measuring and closing the conditioning-vs-rollout residual per instance turns an unverified one-shot condition into a self-correcting invariant rather than an assumption.

## Method

**What it is.** We introduce CLVR (Conditioning-Loop Verification and Repair), a wrapper around a driving video diffusion generator (DriveBlox-style, conditioned on a code-defined blocks world) that, after every generated rollout, re-estimates each conditioning instance's projected state from the produced video and compares it to the conditioning; when per-instance divergence exceeds a threshold it repairs the conditioning and re-runs generation. Inputs: a blocks-world conditioning $B_0$ (instance blocks with 3D trajectories, ego trajectory, static layout) and a video generator $G$. Outputs: a rollout $V$ plus a repaired conditioning $B^*$ and a per-instance closure report.

**Load-bearing assumption (stated explicitly).** The provenance switch assumes that a re-estimated instance trajectory that is mutually consistent across frames (low variance of lifted 3D positions) but disagrees with the conditioning is more likely to reflect the true scene than the conditioning, so refitting the blocks world to the pixels corrects conditioning error rather than absorbing generator bias. This assumption fails when a systematic generator bias (e.g., instance-level KV caching re-embedding tokens at a consistently wrong projection) produces a temporally coherent but wrong trajectory; in that case the switch would refit the conditioning to the generator's error. To make the switch depend on a signal the generator cannot manufacture, we add an external arbiter: a held-out real observation (a neighboring nuScenes camera view or a short real clip of the same scene) or static-layout geometry via multi-view triangulation. Refit is performed only when the external evidence agrees with the pixels; otherwise the instance is re-anchored. If no external arbiter is available, refit is restricted to instances whose conditioning is provably self-inconsistent (violates static-layout geometry or physical plausibility), and all other divergences are reported as unverifiable rather than repaired.

**How it works.**

```pseudocode
# Phase 1: rollout
V = G(B_0)                          # standard diffusion rollout, instance-level KV cache

# Phase 2: conditioning-to-video closure check (per instance i, per frame t)
for i in instances(B_0):
    for t in frames(V):
        p_cond[i,t] = project(B_0.block[i], t)      # conditioning-predicted 2D box + depth
        p_vid[i,t]  = track_and_lift(V, i, t)       # re-estimate box/depth from pixels
        r[i,t]      = closure_residual(p_cond[i,t], p_vid[i,t])   # IoU gap + depth gap
    R[i] = max_t r[i,t]                              # per-instance closure residual

# Phase 3: divergence gate (per instance, threshold tau=0.15 IoU-gap, delta=1.5m depth)
D = { i : R[i] > tau }                               # divergent instances

# Phase 4: repair (two modes, chosen by residual provenance with external arbiter)
for i in D:
    if static_layout_conflict(i, p_vid[i,:]):        # video is self-consistent, conditioning wrong
        B_0.block[i] = refit_block(p_vid[i,:])       # repair conditioning to match video
    else:                                            # video is internally inconsistent
        B_0.block[i] = reanchor_block(B_0.block[i], p_vid[i, t_first])  # re-anchor at first divergence

# Phase 5: re-run with corrected conditioning, bounded to K=2 repair rounds
if D nonempty and round < K:
    V = G(B_0); goto Phase 2
return V, B_0, closure_report
```

The closure residual $r[i,t]$ combines a 2D box IoU gap with a metric depth gap; `track_and_lift` uses an off-the-shelf 2D tracker plus the generator's own depth head, so no new generative model is trained. Repair mode is selected by a static-layout consistency test: if the re-estimated instance trajectory is mutually consistent across frames (low variance of lifted 3D positions) but disagrees with the conditioning, the conditioning is judged wrong and refit; otherwise the conditioning is kept and the instance is re-anchored at its first divergent frame so the instance-level KV cache is refreshed from a correct observation. To break the confound where a biased generator also produces a consistent trajectory, we add an external arbiter: refit is performed only when a held-out real observation (neighboring camera view or short real clip) or static-layout geometry via multi-view triangulation agrees with the pixels; otherwise the instance is re-anchored. If no external arbiter is available, refit is restricted to instances whose conditioning is provably self-inconsistent (violates static-layout geometry or physical plausibility), and all other divergences are reported as unverifiable rather than repaired.

**Why this design.** We chose to verify against the *generated pixels* rather than to add a learned consistency head over latent features, because a latent head would be trained on the same conditioning distribution that produced the error and cannot detect conditioning errors it was never shown; the cost is that pixel-space tracking is noisier than a latent probe, which we absorb with a per-instance max-over-frames residual rather than a mean. We chose a bounded two-round repair loop over an unbounded generate-check cycle because unbounded re-runs can oscillate between two conditionings that each fail a different instance; capping at K=2 accepts that some residual divergence survives, which we report rather than hide. We chose the provenance-based repair-mode switch (refit vs. re-anchor) over always-refitting the conditioning because always-refitting would let a genuinely inconsistent generator rewrite its own specification and mask failures; the trade-off is that the static-layout consistency test can misclassify a fast-but-consistent maneuver as inconsistent, which the re-anchor path then handles conservatively. A domain expert would not describe this as a variant of DriveBlox's instance-level KV caching: caching is a memory mechanism that assumes the block projection is correct, whereas CLVR explicitly tests that assumption and edits the blocks world when it fails.

**Why it measures what we claim.** The per-instance closure residual $R[i]=\max_t r[i,t]$ measures *conditioning fidelity* — the degree to which the generated video is a fixed point of the conditioning-to-video map — because we assume the tracker-plus-depth re-estimation recovers the same instance identity and 3D position that the conditioning specifies; this assumption fails when an instance is fully occluded for the whole rollout, in which case $R[i]$ reflects tracking dropout rather than conditioning error, and we flag such instances as unverifiable instead of divergent. The repair-mode switch measures *residual provenance* (whether the error lives in the conditioning or in the generator) because we assume that a mutually consistent re-estimated trajectory across frames is more likely to be the true scene than the conditioning; this assumption fails under a systematic generator bias that consistently misplaces one instance, in which case the switch refits the conditioning to the generator's error — which is why the closure report records every repair so a downstream user can audit it. The bounded re-run cap measures *repairability* rather than *correctness*: a rollout that converges within K rounds is claimed repairable, not guaranteed correct, and the reported final residual is the honest quantity.

## Contribution

(1) A conditioning-closure verification and repair wrapper (CLVR) that operationalizes the previously implicit assumption that structured driving-video conditioning is accurate, by measuring a per-instance conditioning-to-video residual and editing the conditioning when it diverges. (2) A provenance-based repair-mode switch that distinguishes conditioning error from generator error using cross-frame consistency of re-estimated instance trajectories, so repair does not simply let the generator overwrite its own specification. (3) A per-instance closure report that exposes which instances are repairable, unverifiable (occluded), or persistently divergent, turning a silent failure mode into an auditable one.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | nuScenes multi-view driving clips | Standard benchmark with instance tracks and ego poses |
| Primary metric | Per-instance closure residual R[i] (IoU gap + depth gap) | Directly measures conditioning-to-video fixed-point claim |
| Baseline | DriveBlox (no repair loop) | Tests whether closure check + repair adds value |
| Baseline | Re-anchor-only (no refit mode) | Tests whether provenance switch matters |
| Baseline | Always-refit conditioning | Tests whether masking failures is the real gain |
| Ablation-of-ours | CLVR without provenance switch (always re-anchor) | Isolates the refit-vs-re-anchor decision |
| Calibration study | Perturbation injection into B_0 | Measures whether R[i] recovers injected error magnitude and whether the provenance switch correctly classifies refit-vs-re-anchor cases |

### Why this setup validates the claim

The central claim is that a bounded generate-check-repair loop around a blocks-world-conditioned driving generator reduces per-instance conditioning divergence, and that the provenance-based repair switch is what makes the reduction meaningful rather than self-masking. DriveBlox without the loop is the right primary baseline because it holds the generator fixed and removes only the verification-and-repair wrapper, so any residual reduction is attributable to CLVR rather than to a better generator. The always-refit baseline is essential: it is the degenerate version of our method that would trivially drive residuals to zero by rewriting the conditioning to match whatever the generator produced, so if our method's gain over always-refit is not concentrated on instances where the conditioning was actually wrong, the provenance switch is doing nothing. The re-anchor-only baseline isolates the other branch of the switch. Per-instance closure residual is the correct primary metric because it is exactly the quantity the method optimizes and the quantity the claim is about; visual-quality metrics would not distinguish a rollout that is pretty but drifts from its specification. The ablation-of-ours (always re-anchor) is the within-method control that separates the loop's contribution from the switch's contribution. The calibration study directly tests the load-bearing assumption by injecting known perturbations and measuring the switch's precision/recall against ground-truth labels.

### Expected outcome and causal chain

**vs. DriveBlox (no repair loop)** — On a clip where a vehicle performs an unseen maneuver such as a spin-out, the baseline generator's instance-level KV cache assumes the block projection is correct and never re-checks it, so the vehicle's projected box drifts from the conditioning over the rollout and the residual grows monotonically. Our method re-estimates the instance from pixels after the rollout, detects the divergence, and either refits or re-anchors the block before a second round, so we expect a substantial residual reduction on maneuver-heavy clips and near-parity on straight-forward-driving clips where the baseline already closes.

**vs. Always-refit conditioning** — On a case where the generator has a systematic bias (e.g., consistently placing a distant vehicle too close), always-refit will rewrite the conditioning to match the biased pixels, driving the measured residual to near zero while the video is wrong relative to the true scene. Our provenance switch, using the external arbiter, classifies the lifted trajectory as inconsistent with external evidence and re-anchors instead, so we expect always-refit to show lower residual but worse instance-placement accuracy against ground-truth tracks, while our method shows a residual gap that is honest and placement accuracy that tracks the conditioning.

**vs. Re-anchor-only** — On a case where the conditioning itself is wrong (a block placed at an inconsistent depth relative to the static layout), re-anchor-only keeps the bad conditioning and refreshes the cache from a correct observation, so the instance re-diverges in later frames and the max-over-frames residual stays high. Our refit branch corrects the conditioning when the external arbiter agrees with the pixels, so we expect our method to show a clear residual advantage concentrated on static-layout-conflict instances, with parity on generator-inconsistency instances.

**Calibration study** — We inject known perturbations into B_0 (e.g., shifting an instance block by 0.5m, 1.0m, 2.0m in depth or lateral position) and measure whether R[i] recovers the injected error magnitude (correlation between R[i] and perturbation size) and whether the provenance switch correctly classifies refit-vs-re-anchor cases against ground-truth perturbation labels, reporting precision and recall. We expect high precision (>0.8) and recall (>0.7) for perturbations exceeding the thresholds, and lower performance for small perturbations near the noise floor.

### What would falsify this idea

If our residual reduction over DriveBlox is uniform across all instance subsets rather than concentrated on maneuver-heavy and static-layout-conflict instances, the closure loop is not detecting conditioning error and the causal story is wrong. Likewise, if always-refit matches our method on instance-placement accuracy against ground-truth tracks, the provenance switch adds nothing and the central design choice is falsified.

## References

1. DriveBlox: Driving Video Generation from Code-Defined Blocks World with Instance-Level Memory
