# Growable Residual Basis Refinement for Frozen Video Reconstruction Models

## Motivation

Feed-forward 3D/4D reconstruction models such as D4RT, refined by CROSSBOW, remain bounded by the frozen encoder's fixed representational basis: CROSSBOW's cross-gated adapter injects 2D foundation-model features but cannot create detail that the frozen encoder never captured, so thin structures and sharp boundaries stay unresolved regardless of query density. This is a structural limitation recurring across the tree—CAT4D likewise fixes the detail ceiling at a fixed set of Gaussian primitives, and GenFusion's cyclical fusion expands viewpoints but not representational bandwidth. The field's trajectory toward higher-resolution, detail-complete reconstruction therefore hits a representation-completeness bottleneck that adapter-only refinement cannot cross.

## Key Insight

Detail beyond the frozen encoder's bandwidth can be recovered only if the refinement substrate itself can allocate new capacity, so a residual basis whose support is grown by a video-residual evidence criterion—rather than fixed at initialization—makes representation completeness measurable and attainable.

## Method

**What it is.** GRAB (Growable Residual bAsis refinement) augments a frozen CROSSBOW/D4RT backbone with a learnable, expandable set of anisotropic 3D Gaussian residual primitives. Inputs: a monocular video, frozen backbone features and depth/point-map predictions. Outputs: a refined point map and rendered depth where each Gaussian's contribution is gated by the frozen decoder's cross-gate. The key mechanism is that new primitives are instantiated only where a video-residual evidence score exceeds a threshold, and existing primitives are pruned or split, so representational bandwidth grows with the input rather than being fixed.

**How it works.**
```pseudocode
Input: video frames {I_t}, frozen CROSSBOW features F, frozen D4RT depth/point maps P
Hyperparams: init_primitive_count N0=4096, growth_threshold tau=0.15,
             score_window W=5 frames, max_growth_per_video G=8x, prune_eps=1e-3,
             lambda_d=0.0 (residual depth L1 disabled; see note), lambda_s=1e-3,
             heldout_fraction=0.2, min_heldout_views=2, growth_radius_factor=2.0

1. Initialize basis B = {g_i} of N0 isotropic Gaussians (mean, scale, quat, opacity, residual color)
   sampled on the frozen point map P at frame 0.
2. For each frame t in video:
   a. Render residual depth R_t and residual color C_t from B using differentiable splatting.
   b. Compute frozen prediction P_t and CROSSBOW-gated feature G_t = crossgate(F_t, C_t).
   c. Evidence score s_t(x) = || I_t(x) - C_t(x) ||_2 * (1 - gate_t(x))   for each pixel x,
      where gate_t(x) in [0,1] is the cross-gate output; aggregate over window W by max.
      (Note: s_t(x) is a photometric residual; its validity as a bandwidth proxy is
      stated as assumption A in block D and tested by the correlation diagnostic in the experiment.)
   d. Growth: for each pixel with s_t(x) > tau and no primitive within growth_radius_factor * median_scale,
      instantiate a new Gaussian at the back-projected point with scale = local residual autocorrelation length,
      capped so total primitives <= G * N0.
   e. Prune: remove Gaussians with opacity < prune_eps or whose removal changes rendered residual by < prune_eps.
   f. Optimize B for K=20 steps with loss L = ||I_t - C_t||_1 + lambda_s * scale_regularizer,
      lambda_s=1e-3, Adam lr=1e-3. (The residual depth L1 term lambda_d * ||R_t||_1 is set to lambda_d=0.0
      because it would drive R_t to zero and penalize the detail the basis is meant to add; residual depth
      is instead supervised only through the photometric term and the held-out check in step 3.)
3. Held-out validation and pruning: after processing all frames, render the refined point map and color
   on a held-out set of frames (heldout_fraction=0.2 of frames, at least min_heldout_views=2) not used in
   steps 2a-2f. For each Gaussian g_i, compute its contribution to held-out photometric error;
   remove g_i if its removal reduces held-out error by less than prune_eps (i.e., it does not help on unseen frames).
4. Return refined point map P + R and Gaussian basis B.
```

**Why this design.** We chose a *growable* Gaussian basis over a fixed-capacity neural residual head because the motivation is representation completeness, not expressivity per parameter: a fixed head, however wide, inherits the same bandwidth ceiling that CROSSBOW's frozen decoder already has, accepting the cost that growth adds per-video optimization time and a variable parameter count. We chose a *video-residual evidence* criterion for growth over a learned uncertainty head because the residual is a direct observable of missing detail and requires no calibration, accepting the cost that textured but well-reconstructed regions can trigger spurious growth (mitigated by the cross-gate factor). We chose *pruning and splitting* over monotone growth because unbounded capacity would overfit noise and violate the efficiency goal of CROSSBOW, accepting the cost that pruning may remove primitives that would have been useful later, which is why pruning is deferred until after the window-W aggregation and additionally gated by a held-out-frame check. Unlike CAT4D, which fixes the Gaussian primitive resolution at a pre-specified multi-view sampling stage, GRAB lets the primitive set itself expand in response to evidence, so a domain expert would not describe it as a variant of CAT4D's fixed-resolution 4D Gaussian optimization.

**Why it measures what we claim.** The evidence score s_t(x) measures *representational incompleteness* because the assumption that the frozen backbone's residual color error localizes detail it failed to capture holds when the backbone is otherwise accurate on smooth regions; this assumption fails when the error is caused by occlusion or motion blur rather than missing bandwidth, in which case s_t(x) reflects input corruption instead. The cross-gate factor (1 - gate_t(x)) measures *where the frozen decoder is confident enough to trust its own features* because the assumption that the gate is low precisely where frozen features are uninformative is enforced by CROSSBOW's training objective; this assumption fails when the gate is miscalibrated on out-of-distribution textures, in which case growth is suppressed or over-triggered. The growth count and scale of new primitives measure *allocated representational capacity* because the assumption that each new primitive adds independent bandwidth is enforced by the non-overlap constraint (no primitive within growth_radius_factor * median_scale); this assumption fails when many primitives cluster on one high-frequency edge, in which case the count overstates effective capacity. The held-out photometric check in step 3 measures *whether a primitive adds recoverable detail* because the assumption that a primitive which reduces error on held-out frames captures true geometry rather than overfitting the training frames holds when the held-out frames are drawn from the same video distribution; this assumption fails when the held-out frames are too few or too similar to training frames, in which case the check cannot distinguish useful from spurious primitives.

**(D) Assumption A and its failure mode.** Assumption A: the photometric residual s_t(x) at pixel x is attributable to frozen-encoder bandwidth loss rather than input corruption (occlusion, motion blur, exposure). This assumption fails when textured but well-reconstructed regions and occluded regions both spike s_t(x); in that case s_t(x) reflects input corruption rather than missing bandwidth. We operationalize the test of A in the experiment by measuring the correlation between s_t(x) and ground-truth geometric error on thin-structure subsets, and we report the correlation coefficient so that the validity of s_t(x) as a bandwidth proxy is empirically grounded rather than assumed.

## Contribution

['A growable residual-basis refinement framework (GRAB) that couples a frozen CROSSBOW/D4RT backbone with an expandable set of anisotropic 3D Gaussian residual primitives instantiated by a video-residual evidence criterion, making representational capacity an input-dependent quantity rather than a fixed hyperparameter.', "A design principle showing that adapter-only refinement is bounded by the frozen encoder's bandwidth, and that growth with pruning/splitting is necessary to recover detail beyond that bandwidth without retraining the backbone.", "An evidence-driven growth and pruning schedule with a cross-gate modulation that ties primitive allocation to the frozen decoder's confidence, providing a reproducible recipe for capacity allocation in 4D reconstruction."]

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | D4RT video depth/point-map benchmark suite | Same distribution CROSSBOW/D4RT were validated on |
| Primary metric | Point-map accuracy on thin-structure and boundary subsets | Directly targets missing high-frequency geometry |
| Baseline | Frozen D4RT (no CROSSBOW) | Tests whether growable residual beats no refinement |
| Baseline | CROSSBOW on D4RT | Tests whether growth beats fixed frozen adapter bandwidth |
| Baseline | CAT4D 4D Gaussian optimization | Tests whether evidence-driven growth beats fixed-resolution splatting |
| Baseline | 3DGS adaptive density control on frozen D4RT/CROSSBOW | Tests whether growth beats standard photometric-gradient densification |
| Ablation-of-ours | GRAB with growth disabled (fixed N0 basis) | Isolates growth mechanism from residual-basis fitting |
| Ablation-of-ours | GRAB with held-out pruning disabled | Tests whether held-out check removes spurious primitives |
| Diagnostic | Correlation between s_t(x) and ground-truth geometric error on thin structures | Tests assumption A that s_t(x) proxies bandwidth loss |

### Why this setup validates the claim

The central claim is that representational bandwidth, not expressivity per parameter, is the binding ceiling on fine 3D geometry from video, and that bandwidth must grow with the input. The frozen D4RT baseline tests the trivial sub-claim that refinement helps at all. The CROSSBOW baseline is the decisive one: it already injects high-resolution 2D features into a frozen decoder, so if GRAB's growable residual basis beats it, the gain must come from capacity that scales with evidence rather than from merely adding a fixed adapter. CAT4D tests the alternative hypothesis that a fixed-resolution 4D Gaussian optimization stage is sufficient, isolating whether growth—not Gaussians per se—is doing the work. The 3DGS adaptive density control baseline tests whether GRAB's video-residual evidence criterion is distinguishable from standard photometric-gradient densification: if GRAB matches it, the growth mechanism is a renamed densification heuristic; if GRAB beats it, the evidence criterion (which aggregates over a W-frame window and is gated by the cross-gate) is doing something gradient-based densification cannot. The fixed-N0 ablation is the falsification lever: if disabling growth yields the same accuracy, the growth mechanism is inert and the claim collapses to "another residual head." The held-out pruning ablation tests whether the validation signal in step 3 is necessary to prevent overfitting. The correlation diagnostic directly tests assumption A: if s_t(x) does not correlate with ground-truth geometric error on thin structures, then s_t(x) is not a valid bandwidth proxy and the growth criterion is mis-specified. Point-map accuracy on thin-structure and boundary subsets is the right metric because it is precisely where the predicted bandwidth ceiling manifests; a metric dominated by smooth regions would be blind to the effect we claim.

### Expected outcome and causal chain

**vs. Frozen D4RT (no CROSSBOW)** — On a case where a video contains thin structures (railings, branches) against sky, the frozen D4RT decoder produces blurred, merged geometry because its encoder never captured the high-frequency detail and no decoder can recover it. Our method instantiates Gaussians where the residual evidence score spikes and the cross-gate is low, adding bandwidth exactly at those pixels, so we expect a large point-map accuracy gap concentrated on thin-structure and sky-boundary subsets with near-parity on smooth planar regions.

**vs. CROSSBOW on D4RT** — On a case where a scene has many small, visually similar surfaces at different depths, CROSSBOW's frozen decoder saturates: its fixed adapter bandwidth is exhausted and it separates some but not all surfaces, leaving residual error on the densest regions. Our method grows additional primitives beyond CROSSBOW's capacity ceiling in response to the residual, so we expect CROSSBOW to close most of the gap to D4RT but GRAB to show a further noticeable improvement specifically on high-density, high-frequency subsets, while both are comparable on sparse scenes.

**vs. CAT4D 4D Gaussian optimization** — On a dynamic case with fast motion and thin moving structures, CAT4D's fixed-resolution multi-view sampling stage places a pre-specified number of Gaussians, so fine detail on fast-moving objects is under-sampled and reconstruction smears. Our method grows primitives where video-residual evidence indicates missing detail and prunes elsewhere, so we expect GRAB to match CAT4D on coarse dynamic structure but show a clear edge on thin moving structures, with the gap widening as motion speed increases.

**vs. 3DGS adaptive density control on frozen D4RT/CROSSBOW** — On a case with view-dependent effects (specular highlights, reflections) and occluded regions, standard 3DGS densification clones/splits on photometric gradient, which spikes on view-dependent and occluded pixels, leading to over-densification there and wasted capacity. Our method's evidence score aggregates over a W-frame window and is gated by the cross-gate, so we expect GRAB to allocate fewer primitives to view-dependent and occluded regions and more to thin structures, yielding higher point-map accuracy on thin-structure subsets at comparable or lower primitive count.

**vs. GRAB with growth disabled (fixed N0 basis)** — If growth is the causal mechanism, disabling it should reduce accuracy specifically on thin-structure and boundary subsets where the residual evidence score is high, while leaving smooth regions unchanged. We expect the fixed-N0 ablation to match full GRAB on smooth subsets but underperform on thin-structure subsets, with the gap increasing as the density of thin structures increases.

**vs. GRAB with held-out pruning disabled** — Without the held-out check, primitives that overfit training frames (e.g., on motion blur or occlusion) are retained, so we expect the no-pruning ablation to show lower accuracy on held-out frames and a higher primitive count, with the gap concentrated on frames with motion blur or occlusion.

### What would falsify this idea

If the fixed-N0 ablation (growth disabled) matches full GRAB across all subsets, or if GRAB's gain over CROSSBOW is uniform across smooth and thin-structure subsets rather than concentrated where the residual evidence score is high, or if the correlation between s_t(x) and ground-truth geometric error on thin structures is near zero, then growth is not the causal mechanism and the central claim is wrong.

## References

1. CROSSBOW: Efficient Cross-gated 4D Representation Refinement Built On Frozen Weights for High-Resolution Reconstruction
