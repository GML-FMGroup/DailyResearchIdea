# Anchor-Registered Generative Video Rendering with Geometric Registration Loss

## Motivation

Instance-centric generative rendering such as Object Anchor (arxiv:2612.14777) conditions video generation on per-object InstRoPE anchors and coarse geometry, but geometric conditioning only controls where objects appear — it does not enforce that hallucinated content in under-sampled regions actually registers to the anchor frame or to the underlying 3D/4D Gaussian geometry. Generative Sparse-view Gaussian Splatting (venue:cvpr:2025:8962bc9f3d25) similarly hallucinates pseudo-views using diffusion priors with only view-consistency enforcement, so anchor-frame violations in hallucinated regions remain silent and uncorrectable rather than detectable. The root cause is that no registration invariant ties the anchor-defined object frames to explicit Gaussian splat positions, leaving generative hallucination unconstrained by geometry.

## Key Insight

A registration invariant — that every rendered pixel's Gaussian-splat position, when transformed into its object's anchor frame, must agree with the anchor-frame coordinates implied by InstRoPE — is a checkable geometric constraint on hallucinated content, converting silent anchor drift into a measurable per-pixel residual that can gate and correct generation.

## Method

**What it is.** Anchor-Registered Rendering (ARR) augments an Object Anchor-style generative video renderer with a differentiable registration loss that projects each rendered pixel's Gaussian splat into its object's InstRoPE anchor frame and penalizes disagreement between the anchor-implied object coordinates and the splat-derived coordinates. Inputs: a coarse 3D/4D Gaussian scene with per-object anchors, InstRoPE-conditioned video diffusion model, and a reference video. Outputs: a photorealistic video whose hallucinated content is geometrically registered to anchor frames, plus a per-pixel registration residual map.

**Load-bearing assumption (stated explicitly).** The residual r_p is meaningful only if the anchor-frame coordinate implied by InstRoPE and the anchor-frame coordinate of the splat are two independent estimates of the same world point. Because InstRoPE is an attention-bias modulation and does not emit an explicit coordinate, we define the anchor-implied coordinate operationally as the anchor-frame coordinate obtained by re-projecting the generated pixel through the same 6-DoF camera-to-anchor transform used for splats, using the coarse geometry's depth and the pixel's ray. This makes the residual a check of whether the generated pixel's implied 3D point, when mapped through the anchor transform, lands where the splat geometry says it should. The residual is therefore not self-referential only when the splat assignment is trusted; we therefore restrict L_reg to pixels whose splat assignment confidence exceeds a threshold, and we report residuals separately for observed and hallucinated pixels.

**How it works.**

```pseudocode
# Phase 0: observability and assignment confidence
for each pixel p:
    obs_p = raycast_view_count(p) / max_views          # explicit per-pixel observability in [0,1]
    conf_p = max_o softmax_assignment(p, o)            # splat-to-object assignment confidence
    w_p = 1.0 if obs_p < 0.3 else 0.1                  # under-sampled weight (threshold 0.3)
    valid_p = conf_p > 0.7                             # only trusted splat assignments enter L_reg

# Phase 1: anchor-frame projection
for each object o with anchor A_o in world coordinates:
    for each pixel p with valid_p and splat g_p assigned to o:
        x_anchor = T(A_o)^{-1} * x_world(g_p)          # 6-DoF camera-to-anchor transform
        x_implied = T(A_o)^{-1} * backproject(p, depth_p)  # anchor-frame coord implied by generated pixel
        r_p = || x_anchor - x_implied ||_2             # registration residual (pixels)

# Phase 2: registration-gated loss
L_reg = sum_{p: valid_p} w_p * r_p^2                   # w_p = 1 in under-sampled (obs_p<0.3), 0.1 elsewhere
L_gen = diffusion_loss(x_0, eps_theta(x_t, InstRoPE, coarse_geo))
L_total = L_gen + lambda * L_reg                       # lambda = 0.5

# Phase 3: residual-gated correction (first 5 denoising steps only)
for t in first 5 denoising steps:
    if mean(r_p over under-sampled mask and valid_p) > tau:   # tau = 2 px
        re-render coarse geometry with anchor-corrected splats
        recondition diffusion on corrected coarse video
```

**Why this design.** We chose a differentiable projection loss over a learned consistency discriminator because the anchor-to-splat transform is a known 6-DoF rigid map, so the residual is exact rather than learned — accepting the cost that it requires per-object mesh/splat assignment as in HyperScene. We chose to weight the loss by under-sampled-region masks (w_p=1 there, 0.1 elsewhere) rather than uniform weighting because hallucination risk concentrates where geometry is sparse, accepting that well-sampled regions get weaker geometric supervision. We chose a residual-gated re-render loop over a post-hoc filtering pass because gating during denoising lets the coarse geometry be corrected before the diffusion prior commits to an anchor-violating mode, accepting extra compute per denoising step; we scope this loop to the first 5 denoising steps to bound that cost. A domain expert would not describe this as a variant of GS-GS (venue:cvpr:2025:8962bc9f3d25), which enforces view consistency via diffusion pseudo-views without any anchor-frame registration invariant, nor as a variant of Object Anchor, which uses anchors only as attention conditioning and never projects splats back to check agreement.

**Why it measures what we claim.** The per-pixel registration residual r_p measures anchor-frame consistency because it assumes the 6-DoF camera-to-anchor transform and the backprojected pixel depth both map the same world point to the same anchor-frame coordinate when geometry is correct; this assumption fails when a splat is misassigned to the wrong object instance, in which case r_p reflects instance-assignment error rather than anchor drift — which is why we restrict L_reg to pixels with conf_p > 0.7 and report residuals separately for observed and hallucinated pixels. The under-sampled weight w_p measures hallucination risk because it assumes Gaussian density inversely tracks observation coverage; this assumption fails when sparse views are unevenly distributed, in which case w_p reflects view-count sparsity rather than true unobservability — which is why we replace the proxy with an explicit per-pixel observability estimate obs_p = raycast_view_count(p) / max_views and threshold at 0.3. The gating threshold tau measures anchor violation severity because it assumes residuals above a fixed pixel tolerance are perceptually significant; this assumption fails for high-frequency textures where sub-threshold residuals still cause visible flicker, in which case tau reflects texture frequency rather than geometric drift — we therefore report the residual distribution and flicker separately rather than claiming tau is a universal severity measure.

## Contribution

(1) A differentiable anchor-registration loss that projects Gaussian splat positions into InstRoPE anchor frames and penalizes disagreement, making anchor-frame violations in hallucinated content a measurable per-pixel residual. (2) A residual-gated correction loop that re-renders coarse geometry when under-sampled-region registration residuals exceed a threshold, converting silent anchor drift into a detectable and correctable signal during denoising. (3) A per-pixel registration residual map that localizes where generative hallucination violates anchor-frame geometry, enabling diagnostic analysis of anchor-consistency failures.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
|------|--------|-----------|
| Dataset | HyperScene (Object Anchor) | Instance-level meshes and anchors enable exact registration residuals; long dynamic videos with scene revisits trigger appearance drift. |
| Primary metric | Per-pixel registration residual r_p, reported separately for observed (obs_p ≥ 0.3) and hallucinated (obs_p < 0.3) pixels | Directly measures anchor-frame consistency claim and breaks self-reference by separating trusted from untrusted splats. |
| Secondary metric | Temporal flicker (per-pixel luminance variance across frames) and PSNR/SSIM on held-out views | Tests whether sub-threshold residuals cause visible artifacts and whether registration preserves fidelity. |
| Baseline | Object Anchor | Tests whether projection loss adds beyond attention-only anchors. |
| Baseline | GS-GS | Tests whether anchor invariants beat pseudo-view consistency. |
| Baseline | Diffusion Renderer | Tests whether explicit registration beats learned rendering priors. |
| Ablation-of-ours | ARR without L_reg (w_p=0) | Isolates contribution of differentiable registration loss. |
| Ablation-of-ours | ARR with uniform w_p=1 (no under-sampled weighting) | Tests whether under-sampled weighting specifically targets hallucination drift. |
| Ablation-of-ours | ARR with conf_p threshold removed (all pixels enter L_reg) | Tests whether instance-assignment errors inflate the residual gap. |
| Diagnostic transfer | Apply r_p as a standalone gating signal to GS-GS and Diffusion Renderer outputs | Tests whether the residual generalizes beyond the Object Anchor pipeline. |

### Why this setup validates the claim

The central claim is that projecting splats into InstRoPE anchor frames and penalizing disagreement yields hallucinated content that is geometrically registered, beyond what attention-only anchor conditioning or pseudo-view consistency can achieve. HyperScene is the right testbed because it supplies instance-level meshes and per-object anchors, so the residual r_p is computable exactly rather than approximated, and its long dynamic videos with scene revisits trigger the appearance-drift failure the claim targets. Object Anchor tests the sub-claim that anchors-as-conditioning alone is insufficient: if our residual loss adds nothing over its attention conditioning, the claim collapses. GS-GS tests the sub-claim that an explicit rigid registration invariant beats diffusion-generated pseudo-views, which enforce semantic but not anchor-frame consistency. Diffusion Renderer tests whether explicit geometric registration outperforms a learned rendering prior with no anchor invariant. The ablation, ARR with w_p=0, is the decisive control: it removes only the registration loss while keeping anchors, InstRoPE, and the gated re-render loop, so any gain over it is attributable to the projection loss itself rather than to architecture. The uniform-w_p and no-confidence-threshold ablations isolate whether the under-sampled weighting and assignment-confidence gating are doing the work the claim assigns them. The per-pixel residual is the right primary metric because it is the exact quantity the method optimizes and the quantity the claim asserts becomes small where hallucination occurs; perceptual metrics would conflate realism with registration, so we report them as secondary and separately for observed vs. hallucinated pixels.

### Expected outcome and causal chain

**vs. Object Anchor** — On a scene-revisit case where an object exits and re-enters view under motion, the baseline produces inconsistent object appearance because its InstRoPE conditioning controls where objects appear but never checks that rendered splats agree with the anchor frame across time. Our method instead projects each splat into its anchor frame and penalizes disagreement during denoising, so drift is corrected before the prior commits, and we expect a noticeable residual reduction concentrated on revisit segments with near-parity on single-pass segments. We additionally report the residual on a synthetic controlled test where ground-truth anchor-frame coordinates are known, verifying r_p is zero for correctly assigned splats and nonzero only under injected drift.

**vs. GS-GS** — On an under-sampled region behind an occluder, the baseline produces plausible but anchor-inconsistent hallucinated views because its diffusion pseudo-views enforce semantic view consistency without any rigid anchor-frame invariant tying splats to object coordinates. Our method instead gates the registration loss on the explicit observability mask (obs_p < 0.3) and re-renders anchor-corrected splats when residuals exceed tau, so we expect a clear gap in under-sampled regions and only marginal difference in densely observed regions. We also apply r_p as a standalone diagnostic to GS-GS outputs to test whether the residual flags its anchor inconsistencies without retraining.

**vs. Diffusion Renderer** — On a dynamic multi-object sequence with object insertion, the baseline produces photorealistic but geometrically unregistered content because its video diffusion prior generates from G-buffers without projecting back to per-object anchor frames. Our method instead maintains an exact 6-DoF residual per pixel and corrects coarse geometry mid-denoising, so we expect lower registration residuals on inserted and hallucinated objects while both methods remain comparable on fully observed static regions. We report the residual separately for observed and hallucinated pixels to confirm the gap is not driven by instance-assignment error.

### What would falsify this idea

If ARR's residual reduction over the w_p=0 ablation is uniform across under-sampled and well-sampled regions rather than concentrated in under-sampled regions and scene revisits, the claim that anchor-frame registration specifically targets hallucination drift is wrong. If the residual gap over Object Anchor vanishes once instance-assignment errors are excluded (conf_p > 0.7), the gain is attributable to mesh assignment rather than to the registration invariant.

## References

1. Object Anchor:Scaling Instance-Centric Generative Video Rendering
