# Half-Gaussian Coverage Scaffolds: Anisotropic Angular-Gap Sampling for Feed-Forward 3D Gaussian Splatting

## Motivation

Feed-forward 3D Gaussian Splatting scaffold methods such as CoReSplat allocate a fixed query budget by measuring angular coverage between input views, and this measure is only well-defined for isotropic full-Gaussian primitives whose support is a symmetric ellipsoid. When primitives are replaced by 3D-HGS half-Gaussian kernels to preserve shape and color discontinuities, each primitive's support becomes a one-sided half-space, so the angular gap a primitive can fill depends on the viewing hemisphere it faces and on the orientation of its cut plane — a dependence that CoReSplat's coverage criterion cannot express structurally, not merely numerically. The result is that scaffold reallocation systematically over-allocates queries to directions where a half-kernel contributes no coverage and under-allocates where its flat face is the only evidence source, silently discarding the discontinuity benefit 3D-HGS was introduced to provide.

## Key Insight

A half-Gaussian primitive's angular contribution is a function of the signed angle between its cut-plane normal and the query-to-camera direction, so replacing the isotropic angular gap with a two-sided signed angular gap — one per hemisphere of the cut plane — makes coverage additive and order-independent across heterogeneous kernels, which is the property that lets a single scaffold criterion remain valid when full and half kernels coexist.

## Method

**What it is.** We introduce HAG-Splat (Half-Gaussian Angular-Gap Scaffold), a coverage-aware scaffold refinement module for feed-forward 3DGS that replaces CoReSplat's isotropic angular-gap criterion with a per-primitive signed angular-gap field derived from each kernel's cut-plane normal, and feeds that field into Scene-Ray Geometric Attention as a shape-aware angular bias. Inputs: multi-view images with camera poses, a depth-derived scaffold, and a fixed query budget N_q. Outputs: refined Gaussian centers, per-primitive kernel type (full or half) with cut-plane normal, and the appearance features retrieved for each query.

**How it works.**

```pseudocode
INPUT: views V (images + poses + depth), query budget N_q, scaffold S
HYPER: kappa = 8.0 (bias sharpness), tau = 0.15 (half-kernel threshold),
       r_scale = 1.0 (scaffold-spacing offset scale), L = 4 (attention layers),
       M = 64 (Monte-Carlo samples for footprint coverage)

PHASE 1 -- Signed angular-gap field
for each scaffold anchor a in S:
    for each pair of adjacent views (i, j) sharing a:
        d_i, d_j = unit ray directions from a to camera centers c_i, c_j
        g_iso(a; i, j) = arccos(clip(d_i . d_j, -1, 1))        # CoReSplat gap
    store G_iso(a) = max over pairs of g_iso(a; i, j)

PHASE 2 -- Kernel-aware coverage (the new operation)
for each query q with predicted center mu_q and predicted cut normal n_q:
    for each view i:
        u_qi = normalize(mu_q - c_i)
        s_qi = sign(n_q . u_qi)                              # which half-space
        theta_qi = arccos(clip(|n_q . u_qi|, 0, 1))          # angle off cut plane
        # projected-footprint coverage: solid angle of the one-sided support
        # intersected with the view frustum, estimated by M uniform samples
        # on the unit sphere around mu_q that lie in the supported half-space
        # and inside the view frustum of camera i.
        Omega_qi = (1/M) * sum_{m=1..M} [ (n_q . v_m) >= 0 and v_m in frustum(i) ]
        g_half(q; i) = Omega_qi * (1 + s_qi) / 2             # zero on back side
    G_shape(q) = max_i g_half(q; i) + (1 - max_i g_half(q; i)) * G_iso(anchor(q))
    coverage_score(q) = G_shape(q) * exp(-||mu_q - anchor(q)|| / r_scale)

PHASE 3 -- Kernel-type decision (closed form, no router)
for each query q:
    if G_shape(q) < tau * G_iso(anchor(q)):
        set kernel_type(q) = half, keep n_q from the predicted offset direction
    else:
        set kernel_type(q) = full, n_q := 0

PHASE 4 -- Shape-aware Scene-Ray Geometric Attention
for layer l in 1..L:
    self-attn: Scene-Ray RoPE on global positions of query centers
    cross-attn: query-image correspondence using camera-local directions
        bias_qi = kappa * (1 - g_half(q; i) / (pi/2))        # replaces CoReSplat angular bias
    mu_q <- mu_q + r_scale * spacing(anchor(q)) * delta_q     # scaffold-spacing offset
    re-evaluate PHASE 2 with updated mu_q, n_q
return refined centers, kernel types, normals, retrieved features
```

**Why this design.** We chose a signed angular gap over CoReSplat's unsigned isotropic gap because the isotropic gap is invariant to kernel orientation and therefore cannot distinguish a half-kernel facing a camera from one facing away, accepting the cost that each query now carries an extra normal vector to predict and regularize. We chose a closed-form kernel-type threshold (Phase 3) over a learned router because the coverage score already lives on the same surface as the decision — a half kernel is warranted exactly when its one-sided contribution exceeds a fraction of the isotropic gap — accepting the cost that the threshold tau must be tuned per view-count regime rather than adapted per scene. We chose to inject the shape term as a cross-attention angular bias rather than as a separate coverage loss because the bias acts inside the same attention that retrieves appearance evidence, so geometric refinement and evidence aggregation stay coupled under one fixed query budget, accepting the cost that the bias sharpness kappa becomes a sensitive hyperparameter. A domain expert would not describe HAG-Splat as 'CoReSplat plus 3D-HGS': 3D-HGS supplies a rendering primitive and CoReSplat supplies a sampling heuristic, but neither supplies the signed angular-gap field that makes the two composable, and it is that field — not the primitive or the sampler — that carries the contribution.

**Why it measures what we claim.** The signed angular gap g_half(q; i) measures the one-sided angular evidence a half-kernel can contribute to view i because a half-Gaussian's support is exactly the half-space {x : n·(x - mu) >= 0}, so the solid angle of that half-space intersected with the view frustum is the only angular extent it can fill; this assumption fails when a half-kernel's cut plane is nearly parallel to the viewing ray, in which case g_half reflects grazing incidence rather than genuine coverage and the query is mis-ranked. The kernel-type threshold comparison G_shape(q) < tau * G_iso measures whether a half-kernel is structurally justified because the ratio isolates the orientation-dependent loss relative to the isotropic baseline; this assumption fails when the scaffold anchor is itself poorly placed, in which case the ratio reflects anchor error rather than kernel shape. The attention bias term kappa * (1 - g_half/(pi/2)) measures shape-consistent query-image correspondence because it down-weights views lying on a half-kernel's unsupported side; this assumption fails under strong view overlap, in which case the bias reflects redundancy rather than shape mismatch. The scaffold-spacing offset scale r_scale measures local coverage granularity because spacing is a proxy for how far a query may move without leaving its anchor's basin; this assumption fails at depth discontinuities, in which case spacing reflects depth noise rather than admissible motion.

## Contribution

(1) A signed angular-gap coverage field that generalizes angular-gap sampling from isotropic full-Gaussian primitives to heterogeneous full/half-Gaussian primitive sets, making coverage additive and order-independent across kernel types. (2) A closed-form kernel-type decision rule that couples primitive-shape selection to the coverage criterion itself, so half-Gaussian kernels are allocated where their one-sided support is the dominant evidence source rather than uniformly. (3) A shape-aware angular bias for Scene-Ray Geometric Attention that keeps geometric refinement and appearance retrieval coupled under a fixed query budget when primitives are anisotropic.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | DL3DV-Benchmark | Matches CoReSplat's reported benchmark for direct comparison |
| Primary metric | LPIPS | Perceptual fidelity sensitive to shape/color discontinuities |
| Baseline | CoReSplat | Isolates the contribution of signed angular-gap field |
| Baseline | 3D-HGS (full pipeline) | Tests whether half-kernels alone suffice |
| Baseline | Isotropic-gap + half-kernel, no bias | Tests whether the bias term matters |
| Ablation-of-ours | HAG-Splat w/o Phase 3 (all full kernels) | Isolates kernel-type decision contribution |
| Ablation-of-ours | HAG-Splat with scalar arccos(|n·u|) instead of footprint integral | Tests whether the projected-footprint coverage term is necessary |

### Why this setup validates the claim

The central claim is that a signed, kernel-aware angular-gap field — not a half-Gaussian primitive by itself, and not an isotropic coverage heuristic by itself — is what makes half-kernel placement both geometrically justified and useful for appearance retrieval. DL3DV-Benchmark with 2- and 4-view pose-conditioned and pose-free settings is the right arena because it is exactly where CoReSplat's isotropic gap is reported to work, so any gain there is a gain over a strong, same-family baseline rather than over a strawman. LPIPS is the right primary metric because the predicted effect is a reduction in shape and color discontinuity artifacts at grazing and one-sided coverage regions — precisely the error mode LPIPS is most sensitive to, and precisely the mode that PSNR/SSIM can mask when a half-kernel is misplaced but still renders plausible averages. CoReSplat tests the sub-claim that the signed field beats the unsigned field under the same scaffold and query budget. The full 3D-HGS pipeline tests the sub-claim that a rendering primitive alone, without the coverage field, does not solve the placement problem. The isotropic-gap-plus-half-kernel baseline tests the sub-claim that the shape-aware attention bias, not just the kernel-type switch, drives the gain. The Phase-3 ablation tests whether the closed-form kernel-type decision contributes anything beyond shape-aware attention alone. The scalar-vs-footprint ablation tests whether the projected-footprint integral is necessary or whether the simpler scalar signed angle suffices. Together these form a falsifiable lattice: if our gain is real, it should appear as a specific ordering of these arms, with the largest gap concentrated on views where one-sided coverage is structurally necessary.

### Expected outcome and causal chain

**vs. CoReSplat** — On a case where a thin structure (a railing, a leaf edge) is observed from two views separated by a large angular gap, CoReSplat's isotropic gap ranks the anchor as well-covered and places a full Gaussian there, producing a bilobed blob that smears across the unsupported side and yields halo artifacts. Our method instead computes g_half per view from the predicted cut normal, sees that one view lies on the unsupported half-space, and either places a half-kernel with the cut plane facing the supported side or reallocates the query via the shape-aware bias. We expect a visible LPIPS drop concentrated on thin-structure and occlusion-boundary regions, with near-parity on large flat surfaces where isotropic and signed gaps agree.

**vs. 3D-HGS (full pipeline)** — On a case where a half-kernel is the correct primitive but the query center is placed by an isotropic sampler, 3D-HGS has the right kernel but the wrong position and orientation, so its half-Gaussian cuts through geometry and produces a hard, misaligned seam. Our method instead couples the kernel-type decision to the signed angular-gap field, so the cut normal and the center are chosen jointly under the same coverage score. We expect 3D-HGS to show localized seam artifacts and our method to show a smaller but consistent LPIPS advantage, with the gap widening at higher angular separation between input views.

**vs. Isotropic-gap + half-kernel, no bias** — On a case of strong view overlap, this baseline switches to half-kernels correctly but its cross-attention retrieves appearance from views on the unsupported side, so the half-kernel's rendered color is contaminated by evidence it cannot geometrically explain. Our method instead injects kappa * (1 - g_half/(pi/2)) as an angular bias inside the same attention, down-weighting unsupported views during retrieval. We expect the largest relative gain for this baseline in the 4-view setting, where overlap is greatest, and near-parity in the 2-view setting, which is the diagnostic signature that the bias term, not the kernel switch, carries the improvement.

**vs. HAG-Splat with scalar arccos(|n·u|) instead of footprint integral** — On a case of grazing incidence, the scalar signed angle collapses toward zero because the cut plane is nearly parallel to the viewing ray, so the scalar variant under-allocates queries exactly where the half-kernel is most useful. Our method instead integrates the one-sided support over the visible hemisphere, so coverage degrades gracefully and remains additive. We expect the scalar variant to show higher LPIPS on grazing-angle subsets, with near-parity on frontal views, confirming that the footprint integral is necessary.

### What would falsify this idea

If HAG-Splat's LPIPS gain over CoReSplat is uniform across thin-structure, flat-surface, and high-overlap subsets rather than concentrated on the thin-structure and occlusion-boundary regions where the signed angular gap is predicted to matter, the central claim that the signed field carries the contribution is wrong. A second falsifier: if the Phase-3 ablation (all full kernels) matches the full method, then the kernel-type decision is inert and the gain is attributable to the attention bias alone, contradicting the design's stated causal story.

## References

1. CoReSplat: Coverage-Aware Scaffold Refinement for Feed-Forward 3D Gaussian Splatting
