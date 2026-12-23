# Identity-Anchored Pose Generation for Drift-Free 4D Animation

## Motivation

Feed-forward video-to-4D pipelines such as ActionMeshV2 and CAT4D optimize or generate motion without ever enforcing that the underlying identity representation remains invariant under the generated pose sequence; ActionMeshV2 explicitly assumes a fixed VecSet identity and a compact 128-node pose space but provides no mechanism to verify or preserve that identity under long-horizon extrapolation or self-occlusion, while CAT4D's deformable Gaussian optimization similarly couples appearance and motion without an identity anchor. Structurally, the decoupler/coupler factorization is only meaningful if the coupler's output latent remains in the identity manifold for arbitrary generated poses, yet the unconstrained motion diffusion model is free to emit deformation nodes that push the coupler off that manifold, causing cumulative shape and appearance drift that no existing loss penalizes.

## Key Insight

The coupler's output latent is a deterministic function of the fixed identity latent and the pose nodes, so constraining the Jacobian of that function with respect to pose to have bounded singular values forces the reconstructed latent to remain on the identity manifold for any pose sequence, making identity drift a controllable geometric quantity rather than an emergent failure mode.

## Method

**What it is.** Identity-Anchored Pose Generation (IAPG) replaces ActionMeshV2's unconstrained motion diffusion model with a geometry-aware pose generator that emits 128 deformation nodes per frame while jointly optimizing a spectral drift bound on the coupler's pose-to-latent Jacobian and a temporal consistency loss tying generated nodes to reconstructed 4D geometry. Inputs are the reference asset's VecSet latent, the reference video, and the extracted identity latent; outputs are per-frame deformation node sets whose coupler reconstructions are constrained to stay within a bounded neighborhood of the identity manifold. The load-bearing assumption is stated explicitly: the largest singular value of the coupler's pose-to-latent Jacobian, evaluated at the projected node itself (not only at the identity anchor), is treated as a local upper bound on latent displacement per unit pose change, and the projection is iterated to a fixed point so the bound holds at the deployed node; this local bound is not claimed to be a global guarantee for arbitrary nonlinear pose sequences, and its causal effect is established empirically by the ablation.

**How it works.**

```pseudocode
def IAPG(reference_asset, reference_video, T):
    # Phase 0: identity extraction (inherited from ActionMeshV2)
    identity = Decoupler(reference_asset.vecset_latent)   # fixed, frozen

    # Phase 1: geometry-aware pose generator
    # motion diffusion model conditioned on video + identity,
    # but each denoising step is projected onto a drift-bounded set
    nodes = MotionDiffusion.sample(reference_video, identity, T)  # [T, 128, 3]

    for t in 1..T:
        # (a) trajectory-consistent spectral drift bound on the coupler Jacobian
        # evaluate at the projected node, iterate to fixed point (max 5 iters)
        for it in 1..5:
            J = jacobian(Coupler, wrt=nodes[t], at=identity)   # [D_latent, 384]
            sigma_max = largest_singular_value(J)             # power iteration, 10 steps
            if sigma_max <= tau_drift: break
            nodes[t] = project_to_jacobian_bound(nodes[t], J, tau_drift)
        # tau_drift = 0.15; also record ||Coupler(identity, nodes[t]) - identity||_2
        # as the measured latent displacement for the local-linearity check

        # (b) temporal consistency against reconstructed 4D geometry
        latent_t = Coupler(identity, nodes[t])
        geo_t = Reconstruct4D(latent_t)                    # mesh or Gaussian field
        loss_temporal = ||geo_t - warp(geo_{t-1}, nodes[t], nodes[t-1])||_2
        nodes[t] = nodes[t] - eta * grad(loss_temporal, nodes[t])  # eta = 1e-3

    # Phase 2: identity-consistency objective between novel views and reference
    # coupler is frozen during Phase 1; Phase 2 updates coupler parameters, then
    # re-runs the Phase 1 projection on all nodes so the bound holds for the
    # deployed coupler (one re-projection pass after each coupler update)
    for each rendered novel view v of frame t:
        I_v = Render(geo_t, camera=v)
        loss_id = LPIPS(I_v, reference_identity_views) + ||DINO(I_v) - DINO(ref)||_2
        # backprop through Coupler only (Decoupler frozen)
        update Coupler parameters to minimize loss_id
    re-project nodes[1..T] with the updated Coupler (Phase 1 step (a))

    return nodes
```

**Why this design.** We chose a spectral Jacobian bound on the coupler over a learned identity-preservation head because the coupler is a deterministic differentiable map from pose to latent, so its local Lipschitz constant is a directly computable structural quantity rather than a statistical assertion that pose and identity are independent (which Anti-Pattern 1 warns against — they are operationally coupled through the coupler). We chose to backpropagate the identity-consistency loss through the coupler and not through the decoupler because freezing the decoupler preserves the reference identity as a fixed anchor, accepting the cost that the coupler must absorb all pose-induced variation and may underfit extreme deformations. We chose a temporal consistency loss against reconstructed 4D geometry rather than a latent-space smoothness prior because geometry-space warping is invariant to the representation-agnostic mesh/Gaussian choice that ActionMeshV2 supports, accepting the cost that the warp operator requires a differentiable correspondence field. An expert would not describe this as a variant of ActionMeshV2 because ActionMeshV2's motion diffusion model is unconstrained and its coupler is trained only for reconstruction fidelity; IAPG adds a geometric constraint (bounded Jacobian singular value, evaluated at the projected node and re-applied after coupler updates) and a cross-frame geometric invariant (warped reconstruction consistency) that ActionMeshV2's training objective never sees.

**Why it measures what we claim.** The largest singular value of the coupler Jacobian with respect to pose nodes measures identity-manifold drift because the assumption that the coupler is locally linear in pose around the evaluated node makes the singular value an upper bound on latent displacement per unit pose change; this assumption fails when pose deformations are large enough to leave the local linear regime (e.g., extreme self-occlusion or articulated motion beyond the training distribution), in which case the singular value reflects local sensitivity rather than global drift and the bound should be re-evaluated at the projected node — which the fixed-point projection does, and the ratio ||Coupler(identity, nodes[t]) - identity||_2 / (sigma_max * ||nodes[t]||_2) is logged per frame to quantify the gap between local sensitivity and global displacement. The temporal consistency loss between warped reconstructions measures long-horizon geometric coherence because the assumption that the warp operator correctly transports geometry between adjacent frames makes zero loss equivalent to consistent 4D geometry; this assumption fails when the warp field is inaccurate under occlusion, in which case the loss reflects warp error rather than true geometric drift. The LPIPS/DINO identity-consistency loss between rendered novel views and reference identity views measures appearance preservation because the assumption that the reference identity views are a sufficient statistic for the asset's appearance makes low perceptual distance equivalent to identity preservation; this assumption fails when novel views expose regions unseen in the reference, in which case the loss reflects extrapolation quality rather than identity retention.

## Contribution

(1) A geometry-aware pose generation framework (IAPG) that augments ActionMeshV2's decoupler/coupler pipeline with a spectral Jacobian drift bound on the coupler and a geometry-space temporal consistency loss, producing deformation node sequences whose reconstructions remain on the identity manifold. (2) A design principle showing that identity preservation in factorized 4D animation is a controllable geometric property of the coupler's pose-to-latent map rather than an emergent property of motion diffusion training. (3) An identity-consistency evaluation protocol comparing rendered novel views against reference identity views under distribution-shifted pose sequences and self-occlusion.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | Video-to-4D object benchmarks with long sequences (≥120 frames) | Tests long-horizon identity drift explicitly |
| Primary metric | Identity-preserving 4D reconstruction error | Jointly detects drift and geometric coherence |
| Baseline | ActionMeshV2 | Unconstrained motion diffusion, no Jacobian bound |
| Baseline | SV4D | Per-frame regeneration, no fixed identity anchor |
| Baseline | CAT4D | Optimization-based 4D reconstruction, no pose bound |
| Ablation-of-ours | IAPG without Jacobian projection | Isolates spectral drift bound contribution |
| Ablation-of-ours | IAPG with latent-space L2/cosine identity loss on coupler output | Tests whether Jacobian bound is distinct from a repackaged regularizer |
| Ablation-of-ours | IAPG with spectral normalization / weight decay on coupler | Tests whether Jacobian bound is distinct from a generic coupler regularizer |
| Diagnostic | Local-linearity ratio ||Coupler(identity, nodes[t]) - identity||_2 / (sigma_max * ||nodes[t]||_2) vs. pose magnitude and sequence length | Quantifies local sensitivity vs. global drift gap |
| Diagnostic | Wall-clock overhead relative to ActionMeshV2 (power-iteration Jacobian, fixed-point projection) | Shows the method is practical |

### Why this setup validates the claim

The central claim is that bounding the coupler's pose-to-latent Jacobian at the projected node and enforcing geometry-space temporal consistency keeps generated deformation nodes within a bounded neighborhood of the identity manifold over long horizons. The dataset must therefore contain long video sequences where unconstrained pose generation accumulates drift, and the primary metric must jointly penalize identity deviation and geometric incoherence, since either alone can be gamed. ActionMeshV2 tests the sub-claim that unconstrained motion diffusion drifts; SV4D tests the sub-claim that per-frame regeneration degrades shape; CAT4D tests whether a non-pose-generator optimization baseline already avoids drift. The Jacobian-projection ablation isolates the spectral bound, so any gain attributable to it appears as a gap between full IAPG and the ablated variant on the same sequences. The latent-space L2/cosine and spectral-normalization ablations test whether the Jacobian bound is a distinct mechanism rather than a repackaged regularizer. The local-linearity diagnostic directly measures whether the local Jacobian bound tracks actual latent displacement along generated trajectories, and the wall-clock diagnostic shows the power-iteration and fixed-point projection are practical. Falsification is built in: if the bound does not matter, the ablation matches full IAPG.

### Expected outcome and causal chain

**vs. ActionMeshV2** — On a long sequence with articulated motion, ActionMeshV2's unconstrained motion diffusion produces pose nodes that push the coupler outside its local linear regime, so the regenerated latent drifts and shape degrades over time because nothing constrains the coupler Jacobian. Our method iterates the projection at the projected node and ties nodes to warped reconstructed geometry, so latent displacement per pose change stays bounded. We expect a noticeable gap on long-horizon sequences with large motion, with parity on short or near-static clips. The local-linearity diagnostic is expected to show the ratio staying near 1 for small pose magnitudes and growing with pose magnitude, quantifying where the local bound stops tracking global displacement.

**vs. SV4D** — On a sequence where the reference video shows only partial views of the object, SV4D regenerates the 3D latent at every frame, so unseen regions are re-synthesized inconsistently and the shape identity degrades because no fixed identity anchor exists. Our method freezes the decoupler's identity latent and only generates pose nodes, so the identity is anchored once and pose variation is absorbed by the bounded coupler. We expect lower identity error on partial-view sequences, with the gap growing with sequence length.

**vs. CAT4D** — On a sequence with rapid camera motion and occlusion, CAT4D's optimization-based 4D reconstruction can produce temporally incoherent geometry because its deformable Gaussian optimization lacks an explicit pose-to-latent drift bound and relies on multi-view sampling. Our method enforces geometry-space warped reconstruction consistency per frame, so adjacent reconstructions are tied by a differentiable correspondence field. We expect CAT4D to be competitive on short clips but to show higher geometric incoherence on long occluded sequences, where our temporal loss provides the stabilizing signal.

**vs. latent-space L2/cosine and spectral-normalization ablations** — If the Jacobian bound is a distinct mechanism, full IAPG should outperform both the latent-space identity-loss variant and the spectral-normalization variant on long-horizon identity error, because those variants regularize the coupler output or weights globally rather than bounding pose-to-latent sensitivity at the projected node. If they match full IAPG, the Jacobian bound is not a distinct mechanism.

### What would falsify this idea

If the Jacobian-projection ablation matches full IAPG across all sequence lengths, or if our gain over ActionMeshV2 is uniform rather than concentrated on long-horizon and large-motion subsets where the predicted drift mechanism operates, or if the local-linearity diagnostic shows the ratio is far from 1 even at small pose magnitudes (meaning the local bound does not track displacement), then the spectral drift bound is not the causal driver and the central claim is wrong.

## References

1. ActionMeshV2: Self-Supervised 3D Shape Factorization for Long 4D Generation
