# Seam-Consistent Chunked City Mesh Generation via Shared Boundary Voxel Tokens and Joint Global Refinement

## Motivation

Chunked city-mesh generators such as MetroMesh decode each fixed-metric chunk independently, conditioning only on local observed geometry through Geo-Semantic Conditioning and a geometry-anchored shortcut; consequently, independently completed voxel occupancy in overlapping regions can disagree across seams, and post-hoc mesh concatenation silently inherits these disagreements as cracks, doubled surfaces, and metric-scale drift. The structural cause is that chunk assembly is treated as a concatenation operation rather than a constrained global solve, so no quantity in the pipeline ever enforces that the same physical boundary voxel receives the same occupancy and scale regardless of which chunk decodes it. This is the composition-closed metric consistency gap: the field's trajectory toward sparse-view generative city reconstruction makes it binding, because the more the prior must hallucinate behind tall buildings, the larger the boundary disagreement becomes.

## Key Insight

If overlapping chunks are forced to share the boundary voxel tokens they both observe, then seam consistency becomes an invariant of the decoding graph rather than a post-hoc repair target, and a joint refinement over the shared tokens can only move the assembled mesh along directions that preserve that invariant.

## Method

# SEAM-CITY: Seam-consistent chunked city mesh generation
# Inputs:  sparse aerial views {I_v}, per-view poses, metric chunk size s=64 m,
#          overlap o=16 m, learned voxel-token decoder D_theta, prior p(z)
# Outputs: single watertight city mesh M with per-vertex metric scale

# LOAD-BEARING ASSUMPTION (stated explicitly):
#   A single shared boundary voxel token tensor can be decoded under multiple
#   chunks' Geo-Semantic Conditioning features and prior samples such that
#   gradient descent on the seam residual drives it to one occupancy/scale
#   value that is simultaneously correct for both chunks. This holds only if
#   the per-chunk conditional distributions over boundary voxels are
#   compatible enough that their shared-token optimum is not a compromise
#   that degrades both. We make this assumption testable by (i) adding a
#   non-degeneracy term to R_seam, (ii) training the decoder with the shared
#   topology in the loop, and (iii) reporting seam metrics conditioned on
#   observed-vs-unobserved boundary subsets.

PHASE 1 -- Shared-token graph construction
  Partition city footprint into chunks C_1..C_N of size s with overlap o.
  For every pair (C_i, C_j) with overlap region R_ij:
     allocate SHARED boundary voxel tokens T_ij  (one token per voxel in R_ij)
     register T_ij in BOTH chunks' token lists (no copy, single tensor)
  Build bipartite graph G = (chunks, shared-token-sets), edges = R_ij.

PHASE 2 -- Chunk-conditioned decoding with shared tokens
  For each chunk C_i:
     f_i = GeoSemanticFeatures(I_v in C_i)          # point cloud + image feats
     z_i ~ p(z)                                     # prior sample
     occ_i, attr_i = D_theta(z_i, f_i, {T_ij}_{j in N(i)})
     # decoder reads shared tokens; gradient flows to T_ij from every incident chunk
  # Decoder D_theta is a 12-layer voxel-token transformer with hidden dim 512,
  # 8 attention heads, and a 2-layer MLP head (hidden=256, GeLU) producing
  # per-voxel occupancy logit and scale scalar. Trained with the shared-token
  # topology active (shared tokens are in-distribution at train time).

PHASE 3 -- Boundary-agreement residual
  For each shared set T_ij:
     r_ij = sum_{t in T_ij} || occ_i[t] - occ_j[t] ||^2
                 + lambda_s * || scale_i[t] - scale_j[t] ||^2   # lambda_s = 0.5
     # Non-degeneracy term: penalize collapse of boundary occupancy to a constant
     r_ij += lambda_v * max(0, tau_v - Var_{t in T_ij}(occ_i[t]))
                 + lambda_v * max(0, tau_v - Var_{t in T_ij}(occ_j[t]))
     # lambda_v = 0.1, tau_v = 0.05 (variance floor)
     # Scale-anchoring term from observed point cloud:
     r_ij += lambda_a * sum_{t in T_ij, observed} || scale_i[t] - scale_obs[t] ||^2
     # lambda_a = 0.2, scale_obs from the observed point cloud in R_ij
  Aggregate  R_seam = mean_ij r_ij

PHASE 4 -- Joint global refinement (constrained solve)
  Initialize x = (z_1..z_N, T_shared) from Phase 2.
  Repeat K=20 iterations (LBFGS, lr=0.05):
     x <- x - eta * grad_x [ R_seam(x) + lambda_o * R_obs(x) ]
     # R_obs = per-chunk masked-voxel-completion reconstruction loss on observed views
     # projection step: clamp T_ij to observed occupancy where views are dense
  Stop when max_ij r_ij < tau=1e-3 or K reached.

PHASE 5 -- Mesh assembly
  Extract textured mesh within occupied voxels per chunk.
  Weld vertices across seams using T_shared as the single source of truth
  for boundary occupancy and metric scale; output M.

**Why this design** (block C). We chose a *shared* token tensor over independently decoded then averaged boundary voxels because averaging is a post-hoc repair that cannot recover information the two chunks never agreed on, accepting the cost that the decoder must now be trained with gradient paths through every incident chunk (slower per-step training, larger activation memory). We chose a joint LBFGS refinement over the shared tokens plus latent codes over a learned seam-repair network because a repair network would have to relearn the consistency constraint from data and could not guarantee that observed geometry is respected, accepting the cost that refinement is an iterative optimization at inference rather than a single feed-forward pass. We chose a hard projection step that clamps shared tokens to observed occupancy where views are dense over a soft observation penalty alone because sparse aerial views make some boundary voxels genuinely unobserved, and a soft penalty would let the prior override real measurements at those voxels, accepting the cost that a mislabeled dense region can pin a wrong token. We chose to retain MetroMesh's masked-voxel-completion training objective and geometry-anchored shortcut rather than replacing the decoder, because the contribution is the composition-closed consistency layer, not a new generator; a domain expert would NOT describe this as 'MetroMesh plus a smoothing pass' because the shared-token graph changes the decoding topology itself — the same tensor is an input to multiple chunks during training and inference, which no post-hoc concatenation method does.

**Why it measures what we claim** (block D). Seam-region occupancy IoU plus scale error measures composition-closed metric consistency because it directly quantifies whether the same physical boundary voxel receives the same occupancy and scale regardless of which chunk decodes it; this assumption fails when boundary voxels are unobserved and the prior collapses them to a constant, in which case the metric reflects degenerate agreement rather than correct geometry. The non-degeneracy variance floor and scale-anchoring term are designed to prevent that collapse, and we report the metric conditioned on observed-vs-unobserved boundary subsets to expose the failure regime. The interior-drift metric (mean absolute scale error of interior vertices relative to the observed point cloud) measures whether boundary agreement propagates to interior metric scale; this assumption fails when interior chunks drift independently of seams, in which case the metric reflects accumulated interior error despite perfect seams.

## Contribution

['A composition-closed chunk-assembly framework, SEAM-CITY, in which overlapping chunks share a single boundary voxel-token tensor and a joint constrained refinement over that tensor and the per-chunk latents enforces occupancy and metric-scale agreement across seams before mesh extraction.', 'A design principle: seam consistency in chunked generative city reconstruction is achievable as a decoding-graph invariant (shared tokens with multi-incident gradient paths) rather than as a post-hoc averaging or repair step, and this invariant is what makes assembled meshes composition-closed under chunk overlap.', 'A boundary-agreement residual that combines occupancy disagreement and metric-scale disagreement into a single per-seam quantity usable both as a training regularizer and as an inference-time stopping criterion.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Three held-out cities (MetroMesh split) | Unseen cities test generalization, not memorization |
| Primary metric | Seam-region mesh discontinuity (occupancy IoU + scale error) | Directly measures the consistency claim |
| Secondary metric | Interior-drift: mean absolute scale error of interior vertices vs. observed point cloud | Tests whether seam agreement propagates to interior metric scale |
| Baseline | MetroMesh (independent-chunk decoding) | Tests whether shared tokens beat post-hoc assembly |
| Baseline | MetroMesh + boundary averaging/smoothing | Tests whether post-hoc repair suffices |
| Baseline | Per-scene optimization reconstruction | Tests generative prior vs. dense-observation reliance |
| Baseline | Poisson-surface / screened-Poisson seam fusion | Tests classical consistency formulation vs. shared-token graph |
| Baseline | Diffusion-inpainting seam repair | Tests learned post-hoc repair vs. shared-token graph |
| Ablation-of-ours | SEAM-CITY without joint refinement (Phase 4 off) | Isolates contribution of constrained solve |
| Ablation-of-ours | SEAM-CITY without non-degeneracy term (lambda_v=0) | Tests whether variance floor prevents collapse |
| Ablation-of-ours | SEAM-CITY without scale-anchoring term (lambda_a=0) | Tests whether observed scale anchors boundary tokens |

### Why this setup validates the claim

The central claim is that a shared-token decoding topology produces seam-consistent city meshes that post-hoc assembly cannot, and that this consistency is achieved while still respecting observed geometry. The dataset choice (cities unseen in training) is what makes this falsifiable rather than a fit to one scene: if the method only closes seams on cities it saw, the claim about composition-closed consistency is empty. MetroMesh as a baseline tests the sub-claim that independent per-chunk decoding followed by concatenation leaves boundary disagreement; the boundary-averaging baseline tests the stronger sub-claim that a post-hoc repair pass cannot recover information the chunks never agreed on — this is the precise alternative our design rejects in block C, so it must be present. The Poisson-surface and diffusion-inpainting baselines test whether established consistency formulations (classical and learned) can achieve the same seam metrics without the shared-token graph, directly addressing the novelty question. Per-scene optimization tests whether the generative prior is doing useful work at all versus simply needing dense observations. The ablations isolate whether the shared topology alone suffices, whether the constrained LBFGS solve is load-bearing, and whether the non-degeneracy and scale-anchoring terms prevent the collapse failure mode identified in the load-bearing assumption. Seam-region discontinuity is the right metric because the predicted effect is localized at boundaries: a whole-mesh metric would dilute a boundary-specific gain into noise, whereas a seam-restricted occupancy-IoU-plus-scale-error metric is exactly where the causal mechanism should show up. The interior-drift metric tests the missing equivalence: that boundary-voxel agreement propagates to interior metric scale; if interior drift remains high despite perfect seams, the composition claim is incomplete.

### Expected outcome and causal chain

**vs. MetroMesh (independent-chunk decoding)** — On a case where a tall building straddles a chunk boundary and is only sparsely observed from the aerial views, MetroMesh decodes each chunk's boundary voxels independently, so the two chunks sample different priors and disagree on whether the occluded wall exists, producing a visible crack or doubled wall at the seam. Our method instead registers the same boundary voxel tokens in both chunks, so a single tensor is decoded under both chunks' geo-semantic features and gradients from both push it toward one occupancy, so we expect a large seam-IoU gap on boundary-straddling structures but near-parity on chunk-interior geometry. We also expect our method to show lower interior-drift scale error, because the shared boundary tokens anchor the metric scale that interior chunks inherit.

**vs. MetroMesh + boundary averaging/smoothing** — On a case where two chunks disagree by a full voxel layer at a roof edge, averaging produces a half-thickness boundary surface that is neither chunk's geometry and violates metric scale, so the seam looks smoothed but is geometrically wrong. Our method instead never lets the two chunks form independent estimates, so the boundary token is decoded once and the scale attribute is shared, so we expect averaging to reduce visible cracks yet retain high scale error at seams while ours reduces both, giving a clear separation on the scale-error component specifically. The non-degeneracy term further prevents our shared token from collapsing to the same half-thickness compromise.

**vs. Per-scene optimization reconstruction** — On a case where a boundary region is genuinely unobserved (behind a tall building from all sparse views), per-scene optimization has no observation to fit and leaves a hole or extrapolates arbitrarily, because it relies on dense observations per scene. Our method instead falls back on the learned prior through the shared token, with the projection step only clamping where views are dense, so we expect per-scene optimization to win on densely observed seams but lose badly on unobserved boundary regions, a crossover pattern that is the signature of the prior doing its job.

**vs. Poisson-surface / screened-Poisson seam fusion** — On a case where two chunks produce conflicting boundary occupancy, Poisson fusion smooths the disagreement into a single surface but cannot recover the correct occupancy or metric scale because it operates on the assembled mesh without access to the per-chunk generative prior. Our method instead resolves the disagreement at the token level before meshing, so we expect Poisson fusion to reduce cracks but retain high scale error and fail on unobserved boundaries, while our method reduces both, especially on boundary-straddling structures.

**vs. Diffusion-inpainting seam repair** — On a case where a boundary region is unobserved, a diffusion inpainting model trained to repair seams must hallucinate geometry without the shared-token constraint, so it may produce plausible but inconsistent surfaces across chunks. Our method instead enforces consistency through the shared tensor during decoding, so we expect diffusion inpainting to show lower seam IoU and higher scale error than ours, particularly on unobserved boundary subsets, and to lack the non-degeneracy guarantee.

### What would falsify this idea

If the seam-consistency gain is uniform across all boundary subsets — including densely observed ones where post-hoc averaging should already suffice — rather than concentrated on boundary-straddling and unobserved regions, then the shared-token topology is not doing what the causal story claims and the improvement is a generic smoothing artifact. Equally, if the no-refinement ablation matches the full method on seam metrics, the constrained joint solve is not load-bearing and the central composition claim collapses to the shared tensor alone. If the non-degeneracy ablation shows that removing the variance floor does not increase collapse (i.e., boundary occupancy variance remains high), then the load-bearing assumption is not violated in practice and the repair is unnecessary; if interior-drift remains high despite perfect seams, the composition claim is incomplete.

## References

1. MetroMesh: City Mesh Generation from Sparse Aerial Views via Geometry-Anchored Masked Voxel Completion
