# Feedback-Adaptive Scene Refiner: Closing the Amodal Geometry Loop via Occlusion-Conditioned Feature Adaptation

## Motivation

Existing single-image amodal reconstruction methods treat pretrained geometry priors as fixed oracles: ReGIC's Reciprocal Geometry Guidance optimizes only the input image features of a frozen scene refiner, and GeneMAN similarly relies on frozen human priors, so neither can learn task-specific corrections when occlusion-consistent feedback reveals that the prior's internal representation is wrong. The root cause is structural: the refinement loop is open — gradients from object-relative depth feedback never reach the parameters that encode the prior's geometric assumptions, leaving occlusion-consistent object geometry unidentifiable precisely in the regions where amodal completion is hardest.

## Key Insight

A low-rank, occlusion-mask-conditioned adaptation of the scene refiner's feature space makes the refinement loop closed and learnable, so that reciprocal geometry feedback updates the prior's internal representation exactly where occlusion ambiguity lives, rather than only reweighting frozen tokens.

## Method

**What it is.** FALCON (Feedback-Adaptive Low-rank Closure Of occlusioN) is a test-time adaptation procedure that augments a frozen scene refiner with per-image LoRA updates on its feature-projection layers, conditioned on an occlusion mask, so that Reciprocal Geometry Guidance (RGG) gradients flow into the refiner's representation. Inputs: a single image, a pretrained pixel-aligned 3D object generator, a monocular geometry estimator, and a frozen scene refiner. Output: an adapted refiner whose features yield occlusion-consistent object geometry and regenerated objects in scene context.

**How it works.**
```pseudocode
# Phase 0: initialization (once per image)
I = input image
M_occ = occlusion_mask(monocular_estimator, I)   # binary, 1 = occluded region
G = pixel_aligned_generator(I)
R = frozen_scene_refiner

# Phase 1: inject occlusion-conditioned LoRA adapters
for layer l in R.feature_projection_layers:      # 8 layers: 4 encoder + 4 decoder, each with d=512
    A_l = init_lora(rank=4, cond=M_occ)           # A_l: (512, 4) conditioned on M_occ via FiLM
    B_l = zeros(4, 512)                           # zero-init so adaptation starts as identity
    R.attach_lora(l, A_l, B_l)

# Phase 2: closed-loop refinement (K=20 iterations)
for k in 1..K:
    F = R.encode(I)                               # features now depend on LoRA params
    D_obj = object_relative_depth(monocular_estimator, I)
    L_geo = || D_obj - project_depth(F) ||^2 * M_occ   # masked to occluded regions
    L_cons = || R.decode(F) - G(I) ||^2 * (1 - M_occ)  # visible-region consistency
    L = L_geo + 0.5 * L_cons
    update only {A_l, B_l} via Adam(lr=1e-3)       # frozen R, frozen generator

# Phase 3: regenerate objects with adapted geometry
G_adapted = regenerate(G, R.decode(F_final), M_occ)
return G_adapted
```

**Why this design.** We chose low-rank LoRA adapters over full fine-tuning of the scene refiner because full fine-tuning at test time would destroy the prior's generalizable features and require thousands of samples, whereas rank-4 adapters confine the update to a 4-dimensional subspace that can be estimated from a single image; the cost is that the adaptation may be too restrictive for severe occlusion patterns, which we mitigate by conditioning the adapter on the occlusion mask. We chose occlusion-mask-conditioned FiLM over a global adapter because the feedback signal is only informative in occluded regions (visible regions are already constrained by the input image), and a global adapter would overfit to visible-region noise; the trade-off is that mask estimation errors propagate into the adapter. We chose zero-initialization of the LoRA B matrix over random initialization because it guarantees the adapted refiner starts identical to the frozen one, so the loop is a strict refinement rather than a perturbation; the cost is slower initial convergence, which we address with K=20 iterations. A domain expert would not describe FALCON as a variant of ReGIC because ReGIC is explicitly training-free and never updates any refiner parameter, whereas FALCON's core contribution is the occlusion-conditioned parameter update that makes the refinement loop closed.

**Why it measures what we claim.** The mask-weighted geometry loss L_geo measures occlusion-consistent geometry because the assumption that object-relative depth is a sufficient statistic for amodal shape in occluded regions makes the masked residual equivalent to the amodal completion error; this assumption fails when the monocular estimator's object-relative depth is itself biased in occluded regions, in which case L_geo reflects the estimator's bias rather than the refiner's geometry error. The LoRA rank-4 subspace measures task-specific correction capacity because the assumption that occlusion-consistent corrections lie in a low-dimensional subspace of feature space makes rank-4 sufficient; this assumption fails when the correction requires high-rank feature changes, in which case the adaptation underfits and the loop remains open. The occlusion mask M_occ measures the region of amodal ambiguity because the assumption that monocular occlusion detection is accurate makes M_occ equivalent to the true occluded set; this assumption fails at object boundaries, in which case the loss weights visible-region noise as if it were occlusion feedback.

## Contribution

["A test-time occlusion-conditioned LoRA adaptation procedure (FALCON) that closes the reciprocal geometry guidance loop by making the scene refiner's feature space updatable under masked geometry feedback, with zero-initialized adapters guaranteeing identity at initialization.", 'A design principle that amodal occlusion consistency is best enforced by restricting adaptation to a low-rank subspace conditioned on the occlusion mask, rather than by global fine-tuning or frozen-token reweighting.', "An analysis of when the closed-loop adaptation is identifiable from a single image, characterized by the rank of the occlusion mask's informative subspace."]

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | ReGIC amodal scene benchmark (in-the-wild occluded objects) | Matches occlusion-driven amodal claim directly |
| Primary metric | Occluded-region geometry error (amodal depth/Chamfer) | Isolates the region our mechanism targets |
| Baseline | ReGIC (training-free reciprocal guidance) | Tests whether parameter updates beat frozen guidance |
| Baseline | SPAR3D (feed-forward single-image reconstruction) | Tests occlusion-consistency vs. direct regression |
| Baseline | Frozen refiner + RGG, no LoRA | Isolates the LoRA update from the guidance loop |
| Ablation-of-ours | FALCON with global (unmasked) LoRA adapter | Tests whether occlusion conditioning matters |

### Why this setup validates the claim

The central claim is narrow: injecting occlusion-conditioned low-rank updates into a frozen refiner turns ReGIC's open guidance loop into a closed one, improving geometry specifically where occlusion causes amodal ambiguity. The evaluation must therefore be built so that the predicted effect is separable from generic reconstruction quality. Using ReGIC as a baseline directly tests the sub-claim that parameter updates add something a training-free loop cannot; if ReGIC already matches FALCON, the "closed loop" framing is empty. SPAR3D tests the sub-claim that occlusion-aware adaptation beats plain feed-forward regression on occluded regions while not sacrificing visible fidelity. The frozen-refiner-with-RGG baseline isolates the LoRA mechanism from the guidance signal itself, and the global-adapter ablation isolates occlusion conditioning from mere adaptation capacity. The primary metric must be occluded-region-specific, because a whole-image metric would be dominated by visible surfaces that both methods already reconstruct well, masking the predicted effect. This combination makes the claim falsifiable: an advantage concentrated in occluded regions, absent on visible regions, and lost when the mask is removed, is the exact signature predicted.

### Expected outcome and causal chain

**vs. ReGIC** — On a case where a partially occluded object's hidden extent is underdetermined, ReGIC produces geometry that drifts from the observation because its frozen refiner cannot absorb the object-relative depth signal into its features, leaving the guidance loop open. Our method instead routes that gradient into rank-4 LoRA adapters on the feature-projection layers, so the refiner's representation shifts toward occlusion-consistent geometry. We expect a clear gap on occluded-region geometry error with near-parity on visible surfaces, and the gap widening as occlusion fraction increases.

**vs. SPAR3D** — On a case where the visible silhouette is consistent with several amodal completions, SPAR3D produces a plausible but scene-incompatible shape because feed-forward regression has no feedback from surrounding geometry. Our method instead closes the loop through the refiner, using object-relative depth masked to occluded regions to pull the completion toward the scene context. We expect SPAR3D to be competitive on unoccluded objects but to fall behind on occluded ones, showing a subset-dependent rather than uniform gap.

**vs. Frozen refiner + RGG (no LoRA)** — On a case where the monocular depth prior is systematically biased in the occluded region, the frozen refiner produces the same biased geometry every iteration because no parameter can absorb the correction, so the loop converges to the prior's error. Our method instead lets the adapters encode the residual between prior and observed context, reducing that persistent bias. We expect the no-LoRA variant to plateau early in the iteration count while FALCON continues to improve, an observable convergence-curve separation.

### What would falsify this idea

If FALCON's gain over ReGIC is uniform across occluded and visible regions rather than concentrated in occluded regions, or if the global-adapter ablation matches the occlusion-conditioned adapter, then occlusion conditioning is not doing the claimed work and the central mechanism is wrong. Equally, if the no-LoRA variant converges to the same occluded-region error as FALCON, the closed-loop claim fails.

## References

1. ReGIC: Reciprocal Geometry Guidance with Image-Layer Coupling for Physically Stable Single-Image Amodal Scene Reconstruction
