# Closure-Constrained Token Refinement for Streaming 3D Gaussian Splatting

## Motivation

Streaming feed-forward 3DGS systems such as ReMemSplat (E6) refine retrieved tokens affected by the current chunk without any guarantee that the refined Gaussians remain consistent with the 3D Gaussian spatial memory they were retrieved from; because each chunk's Gaussians are decoded as independent per-pixel outputs, cross-chunk state drifts as memory capacity is exceeded. This is a meta-level structural problem: the feed-forward per-pixel Gaussian paradigm treats each chunk as an independently decodable output, and additive memory retrieval never introduces a closure rule that re-anchors refined outputs to the memory they came from.

## Key Insight

A bounded closure invariant — that each refined Gaussian's memory-rendered projection must agree with its spatial-memory counterpart within a per-token radius — turns token refinement from an unconstrained per-chunk decode into a contraction toward the memory manifold, so drift cannot accumulate across chunks even when memory capacity is exceeded.

## Method

**What it is.** Closure-Constrained Refinement (CCR) is a plug-in module for ReMemSplat-style streaming feed-forward 3DGS. Inputs: the current chunk's query tokens, the retrieved spatial-memory Gaussians rendered into current views, and the streaming token refiner's draft refined Gaussians. Outputs: closed refined Gaussians whose memory-projected positions/colors lie within a per-token radius of the spatial-memory rendering, plus a closure residual used as a training signal.

**Load-bearing assumption (stated explicitly).** CCR assumes the spatial-memory rendering is a faithful, non-stale anchor for previously reconstructed regions, so that clamping each refined Gaussian's position and color toward its nearest memory projection within radius r acts as a contraction toward the true scene manifold rather than toward accumulated memory error. This assumption fails when the memory itself is stale or capacity-limited (as E6 notes for streaming 3DGS), in which case the closure residual reflects staleness of the memory rather than inconsistency of the refined Gaussians. CCR does not add a mechanism to correct a stale memory; it only bounds how far refined Gaussians can move from the memory they were retrieved from. The experiment below includes a staleness-controlled condition that holds memory freshness fixed to isolate true drift from memory staleness.

**How it works.**

```pseudocode
# per streaming chunk t
G_mem_render = render(spatial_memory, poses_t)          # memory-rendered Gaussians
T_draft      = token_refiner(query_tokens, G_mem_render) # draft refined Gaussians
for each refined Gaussian g in T_draft:
    mu_mem, c_mem = nearest_memory_projection(g, G_mem_render)
    delta_mu = mu_mem - g.mu
    delta_c  = c_mem  - g.color
    # differentiable projection: re-anchor within radius r (r=0.02 scene units)
    g.mu    = g.mu    + clamp(delta_mu, -r, r)
    g.color = g.color + clamp(delta_c,  -r, r)
    g.closure_residual = ||delta_mu||^2 + ||delta_c||^2
# closure loss added to refiner training
L = L_render + lambda * mean(g.closure_residual)   # lambda=0.1
```

**Why this design.** We chose a differentiable clamped projection over a hard copy of memory Gaussians because hard copying would freeze newly observed regions and destroy the refiner's ability to correct poorly reconstructed areas, accepting that clamped projection leaves a residual band where the invariant is only approximately enforced. We chose a per-token radius r over a global tolerance because tokens affected by large scene changes need more slack than stable tokens, accepting that r must be tuned per scene scale. We chose to add the closure residual as an auxiliary training loss rather than a post-hoc filter because a post-hoc filter would break differentiability through the refiner, accepting a small increase in training cost. Unlike ReMemSplat (E6), which refines tokens with no consistency constraint, CCR is not a variant of retrieval-augmented 3DGS: retrieval selects which tokens to refine, whereas CCR imposes a contraction invariant on the refinement output itself, so an expert would not describe it as 'ReMemSplat plus a loss'.

**Why it measures what we claim.** The closure residual ||delta_mu||^2 + ||delta_c||^2 measures cross-chunk consistency because the assumption that the spatial-memory rendering is a faithful anchor for previously reconstructed regions makes the residual equivalent to drift from the memory manifold; this assumption fails when the memory itself is stale or capacity-limited, in which case the residual reflects staleness of the memory rather than inconsistency of the refined Gaussians. The clamped radius r measures the boundedness of the invariant because the assumption that scene scale is locally stationary makes a fixed radius equivalent to a per-token tolerance; this assumption fails under abrupt scale changes, in which case r reflects a mis-scaled tolerance rather than a true bound. The auxiliary loss weight lambda measures the trade-off between fidelity and closure because the assumption that rendering loss and closure residual are approximately separable makes lambda a valid Lagrange multiplier; this assumption fails when the two losses are strongly coupled, in which case lambda reflects an uncontrolled reweighting rather than a principled trade-off.

## Contribution

['A closure-constrained refinement module (CCR) that augments streaming token refinement with a differentiable clamped projection re-anchoring refined Gaussians to the 3D Gaussian spatial memory, enforcing a bounded per-token consistency invariant.', 'A design principle: bounded closure residuals act as a contraction toward the memory manifold, preventing cross-chunk Gaussian drift even when memory capacity is exceeded, in contrast to unconstrained per-chunk decoding.', 'A training scheme that folds the closure residual into the refiner loss as an auxiliary term, with a per-token radius and loss weight as the only new hyperparameters.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | Long multi-chunk streaming scenes with overlapping chunks (e.g., Replica or ScanNet sequences split into 20–50 chunks of 8–16 frames each, with ≥30% overlap between consecutive chunks) | Overlap is where cross-chunk drift appears |
| Primary metric | Cross-chunk consistency: render error (PSNR, LPIPS) in revisited overlap regions, reported as a function of chunk index | Directly probes the drift the invariant targets |
| Secondary metric | Closure residual decomposed into a staleness component (per-region age and observation count) and an inconsistency component (residual after controlling for staleness) | Validates that the residual measures drift, not memory staleness |
| Baseline | ReMemSplat (unconstrained token refiner) | Tests whether the closure invariant adds anything |
| Baseline | Hard-copy memory anchoring | Tests clamped projection against freezing memory Gaussians |
| Baseline | Post-hoc residual filter on refined Gaussians | Tests auxiliary loss against non-differentiable filtering |
| Ablation-of-ours | CCR with global tolerance (no per-token radius) | Isolates the per-token radius design choice |
| Ablation-of-ours | CCR with staleness-controlled memory (memory freshness held fixed by replaying a fixed-capacity memory buffer) | Isolates true drift from memory staleness |

### Why this setup validates the claim

The central claim is that imposing a contraction invariant on the refiner output reduces cross-chunk drift without destroying the refiner's ability to correct poorly reconstructed regions. The dataset choice targets exactly the regime where that trade-off bites: long streams with overlapping chunks, where newly observed regions and previously reconstructed regions coexist in the same chunk. The primary metric — render error measured specifically in revisited overlap regions — is the right detector because it isolates the quantity the invariant is supposed to control; a whole-scene PSNR would be dominated by well-reconstructed areas and would mask drift. ReMemSplat tests the core sub-claim that an unconstrained refiner accumulates drift that a closure constraint removes; the hard-copy baseline tests the design claim that clamping beats freezing; the post-hoc filter tests the differentiability claim. The global-tolerance ablation isolates the per-token radius, so if the gain survives without it, the radius is not doing the work we attribute to it. The staleness-controlled ablation directly tests the load-bearing assumption: by holding memory freshness fixed, any remaining overlap-region error gain can be attributed to true cross-chunk drift rather than to memory staleness, and the residual decomposition provides a quantitative check that the closure residual tracks the inconsistency component rather than the staleness component.

### Expected outcome and causal chain

**vs. ReMemSplat (unconstrained token refiner)** — On a case where a chunk revisits a region already reconstructed in an earlier chunk but with slightly shifted pose estimates, the baseline refines those tokens freely and produces Gaussians that drift from the memory manifold, so revisited overlap renderings accumulate misalignment across chunks because nothing constrains the refiner output toward prior reconstruction. Our method instead projects each refined Gaussian back within radius r of the memory rendering because the clamped closure step re-anchors it, so we expect a noticeable gap in overlap-region error that grows with chunk index, with near parity on newly observed regions.

**vs. Hard-copy memory anchoring** — On a case where a previously reconstructed region was poorly captured and the new chunk sees it better, the baseline copies memory Gaussians verbatim and freezes that region at its stale quality because hard copying admits no correction. Our method instead allows the refiner to move within r of the memory projection because the clamped projection permits bounded correction, so we expect our method to match the baseline on stable regions but clearly beat it on regions flagged as poorly reconstructed, with the gap concentrated there.

**vs. Post-hoc residual filter on refined Gaussians** — On a case where the refiner's draft is slightly off but recoverable, the baseline discards or replaces Gaussians whose residual exceeds a threshold after training, producing discontinuities at filter boundaries because the filter is non-differentiable and never informs the refiner. Our method instead shapes the refiner during training via the auxiliary closure loss because the residual is differentiable and backpropagates, so we expect smoother error fields and a smaller residual tail, with the advantage appearing as reduced boundary artifacts rather than lower mean error everywhere.

**vs. CCR with staleness-controlled memory (ablation)** — On a case where memory capacity is exceeded and the memory itself is stale, the baseline (CCR with uncontrolled memory) may show a closure residual dominated by staleness rather than inconsistency. Our method with staleness-controlled memory holds memory freshness fixed, so we expect the overlap-region error gain to persist and the residual decomposition to show that the inconsistency component, not the staleness component, correlates with the error reduction, confirming that the closure invariant targets true drift.

### What would falsify this idea

If the overlap-region error gain is uniform across stable, poorly reconstructed, and newly observed regions rather than concentrated in revisited overlap regions, the closure invariant is not doing the causal work claimed. Likewise, if the global-tolerance ablation matches per-token radius on scenes with abrupt scale changes, the per-token radius design is not justified by the mechanism we attribute to it. Additionally, if under staleness-controlled memory the overlap-region error gain disappears or the residual decomposition shows the staleness component dominates, the load-bearing assumption fails and the closure residual measures memory staleness rather than cross-chunk drift.

## References

1. Feed-Forward Long Sequence Streaming 3D Gaussian Splatting with Token Memory Retrieval
