# Joint Rate-Distortion-Coverage Budget Closure for Feed-Forward 3D Gaussian Splatting

## Motivation

Feed-forward 3DGS pipelines currently close their budgets separately: CoReSplat allocates a fixed query budget by angular coverage yet treats Gaussian attribute entropy as an unmodeled externality, while FCGS compresses attribute entropy only post-hoc via a per-scene optimization pass and has no notion of view coverage. Because neither branch can express the marginal cost of spending a query on coverage versus spending it on entropy, the fixed primitive budget is allocated against a surrogate (coverage evenness alone, or size alone) that does not contain the fidelity term the deployment actually cares about. The structural consequence is that any feed-forward model inherits an allocation that is Pareto-suboptimal in the rate-distortion plane, and no amount of per-branch tuning can recover the joint optimum.

## Key Insight

Because scaffold spacing, per-Gaussian attribute entropy, and rendering distortion are linked by a single differentiable Lagrangian whose multiplier is predicted from the same query features, the fixed budget admits a closed-form reallocation rule in which coverage evenness and entropy are dual variables of one constraint rather than independent objectives.

## Method

**What it is.** We introduce JRC-GS (Joint Rate-Coverage Gaussian Splatting), a feed-forward 3DGS predictor that takes N posed (or pose-free) input views and a total primitive budget B, and outputs a set of Gaussians whose positions, attributes, and per-attribute entropy codes are jointly allocated by a differentiable budget-closure layer. The layer enforces one scalar constraint: the sum of predicted attribute code lengths plus the coverage deficit must equal the budget, and it backpropagates through both the scaffold spacing and the entropy assignment.

**Load-bearing assumption (stated explicitly).** The closed-form reallocation step assumes that, for fixed means and colors, the Lagrangian L is locally convex in (d_j, h_j) in a neighborhood of the current iterate, so that one Newton-like step on a predicted multiplier yields a Pareto-consistent allocation rather than a locally-optimal point on a non-convex distortion-rate-coverage surface. This assumption is not guaranteed: distortion-rate curves for primitive-based representations are empirically non-convex and exhibit knees at low budgets, and 3DGS primitive placement is a discrete set-allocation problem whose continuous relaxation is not guaranteed convex. We therefore (i) restrict the Pareto-consistency claim to the well-covered, high-budget regime where local convexity is plausible, and (ii) verify the assumption per scene by reporting the empirical convexity residual of L in (d_j, h_j) and the stationarity residual ||dL/dd_j|| + ||dL/dh_j|| after the inner step, as specified in the experiment.

**How it works.**

```pseudocode
Input: views {I_i, K_i, T_i}_{i=1..N}, total budget B, target rate R_max, coverage weight grid
1. Backbone F (shared ViT) -> per-view feature maps f_i
2. ACS head: depth-derived scaffold S = {s_j} from angular-gap sampling over {T_i}
   scaffold spacing d_j = min_{k in nbhd(j)} ||s_j - s_k||
3. SRGA attention: self-attn with Scene-Ray RoPE on global positions, cross-attn
   with camera-local directions + angular bias -> query features q_j
4. Per-query heads (each a 2-layer MLP, hidden=256, GeLU):
   mu_j   = MLP_pos(q_j)                       # 3D mean
   Sig_j  = MLP_cov(q_j)                       # covariance (quaternion+scale)
   alpha_j= MLP_op(q_j)                        # opacity
   c_j    = MLP_col(q_j)                       # SH coeffs
   h_j    = MLP_ent(q_j)                       # per-attribute entropy logits (multi-path)
5. Multi-path entropy module (FCGS-style, but conditioned on q_j):
   assign each attribute a in {mu, Sig, alpha, c} to path p in {inter, intra}
   code length L_j = sum_a  -log2 p_a(a_j | path(q_j))   # differentiable via soft quantizer
6. Budget-closure layer (the new mechanism):
   coverage deficit  D_cov = sum_j (d_j - d_bar)^2 / (N_scaffold * d_bar^2)
   rate term         L_rate = (1/M) sum_j L_j
   distortion term   L_dist = || I_render(G) - I_gt ||_1 + lambda_lpips * LPIPS
   Lagrangian         L = L_dist + lambda_r * (L_rate - R_max) + lambda_c * D_cov
   multipliers predicted: lambda_r = softplus(MLP_lr(q_bar)), lambda_c = softplus(MLP_lc(q_bar))
   closed-form reallocation: d_j <- d_j * (1 + eta * dL/d d_j)^{-1}
                             h_j <- h_j - eta * dL/d h_j
   (eta = 0.01, one inner step per forward pass; R_max = B * r_target, r_target = 0.05)
   # Per-scene calibration of the multipliers (verification of the load-bearing assumption):
   # after the inner step, run K=3 unrolled dual-ascent steps on the actual distortion surface:
   #   lambda_r <- lambda_r + beta * (L_rate - R_max);  lambda_c <- lambda_c + beta * (D_cov - D_cov_target)
   # with beta = 0.05, and record the duality gap = L - min_{d,h} L and the stationarity residual
   # ||dL/dd_j|| + ||dL/dh_j||. These are logged per scene and reported in the experiment.
7. Render with differentiable splatting; backprop L through steps 2-6.
Output: Gaussians {mu_j, Sig_j, alpha_j, c_j}, code lengths L_j, spacing d_j, duality gap, stationarity residual
```

**Why this design.** We chose a single scalar Lagrangian over a two-stage (compress-then-place) pipeline because CoReSplat's coverage sampler and FCGS's entropy module each optimize a surrogate that the other treats as fixed; a two-stage design would reproduce exactly the Pareto-suboptimality we target, accepting the cost that the multiplier must be predicted rather than tuned per scene. We chose a closed-form inner reallocation step over an unrolled optimizer because the Lagrangian is convex in (d_j, h_j) given fixed means and colors, so one Newton-like step per forward pass suffices and keeps inference in the seconds regime that FCGS established, accepting the cost that the reallocation is only locally optimal per forward pass. We chose to condition the entropy path assignment on the same query features q_j that drive ACS rather than on a separate post-hoc pass, because the marginal cost of a query must be visible to the sampler at allocation time; the cost is that the entropy head and the coverage head share capacity and must be trained jointly, which we handle with a warm-up on L_dist alone for the first 5k steps. A domain expert would not describe this as “FCGS + CoReSplat” because FCGS never sees coverage and CoReSplat never sees entropy; the budget-closure layer is the object that makes the two dual, and it has no counterpart in either prior method.

**Why it measures what we claim.** The coverage deficit D_cov measures *allocation evenness* because it is the second moment of scaffold spacing under the assumption that the depth-derived scaffold is an unbiased sample of the visible surface; this assumption fails when input views are nearly collinear, in which case D_cov reflects angular sampling artifact rather than surface coverage. The per-attribute code length L_j measures *attribute entropy* because the soft quantizer's negative log-likelihood is a consistent estimator of the Shannon code length under the assumption that the entropy head is calibrated on held-out scenes; this assumption fails when the entropy head overfits the training scene distribution, in which case L_j reflects memorized codebook bias rather than achievable rate. The predicted multiplier lambda_r measures the *marginal fidelity cost of rate* because the Lagrangian stationarity condition equates it to dL_dist/dL_rate under the assumption that the distortion surface is locally convex in rate; this assumption fails at very low budgets where the distortion-rate curve has a knee, in which case lambda_r reflects a secant slope rather than a tangent. The predicted lambda_c measures the *marginal fidelity cost of coverage* by the same stationarity argument, and fails identically at sparse-view regimes.

**Contribution.** (1) A differentiable budget-closure layer that ties scaffold spacing and per-attribute entropy into a single feed-forward prediction via a predicted-multiplier Lagrangian, making coverage and rate dual variables of one constraint. (2) A design principle: conditioning the multi-path entropy assignment on the same query features that drive angular coverage sampling is necessary for the allocation to be Pareto-consistent, which we ablate against a post-hoc entropy pass. (3) An open evaluation protocol on DL3DV-Benchmark reporting rate-distortion-coverage triples rather than LPIPS alone, together with per-scene duality gap and stationarity residual so the Pareto claim is verified rather than assumed.

## Contribution

(1) A differentiable budget-closure layer for feed-forward 3DGS that unifies scaffold spacing and per-attribute entropy under one predicted-multiplier Lagrangian. (2) A design principle showing that entropy path assignment must be conditioned on the same query features as coverage sampling for Pareto-consistent allocation. (3) An evaluation protocol reporting rate-distortion-coverage triples on DL3DV-Benchmark.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | DL3DV-Benchmark | Shared benchmark for CoReSplat; multi-view coverage stress |
| Primary metric | Rate-distortion-coverage triple (LPIPS, bpp, spacing variance) | Detects joint Pareto effect, not LPIPS alone |
| Diagnostic metric | Per-scene duality gap and stationarity residual ||dL/dd_j|| + ||dL/dh_j|| after the inner step | Verifies the load-bearing convexity assumption rather than asserting it |
| Diagnostic metric | Empirical convexity residual of L in (d_j, h_j): fraction of random 2D perturbations (step 0.01) for which L decreases | Measures local convexity per scene |
| Diagnostic metric | Calibration curve: predicted vs. realized code length for the entropy head on held-out scenes | Measures whether L_j is a consistent rate estimator |
| Baseline | CoReSplat | Coverage-only allocation, no entropy awareness |
| Baseline | FCGS | Entropy-only compression, no coverage awareness |
| Baseline | Naive FCGS+CoReSplat two-stage | Tests whether coupling matters vs concatenation |
| Baseline | Oracle per-scene joint allocation (grid search over lambda_r, lambda_c on the actual distortion surface) | Measures the Pareto gap left open by separate-budget practice |
| Ablation-of-ours | JRC-GS with post-hoc entropy pass | Tests query-conditioned entropy necessity |
| Ablation-of-ours | JRC-GS with K=0 dual-ascent steps (single predicted-multiplier step only) | Tests whether calibration steps are needed for Pareto consistency |

### Why this setup validates the claim

The central claim is that coverage and rate are dual variables of one constraint, so a joint allocator should dominate any pipeline that fixes one while optimizing the other. DL3DV-Benchmark with 2- and 4-view settings is the right stage because CoReSplat's own evaluation already exposes the sparse-view regime where coverage allocation is contested, giving us a calibrated comparison surface. The three baselines each isolate a sub-claim: CoReSplat tests whether entropy-awareness adds compression at fixed coverage quality; FCGS tests whether coverage-awareness adds fidelity at fixed rate; the two-stage concatenation tests whether the budget-closure layer's coupling — not merely the presence of both modules — produces the gain. The oracle per-scene joint allocation establishes the size of the Pareto gap that separate-budget practice leaves open, so the significance of any gain is measured against a concrete upper bound rather than asserted. The ablation is the sharpest test: if conditioning entropy on the same query features is necessary, removing it should degrade the Pareto frontier even though the module set is identical. The rate-distortion-coverage triple is the right metric because LPIPS alone would reward either baseline that trades away the other axis; reporting bpp and spacing variance alongside LPIPS makes the Pareto claim falsifiable rather than a single-number win. The duality-gap and stationarity-residual diagnostics make the load-bearing convexity assumption measurable per scene, and the calibration curve makes the rate-estimator assumption measurable, so the method's claims are tied to reported quantities rather than to unverified premises.

### Expected outcome and causal chain

**vs. CoReSplat** — On a sparse 2-view case where angular gaps force the scaffold to place Gaussians unevenly, CoReSplat produces clustered primitives with high spacing variance because its query budget is allocated purely by angular coverage and never sees the marginal code cost of a dense cluster. Our method instead reallocates spacing through the budget-closure layer, since the predicted lambda_r makes the rate cost of each extra primitive visible to the sampler, so we expect a clear LPIPS advantage concentrated on high-spacing-variance subsets with near-parity on well-covered views.

**vs. FCGS** — On a scene with large textureless regions, FCGS compresses attributes well but inherits whatever primitive placement it is given, so it produces blurred renderings in under-covered regions because its entropy module has no signal about spatial coverage. Our method instead lets the coverage deficit term pull primitives toward those regions while the entropy head keeps their code length bounded, so we expect a visible LPIPS gain in textureless or occluded regions at comparable bpp, with parity on densely observed regions.

**vs. Naive FCGS+CoReSplat two-stage** — On a scene where the coverage sampler's preferred placement is expensive to encode, the two-stage pipeline produces either over-budget codes or thinned coverage because each stage treats the other's output as fixed and cannot renegotiate. Our method instead resolves the trade-off inside one Lagrangian with a predicted multiplier, so we expect the two-stage baseline to sit between the single-mechanism baselines and ours, with our margin largest exactly on scenes where the two surrogates disagree most.

**vs. Oracle per-scene joint allocation** — The oracle grid-searches lambda_r and lambda_c on the actual distortion surface for each scene, so it upper-bounds what any joint allocator can achieve. We expect our method to close a measurable fraction of the gap between the two-stage baseline and the oracle, with the residual gap largest at low budgets where the distortion-rate curve has a knee and the single-step reallocation is least reliable; this is the quantitative statement of the Pareto gap that separate-budget practice leaves open.

### What would falsify this idea

If our gain over the two-stage FCGS+CoReSplat baseline is uniform across all scenes rather than concentrated where coverage and rate surrogates disagree, then the budget-closure coupling is not doing causal work and the result is explained by module presence alone. Equivalently, if the post-hoc entropy ablation matches our query-conditioned version on the rate-distortion-coverage triple, the design principle in Contribution 2 is false. Additionally, if the per-scene duality gap and stationarity residual remain large in the high-budget regime where local convexity is claimed, the load-bearing assumption is empirically false and the Pareto-consistency claim must be restricted or withdrawn.

## References

1. CoReSplat: Coverage-Aware Scaffold Refinement for Feed-Forward 3D Gaussian Splatting
