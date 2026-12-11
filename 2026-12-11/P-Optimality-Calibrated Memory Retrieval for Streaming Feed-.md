# P-Optimality-Calibrated Memory Retrieval for Streaming Feed-Forward 3D Gaussian Splatting

## Motivation

Across the streaming and generalizable 3DGS paper-tree, memory and retrieval decisions are made by heuristic proxies rather than a calibrated information measure: ReMemSplat (E6, E11) retrieves previous Gaussians and tokens based on whether a region is 'new or poorly reconstructed,' and HiSplat (E2, E7) uses error-aware compensation without quantifying information gain. The structural root cause is that the Gaussian memory state is an unstructured set of anisotropic blobs whose joint predictive distribution has no native scalar uncertainty, so the field substitutes reconstruction residual — a quantity that is high both when a region is genuinely unobserved and when it is observed but poorly fit — for information gain. POp-GS (E8) shows that optimal-experimental-design objectives can quantify information in a static 3D-GS map, but does not connect that measure to a streaming memory's retrieval and eviction loop, leaving the trajectory-level bottleneck unresolved.

## Key Insight

The block-diagonal Fisher information of the Gaussian memory state, accumulated across chunks under an explicit conditional-independence assumption between memory blocks, makes the information gain of a candidate retrieval or eviction decision computable in closed form and monotone in expected reconstruction error reduction, which reconstruction-residual heuristics cannot distinguish from mere misfit.

## Method

**What it is.** We introduce POMem (P-Optimality Memory for Gaussian Splatting), a streaming feed-forward 3DGS memory controller that replaces ReMemSplat's heuristic retrieval and eviction with a D-optimality information-gain score computed over a block-diagonal covariance approximation of the Gaussian memory state. Inputs: an incoming image chunk, the current Gaussian spatial memory and token memory, and per-block Fisher estimates. Outputs: a retrieval set of prior Gaussians and tokens, an eviction set, and a refined memory state.

**How it works.**
```pseudocode
# Per chunk t, memory M = {(mu_i, Sigma_i, alpha_i, c_i, block_id b_i)}
# Fisher blocks F_b = J_b^T J_b accumulated from rendering Jacobians
# Block size: 32 Gaussians per block (spatial k-means grouping, k=32)

1. RENDER prior Gaussians into current views: I_prior = Rasterize(M, pose_t)
2. COMPUTE residual map r = |I_t - I_prior|
3. For each region R (superpixel, ~64 px):
     J_R = Jacobian of rendered radiance wrt Gaussian params in R
     F_R = J_R^T J_R + lambda * diag(F_b)      # lambda = 0.1 ridge
     score_info(R) = log det(F_R + eps I)       # D-optimality, eps = 1e-6
     score_resid(R) = mean(r in R)
4. RETRIEVE region R into decoder queries iff score_info(R) > tau_info (tau_info = 0.5 * median over chunk)
     AND score_resid(R) > tau_resid (tau_resid = 0.25 * max residual)
5. For each retrieved region, fetch top-k tokens (k = 8) from token memory by
     maximizing score_info of the token's associated Gaussian block
6. EVICT from memory the m = 5% Gaussian blocks with smallest score_info(block)
     subject to score_resid(block) < tau_resid  # never evict genuinely unobserved
7. UPDATE Fisher blocks: F_b <- (1 - rho) F_b + rho F_R, rho = 0.3
8. REFINE retrieved tokens with streaming token refiner (inherited from ReMemSplat)
```

**Why this design.** We chose a D-optimality (log-determinant) criterion over T-optimality or raw residual because log-det is invariant to parameter reparameterization of each Gaussian block, so the score does not silently depend on whether we store scale as log-scale or scale, accepting the cost that log-det requires a Cholesky factorization per block (cheap at block size ≤ 32). We chose a block-diagonal Fisher approximation over a full covariance because the full joint over all Gaussians is intractable at streaming scale, accepting the cost that cross-block correlations are ignored — this is the same approximation POp-GS (E8) uses for its block-diagonal covariance, so a domain expert would recognize the approximation but NOT the use: POp-GS applies it to a static map for next-best-view selection, whereas POMem applies it to a streaming memory's retrieval-and-eviction loop where the Fisher blocks are updated online. We chose a two-threshold retrieval gate (information AND residual) over a single score because the motivation's failure mode is precisely that residual alone conflates unobserved with misfit; requiring both prevents retrieving regions that are well-fit but low-information, accepting the cost that some genuinely novel low-texture regions are skipped. We chose to update Fisher blocks with an exponential moving average (rho = 0.3) over recomputing from scratch because streaming chunks arrive faster than a full Jacobian pass, accepting the cost that stale information decays slowly after large scene changes.

**Why it measures what we claim.** The quantity `score_info(R) = log det(F_R + eps I)` measures the information gain of retrieving region R because, under the assumption that the rendering Jacobian locally linearizes the map from Gaussian parameters to pixels and that block-diagonal Fisher blocks are conditionally independent given the current pose, the log-determinant equals the expected reduction in the Cramér–Rao lower bound on reconstruction error from observing R; this assumption fails when a chunk introduces a large scene change that invalidates the linearization (e.g., a moving object), in which case score_info reflects the stale Fisher geometry of the previous chunk rather than the information the new chunk would provide. The quantity `score_resid(R)` measures reconstruction misfit because, under the assumption that the rasterizer is unbiased given correct Gaussian parameters, the residual is zero-mean noise around the true radiance; this assumption fails under occlusion or view-dependent effects, in which case score_resid reflects appearance mismatch rather than missing geometry. The conjunction `score_info > tau_info AND score_resid > tau_resid` measures 'genuinely unobserved region' because a region must be both high-information (Fisher says observing it would reduce uncertainty) and high-residual (the current render disagrees with the observation); this conjunction assumption fails when a region is high-information but low-residual because the memory already contains a correct coarse Gaussian, in which case the gate correctly skips it but the method forgoes a refinement opportunity. The eviction score `score_info(block)` measures the redundancy of a memory block because a low log-det Fisher block contributes little to the joint information of the memory; this assumption fails when two blocks are individually low-information but jointly informative through a shared surface, in which case eviction removes one and degrades the other's reconstruction.

**(D) Load-bearing assumption and calibration.** The central equivalence — that `score_info(R) = log det(F_R + eps I)` is monotone in expected reconstruction-error reduction — rests on assumption A: the rendering Jacobian locally linearizes the Gaussian-to-pixel map, and block-diagonal Fisher blocks are conditionally independent given the current pose. This assumption fails (failure mode F) under (i) large scene changes such as moving objects that invalidate the linearization, and (ii) cross-block correlations through shared surfaces under alpha-compositing, where two individually low-log-det blocks can be jointly informative. To operationalize and validate the equivalence, we add a calibration step: on a held-out calibration chunk (512 regions sampled from the first 10% of each sequence), we measure the empirical reconstruction-error reduction ΔE(R) = mean(|I_t - I_prior|) - mean(|I_t - I_refined|) after retrieving region R, and fit a monotone isotonic regression map g: score_info(R) → ΔE(R). We report the Spearman correlation ρ between score_info and ΔE on this calibration set. If ρ < 0.5 (weak monotonicity), we apply g to score_info before thresholding in steps 4 and 6, so the ranking is calibrated rather than assumed. This calibration is performed once per dataset and frozen for evaluation; it does not alter the streaming loop.

## Contribution

['POMem, a streaming 3DGS memory controller that computes a D-optimality information-gain score from online-updated block-diagonal Fisher estimates over the Gaussian memory state and uses it to drive both token retrieval and memory eviction, replacing heuristic residual-based criteria.', 'A two-threshold retrieval gate (information gain AND reconstruction residual) that separates genuinely unobserved regions from merely poorly-fit regions, a distinction the residual-only heuristic in ReMemSplat cannot make.', 'An online Fisher-block update rule (exponential moving average over per-chunk rendering Jacobians) that keeps the information score current under streaming chunks without a full recomputation pass.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Long multi-chunk streaming scenes (ReMemSplat-style sequences) | Matches streaming retrieval/eviction regime the method targets. |
| Primary metric | Reconstruction fidelity vs. memory footprint curve | Jointly captures quality-per-byte, the core tradeoff claimed. |
| Baseline | ReMemSplat (heuristic retrieval/eviction) | Direct predecessor whose heuristic we replace. |
| Baseline | Residual-only gating | Isolates value of the information-gain term. |
| Baseline | Random/LRU eviction | Tests whether D-optimal eviction beats naive memory policies. |
| Ablation-of-ours | No Fisher EMA update (static Fisher) | Tests whether online Fisher updating matters. |
| Ablation-of-ours | No calibration (raw score_info) | Tests whether isotonic calibration of score_info matters. |
| Diagnostic | Synthetic ground-truth Gaussian scene (known parameters) | Validates monotonicity of score_info vs. error reduction. |

### Why this setup validates the claim

The central claim is that a D-optimality information-gain score over block-diagonal Fisher estimates yields better retrieval-and-eviction decisions than ReMemSplat's heuristics, producing higher fidelity at equal or smaller memory. Long streaming sequences are the right testbed because they force repeated retrieval and eviction under overlapping chunks — exactly the regime where heuristic redundancy handling degrades. ReMemSplat as baseline tests the sub-claim that information-gain scoring beats heuristic retrieval; residual-only gating isolates the sub-claim that the information term (not residual alone) prevents conflating unobserved with misfit; random/LRU eviction tests the sub-claim that D-optimal eviction preserves informative blocks. The fidelity-vs-footprint curve is the correct metric because the method's benefit should appear as a shifted Pareto frontier, not a single-point improvement — a uniform gain everywhere would suggest a generic capacity effect rather than the claimed mechanism. The static-Fisher ablation tests whether online Fisher updating is load-bearing. The no-calibration ablation tests whether the isotonic calibration step (added to address the load-bearing assumption) is necessary for the score to be monotone in error reduction. The synthetic ground-truth diagnostic directly measures the Spearman correlation between score_info and actual error reduction, providing a controlled test of the monotonicity assumption A and identifying the regime where linearization breaks.

### Expected outcome and causal chain

**vs. ReMemSplat** — On a case where a long sequence revisits a previously reconstructed region with slight parallax, ReMemSplat's pixel-aligned heuristic regenerates redundant Gaussians and its retrieval cannot distinguish already-well-modeled regions from genuinely new ones, so memory bloats and cross-chunk misalignment corrupts renders. Our method instead scores each region by log-det Fisher information, retrieving only high-information regions and evicting low-information blocks, so we expect a noticeably better fidelity-per-byte curve on revisit-heavy sequences while matching ReMemSplat on monotone novel-view sequences.

**vs. Residual-only gating** — On a case where a low-texture wall is well-fit by a coarse Gaussian but a texture-rich object is under-reconstructed, residual-only gating retrieves the high-residual wall (appearance mismatch) and skips the informative object because its residual is moderate. Our conjunction gate requires both high information and high residual, so we expect a visible quality gap concentrated on texture-rich, low-residual regions, with parity on high-residual occlusion regions.

**vs. Random/LRU eviction** — On a case where early chunks contain a structurally central surface observed briefly, LRU evicts it once stale while random eviction may drop it by chance, degrading later reconstructions that depend on it. Our D-optimal eviction preserves low-log-det-but-structurally-load-bearing blocks by scoring information rather than recency, so we expect a gap that widens with sequence length and revisit distance.

**vs. No calibration (raw score_info)** — On sequences with large scene changes (moving objects), the raw block-diagonal log-det score may invert relative to true error reduction due to stale linearization. The calibrated variant applies an isotonic map g fitted on a held-out calibration set, so we expect the calibrated variant to show higher Spearman correlation with error reduction and better fidelity-per-byte on scene-change-heavy sequences, with parity on static sequences.

**Synthetic ground-truth diagnostic** — On a synthetic scene with known Gaussian parameters, we measure Spearman ρ between score_info(R) and the actual reduction in reconstruction error ΔE(R) after retrieving R. We expect ρ > 0.7 in the well-linearized regime (small viewpoint changes) and ρ < 0.4 in the non-linear regime (large viewpoint changes or moving objects), confirming the stated failure mode F and justifying the calibration step.

### What would falsify this idea

If the fidelity-vs-footprint gain over ReMemSplat is uniform across all subsets rather than concentrated on revisit-heavy and texture-rich/low-residual regions where the predicted failure modes occur, the information-gain mechanism is not doing the claimed causal work. Likewise, if the static-Fisher ablation matches the online-EMA variant, then online Fisher updating is not load-bearing and the central design choice is unsupported. Additionally, if the synthetic diagnostic shows Spearman ρ < 0.5 even in the well-linearized regime, the monotonicity assumption A is falsified and the D-optimality score is not a valid proxy for error reduction.

## References

1. Feed-Forward Long Sequence Streaming 3D Gaussian Splatting with Token Memory Retrieval
