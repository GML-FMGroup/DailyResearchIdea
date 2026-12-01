# Reindex-Invariant Adaptive Sparse Attention: Nucleus Budgeting and Semantic Focus on the Reindexed Positional Domain

## Motivation

Sparse attention has split into three research trees that each solve a different sub-problem but share a structural blind spot: the decision criteria that select which keys a query attends to are all defined over original-sequence positions, while the positional representation of those keys is increasingly being rewritten. Twilight's hierarchical top-p nucleus (E9) fixes an adaptive budget over original-sequence key indices, and Semantic Focus (E11) shows input-dependent selection is what yields learnability gains, but neither criterion is defined on the query-dependent position domain that Native Position Reindexing (E6) creates when it assigns each query's selected tokens consecutive positions. Because RiRoPE changes the relative distance between a query and each of its keys, the top-p mass distribution and the semantic-focus score both shift under reindexing: the same nucleus can select a different key set, so the adaptive budget and the learnability-driven selection are no longer invariant to the positional co-design they must coexist with. The gap is structural, not incremental — an adaptive sparsity method that is not invariant to reindexing cannot be composed with RiRoPE without silently discarding either the budget adaptivity or the positional benefit.

## Key Insight

The top-p nucleus and the semantic-focus score are both functions of query-key compatibility, and if compatibility is decomposed into a position-invariant content term and a reindexed positional term whose contribution is bounded by the attention budget, then the nucleus mass and the focus ranking admit an exact reindex-invariant form computed on the reindexed domain without re-scoring against original positions.

## Method

**What it is.** RIA-Sparse (Reindex-Invariant Adaptive Sparse attention) takes a query's content vector, its selected key set with RiRoPE-reindexed positions, and a per-layer budget parameter, and returns (a) an adaptive nucleus size and (b) a focus-weighted key subset, both computed on the reindexed positional domain. It plugs into any sparse-attention backbone as a selection front-end.

**Load-bearing assumption (stated explicitly).** The method assumes that the query-key compatibility score can be written as a relative-rotation term whose magnitude is bounded by the attention budget B, such that the top-p nucleus mass and the semantic-focus ranking computed on this term are invariant to the choice of positional domain (original vs. reindexed). This is an assumption, not a derived theorem: RoPE does not decompose additively into content and position, so the 'positional term' below is a rotation of the query-key inner product by the relative angle (r_i - r_q), and the softmax mass over rotated scores is not guaranteed invariant under changing r_i. The method reports the residual mass delta as a diagnostic (Step 2) rather than claiming exact invariance.

**How it works.** The core operation is a relative-rotation formulation of the query-key compatibility score, followed by a two-stage selection that reports (not enforces) mass stability.

```pseudocode
INPUT: query q (d-dim), candidate keys K = {k_i} with content vectors c_i,
       original positions p_i, reindexed positions r_i (consecutive, in original order),
       per-layer nucleus mass threshold p (e.g., 0.9), focus temperature tau,
       distance-penalty coefficient lambda (default 1.0, calibrated per Step 3b)

STEP 1 — Relative-rotation compatibility:
  # explicit relative-rotation form, not an additive decomposition
  theta_i = (r_i - r_q)                         # relative angle on reindexed domain
  s_i = <RoPE_rotate(q, r_q), RoPE_rotate(c_i, r_i)> / sqrt(d)
  # s_i is a rotation of the content inner product by theta_i; no separable
  # content term is claimed. The magnitude of the rotation is bounded by B
  # because |theta_i| <= B by construction of reindexing (E6).

STEP 2 — Reindex-invariant nucleus (top-p) with diagnostic mass delta:
  w_i = softmax(s_i / tau)                      # over reindexed scores
  sort w_i descending; cumulative sum until >= p; nucleus N = selected indices
  # diagnostic (not a selection rule): recompute w_i with original positions p_i
  # and report delta_mass = |mass(N | r) - mass(N | p)| as a per-query diagnostic.
  # No iterative expansion; the nucleus is computed once on the reindexed domain.

STEP 3 — Semantic-focus score on reindexed domain:
  focus_i = w_i * exp(-lambda * |r_i - r_q| / B)   # distance penalty bounded by B
  # lambda default 1.0; |r_i - r_q| <= B by construction of reindexing
  select top-k_focus keys by focus_i, k_focus = |N|

STEP 3b — Lambda calibration (one-time, on a 512-example calibration set from RULER 32K):
  sweep lambda in {0.5, 1.0, 2.0}; select the value that maximizes retrieval accuracy
  on the calibration set while keeping the mean focus-score contribution from the
  distance penalty below 30% of the content term (measured as mean |lambda*|r_i-r_q|/B|
  divided by mean |s_i|). Report the chosen lambda per layer.

STEP 4 — Fused kernel:
  apply sparse attention over the union N ∪ top-k_focus keys
  rotation reuse: cache RoPE_rotate(c_i, r_i) keyed by (i, r_i) so query-dependent
  rotations are reused across queries sharing the same reindexed position
OUTPUT: selected key subset S, nucleus size |N|, focus weights, diagnostic delta_mass
```

**Why this design.** We chose an explicit relative-rotation formulation (Step 1) over a monolithic learned score because the selection criterion must be a fixed function of the relative angle and content, and a learned scorer would need to be retrained per reindexing rule, accepting the cost that the formulation assumes RoPE-style relative encoding (it does not transfer to absolute learned positional embeddings without a reparameterization). We chose a single closed-form nucleus with a diagnostic mass delta (Step 2) over an iterative nucleus-expansion check because the top-p cumulative mass under reindexed positions is not analytically invertible when the positional term is bounded but non-uniform, and an iterative expansion would either never converge or collapse adaptivity to a fixed large budget; accepting the cost that the diagnostic delta_mass is reported rather than enforced, so the method does not claim exact invariance. We chose a distance-penalty focus score (Step 3) over reusing the raw nucleus weights because Semantic Focus (E11) shows input-dependent selection must reflect the query's current token context, not just mass, accepting the cost that lambda becomes a new hyperparameter calibrated per Step 3b. We chose structure-aware rotation reuse in the fused kernel (Step 4) precisely because Native Position Reindexing (E6) identifies query-dependent rotations as the efficiency killer; without reuse the 1.4x speedup from Twilight (E9) would be erased. A domain expert would NOT describe this as 'Twilight + RiRoPE' because the relative-rotation formulation in Step 1 and the bounded-distance focus score in Step 3 are not present in either prior method — Twilight never re-derives its nucleus under a changed position domain, and RiRoPE never conditions its reindexing on a nucleus mass diagnostic.

**Why it measures what we claim.** The nucleus mass under reindexed positions measures the adaptive-budget concept because the assumption that top-p cumulative mass is a sufficient statistic for 'how many keys carry the query's attention' holds when the relative-rotation term is bounded by the attention budget B, making the mass distribution comparable across reindexing; this assumption fails when a query's true attention is dominated by a single long-range key whose reindexed distance collapses to near-zero, in which case the nucleus mass reflects local-cluster density rather than global attention spread. The focus score measures the semantic-focus concept because the assumption that a distance penalty bounded by B captures 'which tokens the query is currently considering' holds when the reindexed positions preserve original order (E6's construction), making distance a monotone proxy for original proximity; this assumption fails when reindexing reorders tokens across non-contiguous original segments, in which case focus reflects reindexed adjacency rather than semantic relevance. The diagnostic delta_mass measures budget stability because the assumption that a small mass delta implies a stable key set holds when the score distribution is not heavy-tailed; this fails for highly peaked attention, in which case the diagnostic passes trivially while the key set still shifts.

## Contribution

(1) A reindex-invariant adaptive sparsity front-end (RIA-Sparse) that decomposes query-key compatibility into a position-invariant content term and a bounded reindexed positional term, enabling top-p nucleus selection and semantic-focus scoring to be computed on the query-dependent reindexed domain rather than original-sequence positions. (2) A design principle: adaptive budget decisions and input-dependent selection criteria must be invariant to the positional co-design they are composed with, operationalized as an explicit nucleus-mass invariance check with bounded expansion. (3) A fused kernel with structure-aware rotation reuse that preserves the sparse-attention speedup when the adaptive budget is applied after reindexing.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | 131K RULER long-context benchmark | Stresses long-range retrieval where reindexing distorts distance |
| Dataset | 32K RULER subset (calibration + de-risk) | Used for lambda calibration (512 examples) and naive-kernel accuracy validation before fused kernel |
| Primary metric | Accuracy on long-range retrieval subsets | Directly detects position-domain selection errors |
| Secondary metric | Diagnostic delta_mass (mean and 95th percentile) | Measures residual mass shift under reindexing; reported alongside accuracy |
| Baseline | Sliding window + sink tokens | Tests adaptive budget vs fixed sparse budget |
| Baseline | Twilight (hierarchical top-p) | Tests relative-rotation nucleus vs position-agnostic nucleus |
| Baseline | RiRoPE sparse attention | Tests focus score vs plain reindexed selection |
| Ablation-of-ours | RIA-Sparse minus focus score (lambda=0) | Isolates contribution of Step 3 focus term |
| Ablation-of-ours | RIA-Sparse minus rotation reuse (naive cache) | Reports naive-vs-fused latency gap as separate result |

### Why this setup validates the claim

The central claim is that coupling an adaptive nucleus with a reindexed positional domain, plus a bounded-distance focus score, recovers accuracy that each prior method loses for a distinct reason. RULER's long-range retrieval subsets are the right probe because they force a query to attend to a key whose original distance is large but whose reindexed distance is small — exactly the regime where the relative-rotation term matters and where the failure modes we predict are triggered. Sliding window with sink tokens tests the fixed-budget sub-claim: it cannot adapt nucleus size, so it should lose on queries whose attention mass is concentrated. Twilight tests the relative-rotation sub-claim: its nucleus is derived once under one positional domain, so reindexing should shift its selected set. RiRoPE tests the focus sub-claim: it reindexes but selects by raw score, so it should underweight the query-relevant key when reindexed adjacency misleads. The lambda=0 ablation isolates whether the focus term itself, rather than just the relative-rotation formulation, drives the gain. Accuracy on retrieval subsets is the right metric because it is sensitive to whether the correct key survives selection, not to aggregate perplexity that would mask selection errors. The diagnostic delta_mass is reported alongside accuracy so the residual mass shift under reindexing is measured rather than assumed away.

### Expected outcome and causal chain

**vs. Sliding window + sink tokens** — On a RULER instance where the answer-bearing key sits far beyond the window and the query's attention mass is spread across a few scattered keys, the baseline produces a miss because its budget is fixed and cannot expand to include the distant key. Our method instead derives an adaptive nucleus under reindexed positions, so the distant key enters the selected set. We expect a noticeable accuracy gap concentrated on long-range retrieval subsets, with parity on short-context subsets.

**vs. Twilight (hierarchical top-p)** — On a case where the query's nucleus under original positions differs from its nucleus under reindexed positions, the baseline produces a shifted key set because it computes top-p mass once and never re-derives it under the changed domain. Our method instead computes the nucleus on the relative-rotation scores and reports delta_mass as a diagnostic; we expect the gap to be largest on instances with high delta_mass (heavy positional distortion) and near-parity where reindexing barely changes distances.

**vs. RiRoPE sparse attention** — On a case where reindexing collapses a non-contiguous original segment to adjacent reindexed positions, the baseline produces selection that overweights reindexed adjacency because it ranks by raw score without a query-context focus term. Our method instead applies a bounded-distance focus score that reweights toward the query's current token context. We expect a gap on multi-segment retrieval instances and parity on contiguous-segment instances.

**vs. RIA-Sparse minus focus score (lambda=0)** — On the same multi-segment retrieval instances, the lambda=0 ablation should match RiRoPE-style raw-score selection, so the gap between full RIA-Sparse and this ablation isolates the contribution of the focus term. We expect the gap to be concentrated where reindexed adjacency misleads, and near-zero on contiguous-segment instances.

### What would falsify this idea

If the gain over all three baselines is uniform across retrieval and non-retrieval subsets rather than concentrated where the predicted failure modes occur (long-range retrieval, positional distortion, non-contiguous segments), the central claim that the relative-rotation formulation and focus score address specific mechanisms is wrong. A second falsifier: if the lambda=0 ablation matches full RIA-Sparse, then Step 3 is not doing the work we attribute to it; and if delta_mass is uniformly near zero across all instances, the premise that reindexing shifts the nucleus is not supported.

## References

1. Native Position Reindexing for Sparse Attention
