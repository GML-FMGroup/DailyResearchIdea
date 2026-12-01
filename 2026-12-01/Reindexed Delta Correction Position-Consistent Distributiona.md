# Reindexed Delta Correction: Position-Consistent Distributional-Shift Correction for Sparse Attention

## Motivation

Sparse attention methods treat key selection and positional encoding as separable modules: Delta Attention (E1, E7) corrects the distributional shift induced by sparse computation in value space but is entirely position-agnostic about which keys it aligns to, while Native Position Reindexing / RiRoPE (E6, E10) reindexes each query's selected tokens to consecutive positions yet inherits whatever selection policy exists, so the positional consistency of the selected-key set under distributional shift is never established by either branch. The structural root cause is that the delta-correction kernel operates on the original-sequence positional frame while reindexing operates on a query-dependent frame, so the two corrections can disagree about the relative-distance geometry of the same selected keys. Closing this gap requires a single shared frame in which both value-distribution alignment and relative-distance alignment are computed.

## Key Insight

If the delta-correction kernel consumes the identical query-dependent reindexed positional frame that RiRoPE assigns to the selected keys, then value-space correction and relative-distance correction become two projections of one consistent geometry, so the corrected output cannot be aligned in value space while being misaligned in reindexed distance space.

## Method

**What it is.** Reindexed Delta Correction (RDC) is a drop-in correction layer for any sparse attention method that emits a per-query selected-key set. Inputs: query q, selected-key set S(q) with attention weights, per-key value vectors, and the RiRoPE structure-aware rotation-reuse index R(q) that maps each selected key to its consecutive reindexed position. Outputs: a corrected attention output whose value distribution and reindexed relative-distance frame are jointly aligned to the quadratic-attention reference.

**How it works.**

```pseudocode
# Phase 1: shared frame extraction (reuses RiRoPE index)
for each query q:
    S(q)          = sparse selector(q)              # from any sparse attention backend
    R(q)          = rirope_reuse_index(q, S(q))      # structure-aware rotation-reuse index
    pos_re(q,k)   = consecutive_rank(k in S(q))      # reindexed position, original order
    pos_orig(q,k)= original sequence position of k   # retained for two-argument phi

# Phase 2: value-space delta (Delta Attention core, but frame-conditioned)
delta_v(q) = sum_{k in S(q)} a_qk * (v_k - mean_v(S(q)))     # standard delta term

# Phase 3: position-space delta over the SAME reindexed frame
# phi now takes BOTH reindexed rank and original distance to avoid rank-collapse aliasing
delta_p(q) = sum_{k in S(q)} a_qk * phi(pos_re(q,k), pos_orig(q,k)) * (v_k - mean_v(S(q)))
             where phi(d_re, d_orig) = [cos(w_i * d_re), sin(w_i * d_re), cos(w_i * d_orig), sin(w_i * d_orig)]_{i=1..d/4}
             # two-argument RoPE basis: first half reindexed, second half original

# Phase 4: joint correction, gated by frame-consistency residual
# r(q) computed directly in value space without projecting through P_R
r(q)   = || delta_p(q) - delta_v(q) ||_2        # disagreement between position-space and value-space deltas
lambda = sigmoid(alpha * r(q) + beta)                  # alpha, beta learned scalars
out(q) = sparse_out(q) + lambda * (delta_v(q) + gamma * delta_p(q))
         # gamma = 0.5 fixed; no pseudo-inverse term
```

Hyperparameters: `alpha`, `beta` learned per layer; `gamma=0.5` fixed; two-argument basis dimension `d/2` (split evenly between reindexed and original distances).

**Why this design.** We chose to condition the delta kernel on the RiRoPE reuse index rather than recomputing positions independently, because recomputing would reintroduce the exact frame mismatch that Delta Attention (E1/E7) and RiRoPE (E6/E10) each leave unaddressed, accepting the cost that RDC is coupled to RiRoPE's structure-aware reuse and cannot be used with other positional schemes without re-deriving the index. We chose a consistency residual `r(q)` as the gate rather than a fixed correction strength, because the magnitude of the frame mismatch is query-dependent (some queries select keys whose reindexed distances are nearly uniform, others do not), accepting the cost that the gate adds a learned scalar pair per layer that must be trained. We chose to compute `r(q)` directly in value space (without projecting through `P_R`) and to use a two-argument `phi` that retains original distance, because the reindexed basis alone is blind to original-sequence distance and would conflate genuine positional inconsistency with rank-collapse aliasing; accepting the cost that the correction now requires storing both reindexed and original positions per selected key. A domain expert would not describe RDC as Delta Attention plus RiRoPE: Delta Attention's correction is a position-agnostic value-space shift, and RiRoPE is a positional encoding with no correction term; RDC's load-bearing quantity is the frame-consistency residual that neither method computes.

**(D) Sufficient-statistic assumption and its bound.** The gate `lambda` and the correction term `delta_p` are valid only if the position-dependent component of the sparse-attention value shift lies in the span of the two-argument basis `phi(pos_re, pos_orig)`. This assumption is made explicit: we assume that any position-dependent value-shift component can be represented as a linear combination of the rotary basis functions evaluated at both reindexed rank and original distance. This assumption fails when the sparse selector picks keys whose original-sequence distances carry information not recoverable from their reindexed ranks (e.g., a key at original distance 4096 and one at 4097 both reindex to adjacent ranks). In that case, `r(q)` reflects reindexed-rank disagreement rather than true positional inconsistency. To bound the residual under this failure mode, we compute the fraction of shift energy outside the span of `phi` as a function of reindexed-rank collision rate on a calibration set of 512 queries from the training distribution. We report this fraction and use it to set a threshold: if the out-of-span energy exceeds 10% on average, the gate is considered unreliable and the correction is disabled for that layer.

**Why it measures what we claim.** The frame-consistency residual `r(q) = ||delta_p(q) - delta_v(q)||` measures positional consistency of the selected-key set under distributional shift because we assume that the two-argument basis `phi(pos_re, pos_orig)` is a sufficient statistic for the relative-distance geometry of S(q) — i.e., that any position-dependent component of the value shift lives in the span of `phi`; this assumption fails when the sparse selector picks keys whose original-sequence distances carry information not recoverable from their reindexed ranks (e.g., a key at original distance 4096 and one at 4097 both reindex to adjacent ranks), in which case `r(q)` reflects reindexed-rank disagreement rather than true positional inconsistency. The gated correction `lambda * (delta_v + gamma * delta_p)` measures alignment of the corrected output to the quadratic-attention reference because we assume that the quadratic output decomposes as sparse output plus a value-space delta plus a reindexed-frame delta; this assumption fails when quadratic attention attends to keys outside S(q), in which case the correction reflects only the in-set distributional shift and not the full quadratic output. The direct value-space residual `r(q)` measures the reindexed-frame component of the shift because we assume that the two-argument basis captures the position-dependent part; this assumption fails when the structure-aware reuse groups keys into non-orthogonal blocks, in which case `r(q)` reflects block-correlated rotation rather than independent per-key reindexing.

## Contribution

(1) A position-aware delta-correction kernel that consumes the same structure-aware rotation-reuse index as RiRoPE, making value-space and reindexed-distance-space correction two projections of one shared frame. (2) A frame-consistency residual gate that adapts correction strength per query based on the disagreement between the value-space and position-space delta terms. (3) A drop-in correction layer compatible with any sparse attention selector that exposes a selected-key set and a RiRoPE index.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | 131K RULER long-context benchmark | Long-context stress where reindexed distances diverge most |
| Primary metric | Accuracy on quadratic-attention reference gap | Directly measures recovery of dense attention behavior |
| Baseline | Delta Attention (value-space correction only) | Isolates missing frame/positional delta term |
| Baseline | RiRoPE sparse attention (reindexing only) | Isolates missing value-space correction term |
| Baseline | Vanilla sparse attention (sliding window + sinks) | Lower bound: uncorrected sparse output |
| Ablation-of-ours | RDC with fixed lambda (no residual gate) | Tests whether frame-consistency gating drives gains |
| Ablation-of-ours | RDC with single-argument phi (reindexed only) | Tests whether original-distance conditioning in phi is necessary |
| Ablation-of-ours | RDC with r(q) computed under Delta Attention's original frame | Tests whether the gate signal is reducible to Delta Attention's frame |
| Ablation-of-ours | RDC with r(q) computed under RiRoPE's frame | Tests whether the gate signal is reducible to RiRoPE's frame |
| Diagnostic | Synthetic probe: two keys at original distances 4096 and 4097 reindexed to adjacent ranks | Measures whether r(q) separates true positional inconsistency from rank-collapse aliasing |

### Why this setup validates the claim

The central claim is that jointly correcting the value-space shift and the reindexed-frame shift recovers more quadratic-attention accuracy than correcting either alone. RULER at 131K is the right stressor because that is precisely where sparse selectors pick keys whose original-sequence distances are large and poorly covered by dense-training positional encodings — the regime where the frame mismatch RDC targets should be largest and where Delta Attention's value-only correction and RiRoPE's position-only reindexing each leave a residual. The quadratic-attention gap metric is chosen over raw accuracy because it directly expresses "how much of dense behavior is recovered," which is the quantity RDC claims to improve; a uniform accuracy gain on an easy benchmark would not discriminate our mechanism from generic regularization. Delta Attention tests the sub-claim that value-space correction alone is insufficient without frame conditioning; RiRoPE tests the sub-claim that reindexing alone is insufficient without distributional correction; vanilla sparse attention establishes the floor. The fixed-lambda ablation is load-bearing: if the residual gate is doing real work, removing it should degrade performance specifically on queries whose selected-key sets have heterogeneous reindexed spacing, not uniformly. The single-argument phi ablation tests whether the two-argument basis is necessary to avoid rank-collapse aliasing. The two frame-specific r(q) ablations test whether the gate signal is reducible to either parent method's frame. The synthetic probe directly measures the sufficient-statistic assumption: for queries where two keys at original distances 4096 and 4097 reindex to adjacent ranks, we compute the true position-dependent component of the value shift and its projection residual onto span(phi), reporting the fraction of shift energy outside the rotary subspace as a function of reindexed-rank collision rate. Together these form a falsifiable test: the predicted pattern is a gain concentrated where frame mismatch is high, with parity elsewhere.

### Expected outcome and causal chain

**vs. Delta Attention** — On a case where a query selects keys spanning a wide range of original distances that collapse to adjacent reindexed ranks, Delta Attention corrects only the value-space mean shift and leaves the reindexed-frame component unmodeled, so its output aligns to the quadratic reference only in the value subspace. Our method adds the position-space delta over the same reindexed frame, capturing the distance-dependent residual Delta Attention ignores. We expect a noticeable gap on long-distance multi-hop subsets of RULER but near-parity on short-range retrieval subsets.

**vs. RiRoPE sparse attention** — On a case where the sparse selector's chosen keys induce a distributional shift in the attention output (the Delta Attention failure mode), RiRoPE supplies consistent reindexed positions but no correction term, so decoding-time queries still misalign with prefill keys. Our method inherits RiRoPE's frame and adds the gated value-space delta, so the corrected output tracks the quadratic distribution. We expect RiRoPE to show a large quadratic gap that RDC closes substantially, with the largest improvement on subsets requiring long-range aggregation.

**vs. Vanilla sparse attention (sliding window + sinks)** — On a case where keys relevant to a query fall outside the sliding window and only sink tokens are retained, vanilla sparse attention omits them entirely, producing a large accuracy drop versus quadratic. Our method cannot recover keys outside S(q), so we expect it to improve over vanilla only on the in-set distributional-shift component, showing a moderate gain that is smaller than the full quadratic gap — a diagnostic that RDC corrects shift, not selection.

**vs. RDC with single-argument phi** — On the synthetic probe where original distances 4096 and 4097 collapse to adjacent reindexed ranks, the single-argument phi cannot distinguish the two keys, so its delta_p is identical for both and r(q) fails to separate true positional inconsistency from rank-collapse aliasing. Our two-argument phi retains original distance, so r(q) correctly reflects the true positional difference. We expect the single-argument variant to show a larger quadratic gap on queries with high rank-collapse rate, confirming the necessity of original-distance conditioning.

**vs. RDC with r(q) under Delta Attention's frame** — Delta Attention's frame is position-agnostic, so r(q) computed there reduces to a constant or near-constant value across queries, providing no gate signal. Our frame-conditioned r(q) varies with query-specific reindexed-distance heterogeneity. We expect the Delta-frame variant to perform like the fixed-lambda ablation, showing that the gate signal is not reducible to Delta Attention's frame.

**vs. RDC with r(q) under RiRoPE's frame** — RiRoPE's frame provides reindexed positions but no value-space delta, so r(q) computed there reduces to the magnitude of the reindexed-frame delta alone, which does not capture the value-space shift. Our r(q) measures the disagreement between position-space and value-space deltas. We expect the RiRoPE-frame variant to show a weaker correlation with per-query quadratic-gap reduction than our r(q), confirming that the gate signal is not reducible to RiRoPE's frame.

### What would falsify this idea

If RDC's gain over Delta Attention and RiRoPE is uniform across RULER subsets rather than concentrated on subsets where reindexed-distance heterogeneity is high, the frame-consistency residual is not the causal driver and the central claim fails. Likewise, if the fixed-lambda ablation matches the gated version everywhere, the residual gate is inert and the joint-correction story is wrong. Additionally, if the synthetic probe shows that r(q) does not separate true positional inconsistency from rank-collapse aliasing (i.e., the out-of-span energy exceeds 10% on average), the sufficient-statistic assumption is violated and the gate is unreliable.

## References

1. Native Position Reindexing for Sparse Attention
