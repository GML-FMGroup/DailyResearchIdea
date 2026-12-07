# Certified Adaptive Block Sparsity for Hardware-Co-Designed Sparse Attention

## Motivation

Current block-sparse attention kernels—MSA2's index branch and MoBA's MoE gating—commit to a fixed number of attended blocks per query before any accuracy signal is observed, so the kernel cannot certify that the chosen sparsity level is accuracy-optimal for the actual query distribution at inference time. This is a structural, not empirical, limitation: the budget is a compile-time constant in the selection kernel, while the accuracy-efficiency frontier depends on the query's position, the head's role, and the evolving KV cache. Twilight shows that top-p nucleus pruning can adapt budgets without accuracy loss, but it is a pruning wrapper over existing sparse kernels, not a property of the hardware-co-designed index branch that MSA2 relies on for arithmetic intensity and KV offloading.

## Key Insight

Block-score mass concentrates sharply enough that the smallest prefix whose normalized nucleus mass exceeds a per-query threshold is the accuracy-optimal budget, and that threshold can be computed online from the index branch's own block scores without any reference to full attention.

## Method

**What it is.** CARB (Certified Adaptive Regional Budget) replaces MSA2's fixed top-k block selection with a per-query, per-head adaptive budget: given the index branch's block scores, it selects the smallest prefix whose normalized nucleus mass exceeds a threshold τ that is calibrated online by a lightweight residual-mass estimator, then dispatches exactly that many blocks to the main branch. Inputs: block scores s ∈ R^B from MSA2's low-precision index branch, per-head running statistics (μ, σ) of the nucleus-mass gap, and a target residual-mass budget ε. Outputs: a per-query block mask and a dispatched block count n_q, plus a scalar certificate c_q ∈ [0,1] reporting the estimated omitted-mass fraction.

**Load-bearing assumption (stated explicitly).** CARB assumes that the index branch's low-precision max-over-heads block scores are a calibrated sufficient statistic for the main branch's per-head softmax attention mass, so that the sorted-tail mass computed from those scores equals (or conservatively upper-bounds) the true omitted attention mass. This assumption is load-bearing: if it fails, r_hat reflects index-branch ranking error rather than true omitted attention, and c_q under-reports the true omitted mass. The method therefore includes an explicit per-head calibration map and a calibration-error term δ_cal in the certificate, as specified below.

**How it works.**
```pseudocode
# Per query q, per head h, at decode step t
s = index_branch_scores(q, h)              # MSA2 low-precision max-over-heads logits
p = softmax(s / T)                         # T = head-dim temperature from MSA2
# 0. Per-head calibration map (isotonic, fit online on fallback queries)
#    g_h: R -> R is a monotone piecewise-constant map from index scores to
#    measured main-branch block mass, fit on the last 512 fallback queries
#    for head h (see calibration update below).
p_cal = g_h(p)                             # calibrated block-mass estimates
# 1. Nucleus prefix selection
cdf = cumsum(sort_desc(p_cal))
n_floor = argmin_n { cdf[n] >= 1 - epsilon }   # epsilon = 0.02 residual-mass target
# 2. Online threshold calibration via residual-mass estimator
r_hat = residual_mass_estimate(p_cal, n_floor)  # see Eq. below
# 3. Certificate-gated dispatch
if r_hat + delta_cal <= epsilon:
    n_q = n_floor
    c_q = 1 - r_hat - delta_cal
else:
    n_q = min(B, n_floor + ceil( (r_hat + delta_cal - epsilon) / delta ))  # delta = 0.01 margin
    c_q = 1 - r_hat - delta_cal
# 4. Update per-head running stats (EMA, beta=0.9)
mu_h, sigma_h = ema_update(mu_h, sigma_h, r_hat)
# 5. Dispatch n_q blocks to main branch; if c_q < 0.95, fall back to full attention for this query
#    Fallback queries are logged and used to update g_h (see calibration update).
```
Residual-mass estimator: `r_hat = sum_{i>n_floor} p_cal_i * exp(-lambda_h * (i - n_floor))` where lambda_h is a per-head tail-decay parameter estimated online by a Hill estimator on the sorted tail of p_cal over the last 512 queries for head h (initialized to 0.5, updated every 64 steps). The sum is computed by a single warp-level reduction over the sorted tail; this is the only new kernel primitive and it reuses MSA2's existing max-reduction hardware path.

Calibration update: every query where the certificate-gated fallback fires (c_q < 0.95), full attention is computed anyway; for those queries we record the true main-branch block mass m_true (computed from the full attention logits) and the index-branch score s for each block. We maintain a per-head isotonic regression g_h from s to m_true using a pool of the most recent 512 such (s, m_true) pairs, refit every 64 steps. The calibration-error term δ_cal is the maximum absolute deviation between g_h(s) and m_true on a held-out 64-query slice of that pool, clipped to [0, 0.1].

**Why this design.** We chose a nucleus-prefix rule over a learned budget predictor because the index branch already produces a ranking whose tail mass is a sufficient statistic for omitted attention, avoiding a second network that would need its own training signal and would double index-branch latency; the cost is that τ must be calibrated per head rather than learned end-to-end. We chose an EMA-calibrated residual estimator over a fixed ε because head-level score distributions drift across layers and decode steps, and a fixed ε either over-attends on flat heads or under-attends on peaked ones; the cost is a 0.9-EMA lag of a few hundred steps after distribution shift. We chose certificate-gated fallback to full attention over unconditional sparse dispatch because MSA2's abstract reports no accuracy trade-off verification, so a certified query-level escape hatch is the only way to bound worst-case quality loss without retraining; the cost is that fallback queries lose the sparse-kernel speedup. We chose an explicit per-head isotonic calibration map g_h and a calibration-error term δ_cal over an assumed identity between index scores and main-branch mass because MSA2's index branch is a lossy low-precision max-over-heads reduction, so the identity is not guaranteed; the cost is that g_h requires fallback queries to fit, which are already computed for the certificate. A domain expert would not describe CARB as 'Twilight applied to MSA2' because Twilight prunes tokens inside an existing dense/sparse kernel using top-p sampling, whereas CARB changes the block-selection contract of MSA2's index branch itself—the budget is emitted by the same low-precision max-reduction that scores blocks, with no separate pruning pass and no reference to full attention logits.

**Why it measures what we claim.** The quantity `r_hat` measures the accuracy cost of the chosen budget because the assumption that block scores are a sufficient statistic for block attention mass makes the tail sum equivalent to the omitted softmax mass; this assumption fails when the index branch's max-over-heads logits are miscalibrated relative to the main branch's per-head softmax, in which case `r_hat` reflects index-branch ranking error rather than true omitted attention. The quantity `c_q = 1 - r_hat - delta_cal` measures the certificate of accuracy-optimality because the assumption that the residual mass concentrates exponentially in the sorted tail (with per-head decay lambda_h) makes the truncated tail sum a conservative upper bound on omitted mass, and delta_cal accounts for the measured calibration error of g_h; this assumption fails on heavy-tailed block-score distributions (e.g., retrieval heads with many near-tied blocks), in which case `c_q` under-reports the true omitted mass and the fallback triggers too rarely. The EMA statistics μ_h, σ_h measure the per-head drift of the accuracy-efficiency frontier because the assumption that head-level score distributions are locally stationary over a 0.9-EMA window makes the running mean a valid calibration anchor; this assumption fails at task boundaries or prompt-format shifts, in which case the threshold lags and the certificate is optimistic for a few hundred steps.

## Contribution

(1) A certified adaptive block-selection mechanism for hardware-co-designed sparse attention that emits a per-query, per-head block budget from the index branch's own scores, replacing the fixed top-k contract with a nucleus-prefix rule and an online residual-mass certificate. (2) A residual-mass estimator kernel that reuses MSA2's max-reduction hardware path and provides a per-query accuracy certificate c_q gating fallback to full attention, establishing a design principle that sparse-attention kernels can self-report their omitted-mass fraction without a second scoring pass. (3) An empirical characterization of when index-branch block scores are a sufficient statistic for main-branch attention mass across heads and decode steps, with the certificate's failure modes (heavy-tailed retrieval heads, distribution shift) identified as boundary conditions.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Long-context retrieval + long-context understanding suite (e.g., LongBench, RULER) | Exercises tail-mass structure and flat-head regimes |
| Primary metric | Accuracy at matched average dispatched-block count | Isolates budget quality from raw compute |
| Baseline | MSA2 fixed top-k | Tests whether adaptivity beats a static budget |
| Baseline | Twilight top-p sparse attention | Tests whether block-contract adaptivity beats token pruning |
| Baseline | Full attention (upper bound) | Anchors the quality ceiling the certificate should approach |
| Ablation-of-ours | CARB with fixed ε, no EMA calibration | Tests whether online calibration drives the gain |
| Ablation-of-ours | CARB with identity calibration (g_h = identity, δ_cal = 0) | Tests whether explicit calibration map is necessary |
| Diagnostic metric | Calibration error: |r_hat - true omitted mass| on held-out probe set | Validates residual estimator against ground truth |

### Why this setup validates the claim

The central claim is that a certified per-query, per-head block budget derived from the index branch's own scores recovers full-attention quality at lower average block count than a fixed budget. Matching average dispatched blocks across methods is what makes this falsifiable: if CARB only wins because it spends more compute, the comparison collapses, so the metric must be accuracy at equal mean block count. MSA2 fixed top-k tests the adaptivity sub-claim directly — same index branch, same kernels, only the selection contract changes, so any gap is attributable to the budget rule rather than to kernel differences. Twilight tests the block-contract sub-claim: it prunes tokens with top-p inside a kernel, so if CARB's advantage vanishes against it, the claimed distinction between block-level and token-level adaptivity is not doing work. The fixed-ε ablation isolates the calibration mechanism, since it keeps nucleus prefix selection but removes EMA drift correction; if gains persist without calibration, the online estimator is decorative. The identity-calibration ablation isolates the contribution of the explicit per-head isotonic map g_h and the δ_cal term: if CARB with identity calibration matches full CARB, the load-bearing assumption holds without correction and the calibration machinery is unnecessary. The calibration-error diagnostic directly tests the load-bearing assumption by comparing r_hat to true omitted mass computed from full attention on a held-out probe set of 512 queries; a large calibration error would indicate that the index-branch scores are not a sufficient statistic, falsifying the assumption. Accuracy at matched budget is the right metric because the predicted effect is a redistribution of blocks toward queries where omitted mass is high, which shows up as quality recovery on exactly those queries, not as uniform improvement.

### Expected outcome and causal chain

**vs. MSA2 fixed top-k** — On a case where a retrieval query has a few dominant blocks while neighboring queries have flat, diffuse scores, fixed top-k spends the same k everywhere, over-attending the flat query and truncating the peaked one's tail, so omitted mass spikes on the peaked query. CARB instead reads the nucleus prefix per query and dispatches n_q blocks, giving the peaked query its full mass and shrinking the flat query's budget. We expect a visible accuracy gap concentrated on peaked-score queries with near-parity on diffuse ones, at equal mean block count.

**vs. Twilight top-p sparse attention** — On a case where a token-level top-p rule keeps many scattered low-rank tokens that individually fall below the nucleus threshold but collectively carry tail mass, Twilight's per-token pruning discards them and the certificate has no block-level signal to recover them. CARB operates on block scores from the index branch, so correlated tail mass inside a block is retained as one dispatch decision, and its residual estimator flags the omitted fraction. We expect CARB to lead on queries with block-correlated tails and to tie on queries where mass is genuinely token-sparse.

**vs. Full attention (upper bound)** — On a case where the index branch's max-over-heads logits are miscalibrated against the main branch's per-head softmax, the residual estimate under-reports omitted mass, so c_q stays high and fallback never fires, letting a bad sparse dispatch through. Full attention has no such failure. CARB's certificate-gated fallback should catch the worst of these queries, so we expect CARB to sit close to full attention with a small residual gap on heavy-tailed retrieval heads, rather than matching it exactly. The explicit calibration map g_h and δ_cal term are designed to reduce this gap by correcting the index-to-main misalignment; we expect the identity-calibration ablation to show a larger gap, confirming that the calibration step is necessary.

### What would falsify this idea

If CARB's accuracy gain over fixed top-k is uniform across peaked and diffuse query subsets rather than concentrated where the predicted omitted-mass failure occurs, the adaptive-budget mechanism is not the cause. Likewise, if the fixed-ε ablation matches CARB at equal block count, the online calibration claim is wrong. Additionally, if the calibration-error diagnostic shows |r_hat - true omitted mass| > 0.05 on average, the load-bearing assumption that index scores are a calibrated sufficient statistic is falsified.

## References

1. MiniMax Sparse Attention 2: Hardware-Efficient Long-Context Modeling at Frontier Scale
