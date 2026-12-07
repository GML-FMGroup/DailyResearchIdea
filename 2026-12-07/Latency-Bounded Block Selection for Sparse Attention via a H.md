# Latency-Bounded Block Selection for Sparse Attention via a Hardware Cost Model

## Motivation

Sparse attention methods such as MSA2 and MoBA reduce theoretical FLOPs by restricting each query to a fixed top-k set of blocks, yet this structural prior is chosen without any link to realized per-token latency: MSA2's Index Branch scores blocks cheaply but never constrains the selected set to what the hardware can actually execute within a latency budget, and MoBA's fixed block granularity is likewise evaluated post hoc. The root cause is that block selection and kernel scheduling are treated as separate concerns, so a selection rule that looks good on paper (fewer FLOPs) can produce a block set whose arithmetic intensity, softmax-exponential load, and memory traffic violate the actual throughput regime of the GPU. This means the claimed efficiency of sparse attention is never formally coupled to the decision that produces the sparsity.

## Key Insight

A block set is only worth selecting if it is jointly feasible — its predicted per-token latency under a fitted hardware cost model is within budget — so the selection rule and the throughput constraint must be the same optimization, not a selection followed by a post-hoc speedup check.

## Method

**What it is.** LBCS (Latency-Bounded Cost-aware Selection) is a block-selection controller for MSA2's Index Branch. Its input is the per-query block-score vector produced by MSA2's low-precision indexer plus a per-GPU cost-model state; its output is a selected block set whose predicted per-token latency is within a budget τ, together with the kernel schedule (block-tile order and KV-load grouping) that realizes that latency.

**Load-bearing assumption (stated explicitly).** LBCS assumes that a single linear surrogate `latency(block_set) = a·FLOPs_est + b·SFU_exp_calls + c·bytes_loaded + d`, fit once per (GPU, kernel config) by micro-benchmarking, preserves the measured latency ordering of candidate block sets well enough that the greedy score-prefix it admits is genuinely within budget τ at deployment. This assumption can fail when the deployment workload falls outside the micro-benchmark sweep (different KV-cache dtype, batch size, or KV residency) or when the kernel is SFU-bound or memory-traffic-bound rather than matrix-unit-bound, in which case the linear terms mis-rank block sets and the budget check reflects an extrapolated surrogate rather than measured latency. The calibration and verification procedure below is designed to test this assumption directly.

**How it works.**

```pseudocode
# Precompute once per (GPU, kernel config): fit cost model
# latency(block_set) = a * FLOPs_est + b * SFU_exp_calls + c * bytes_loaded + d
# coefficients a,b,c,d fit by least squares on micro-benchmark sweeps
# of MSA2 sparse-attention kernels over (n_blocks, head_dim, dtype, tile)
# Sweep grid (pre-registered): n_blocks ∈ {8,16,32,64,128,256},
#   head_dim ∈ {64,128,256}, dtype ∈ {fp16,bf16,fp8},
#   tile ∈ {16,32,64,128}, batch_size ∈ {1,4,16}, KV_residency ∈ {hot,cold}
# Fit on 80% of grid points; hold out 20% for ordering-fidelity check.

for each query q:
    s = indexer_scores(q)              # MSA2 low-precision block scores, shape [n_blocks]
    order = argsort_desc(s)
    selected = []
    for b in order:                    # greedy prefix under the invariant
        cand = selected + [b]
        if predict_latency(cand, cost_model) <= tau:
            selected = cand
        else:
            break                      # monotone: adding blocks only raises latency
    schedule = plan_schedule(selected, cost_model)   # tile order minimizing predicted bytes
    emit(selected, schedule)

# Online calibration (per deployment, after every 512 emitted queries):
# measure realized latency for the emitted set; update (a,b,c,d) by
# recursive least squares with forgetting factor λ=0.99; if measured
# latency exceeds τ by >5% for 3 consecutive batches, shrink τ by 2%
# until the 95th-percentile measured latency falls within τ.
```

The cost model is a linear surrogate over three measurable hardware quantities — estimated matrix-unit FLOPs, softmax-exponential (SFU) call count, and bytes loaded from the KV cache — with coefficients fit once per deployment by micro-benchmarking the MSA2 kernels over the pre-registered sweep grid above. Because predicted latency is monotone non-decreasing in the number of selected blocks, the greedy prefix scan yields the highest-scoring block set that still satisfies the budget; τ is a single per-deployment scalar, and the cost-model coefficients are the only learned quantities. The online calibration step measures realized latency for emitted sets and corrects the coefficients and τ, so the budget check is verified rather than extrapolated.

**Why this design.** We chose a fitted linear cost model over an analytical roofline model because MSA2's kernels mix matrix-unit, SFU, and memory traffic in ways that a closed-form roofline cannot capture on a specific GPU, accepting the cost that the model must be refit per hardware/kernel configuration. We chose a greedy monotone prefix scan over a learned policy or beam search because monotonicity of latency in block count makes the greedy set the exact maximizer of indexer score subject to the budget, accepting the cost that the selected set is always a score-prefix and cannot exploit non-prefix block combinations. We chose to co-emit the tile schedule with the selection over selecting blocks first and scheduling afterward because the two share the same cost model, accepting the cost that a schedule change forces re-evaluation of the budget check. A domain expert would not describe this as a variant of MSA2's fixed top-k indexer: MSA2 picks a fixed number of blocks and measures speedup afterward, whereas here the budget τ enters the selection rule itself and the number of blocks is an output, not an input.

**Why it measures what we claim.** The predicted latency `predict_latency(cand, cost_model)` measures the motivation-level concept of realized per-token latency because the cost model is fit directly on measured kernel runtimes for the same (n_blocks, head_dim, dtype, tile) regime, so within that regime the linear surrogate is equivalent to the measured latency; this assumption fails when the deployment workload falls outside the micro-benchmark sweep (e.g., a different KV-cache dtype or a batch size not covered), in which case the quantity reflects an extrapolated surrogate rather than measured latency. The indexer score `s` measures block relevance because MSA2's indexer is trained to rank blocks by their contribution to the attention output; this assumption fails when the indexer is miscalibrated on out-of-distribution long contexts, in which case the greedy prefix maximizes a stale relevance ranking rather than true block utility. The budget τ measures the deployment's latency constraint because it is set from the target per-token SLA; this assumption fails when the serving system's latency is dominated by non-attention components, in which case τ no longer isolates the attention kernel's contribution.

## Contribution

(1) A latency-bounded block-selection controller that makes the sparse-attention budget an explicit constraint inside the selection rule rather than a post-hoc measurement, with a per-deployment hardware cost model over FLOPs, SFU calls, and memory bytes. (2) A design principle: because predicted latency is monotone in block count, a greedy score-prefix scan is the exact score-maximizing selection under a latency budget, so selection and scheduling can share one cost model. (3) An open-source micro-benchmark harness that fits the cost-model coefficients for MSA2-style kernels across GPU configurations.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | Long-context retrieval (e.g., Needle-in-a-Haystack) + long-context understanding (e.g., LongBench) benchmarks | Exercises variable per-query block relevance |
| Primary metric | Realized per-token latency at fixed task accuracy | Directly tests the budget-to-latency claim |
| Baseline | MSA2 fixed top-k indexer | Tests whether budget-in-rule beats fixed block count |
| Baseline | Twilight adaptive top-p sparsity | Tests whether hardware cost model beats accuracy-driven budget |
| Baseline | Analytical roofline selector | Tests whether fitted surrogate beats closed-form latency model |
| Ablation-of-ours | LBCS with schedule fixed after selection | Tests whether co-emitted tile schedule matters |
| Calibration metric | Predicted-vs-measured latency R² and max absolute error on held-out sweep points; fraction of queries where predicted ordering of block sets disagrees with measured ordering | Directly tests the load-bearing assumption that the linear surrogate preserves measured ordering |

### Why this setup validates the claim

The central claim is that making latency budget τ enter the selection rule — rather than fixing a block count and measuring speedup afterward — yields block sets that sit at the latency constraint while retaining indexer-ranked relevance. The MSA2 fixed top-k baseline tests the sub-claim that block count must be an output rather than an input: if a fixed count already saturates the budget on every query, LBCS's adaptive count buys nothing. The Twilight baseline tests the sub-claim that the budget must be grounded in a hardware cost model rather than an accuracy-driven token count, since Twilight adapts how many tokens to keep but not against a predicted latency target. The roofline baseline isolates the sub-claim that a fitted linear surrogate over FLOPs, SFU calls, and bytes is necessary — if a closed-form model matches it, the fitting machinery is unjustified. The ablation isolates the co-emitted schedule claim. The calibration metrics directly test the load-bearing assumption: if the fitted cost model's predicted ordering fails to match measured ordering even inside the micro-benchmark sweep (R² below 0.9 or ordering disagreement above 5%), the surrogate premise collapses and the budget check cannot be trusted. Realized per-token latency at matched accuracy is the right metric because the claim is about where the selection lands relative to τ, not about accuracy in isolation; accuracy parity plus latency concentrated at the budget is the predicted signature.

### Expected outcome and causal chain

**vs. MSA2 fixed top-k indexer** — On a case where per-query block-score distributions are heavy-tailed and the optimal block count swings widely across queries, the fixed top-k baseline produces a constant block count that over-spends latency on flat-score queries and under-spends on peaked ones, because its count is a static hyperparameter. Our method instead sets the count per query by scanning the score prefix until the predicted latency hits τ, because the budget enters the selection invariant. We expect latency to track τ tightly across the query mix while accuracy stays at parity, with the gap to fixed top-k concentrated on the high-variance queries.

**vs. Twilight adaptive top-p sparsity** — On a case where nucleus-style pruning keeps a token count that is accuracy-appropriate but hardware-expensive (many small blocks, poor tile alignment, high SFU-call density), Twilight produces near-lossless accuracy but a latency that drifts above the SLA because its budget is a probability mass, not a hardware cost. Our method instead re-ranks the same relevance scores under a cost-aware budget, so it trades a small accuracy margin for latency that lands inside τ. We expect Twilight to lead slightly on accuracy but to violate the latency target on the costly-block subset, where LBCS holds the budget.

**vs. Analytical roofline selector** — On a case where the MSA2 kernel is SFU-bound or memory-traffic-bound rather than matrix-unit-bound, the roofline selector produces latency predictions that mis-rank block sets, because a closed-form model cannot capture the mixed-unit interaction on that GPU. Our method instead uses coefficients fit by micro-benchmarking the actual kernels, so its predicted ordering matches measured ordering within the swept regime. We expect the roofline selector's budget check to admit sets that overshoot τ on the SFU-heavy subset, while LBCS's admitted sets stay within budget there and match on the matrix-bound subset.

### What would falsify this idea

If LBCS's latency advantage over fixed top-k is uniform across all query subsets rather than concentrated on high-score-variance and SFU-heavy queries, the mechanism claim that budget-in-rule and cost-model grounding drive the gain is wrong. Equivalently, if the fitted cost model's predicted latency ordering fails to match measured ordering even inside the micro-benchmark sweep (R² below 0.9 or ordering disagreement above 5% on held-out points), the surrogate premise collapses.

## References

1. MiniMax Sparse Attention 2: Hardware-Efficient Long-Context Modeling at Frontier Scale
