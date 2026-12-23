# Device-Conditioned Feasibility Certificates for Joint Expert-Cache, Sparsity, and Precision Scheduling in On-Device LLM Inference

## Motivation

Existing on-device LLM inference methods optimize caching, activation sparsity, and quantization independently, each against its own efficiency metric rather than a shared device operating point. ESPA's LUMI hierarchical expert caching targets bit-exact inference beyond native memory capacity, R-Sparse targets 50% model-level activation sparsity with 43% end-to-end kernel improvement, and DP-LLM targets dynamic layer-wise precision for latency-accuracy trade-offs, yet none of these works guarantees that a chosen combination of resident experts, active rank/sparsity pattern, and per-layer bitwidth is simultaneously feasible under one concrete consumer memory hierarchy's capacity, bandwidth, and latency constraints. The root cause is structural: caching decisions alter the working-set footprint seen by the memory hierarchy, sparsity patterns alter the effective compute and memory-movement cost per layer, and precision assignments alter both weight footprint and arithmetic intensity, so the three levers interact through the same device resources and cannot be certified by separate efficiency metrics.

## Key Insight

For a fixed device memory hierarchy and a fixed model, the set of jointly feasible operating points (resident expert set, active rank/sparsity pattern, per-layer bitwidth) is a downward-closed set whose boundary can be computed directly from per-layer memory-footprint and latency cost functions, so a single feasibility frontier replaces three independent efficiency metrics as the binding constraint on the operating point.

## Method

**What it is.** FACE (Feasibility-Aware Co-scheduler for on-device inference) takes as input a model's per-layer weight and activation sizes, a device memory hierarchy profile (capacity, bandwidth, and access latency for each tier), a per-request latency budget, and an accuracy floor, and outputs a feasibility certificate: a set of jointly feasible operating points (resident expert set, active rank/sparsity pattern, per-layer bitwidth) together with the scheduled execution order that achieves the requested latency-accuracy operating point.

**Load-bearing assumption (stated explicitly).** FACE's certificate is valid only if the offline cost model is a faithful predictor of the realized latency and peak memory footprint of a given (R, S, B) operating point on the real device. Concretely, we assume: (A1) per-layer costs are additive across layers with no cross-layer overlap beyond the cache-miss term; (A2) the resident expert set, active sparsity pattern, and bitwidth vector determine the peak simultaneous memory footprint; (A3) the held-out calibration set is representative of the request distribution. We do not leave these as acknowledged failure modes: each is measured and bounded on the target device before a certificate is issued (Phase 1b below), and the certificate records the measured residual for each assumption.

**How it works.** FACE computes the feasibility frontier in four phases over the same cost model.

```pseudocode
# Phase 1: per-layer cost table (computed once per model+device pair)
for each layer l, bitwidth b in {4,8,16}, sparsity s in {0, 0.25, 0.5}:
    W_l(b)        = weight_bytes(l) * b / 16
    A_l(b, s)     = activation_bytes(l) * b / 16 * (1 - s)
    T_l(b, s)     = W_l(b)/BW_tier(l) + A_l(b, s)/BW_tier(l)
                    + FLOPs(l) * (1 - s) / PEAK_ops(device)
    # tier assignment: largest tier whose capacity >= W_l(b) + A_l(b, s)

# Phase 1b: on-device calibration of the cost model (once per model+device pair)
#   Measured sweep over the candidate grid on the target device:
#     - 2 consumer devices (1 laptop, 1 phone), 3 bitwidths x 3 sparsity levels
#     - per-layer latency measured under the actual overlapped execution schedule
#     - fit a small correction model (linear regression on log-latency, 6 features:
#       W_l, A_l, FLOPs, tier index, overlap fraction, eviction bytes)
#     - report residuals: median and 95th-percentile relative error per (b, s) cell
#   cache_miss_cost(R, S, B) is now a function of all three levers, not R alone:
#     cache_miss_cost(R, S, B) = eviction_bytes(R, S, B) / BW_tier + reload_latency(R, S, B)
#     where eviction_bytes depends on the working set W_l(B_l) + A_l(B_l, S_l)
#   overlap_fraction is measured per device and enters T_l as a multiplicative factor:
#     T_l_calibrated(b, s) = T_l(b, s) * (1 - overlap_fraction)
#   Accuracy calibration: accuracy_floor_estimate(S, B) is computed as a
#     per-input-regime quantile (5th percentile over 8 calibration clusters of
#     512 examples each) rather than a single scalar average; the certificate
#     records the cluster-level spread.

# Phase 2: feasibility frontier over (resident expert set R, sparsity pattern S, bitwidth vector B)
#   Candidate set sizes (pinned): top-8 experts by reuse frequency, 3 sparsity levels
#   per layer, 3 bitwidths per layer; branch-and-bound pruning using per-layer lower
#   bounds on memory and latency to bound enumeration time.
frontier = []
for R in candidate_resident_sets(model.experts, device.memory_tiers, top_k=8):
    for S in candidate_sparsity_patterns(model.layers, s_grid={0, 0.25, 0.5}):
        for B in candidate_bitwidth_vectors(model.layers, b_grid={4, 8, 16}):
            mem = sum(W_l(B_l) for l in layers) + sum(A_l(B_l, S_l) for l in layers)
            lat = sum(T_l_calibrated(B_l, S_l) for l in layers) + cache_miss_cost(R, S, B)
            acc = accuracy_floor_estimate(model, S, B)   # 5th-pct over 8 clusters x 512
            if mem <= device.total_capacity and lat <= latency_budget and acc >= accuracy_floor:
                frontier.append((R, S, B, mem, lat, acc))
frontier = pareto_prune(frontier, keys=(mem, lat, -acc))

# Phase 3: online scheduling per request
for request in stream:
    (R*, S*, B*) = select(frontier, target_latency=request.latency_budget)
    schedule_lumi_residency(R*)          # pin resident experts in fastest tier
    schedule_sparse_kernels(S*, B*)      # rank-aware sparse kernels at assigned bitwidth
    emit_certificate(R*, S*, B*, mem, lat, acc, calibration_residuals)
```

**Why this design.** We chose to enumerate and Pareto-prune a discrete frontier over (resident expert set, sparsity pattern, bitwidth vector) rather than run three separate optimizers because the three levers share the same memory-capacity and bandwidth budget, so separate optimizers each assume the full budget and produce combinations that are individually optimal but jointly infeasible; the cost is combinatorial enumeration, which we bound by restricting candidate resident sets to top-8 experts by reuse frequency and candidate sparsity patterns to a 3-level grid, with branch-and-bound pruning using per-layer lower bounds on memory and latency. We chose a per-layer cost table computed once per model-device pair over re-measuring latency per request because the cost table is a reusable artifact that makes the frontier computable offline, accepting the cost that runtime cache-miss effects are approximated by a calibrated cache_miss_cost(R, S, B) term rather than measured online; the calibration sweep (Phase 1b) is what makes that approximation a measured residual rather than an unverified assumption. We chose a held-out calibration set to estimate accuracy_floor_estimate rather than trusting per-layer quantization error bounds because layer sensitivity is input-dependent (as DP-LLM observes), accepting the cost that the accuracy estimate is a sample-based quantile estimate rather than a worst-case bound. This differs from ESPA's LUMI caching, R-Sparse's rank-aware activation sparsity, and DP-LLM's dynamic precision assignment in that none of those works computes a joint feasibility frontier over all three levers against one device constraint set; an expert would not describe FACE as a variant of any of them because the output is a certificate over the joint space, not an improved instance of one lever.

**Why it measures what we claim.** The per-layer cost table entry T_l_calibrated(b, s) measures the layer's contribution to end-to-end latency because we assume the device's bandwidth and peak-ops model is additive across layers with no cross-layer overlap beyond the cache-miss term, and we measure the overlap_fraction per device in Phase 1b so the residual is bounded rather than assumed; this assumption fails when the runtime overlaps data movement with computation across layers (as ESPA's co-optimization does), in which case T_l reflects a serialized upper estimate of layer latency rather than the achieved overlapped latency, and the calibration residual reports the size of that gap. The frontier membership test mem <= device.total_capacity measures joint memory feasibility because we assume the resident expert set, active sparsity pattern, and bitwidth vector determine the peak simultaneous memory footprint; this assumption fails when expert cache eviction and reload overlap with active-layer execution, in which case the test reflects a conservative peak-footprint bound rather than the true instantaneous footprint, and cache_miss_cost(R, S, B) now accounts for the eviction traffic that sparsity and bitwidth change. The accuracy_floor_estimate measures the accuracy cost of a sparsity-precision configuration because we assume the held-out calibration set is representative of the request distribution; this assumption fails when requests shift away from the calibration distribution, in which case the estimate reflects calibration-set accuracy rather than deployed accuracy, and the 5th-percentile-over-clusters quantile reports the spread across input regimes rather than a single average.

## Contribution

['FACE, a device-conditioned feasibility certificate that computes a Pareto frontier over the joint space of resident expert sets, active rank/sparsity patterns, and per-layer bitwidths against one memory-capacity, bandwidth, and latency constraint set for a concrete consumer memory hierarchy.', 'A design principle showing that caching, sparsity, and precision levers interact through a shared memory-capacity and bandwidth budget, so joint feasibility must be certified before any single-lever efficiency claim can be trusted on a given device.', 'A reusable per-layer cost-table artifact and offline frontier computation procedure that makes joint feasibility certification tractable for consumer devices.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | On-device request trace from user workloads | Captures realistic latency budgets and accuracy floors |
| Dataset | 2 consumer devices (1 laptop, 1 phone) for calibration sweep | Grounds the cost model on real hardware |
| Primary metric | Certified-feasible request rate | Directly measures joint feasibility, not isolated speed |
| Secondary metric | Calibration residual (median and 95th-pct relative latency error) | Bounds the load-bearing additivity assumption |
| Baseline | ESPA-LUMI | Tests expert-caching-only feasibility claims |
| Baseline | R-Sparse | Tests activation-sparsity-only feasibility claims |
| Baseline | DP-LLM | Tests dynamic-precision-only feasibility claims |
| Ablation-of-ours | FACE without joint frontier | Isolates value of joint enumeration and pruning |
| Ablation-of-ours | FACE with static additive cost table (no Phase 1b calibration) | Isolates value of measured cost model |
| Ablation-of-ours | FACE with scalar accuracy estimate (no per-cluster quantile) | Isolates value of per-regime accuracy bound |

### Why this setup validates the claim

The central claim is that jointly enumerating resident experts, activation sparsity, and per-layer bitwidth against one device constraint set yields feasible operating points that separate optimizers miss. The on-device request trace supplies concrete latency budgets and accuracy floors, so feasibility can be checked per request rather than inferred from average speed. The two consumer devices (laptop and phone) are used for the Phase 1b calibration sweep: per-layer latency and memory footprint are measured across the 3-bitwidth x 3-sparsity grid under the actual overlapped execution schedule, the additive model is fit, and median and 95th-percentile relative residuals are reported per (b, s) cell; this directly tests the load-bearing assumption that the offline cost table predicts realized latency. ESPA-LUMI tests whether expert caching alone can satisfy the same budgets; R-Sparse tests sparsity alone; DP-LLM tests precision alone. The ablation without the joint frontier tests whether the gain comes from joint enumeration rather than from any single lever; the ablation with the static additive cost table tests whether the calibration sweep is what makes the certificate valid; the ablation with a scalar accuracy estimate tests whether the per-cluster quantile is what makes the accuracy floor a bound rather than a point estimate. Certified-feasible request rate is the right primary metric because it directly counts requests for which memory, latency, and accuracy constraints are simultaneously met, which is exactly the claim; a speed-only metric could reward configurations that violate memory or accuracy.

### Expected outcome and causal chain

**vs. ESPA-LUMI** — On a case where the request latency budget is tight and the resident expert set alone exceeds the fastest memory tier, ESPA-LUMI produces a cache-resident schedule that still misses the budget because it treats expert residency as the only adjustable lever and assumes the remaining layers run at fixed precision and dense activations. Our method instead selects a jointly feasible point that trades expert residency against sparsity and bitwidth, because the frontier enumerates all three levers under one capacity and bandwidth budget. We expect a noticeable gap in certified-feasible request rate on tight-budget requests, with parity on loose-budget requests where caching alone suffices.

**vs. R-Sparse** — On a case where activation sparsity at 50% reduces compute but the weight footprint still exceeds the target memory tier, R-Sparse produces a sparse kernel schedule that improves end-to-end latency yet fails the memory constraint, because it optimizes sparsity without jointly choosing bitwidth or expert residency. Our method instead picks a frontier point that lowers weight bytes via bitwidth while retaining enough sparsity for latency, because the feasibility test checks memory and latency simultaneously. We expect a clear gap on memory-constrained requests and near-parity on compute-bound requests where sparsity is the binding constraint.

**vs. DP-LLM** — On a case where per-layer precision is reassigned dynamically but the resident expert set and activation pattern remain fixed, DP-LLM produces a precision schedule that meets latency on average yet violates the accuracy floor on inputs where layer sensitivity shifts, because its runtime adaptation does not co-select sparsity or residency against the same constraint set. Our method instead selects a certified point from the joint frontier calibrated on held-out inputs, because accuracy is estimated as a 5th-percentile-over-8-clusters quantile for the combined sparsity-precision configuration. We expect a gap concentrated on requests whose input distribution shifts layer sensitivity, with parity on stable inputs.

**vs. FACE without joint frontier** — On a case where each lever is optimized independently against the full device budget, the ablation produces combinations that are individually optimal but jointly infeasible, because separate optimizers each assume the full capacity and bandwidth. Our method instead enumerates the joint space and Pareto-prunes, so we expect a gap in certified-feasible request rate concentrated on requests where at least two levers are simultaneously binding.

**vs. FACE with static additive cost table** — On a case where the runtime overlaps data movement with computation across layers, the static table's serialized upper bound rejects points that are actually feasible under overlap and certifies points whose true cost is dominated by eviction traffic, because cache_miss_cost is independent of S and B. Our calibrated model instead measures overlap_fraction and makes cache_miss_cost a function of (R, S, B), so we expect the calibrated model to have lower calibration residual and higher certified-feasible request rate on overlap-heavy workloads.

**vs. FACE with scalar accuracy estimate** — On a case where input distribution shifts layer sensitivity, the scalar average over the calibration set over-certifies points that fail the accuracy floor on shifted inputs, because a single scalar cannot capture per-regime spread. Our per-cluster 5th-percentile quantile instead reports the spread across 8 calibration clusters, so we expect fewer accuracy-floor violations on shifted requests at a small cost in certified-feasible request rate on stable requests.

### What would falsify this idea

If FACE's certified-feasible request rate gain is uniform across all request subsets rather than concentrated on the tight-budget, memory-constrained, and sensitivity-shifted subsets where the predicted failure modes occur, the joint-frontier mechanism is not the cause. If the ablation without joint enumeration matches FACE on those subsets, the central claim that joint feasibility enumeration is necessary is wrong; if the calibration residual exceeds the measured gap between FACE and the static-table ablation, the certificate is not a faithful predictor and the contribution reduces to a scheduling heuristic.

## References

1. ESPA: An Efficient and Secure Personal Assistant Powered by Trillion-Parameter Models on Consumer Devices
