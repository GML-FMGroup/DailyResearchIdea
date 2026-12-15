# Admission Control for Transfer-Closed RAM-Centric LLM Training

## Motivation

RAM-centric training engines such as NexTron keep persistent model state in host RAM and overlap host-to-device movement with GPU execution, but their reported overlap and MFU are empirical outcomes of a particular configuration, not a structural property of the runtime. The root cause is that host RAM bandwidth, PCIe/NVLink transfer cost, and GPU compute are treated as independent elastic resources, so a configuration can be admitted whose per-step transfer volume exceeds the overlap window and silently degrades to a bandwidth-bound regime. This failure recurs across RAM-offloaded and checkpointed training systems because no runtime enforces a transfer-compute overlap condition as a closed resource invariant before execution.

## Key Insight

A RAM-centric training step is throughput-closed exactly when the per-step host-to-device transfer volume is bounded by the GPU compute window minus the residual transfer that cannot be hidden, and this condition can be checked from declared model, batch, and context dimensions before any GPU time is spent.

## Method

**What it is.** Transfer-Closed Admission Control (TCAC) is a runtime admission layer for RAM-centric LLM training engines. Its inputs are a declared training configuration (model parameter count and layer structure, micro-batch size, sequence length, optimizer state precision, and the target GPU count) plus measured host-RAM read bandwidth, PCIe/NVLink link bandwidth, and per-layer GPU compute time. Its outputs are an admission decision (ADMIT or REJECT with the binding resource), a double-buffer schedule that satisfies the overlap condition, and a per-configuration throughput-closure certificate recording the slack between transfer time and compute time.

**Load-bearing assumption (stated explicitly).** TCAC assumes that per-layer host-to-device transfer time and per-layer GPU compute time are additive, independently measurable quantities that can be summed into a single overlap window, so that non-negative slack (`safety_margin * sum(t_compute) - sum(t_transfer)`) is equivalent to actual hiding of host-to-device movement. This assumption fails when link bandwidth is shared with co-tenant traffic, when host-RAM read latency spikes, or when recomputation/checkpointing adds transfers not counted in `V[l]`; in those cases the certificate reflects nominal rather than achieved overlap. TCAC therefore treats the certificate as a bound with an explicit uncertainty interval, not a nominal equality, and calibrates its per-layer timing terms against achieved overlap on the target topology before admitting.

**How it works.**

```pseudocode
# Inputs:
#   cfg: {layers L, params_per_layer P, micro_batch B, seq_len S,
#         opt_state_bytes O, dtype_bytes d, gpus G,
#         recompute_factor rho (default 1.0; >1 when activation checkpointing is on)}
#   hw:  {ram_bw R, link_bw C, gpu_compute_per_layer T_c[1..L],
#         overlap_efficiency eta (calibrated, default 0.85),
#         eta_ci (95% bootstrap interval half-width, default 0.05)}
#   policy: {buffer_slots=2, safety_margin=0.85, calibration_models=3}

# Phase 0: calibration of per-layer timing terms (run once per hardware generation)
#   For each of calibration_models (>=3 of the 14 target models):
#     - microbenchmark isolated per-layer GPU compute on H100: T_c[l] = median of 20 runs,
#       record variance; use median as T_c[l] and 95th percentile as T_c_hi[l]
#     - measure per-layer host->device transfer time with a 2-slot double buffer on the
#       target topology (8-224 H100s) under idle link: t_transfer_meas[l]
#     - measure achieved overlap fraction eta_meas = (t_compute_serial - t_step_measured) /
#       t_transfer_serial; set eta = median(eta_meas) across calibration models,
#       eta_ci = 95% bootstrap half-width over the 20 runs per layer
#   Derive V_act[l] from actual tensor shapes of the target model (hidden[l], B, S, d)
#   rather than a placeholder hidden dimension.

# Phase 1: per-layer transfer volume (bytes moved host RAM -> GPU HBM)
for l in 1..L:
    V_state[l] = P[l] * d * (1 + O)                    # weights + optimizer state
    V_act[l]   = B * S * d * hidden[l] * rho           # activation working set incl. recompute
    V[l]       = V_state[l] + V_act[l]

# Phase 2: closed-resource timing model (contention-adjusted)
t_transfer[l] = V[l] / min(R, C) / eta               # eta discounts nominal link bandwidth
                                                     # to calibrated achieved overlap
t_compute[l]  = T_c[l] * (B * S) / ref_tokens        # scaled GPU compute window

# Phase 3: overlap feasibility with double-buffered prefetch
transfer_window = sum(t_compute[l] for l in 1..L) - t_compute[1]
required_transfer = sum(t_transfer[l] for l in 1..L) - t_transfer[1]
slack = policy.safety_margin * transfer_window - required_transfer
slack_lo = slack - eta_ci * required_transfer        # lower bound of uncertainty interval
slack_hi = slack + eta_ci * required_transfer

# Phase 4: admission decision and certificate
if slack_lo >= 0:
    decision = ADMIT
    certificate = {"slack_bytes": slack_lo * min(R, C) * eta,
                   "slack_interval_bytes": [slack_lo * min(R, C) * eta,
                                            slack_hi * min(R, C) * eta],
                   "binding_resource": argmax(t_transfer, t_compute),
                   "eta_used": eta, "eta_ci": eta_ci,
                   "schedule": double_buffer_prefetch(layers=1..L,
                                                    slots=policy.buffer_slots)}
else:
    decision = REJECT
    certificate = {"deficit_bytes": -slack_lo * min(R, C) * eta,
                   "binding_resource": "host_ram" if R < C else "interconnect",
                   "suggested_fix": reduce(B) or reduce(S) or increase(G)}
return decision, certificate
```

**Why this design.** We chose an analytic closed-resource timing model over a learned or profiled throughput predictor because the admission decision must be inspectable and reproducible from declared dimensions, accepting the cost that the model ignores transient contention and must be recalibrated per hardware generation. We chose a double-buffered prefetch schedule with a fixed two-slot buffer over deeper pipelining because two slots are sufficient to hide one layer's transfer behind the previous layer's compute while keeping HBM working-set growth bounded, accepting the cost that very short compute windows cannot be hidden at any buffer depth. We chose a conservative safety margin (0.85) over an exact equality check because measured link bandwidth varies with topology and co-tenant traffic, accepting the cost that some marginally feasible configurations are rejected. We chose to calibrate `eta` and `T_c[l]` on at least 3 of the 14 target models rather than trust nominal bandwidth because the load-bearing additivity assumption is only as good as the measured overlap it is anchored to, accepting the cost of a one-time calibration run per hardware generation. This differs from NexTron's generic overlap claim: NexTron reports that its runtime overlaps data movement with GPU execution and achieves high MFU on specific runs, whereas TCAC makes overlap a checked precondition of admission rather than an observed outcome, so a domain expert would not describe it as a variant of NexTron's scheduler.

**Why this measures what we claim.** The computed quantity `slack = safety_margin * transfer_window - required_transfer` measures transfer-compute closure because the assumption that per-layer transfer and compute are serializable into a single overlap window makes non-negative slack equivalent to full hiding of host-to-device movement; this assumption fails when link bandwidth is shared with other tenants or when host RAM read latency spikes, in which case the metric reflects nominal rather than achieved overlap and the certificate overstates closure. The quantity `binding_resource = argmax(t_transfer, t_compute)` measures whether the configuration is bandwidth-bound or compute-bound because the assumption that the slower of the two resources sets step time makes the argmax equivalent to the bottleneck; this assumption fails when transfer and compute are partially overlapped rather than fully serialized, in which case it reflects the dominant nominal cost rather than the realized critical path. The quantity `V[l] = V_state[l] + V_act[l]` measures per-layer host-to-device movement because the assumption that persistent state and activation working set are the only tensors crossing the link makes the sum equivalent to actual transfer volume; this assumption fails when recomputation or checkpointing adds extra transfers, in which case it undercounts movement — which is why `rho` is included and calibrated. The quantity `eta` measures the fraction of nominal link bandwidth actually realized as overlap because the assumption that achieved overlap is stable across configurations on the same topology makes a single calibrated scalar transferable; this assumption fails when co-tenant traffic varies, in which case `eta_ci` widens the certificate interval and the admission decision becomes conservative rather than exact.

## Contribution

(1) Transfer-Closed Admission Control (TCAC), a runtime admission layer that models host RAM bandwidth, interconnect bandwidth, and GPU compute as a closed resource system and emits a per-configuration throughput-closure certificate with a binding-resource diagnosis. (2) A double-buffered state-prefetch schedule whose feasibility is checked against an explicit transfer-compute overlap condition before execution, turning overlap from an empirical claim into an admission precondition. (3) A configuration-admission procedure that flags bandwidth-bound configurations and suggests the binding dimension to reduce, providing an operating-envelope map for RAM-centric training.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | 14 open dense and MoE models (4B–2.8T), H100 8–224 GPUs | Matches NexTron scale and hardware regime |
| Calibration tier | 3 of the 14 models (e.g., 4B, 13B, 70B) on 8 H100s, 20 runs/layer | Grounds `T_c[l]` and `eta` empirically |
| Scaled-down validation tier | 370M–2.7B models on 8 H100s (Patch-Level Training scale) | Full overlap-feasibility measurement at feasible cost |
| Spot-check tier | 2.8T/224-GPU Kimi-K3.1-Pro configuration, 1–2 runs | Confirms certificate at frontier scale |
| Primary metric | Admission-decision accuracy against measured overlap feasibility | Directly tests closure certificate, not raw throughput |
| Secondary metric | Certificate calibration error: |predicted slack − measured slack| / measured slack | Tests whether slack is a bound, not nominal |
| Secondary metric | GPU-hour savings from rejected runs across configuration sweep | Quantifies significance of admission decisions |
| Baseline | NexTron overlap runtime | Tests whether generic overlap claim suffices |
| Baseline | Megatron Bridge / Megatron Core | Tests nominal-vs-achieved overlap gap |
| Baseline | Static capacity-only admission | Tests need for per-layer transfer-compute timing |
| Baseline | Checkpointed ZeRO-Offload-style runtime | Tests transfer across a second RAM-centric system |
| Ablation-of-ours | TCAC without safety margin (exact equality check) | Isolates margin's role in false-admit rejection |
| Ablation-of-ours | TCAC with `rho=1.0` (no recomputation volume) | Isolates recomputation undercount |
| Ablation-of-ours | TCAC with `eta=1.0` (no calibration) | Isolates calibration's role in nominal-vs-achieved gap |

### Why this setup validates the claim

The central claim is that transfer-compute closure can be decided analytically before a run, and that the resulting certificate predicts which configurations will achieve hidden host-to-device movement. The dataset of dense and MoE models from 4B to 2.8T on H100s is the regime where NexTron reports overlap and high MFU, so it is exactly where a generic overlap claim and a checked precondition should diverge. The primary metric—agreement between TCAC's ADMIT/REJECT decision and measured overlap feasibility on the same configuration—tests the certificate's predictive content rather than raw speed. The calibration tier (3 models, 20 runs per layer) grounds `T_c[l]` and `eta` in measured per-layer times with variance, so the certificate is a calibrated bound rather than a nominal equality; the scaled-down 370M–2.7B tier provides full overlap-feasibility measurements at feasible cost, while the 2.8T/224-GPU configuration is a spot check rather than primary evidence. NexTron's runtime tests whether an observed overlap claim can substitute for an admission check; Megatron Bridge and Megatron Core expose the nominal-versus-achieved gap when transfer and compute are only partially serialized; the ZeRO-Offload-style baseline tests whether the certificate transfers to a second RAM-centric system; static capacity-only admission tests whether per-layer timing adds information beyond total memory fit. The no-margin, no-recompute, and no-calibration ablations isolate whether the 0.85 safety factor, the `rho` term, and the `eta` calibration are doing real work or merely rejecting feasible configurations.

### Expected outcome and causal chain

**vs. NexTron overlap runtime** — On a configuration where host-RAM read bandwidth is the binding resource and per-layer compute windows are short, NexTron still launches the run and reports overlap as an observed runtime property, so it produces high MFU on some runs but no advance signal that a neighboring configuration will stall. Our method instead computes per-layer transfer volume and the closed-resource slack before launch, because it treats overlap as a checked precondition rather than an outcome, so we expect TCAC to reject the binding-resource cases that NexTron runs and to show a concentrated gap on RAM-bound configurations with parity on compute-bound ones.

**vs. Megatron Bridge / Megatron Core** — On a case where link bandwidth is shared with co-tenant traffic or host-RAM read latency spikes, the baseline produces nominal overlap that degrades into partially serialized transfer, because its scheduling assumes the slower resource sets step time without checking the transfer window. Our method instead flags the configuration as marginal through the safety margin, the calibrated `eta`, and the binding-resource argmax, because it compares required transfer against the compute window explicitly, so we expect TCAC's certificate to predict the degraded-overlap subset while agreeing with the baselines on clean, isolated runs.

**vs. Static capacity-only admission** — On a case where total model state fits in HBM but per-layer transfer volume exceeds the compute window, the baseline admits the configuration because it checks only capacity fit, producing a run that fits in memory yet cannot hide movement. Our method instead rejects it because slack is negative under the per-layer timing model, so we expect the static baseline to false-admit a distinct subset of bandwidth-bound configurations that TCAC correctly rejects, with both agreeing on capacity-infeasible cases.

**vs. Checkpointed ZeRO-Offload-style runtime** — On a configuration with activation checkpointing enabled, the baseline adds recomputation transfers that are not visible to a nominal transfer model, so its achieved overlap falls below its nominal overlap. Our method instead includes `rho` in `V[l]` and calibrates `eta` on the target topology, so we expect TCAC's certificate to track the measured overlap on the checkpointed baseline and to show lower calibration error than the `rho=1.0` ablation.

### What would falsify this idea

If TCAC's admission decisions show no concentration of disagreement with the baselines on RAM-bound and short-compute-window configurations—that is, if its rejections are uniform across binding-resource subsets rather than concentrated where the predicted transfer-compute closure failure occurs—then the certificate is not measuring closure and the central claim is wrong. Additionally, if the certificate's calibration error against measured overlap exceeds the reported `eta_ci` interval on the scaled-down validation tier, then the calibrated bound is not a valid bound and the admission decision is not trustworthy.

## References

1. NexTron: Next-Generation Training Engine for Frontier Models
