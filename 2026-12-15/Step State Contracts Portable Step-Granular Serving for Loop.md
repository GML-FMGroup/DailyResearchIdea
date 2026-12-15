# Step State Contracts: Portable Step-Granular Serving for Looped and Non-Looped LLMs

## Motivation

LoopServe demonstrates that loop-step-granular scheduling can raise active-kernel GPU time to 77–90% across four LoopLMs, but its single host-owned Step State and declarative loop specification are validated only on that narrow model set, so the abstraction's semantic and capacity invariance across hardware, model sizes, and mixed looping/non-looping batches remains unproven. The root cause is structural: the Step State is a concrete host-owned object rather than a backend-neutral contract, so any extension to new accelerators or non-looping requests requires model- or device-specific patches that break the claimed generality of the Step Layer. This leaves the field unable to adopt step-granular scheduling as a general serving substrate, exactly as EPIC's position-independent KV reuse and Loquetier's multi-LoRA virtualization show that serving abstractions only scale when their invariants are made explicit and testable.

## Key Insight

If the Step State is specified as a portable contract with a machine-checkable per-step semantic invariant and an explicit KV translation relation, then semantic equivalence and capacity invariance become decidable properties of the contract rather than empirical claims tied to four models, so any conforming backend can be admitted before dispatch.

## Method

**What it is.** We introduce **StepPort**, a backend-abstracted step-granular serving substrate that takes a declarative loop specification (per-model loop body, depth policy, step-indexed KV policy) plus a backend capability descriptor (GPU/TPU/CPU, memory hierarchy, KV layout), and outputs a validated dispatch plan and a portable Step State contract instance that guarantees exact per-step semantics and capacity invariance across heterogeneous model sizes and mixed looping/non-looping request batches.

**Load-bearing assumption (stated explicitly).** StepPort assumes that a backend's declared capability descriptor and KV layout map faithfully determine actual execution semantics and effective memory capacity, so a static pre-dispatch invariant check plus a nominal capacity bound K can certify exact per-step semantics and mixed-batch admissibility without observing the backend's real kernel behavior. This assumption is load-bearing and is not assumed away: the contract is two-tier, so the static check is a precondition that must be discharged by backend-attested execution evidence (Phase 2b) and the nominal bound K is corrected by a runtime-calibrated effective-capacity term (Phase 4b). The assumption fails when kernel fusion or graph-level rewriting reorders or eliminates intermediate KV reads/writes across steps (e.g., FlashAttention-style fused attention kernels, CUDA-graph/torch.compile fusion in vLLM and TensorRT-LLM), or when runtime block fragmentation, preemption, and allocator state (PagedAttention/vLLM block manager) make effective KV capacity diverge from the nominal hierarchy model. Both failure modes are measured rather than assumed absent.

**How it works.**

```pseudocode
# Phase 1: Contract instantiation
input: loop_spec L, backend_desc B, model_meta M
state_contract C <- instantiate(L, B, M)
  # C fields: step_index, depth_policy, kv_layout_map,
  #           semantic_invariant_set I, capacity_model K
  # I is a finite set of machine-checkable predicates, one per
  #   (step s, layer l, KV read/write event) in L, e.g.:
  #   - KV_write(s, l) precedes KV_read(s+1, l) for all s
  #   - depth_policy(r) is monotone non-increasing in step index
  #   - loop-body weight tensor is shared across all steps
  # K = nominal_capacity(C.kv_layout_map, B.memory_hierarchy)

# Phase 2: Static invariant check (precondition, before any dispatch)
for inv in C.I:
    assert check_invariant(inv, L, B, M)
    # e.g. step-indexed KV read/write ordering,
    # depth-policy monotonicity, loop-body weight sharing

# Phase 2b: Backend-attested execution evidence (discharges Phase 2)
# Each backend emits a machine-checkable kernel-level read/write manifest
# (or a formally verified fusion whitelist) listing, per executed kernel,
# the (token, step, layer) KV coordinates read and written.
manifest <- backend.emit_rw_manifest(C, B)
for inv in C.I:
    assert check_invariant_against_manifest(inv, manifest)
    # detects fusion that reorders KV accesses across steps;
    # a manifest entry not covered by the whitelist fails the check

# Phase 3: Cross-backend KV translation adapter
adapter A <- build_kv_adapter(C.kv_layout_map, B.memory_hierarchy)
  # maps logical (token, step, layer) KV coordinates to
  # backend-physical addresses; zero-copy when layout matches,
  # explicit copy schedule otherwise

# Phase 4: Mixed-batch admission
for request r in batch:
    if r.is_looping:
        bind r to C with depth_policy(r)
    else:
        bind r to identity_step_contract(C)  # non-looping = depth 1
    assert capacity_bound(r, C.K) <= B.free_capacity

# Phase 4b: Runtime-calibrated effective capacity (per wave)
# K_eff is measured from the allocator's fragmentation/preemption state,
# not taken from the nominal hierarchy model.
K_eff <- calibrate_capacity(C.K, allocator_state(B))
  # allocator_state(B) = (free_blocks, largest_contiguous_run,
  #                       preemption_count, fragmentation_ratio)
  # K_eff = K * (1 - fragmentation_ratio) - reserved_preemption_slack
for request r in admitted_batch:
    assert capacity_bound(r, K_eff) <= B.free_capacity

# Phase 5: Step-granular dispatch
while requests remain:
    wave <- bucket_by_step_index(active_requests)
    for step in wave:
        execute_step(step, C, A)   # single-writer Step State
        verify_post_step(C, step)  # runtime invariant check
        # log actual KV read/write addresses for this step and compare
        # against the contract's declared step-indexed ordering
        trace <- log_kv_addresses(step)
        divergence_rate <- compare_ordering(trace, C.I)
```

**Why this design.** We chose a declarative contract with a static invariant checker over LoopServe's concrete host-owned Step State because the latter cannot express backend-specific KV layouts without patches, accepting the cost of an extra pre-dispatch validation pass. We chose a cross-backend KV translation adapter that is zero-copy when layouts match and an explicit copy schedule otherwise, rather than forcing a canonical KV layout on all backends, because TPU and CPU memory hierarchies differ structurally from GPU and a canonical layout would serialize capacity; the trade-off is that mismatched layouts incur copy overhead that must be amortized by bucketing. We chose to represent non-looping requests as depth-1 instances of the same contract rather than routing them to a separate scheduler, because a single contract surface eliminates the controller/router split that makes mixed-batch systems hard to verify; the cost is that non-looping requests pay a small invariant-check overhead. We chose to make the static check a precondition discharged by a backend-emitted read/write manifest and to correct K by a measured fragmentation term, rather than treating either as a proof, because kernel fusion and allocator fragmentation are the two places where declared and realized behavior diverge; the cost is one manifest emission per backend and one allocator-state read per wave. A domain expert would not describe StepPort as a variant of LoopServe's Step Layer: LoopServe validates a fixed host-owned state on four models, whereas StepPort makes the state a portable contract whose invariants are checked before dispatch, discharged by backend-attested execution evidence, and whose KV translation is an explicit, backend-parameterized relation.

**Why it measures what we claim.** The static invariant-check pass operationalizes *exact per-step semantics* because the invariant set I is derived directly from the loop specification's step-indexed KV read/write ordering, so a passing check means the backend executes the same logical step graph as the reference model; this assumption fails when a backend performs undocumented fusion that reorders KV reads across steps, in which case the check reflects the declared layout rather than actual execution — which is why Phase 2b validates I against the backend-emitted read/write manifest and Phase 5 logs actual KV addresses and reports the fraction of steps where declared and observed orderings diverge. The capacity bound K operationalizes *capacity invariance* because K is computed from the contract's logical KV footprint and the backend's declared memory hierarchy, so the admission test measures whether mixed looping/non-looping batches fit without eviction; this assumption fails when runtime fragmentation exceeds the declared hierarchy model, in which case the bound reflects nominal rather than effective capacity — which is why Phase 4b replaces K with K_eff calibrated from the allocator's free blocks, largest contiguous run, preemption count, and fragmentation ratio, and re-checks admission per wave. The post-step runtime verification operationalizes *semantic preservation under dispatch* because it re-checks the invariant after each wave, so a violation indicates a dispatch-level bug rather than a contract-level one; this assumption fails when the violation is masked by tolerance in the runtime check, in which case the metric reflects check granularity rather than true semantic drift.

## Contribution

["StepPort, a backend-abstracted step-granular serving substrate that replaces LoopServe's single host-owned Step State with a portable Step State contract comprising a declarative loop specification, a machine-checkable semantic invariant set, a capacity model, and a cross-backend KV translation adapter.", 'A conformance-testing suite that executes declarative loop specifications against heterogeneous model sizes, accelerators (GPU/TPU/CPU), and mixed looping/non-looping request batches, establishing semantic and capacity invariance as empirically verified contract properties rather than four-model demonstrations.', 'A design principle: step-granular serving abstractions become adoptable across hardware and workloads only when their state is specified as a contract with pre-dispatch invariant checking and an explicit KV translation relation.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | LoopLM mixed-batch traces (looping + non-looping requests) | Mixed batches exercise one contract surface |
| Dataset | Non-looped model requests (standard Llama) | Tests depth-1 identity contract path |
| Backend | GPU (reference layout) | Reference backend for parity check |
| Backend | CPU (non-GPU, different memory hierarchy) | Tests backend-parameterized KV translation |
| Primary metric | Capacity at fixed SLO | Measures capacity invariance under mixed batches |
| Secondary metric | Declared-vs-observed KV ordering divergence rate | Tests static-check assumption against real execution |
| Secondary metric | Effective vs nominal capacity gap under fragmentation | Tests nominal bound K against allocator state |
| Secondary metric | Backend-specific LOC to port StepPort vs LoopServe | Tests abstraction reduces integration cost |
| Baseline | Unmodified fixed-depth vLLM | Tests step-granular dispatch and mixed-batch admission |
| Baseline | LoopServe | Tests portability and backend-parameterized KV translation |
| Baseline | LoopServe with GPU-only canonical KV | Tests zero-copy versus explicit copy trade-off |
| Ablation-of-ours | StepPort without static invariant check | Isolates pre-dispatch validation contribution |
| Ablation-of-ours | StepPort without Phase 2b manifest check | Isolates backend-attested evidence contribution |
| Ablation-of-ours | StepPort with nominal K only (no K_eff) | Isolates fragmentation-calibrated capacity contribution |

### Why this setup validates the claim

The central claim is that StepPort's portable contract, static invariant check, backend-parameterized KV translation, and mixed-batch admission preserve exact per-step semantics while maintaining capacity across heterogeneous backends. The mixed-batch trace dataset is the right stress case because it forces looping and non-looping requests to share one scheduler and one Step State contract, which is exactly where controller/router splits and model-specific patches fail. Adding a non-looped model (standard Llama) and a non-GPU backend (CPU) directly tests the two axes of the portability claim: the depth-1 identity contract path and the backend-parameterized KV adapter. Unmodified fixed-depth vLLM tests whether step-granular dispatch and mixed-batch admission actually improve capacity over inter-token scheduling; LoopServe tests whether a portable contract and explicit KV translation adapter can match or exceed a concrete host-owned Step State; and the GPU-only canonical-KV variant tests whether backend-parameterized translation avoids the capacity serialization cost of forcing one layout. The declared-vs-observed KV ordering divergence rate and the effective-vs-nominal capacity gap are the two measurements that test the load-bearing assumption directly: if the static check certifies declared semantics but observed addresses diverge, or if K overstates effective capacity under fragmentation, the assumption is falsified rather than hidden. Capacity at fixed SLO is the right primary metric because the claim is about capacity invariance, not raw latency; a method that is fast but cannot admit mixed batches at the target SLO has not validated the claim. Backend-specific LOC quantifies the integration-cost claim that the abstraction is supposed to reduce.

### Expected outcome and causal chain

**vs. Unmodified fixed-depth vLLM** — On a mixed batch where looping requests have per-request depth and non-looping requests arrive concurrently, the baseline produces inter-token scheduling that treats each token as a black box, so step-indexed KV reads and depth changes are not coordinated and GPU time is lost to coupled control and memory bubbles. Our method instead buckets active requests by step index and binds non-looping requests to depth-1 contracts, so the same wave dispatch handles both without a controller split. We expect a clear capacity gain on mixed batches, concentrated where depth varies per request, with near-parity on fixed-depth uniform batches.

**vs. LoopServe** — On a backend whose KV layout differs structurally from the reference GPU layout (the CPU backend), the baseline produces model-specific patches or a fixed host-owned state that cannot express the backend's physical KV mapping without modification, so either capacity serializes or the port requires manual patching. Our method instead instantiates a portable contract and builds a KV adapter that is zero-copy when layouts match and uses an explicit copy schedule otherwise, so the same loop specification runs across backends. We expect parity on the reference GPU backend and a capacity advantage on the CPU backend, with the gap growing as layout mismatch increases, and we expect backend-specific LOC to be lower for StepPort than for LoopServe.

**vs. LoopServe with GPU-only canonical KV** — On the CPU backend with a different memory hierarchy, the baseline produces a canonical KV layout that forces copies or serializes capacity because the layout does not match the backend's physical hierarchy. Our method instead parameterizes the KV translation relation by the backend descriptor, so capacity is computed from the declared hierarchy and copies are scheduled only when layouts mismatch. We expect the baseline to lose capacity on the CPU backend while our method maintains capacity close to the backend's nominal bound, with the largest gap on backends whose hierarchy differs most from GPU.

**vs. StepPort without static invariant check** — Removing the pre-dispatch check means the contract is instantiated but never validated against the loop specification before dispatch, so a backend whose manifest reorders KV reads across steps is admitted silently. We expect the declared-vs-observed KV ordering divergence rate to rise and semantic violations to appear only in this ablation, isolating the static check as the mechanism that catches them before dispatch.

**vs. StepPort without Phase 2b manifest check** — Removing the backend-attested manifest check leaves the static check certifying the declared layout only, so undocumented fusion that reorders KV accesses is not detected. We expect the divergence rate to be nonzero on the GPU backend (where fused attention kernels are used) and near zero on the CPU backend, isolating the manifest check as the mechanism that discharges the load-bearing assumption.

**vs. StepPort with nominal K only** — Removing the fragmentation-calibrated K_eff means admission uses the nominal hierarchy bound, so batches are admitted that the allocator cannot actually hold. We expect the effective-vs-nominal capacity gap to be largest on the CPU backend and under high fragmentation, with preemption counts rising in this ablation, isolating K_eff as the mechanism that enforces mixed-batch admissibility.

### What would falsify this idea

If StepPort's capacity gain is uniform across all backends and batch compositions rather than concentrated on mixed looping/non-looping batches and mismatched-layout backends, then the predicted mechanism is not what produces the gain. Likewise, if removing the static invariant check, the Phase 2b manifest check, or the K_eff calibration produces no change in divergence rate, semantic violations, or preemption counts on any backend, then the corresponding component is not doing the work the claim assigns to it.

## References

1. LoopServe: Efficient Serving of Looped Language Models at Loop-Step Granularity
