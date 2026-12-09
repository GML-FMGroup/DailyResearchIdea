# Closure-Certified Promotion for Recursive Self-Improvement of AI Infrastructure

## Motivation

Across recursive self-improvement systems, promotion of a self-modification is decided by per-round scalar oracles — Armil gates on Aritheia operator verification plus aggregate throughput and replay-time metrics — so no invariant is preserved by the update operator across promoted versions. This is structural: a pointwise gate can certify each version in isolation while allowing silent numerical drift to accumulate in the inherited baseline, because the gate never relates version k to version k+1 as a composable step. The same per-round-oracle pattern recurs in self-improvement work that validates by outcome rather than by mechanism (e.g., SCoRe's reward-bonus RL and the sharpening framework's SFT/RLHF analysis both certify outputs, not the closure of the update operator).

## Key Insight

Promotion is membership in a versioned observational-equivalence class over a fixed kernel-level trace semantics, so the promotion controller enforces a compositional closure invariant that pointwise scalar gates cannot express and silent drift cannot survive.

## Method

**What it is.** *ClosureCert* is a promotion controller for Armil-style recursive self-improvement. Its inputs are the inherited baseline execution stack B_k (the last promoted version), a candidate stack C, and a fixed kernel-level trace semantics T (a deterministic instrumentation harness that records, per kernel launch, the exact FP operands, rounding mode, reduction order, and gradient tensors). Its output is a promotion decision together with a machine-checkable certificate record R_k that is chained to R_{k-1}, defining membership in an equivalence class [B_k]_T.

**Load-bearing assumption (stated explicitly).** ClosureCert assumes that bitwise (zero-ULP) trace equality on a *coverage-certified* probe set — not a fixed seed set — is a sound proxy for observational equivalence of the inherited execution stack on the declared kernel-contract domain, so that a candidate passing Phase 2/3 cannot introduce silent numerical drift on any kernel path the optimizer will later exercise. This assumption is load-bearing: if the probe set under-covers a kernel path (e.g., a rare reduction shape), `replay_ok` reflects probe coverage rather than true equivalence. To make the assumption testable rather than hidden, the probe set is generated from the kernel contract and the certificate records a machine-checkable coverage obligation (Phase 1a below); and zero-ULP equality is replaced by a per-reduction proven error-bound equivalence (Phase 2 below) so that legitimate FP reorderings are certified rather than forced into audited class splits.

**How it works.**

```pseudocode
# Fixed at system initialization; never modified by any candidate
T  = TraceSemantics(kernel_hooks, fp_env, reduction_order, grad_taps)
EQ = ErrorBoundEquivalence(per_reduction_bound)  # replaces zero-ULP; see Phase 2

function CERTIFY(B_k, C, R_{k-1}):
    # Phase 1a: coverage-certified probe generation from kernel contract
    # Enumerate symbolic shape/stride/reduction-order space of each kernel
    # in B_k's contract; synthesize adversarial rare-shape probes.
    probes, coverage_obligation = GenerateProbes(
        contract   = B_k.kernel_contract,
        shapes     = enumerate_shapes(max_rank=4, max_dim=4096),
        strides    = enumerate_strides(alignment=16),
        reductions = enumerate_reduction_orders(max_tree_depth=8),
        rare_shapes= synthesize_rare(reduction_axes in {1,3,7,13,31}),
        seed       = 0xC105E  # fixed, held out from optimizer
    )
    # coverage_obligation is a set of (kernel_id, shape_class, reduction_class)
    # triples that the probe set must cover; checked below.

    # Phase 1b: canonical trace extraction
    tr_B   = T.run(B_k, probes)
    tr_C   = T.run(C,   probes)

    # Phase 2: error-bound equivalence check (replaces zero-ULP)
    # For each reduction, bound = gamma_n * sum|operands|, where gamma_n =
    # n*u/(1-n*u), u = 2^-24 for fp32 (2^-53 for fp64), n = reduction length.
    # EQ(a,b) holds iff |a-b| <= bound for every element.
    replay_ok = all(EQ(tr_B.replay[i], tr_C.replay[i], bound=per_reduction_bound(i))
                    for i in probes)
    grad_ok   = all(EQ(tr_B.grad[i],   tr_C.grad[i],   bound=per_reduction_bound(i))
                    for i in probes)
    coverage_ok = coverage_obligation <= observed_coverage(tr_C)
    if not coverage_ok:
        return REJECT(reason=coverage_gap, witness=missing_triple)
    if not (replay_ok and grad_ok):
        return REJECT(reason=trace_mismatch, witness=first_mismatch)

    # Phase 3: closure rule — candidate must also be equivalent to the
    # inherited class representative, not merely to its immediate parent
    class_ok = EQ(tr_C, R_{k-1}.class_representative_trace,
                  bound=per_reduction_bound)
    if not class_ok:
        return REJECT(reason=class_break)

    # Phase 4: emit proof-carrying record chained by hash
    R_k = Certificate(
        class_id          = hash(R_{k-1}.class_id, T.version),
        parent_hash       = hash(R_{k-1}),
        trace_digest      = hash(tr_C),
        probe_suite       = probes.id,
        coverage_obligation = coverage_obligation,
        error_bound       = per_reduction_bound,
    )
    return PROMOTE(C, R_k)
```

A candidate that fails Phase 2 may still be promotable via a *declared class split*: the optimizer must submit a new trace semantics T' and a witness trace pair demonstrating that the divergence is semantically justified (e.g., a documented precision/throughput tradeoff), which resets the class representative and is recorded as a class-split event in the chain. The class-split audit procedure is fixed: (i) the witness pair must be a (B_k, C) trace pair on a probe set that satisfies the same coverage obligation as Phase 1a; (ii) T' must be a deterministic instrumentation harness that records the same fields as T (FP operands, rounding mode, reduction order, gradient tensors) and must itself pass a self-certification run on B_k (T'.run(B_k, probes) must be bitwise identical to T.run(B_k, probes)); (iii) the split is recorded as a class-split event with T' hash, witness pair hash, and coverage obligation, and is audited by the same controller that runs Phase 4 — no human sign-off is required, so the escape hatch is mechanistic rather than human-audited.

**Why this design.** We chose a *fixed, system-level trace semantics T* over a per-candidate configurable verifier because a configurable verifier lets the candidate weaken its own test, which is exactly the failure mode Armil's aggregate-metric gate already exhibits; the cost is that T cannot adapt to genuinely new kernel families, which is why class splits are an explicit, audited escape hatch rather than an automatic one. We chose a *chained hash certificate* over a stateless pass/fail flag because the closure rule requires relating version k to version k+1, and a hash chain makes the relation tamper-evident without storing full traces; the cost is that any certificate corruption forces re-verification from the last intact chain node. We chose *error-bound equivalence* over zero-ULP equality because zero-ULP is non-compositional under legitimate FP reorderings (floating-point addition is non-associative), so a zero-ULP closure invariant is either trivially preserved (no change allowed) or broken by any real optimization; the per-reduction bound gamma_n * sum|operands| certifies legitimate reorderings while still rejecting drift beyond the proven bound. The cost is that the bound must be computed per reduction, which is a fixed, auditable computation. We chose a *coverage-certified probe generator* over a fixed seed set because a fixed seed set makes `replay_ok` reflect probe coverage rather than true equivalence; the coverage obligation is a machine-checkable set of (kernel_id, shape_class, reduction_class) triples that the probe set must cover, and a candidate that diverges only on an uncovered rare reduction shape is caught by the coverage_gap rejection rather than silently admitted. A domain expert would not describe ClosureCert as a variant of Armil, SCoRe, or the sharpening framework: Armil's Aritheia verifies a candidate against operator-level contracts per round, SCoRe optimizes a reward bonus over self-correction traces, and sharpening analyzes SFT/RLHF mass-placement — none of these defines a compositional closure invariant relating successive promoted versions, which is the load-bearing mechanism here.

**Why it measures what we claim.** `replay_ok` measures *observational equivalence of the inherited baseline* because the trace semantics T records the exact FP operands and reduction order and EQ uses a per-reduction error bound gamma_n * sum|operands|, under the assumption that error-bound equality on the coverage-certified probe set implies behavioral equivalence on any input drawn from the declared kernel-contract domain; this assumption fails when the probe generator's coverage obligation omits a kernel path (e.g., a reduction shape outside the enumerated max_rank=4 or max_dim=4096), in which case `replay_ok` reflects the coverage obligation rather than true equivalence — which is why Phase 1a emits coverage_ok as a separate rejection reason. `grad_ok` measures *training-side closure* because gradient tensors are tapped at the same points Armil's training checks use and compared under the same per-reduction bound, under the assumption that matching gradients on the coverage-certified probe set implies matching the optimizer's update direction; this fails when the candidate changes only the backward-pass scheduling, in which case `grad_ok` reflects forward-graph equivalence. `class_ok` measures *compositional closure across promoted versions* because the class representative trace is the inherited baseline's canonical trace and is compared under the same error bound, under the assumption that the hash chain is intact and the representative was itself certified; this fails after an unrecorded class split, in which case `class_ok` reflects the last audited representative rather than the true baseline. `coverage_ok` measures *probe-suite adequacy* because the coverage obligation is a machine-checkable set of (kernel_id, shape_class, reduction_class) triples derived from the kernel contract, under the assumption that the enumerated shape/stride/reduction-order space covers the kernel-contract domain; this fails when a candidate exercises a kernel path outside the enumeration, in which case `coverage_ok` reflects the enumeration bounds rather than contract coverage.

## Contribution

["A promotion controller (ClosureCert) that replaces Armil's pointwise aggregate-metric gate with a versioned observational-equivalence certificate chained across promoted versions, making promotion a membership test in a closed equivalence class over a fixed kernel-level trace semantics.", 'A closure rule and audited class-split protocol that let the optimizer propose semantically justified divergence from the inherited class while keeping the certificate chain tamper-evident, resolving the tension between strict bitwise equivalence and legitimate precision/throughput tradeoffs.', 'A frozen probe-suite and trace-digest certificate format that makes silent numerical drift a detectable, attributable event with a witness trace, rather than an aggregate-metric anomaly.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | VRSI-Bench faulty-candidate suite | Controlled silent-numerical-error candidates with known ground truth |
| Dataset (reduced) | Single-GPU synthetic faulty-candidate generator (2-GPU max) | Runnable within timeline; defers eight-GPU reproduction |
| Primary metric | Silent-error admission rate per promoted round | Directly measures the gate's core failure mode |
| Secondary metric | Probe-coverage false-admission rate (withheld-path stress test) | Quantifies the load-bearing assumption's failure mode |
| Baseline | Armil aggregate-metric gate | Tests whether trace closure beats scalar thresholds |
| Baseline | Aritheia operator-contract verification | Tests whether compositional chaining adds over per-round checks |
| Baseline | Tolerance-band trace equivalence | Tests whether error-bound closure is doing the work |
| Ablation-of-ours | ClosureCert without Phase 3 class rule | Isolates the compositional closure claim |
| Ablation-of-ours | ClosureCert with fixed seed probe set (no Phase 1a coverage) | Isolates the coverage-certified probe generator |

### Why this setup validates the claim

The central claim is that a compositional closure invariant over chained, error-bound trace certificates blocks silent numerical corruption that scalar gates admit. VRSI-Bench is the right dataset because it supplies controlled faulty candidates whose divergence is real but aggregate-invisible — exactly the regime where the mechanism gap between baselines and our method should manifest. The Armil aggregate-metric baseline tests the sub-claim that scalar gating is insufficient; Aritheia tests whether per-round operator contracts, without chaining, already suffice; the tolerance-band baseline tests whether error-bound strictness rather than chaining is load-bearing. The no-Phase-3 ablation is decisive: if removing the closure rule does not raise silent-error admission, then compositional chaining is not the causal mechanism and the idea collapses to per-round verification. The fixed-seed-probe ablation is decisive for the load-bearing assumption: if removing the coverage-certified probe generator does not raise silent-error admission, then probe coverage is not the mechanism and the certificate inherits probe coverage rather than contract equivalence. The probe-coverage stress test deliberately withholds one kernel path (a rare reduction shape, e.g., reduction_axis=13) from the probe set and measures the resulting false-admission rate, directly quantifying the failure mode the load-bearing assumption names. Silent-error admission rate is the correct primary metric because it is the outcome Armil's own framing identifies as the failure mode, and it is binary-diagnostic rather than a noisy performance scalar. The reduced single-GPU synthetic generator makes the core closure-vs-pointwise comparison runnable within the timeline, with full eight-GPU reproduction deferred to a follow-up.

### Expected outcome and causal chain

**vs. Armil aggregate-metric gate** — On a candidate that introduces a rare-shape reduction reorder, the baseline promotes it because aggregate throughput and loss stay within tolerance, silently corrupting the baseline for later rounds. Our method instead rejects at Phase 2 with an error-bound replay witness, because the coverage-certified probe generator includes that reduction shape and the per-reduction bound catches the divergence. We expect a marked gap in silent-error admission concentrated on the faulty-candidate subset, with near-parity on clean candidates.

**vs. Aritheia operator-contract verification** — On a candidate that passes each operator's local contract but drifts the inherited class representative across two successive promotions, the baseline accepts both rounds because it never relates version k to k+1. Our method instead fails Phase 3, because the chained class representative exposes the cumulative drift. We expect the gap to appear specifically on multi-round drift sequences, not on single-round faults, since Aritheia is sound per round.

**vs. Tolerance-band trace equivalence** — On a candidate that shifts a reduction order within a plausible ULP band, the baseline admits it because the scalar tolerance swallows the divergence, reintroducing the threshold failure under a new name. Our method instead rejects unless the optimizer files an audited class split with a witness pair. We expect the tolerance baseline to admit a small but nonzero set of order-shift faults that our method cleanly rejects, with the gap shrinking to zero once class splits are declared.

**vs. ClosureCert with fixed seed probe set (no Phase 1a coverage)** — On a candidate that diverges only on a rare reduction shape outside the fixed seed set, the fixed-seed variant admits it because `replay_ok` reflects probe coverage rather than contract equivalence. Our method instead rejects at Phase 1a with a coverage_gap witness. We expect the fixed-seed variant to show a nonzero silent-error admission rate on the withheld-path subset, and our method to show zero, with the gap concentrated on the withheld-path subset and near-parity on covered paths.

### What would falsify this idea

If the no-Phase-3 ablation shows silent-error admission indistinguishable from full ClosureCert, then compositional chaining is not the causal mechanism and the idea reduces to per-round verification. Likewise, if the fixed-seed-probe ablation shows silent-error admission indistinguishable from full ClosureCert on the withheld-path subset, then the coverage-certified probe generator is not the mechanism and the load-bearing assumption is unsupported.

## References

1. Armil: Verifiable Recursive Self-Improvement of AI Infrastructure
