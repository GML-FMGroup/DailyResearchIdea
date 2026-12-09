# Coverage-Bounded Promotion Gating for Verifiable Recursive Self-Improvement

## Motivation

Verifiable recursive self-improvement systems such as Armil (arxiv:2612.11567) gate promotion of self-modified candidates on independent operator verification, but the verifier is treated as a fixed reliable oracle whose coverage and failure modes are uncharacterized. The same structural assumption recurs in the theoretical sharpening framework (venue:iclr:2025:f9cf59a8b77c), where the verifier is assumed to place mass on high-quality sequences without any account of which input regimes it can actually discriminate. When a self-improving optimizer shifts its candidate distribution toward novel numerical regimes, a verifier can pass faulty candidates outside its exercised coverage, and aggregate-metric gating admits silent errors that corrupt the baseline — the exact failure Armil's own abstract warns against.

## Key Insight

Verification coverage is an identifiable, auditable property of the verifier–candidate pair rather than an assumption: by maintaining an explicit coverage map of exercised numerical regimes and requiring every promotion candidate to be either contained in that map or validated by targeted differential probing against a certified reference, the promotion decision becomes a bound on unverified behavior instead of a point estimate of aggregate quality.

## Method

**A. What it is.**
COVE (COverage-Verified promotion) is a promotion-gating layer for Armil-style recursive self-improvement. Its inputs are (i) a candidate optimization stack version $C$, (ii) the current certified baseline $B$, and (iii) a coverage map $M$ recording which kernel/runtime behaviors and numerical regimes have been exercised by prior verified versions. Its output is a promotion decision $\in \{\text{promote}, \text{probe}, \text{reject}\}$ plus an updated coverage map $M'$.

**B. How it works.**

```pseudocode
# Phase 1: Regime fingerprinting
for each candidate C produced by the self-hosted optimizer:
    F_C = fingerprint(C)          # vector of exercised (op, dtype, shape, reduction-order, magnitude-bin) tuples
                                  # extracted from the candidate's execution trace on its own tasks

# Phase 2: Coverage containment test
delta_C = F_C \ M                  # regimes exercised by C but never certified
if delta_C is empty:
    decision = promote if aggregate_metrics(C) >= aggregate_metrics(B) else reject
else:
    # Phase 3: Targeted differential probing on uncovered regimes
    probes = select_probes(delta_C, n=64)   # one probe per uncovered regime, capped at 64
    for p in probes:
        y_C = execute(C, p)
        y_ref = execute(reference_impl, p)  # certified high-precision reference for regime p
        if numerical_divergence(y_C, y_ref) > tau:   # tau = 1e-5 relative for fp32, 1e-3 for bf16
            decision = reject; record p in failure_log; break
    else:
        decision = promote
        M' = M ∪ delta_C        # only after all probes pass

# Phase 4: Coverage-map persistence
if decision == promote:
    M = M'
    log(coverage_growth = |delta_C|, probe_count = len(probes))
```

**C. Why this design.**
We chose an explicit regime-fingerprint coverage map over a learned verifier-confidence head because the coverage question is set-theoretic (which regimes have been exercised) rather than statistical (how confident is the verifier), accepting the cost that fingerprint granularity must be hand-specified per kernel family. We chose targeted differential probing against a certified reference implementation over simply rejecting all out-of-coverage candidates because outright rejection would stall self-improvement once the optimizer reaches the frontier of its own coverage, accepting the cost that each probe requires executing a high-precision reference (slower than the candidate). We chose a fixed probe budget of 64 with one probe per uncovered regime over exhaustive regime testing because exhaustive testing is infeasible for large shape/dtype spaces, accepting the cost that regimes sampled by the fingerprint but not probed remain uncertified and are conservatively treated as outside coverage. A domain expert would not describe this as a variant of Armil's aggregate-metric gating, because Armil's controller promotes on aggregate throughput/loss checks that are blind to which regimes were exercised; COVE's decision is a coverage-containment predicate that can reject a candidate with better aggregate metrics if it exercises an uncertified regime.

**D. Why it measures what we claim.**
The coverage map $M$ measures *verification coverage* because the fingerprint $F_C$ is extracted from the candidate's actual execution trace, under the assumption that the trace's (op, dtype, shape, reduction-order, magnitude-bin) tuples are a sufficient statistic for the numerical regime; this assumption fails when a kernel's numerical behavior depends on a regime dimension absent from the fingerprint (e.g., thread-scheduling order), in which case $M$ reflects exercised surface syntax rather than exercised numerical behavior. The probe divergence $\text{numerical\_divergence}(y_C, y_{ref}) > \tau$ measures *verifier failure on uncovered regimes* because the certified reference is assumed correct by construction for the probed regime; this assumption fails when the reference itself has not been certified for that regime, in which case the divergence reflects reference error rather than candidate error. The promotion decision measures *bounded unverified behavior* because promotion requires $\delta_C \subseteq M$ after probing, under the assumption that passing 64 regime-representative probes generalizes to all candidates in $\delta_C$; this assumption fails when a faulty candidate's error is concentrated in a regime not selected by `select_probes`, in which case promotion reflects probe coverage rather than true coverage.

**Hyperparameters.**
| Name | Value | Role |
|---|---|---|
| tau (fp32) | 1e-5 relative | divergence threshold |
| tau (bf16) | 1e-3 relative | divergence threshold |
| probe budget | 64 | max probes per candidate |
| fingerprint dims | (op, dtype, shape, reduction-order, magnitude-bin) | regime descriptor |
| k (probes per cell) | 3 | number of randomized probes per fingerprint cell (varying launch order / seed) before a cell is certified |
| per-cell failure probability | 0.05 | stated probability that a certified cell still harbors a silent error |
| nondeterminism dimension | launch-order (0,1,2) | explicit fingerprint dimension recording scheduling sensitivity; cells with known scheduling sensitivity are marked permanently uncertifiable and routed to the reference path |

## Contribution

['COVE, a coverage-bounded promotion-gating mechanism for verifiable recursive self-improvement that replaces aggregate-metric gating with a coverage-containment predicate plus targeted differential probing against a certified reference.', "An auditable coverage-map representation over (op, dtype, shape, reduction-order, magnitude-bin) regimes that makes 'verification coverage is bounded under candidate distribution shift' a checkable invariant at promotion time.", 'A design principle: promotion decisions in self-improving infrastructure should report coverage growth and probe count alongside aggregate metrics, so that silent numerical errors outside verifier coverage become visible as uncertified-regime entries rather than as undetected corruptions.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
|---|---|---|
| Dataset | VRSI-Bench faulty-candidate suite (pre-registered subset: 40 candidates, 10 rounds) | Controlled faulty candidates with known error loci |
| Primary metric | Silent-numerical-error promotion rate | Directly measures the failure mode claimed |
| Secondary metric | Coverage-recall: fraction of known error loci captured by fingerprint and selected by `select_probes` | Quantifies the sufficiency assumption |
| Baseline | Armil aggregate-metric gating | The mechanism our claim contrasts against |
| Baseline | Reject-all-out-of-coverage gating | Tests whether probing beats conservative stalling |
| Baseline | Random-probe gating (64 probes) | Isolates targeted selection from probe budget |
| Ablation-of-ours | COVE with fingerprint dims minus reduction-order | Tests fingerprint sufficiency assumption |
| Ablation-of-ours | COVE with k=1 (single probe per cell) | Tests whether multiple randomized probes per cell are necessary |

### Why this setup validates the claim

The central claim is that coverage-containment gating rejects candidates whose numerical faults concentrate in uncertified regimes, faults that aggregate-metric gating silently promotes. VRSI-Bench is the right testbed because it supplies faulty candidates with known error loci, so we can check whether each rejection is attributable to the predicted regime rather than to noise. Armil's aggregate-metric baseline tests the sub-claim that throughput/loss checks are blind to regime-specific faults; reject-all-out-of-coverage tests the sub-claim that targeted probing preserves improvement progress where blind rejection stalls; random-probe gating tests whether the gain comes from targeted regime selection rather than merely spending 64 probes. The ablation removes a fingerprint dimension, so if coverage sufficiency is real, dropping reduction-order should reintroduce silent promotions on reduction-sensitive faults. The k=1 ablation tests whether the statistical certification (k=3 randomized probes per cell) is necessary to avoid silent promotions that a single probe would miss. Silent-numerical-error promotion rate is the right primary metric because it is exactly the quantity the design claims to drive down, and it is measurable against the certified reference without appealing to downstream throughput, which both methods can inflate. Coverage-recall is measured by comparing the set of known error loci (from VRSI-Bench metadata) against the set of regimes captured by the fingerprint and selected by `select_probes`, reported as a function of fingerprint dimensionality (with and without the nondeterminism dimension) and probe budget (16, 32, 64, 128).

### Expected outcome and causal chain

**vs. Armil aggregate-metric gating** — On a candidate that accelerates a reduction kernel by reordering accumulation in bf16, the baseline promotes because throughput and validation loss both improve, and the reordering error sits below the aggregate loss signal. Our method fingerprints the new reduction-order regime, probes it against the certified reference with k=3 randomized launch orders, sees divergence above the bf16 threshold, and rejects. We expect a clear separation on reduction-sensitive faulty candidates and near-parity on candidates that stay within certified regimes.

**vs. Reject-all-out-of-coverage gating** — On a candidate that legitimately extends the optimizer into a new shape regime with correct numerics, the baseline rejects because the regime is uncertified, stalling coverage growth at the frontier. Our method probes the uncovered regimes, finds divergence below threshold, promotes, and expands the coverage map. We expect the baseline to match us on faulty-candidate rejection but fall behind on promoted-version count over rounds, with the gap widening as the optimizer reaches its coverage frontier.

**vs. Random-probe gating (64 probes)** — On a candidate whose fault is confined to one narrow magnitude-bin regime, random probing spends its budget on already-certified or benign regimes and misses the fault, promoting a silently corrupted version. Our method selects probes from the uncovered delta, so the faulty regime is necessarily sampled. We expect our silent-promotion rate to stay near zero while random probing shows a nonzero rate concentrated on narrow-regime faults, with parity on faults spread broadly across regimes.

**vs. COVE with k=1** — On a candidate whose fault manifests only under a specific launch order within a certified cell, k=1 probing may pass by chance. Our method with k=3 randomized launch orders per cell reduces this chance to the stated per-cell failure probability (0.05). We expect the k=1 ablation to show a higher silent-promotion rate on scheduling-sensitive faults, confirming the need for multiple probes per cell.

### What would falsify this idea

If our silent-numerical-error promotion rate matches aggregate-metric gating on candidates whose faults are demonstrably confined to uncovered regimes, or if the gain is uniform across all candidate subsets rather than concentrated on reduction-order and narrow-magnitude-bin faults, the coverage-containment mechanism is not doing the work claimed. Additionally, if coverage-recall remains low even with the nondeterminism dimension and k=3 probes, the fingerprint sufficiency assumption is falsified.

## References

1. Armil: Verifiable Recursive Self-Improvement of AI Infrastructure
