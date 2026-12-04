# Pareto-Consistency Diagnostics for Human-Referenced GUI Grounding Efficiency Metrics

## Motivation

H-GATE (Time to Ground, E4/E7) scalarizes accuracy and human-referenced latency into a single score, but the field has never established that this scalarization preserves the underlying accuracy-latency Pareto ordering; a model dominated on both axes can, in principle, receive a higher H-GATE score, invalidating the deployment decisions the metric is meant to support. This is a structural property of any weighted scalarization, not a flaw specific to one benchmark, and it recurs across every GUI-grounding efficiency metric that collapses a multi-objective frontier to a single number.

## Key Insight

A scalarization is only a valid efficiency summary if its induced ordering is monotone with respect to Pareto dominance on the empirical (accuracy, human-referenced latency) frontier, and this monotonicity can be tested exhaustively over the finite set of 87 inference configurations without assuming any parametric form.

## Method

**What it is.** Pareto-Consistency Diagnostic (PCD) is a post-hoc audit procedure that takes the full H-GATE evaluation matrix (5 benchmarks × 87 inference configurations × per-task accuracy and latency) and returns, for each benchmark and for the pooled matrix, a Pareto-consistency certificate: the count and identity of dominance violations, the fraction of the frontier that is H-GATE-orderable, and a rank-correlation between H-GATE ordering and Pareto-layer ordering. The audit is run under two dominance definitions — mean-based and distributional — so that averaging artifacts are separated from scalarization invalidity.

**Load-bearing assumption (stated explicitly).** PCD assumes that the per-task-averaged pair (mean accuracy, mean human-referenced latency efficiency) is a faithful proxy for the true Pareto dominance relation, so that dominance violations detected on these averages constitute genuine scalarization invalidity rather than averaging artifacts. This assumption is not verified a priori; it is tested by running the audit under both mean-based and distributional dominance and reporting both violation sets side by side. If the two sets diverge, the divergence is reported as an averaging artifact, not as scalarization invalidity.

**How it works.**

```pseudocode
Input: configs C = {c_1..c_87}, benchmarks B = {b_1..b_5}
       per-task accuracy a[c,b,t], latency l[c,b,t], human ref h[b,t]
       H-GATE weights w_acc, w_lat (as reported by E4)
Output: PCD report per benchmark and pooled, under both dominance definitions

Phase 1 — Reconstruct H-GATE scores
  for each c, b:
    H-GATE[c,b] = w_acc * mean_t a[c,b,t]
                + w_lat * mean_t f(l[c,b,t], h[b,t])   # f as in E4

Phase 2 — Build empirical Pareto frontier per benchmark, under two definitions
  # Definition A (mean-based, original):
  for each pair (c_i, c_j):
    dominates_mean(c_i, c_j) iff
        mean_t a[c_i,b,t] >= mean_t a[c_j,b,t]
    and mean_t f(l[c_i,b,t],h[b,t]) >= mean_t f(l[c_j,b,t],h[b,t])
    and at least one strict
  # Definition B (distributional, per-task paired):
  for each pair (c_i, c_j):
    dominates_dist(c_i, c_j) iff
        Q_0.5( a[c_i,b,t] - a[c_j,b,t] ) >= 0
    and Q_0.5( f(l[c_i,b,t],h[b,t]) - f(l[c_j,b,t],h[b,t]) ) >= 0
    and at least one strict
    # Q_0.5 = median over tasks; ties broken by requiring strict on >= 50% of tasks
  assign each c its Pareto layer L_A[c,b] and L_B[c,b] (non-dominated = layer 0)

Phase 3 — Dominance-violation audit, under both definitions
  for D in {mean, dist}:
    V_D[b] = { (c_i,c_j) : dominates_D(c_i,c_j) and H-GATE[c_i,b] < H-GATE[c_j,b] }
    violation_rate_D[b] = |V_D[b]| / |{(c_i,c_j): dominates_D(c_i,c_j)}|
  report V_mean[b], V_dist[b], and the symmetric difference V_mean[b] Δ V_dist[b]
  as the averaging-artifact set

Phase 4 — Monotonicity test, under both definitions
  for D in {mean, dist}:
    Spearman_rho_D[b] = rank_corr(H-GATE[c,b], -L_D[c,b])
    report rho_D with 10,000-task bootstrap CI (resample tasks, not configs)

Phase 5 — Weight-sensitivity sweep, under both definitions
  for w_lat in grid {0.0,0.1,...,1.0} with w_acc = 1 - w_lat:
    recompute Phase 3-4 for both D, record violation_rate_D[b](w_lat)
  report the weight interval over which violation_rate_D = 0 for each D
```

**Why this design.** We chose an exhaustive pairwise dominance audit over a parametric frontier fit (e.g., fitting a convex hull or a monotone curve) because the config set is finite and small (87), so enumeration is exact and requires no modeling assumption about the shape of the accuracy-latency trade-off, accepting the cost that the audit is O(|C|²·|B|) and does not extrapolate to unseen configs. We chose to report both the raw violation count and a bootstrap rank correlation rather than a single pass/fail flag because a single flag hides whether violations are concentrated in a few near-tied pairs (benign) or involve the top-ranked configs (deployment-critical), accepting the cost that the report is multi-number rather than a headline scalar. We chose to sweep the H-GATE weight w_lat rather than audit only the authors' reported weights because the violation set is a function of the scalarization, and the deployment-relevant question is whether *some* weight choice is Pareto-consistent, accepting the cost that the sweep produces a family of reports rather than one. We chose to run the audit under both mean-based and distributional dominance because the mean-based definition is the one H-GATE itself uses, while the distributional definition removes the unverified averaging equivalence; reporting both separates averaging artifacts from scalarization invalidity, accepting the cost that the certificate is doubled in size. This differs from prior efficiency-metric work such as H-GATE (E4/E7), which reports a single scalar without auditing its ordering; a domain expert would not describe PCD as a variant of H-GATE because PCD does not propose a new score — it interrogates the ordering induced by an existing score against the empirical frontier, which H-GATE never constructs.

**Why it measures what we claim.** The pairwise dominance relation `dominates_mean(c_i,c_j)` measures *Pareto dominance under mean aggregation* because it is defined directly on the two per-task-averaged axes (accuracy and human-referenced latency efficiency) with no scalarization; this assumption fails when per-task averaging masks heterogeneous trade-offs (a config that wins on average may lose on the time-sensitive subset), in which case the audit reflects average-case dominance rather than per-task dominance. The relation `dominates_dist(c_i,c_j)` measures *distributional Pareto dominance* because it requires the median per-task difference to be non-negative on both axes; this assumption fails when the per-task difference distribution is bimodal with a near-zero median, in which case the audit reflects median dominance rather than stochastic dominance. The violation set `V_D[b]` measures *scalarization invalidity under definition D* because an inversion of H-GATE ordering under dominance is exactly the condition under which the scalar score cannot be a monotone summary of the frontier; this assumption fails when the two configs are within task-level noise, in which case `V_D[b]` reflects sampling noise rather than genuine invalidity — hence the bootstrap CI. The symmetric difference `V_mean[b] Δ V_dist[b]` measures *averaging artifact* because it contains exactly the pairs whose dominance status changes when the aggregation is changed from mean to distributional; this assumption fails when the two definitions are not nested (neither implies the other), in which case the symmetric difference reflects definitional disagreement rather than a pure averaging effect. The Spearman correlation `rho_D` measures *ordering fidelity under definition D* because rank correlation between H-GATE and negative Pareto layer is zero exactly when H-GATE ordering is unrelated to frontier position; this assumption fails when the frontier has many layers with few configs each, in which case `rho_D` reflects layer granularity rather than ordering quality. The weight sweep measures *robustness of consistency to scalarization choice* because it recomputes the violation set across the full weight simplex; this assumption fails when the reported H-GATE weights are the only operationally relevant ones, in which case the sweep reflects hypothetical rather than deployed consistency.

## Contribution

['A Pareto-consistency diagnostic (PCD) that audits any accuracy-latency scalarization against the empirical Pareto frontier of a finite inference-configuration matrix, producing violation sets, rank-correlation with Pareto layers, and a weight-sensitivity interval.', 'An empirical characterization of whether H-GATE ordering is monotone with respect to Pareto dominance on the 87-configuration GUI grounding matrix, and identification of which configuration pairs (if any) are misordered.', 'A reusable audit protocol and reporting template for human-referenced efficiency metrics in GUI grounding, applicable to any future scalar metric that reuses the SS-E per-task human-time annotations.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | H-GATE matrix (5 benchmarks × 87 configs) | Full accuracy/latency matrix with human refs |
| Primary metric | Dominance-violation rate (mean-based and distributional) + Spearman rho (both) | Directly tests ordering validity, not score value; separates averaging artifacts from scalarization invalidity |
| Baseline | H-GATE scalar ordering (as reported) | The ordering PCD interrogates |
| Baseline | Top-accuracy-only ordering | Ignores latency, maximal dominance inversion |
| Baseline | Accuracy/latency lexicographic ordering | Common naive Pareto proxy |
| Ablation-of-ours | Pooled-matrix audit without bootstrap | Isolates noise-vs-genuine violation |
| Ablation-of-ours | Mean-based dominance only (no distributional variant) | Isolates averaging-artifact contribution |

### Why this setup validates the claim

The central claim is that H-GATE's scalar ordering is not guaranteed to be a monotone summary of the empirical accuracy-latency frontier, and that this failure is measurable, localized, and weight-dependent. The H-GATE matrix is the right dataset because it is the exact object the claim is about: it contains the per-task accuracy and human-referenced latency that both the score and the frontier are computed from, so the audit is an internal-consistency test rather than a cross-dataset extrapolation. The H-GATE scalar baseline tests whether the reported ordering itself contains dominance violations; the top-accuracy-only and lexicographic baselines test whether violations are an artifact of *any* scalarization or specific to H-GATE's weighting, which is what distinguishes a genuine critique from a generic one. The ablation (pooled audit without bootstrap) tests whether observed violations survive when task-level sampling noise is removed from the picture, so that a nonzero violation rate cannot be dismissed as resampling jitter. The ablation (mean-based dominance only) tests whether the violation set is an artifact of per-task averaging by comparing it to the distributional-dominance violation set; the symmetric difference is reported as the averaging-artifact set. Dominance-violation rate and Spearman rho are the right metrics because they are defined on the ordering relation itself — a score that is a valid monotone summary must yield zero violations and rho near one, so any deviation is a direct, falsifiable signal rather than a downstream performance proxy.

### Expected outcome and causal chain

**vs. H-GATE scalar ordering** — On a case where a high-accuracy config achieves its accuracy through extended reasoning and zooming at substantial latency cost while a slightly-lower-accuracy config grounds in near-human time, H-GATE's fixed weights can rank the slow config above the fast one even though the fast config dominates on both axes. Our method enumerates the pairwise dominance relation directly on the two per-task-averaged axes and flags this inversion as a violation. We expect a nonzero but small violation rate concentrated among near-tied configs, with rho high but strictly below one, and the violations shrinking to zero over a nontrivial interval of w_lat around the reported weight. Under distributional dominance, we expect the violation set to be a subset of the mean-based set, with the symmetric difference concentrated among configs whose per-task accuracy variance is high.

**vs. Top-accuracy-only ordering** — On a case where the most accurate config is the slowest on time-sensitive tasks, accuracy-only ordering places it first despite being dominated on the latency axis by faster configs with marginally lower accuracy. Because it ignores the second axis entirely, it produces a large violation set and low rho. Our method exposes this as the extreme end of the weight sweep: as w_lat approaches zero, violation rate rises sharply, showing that the consistency of H-GATE depends on latency being weighted at all. We expect a monotone violation-rate curve across the sweep, with the reported H-GATE weight sitting inside the consistent interval, and the curve under distributional dominance lying below the mean-based curve at all weights.

**vs. Accuracy/latency lexicographic ordering** — On a case where two configs are within task-level noise on accuracy but differ slightly on latency, lexicographic ordering declares a strict winner and manufactures dominance relations that are not robust. Our method's bootstrap over tasks reveals these as noise-driven rather than genuine, so the ablation without bootstrap will show inflated violations relative to the bootstrapped audit. We expect the bootstrapped violation rate to be noticeably lower than the un-bootstrapped rate on near-tied pairs, with the gap concentrated among configs whose per-task accuracy variance is high. The distributional-dominance audit is expected to show a smaller gap than the mean-based audit because the median per-task comparison is less sensitive to near-tied averages.

### What would falsify this idea

If the violation rate is zero at the reported H-GATE weights and rho is indistinguishable from one across all five benchmarks under both dominance definitions, then H-GATE's ordering is already Pareto-consistent and the central claim of scalarization invalidity is wrong. Likewise, if the symmetric difference between mean-based and distributional violation sets is large and uniformly distributed across near-tied and top-ranked configs, the diagnostic would be measuring averaging artifacts rather than deployment-critical ordering failure.

## References

1. Time to Ground: Can GUI Grounding Match Human Efficiency?
