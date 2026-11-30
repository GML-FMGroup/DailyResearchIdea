# Monotone-Consistency Gated Recursive Self-Improvement with Variance-Reduced ReKey Edits

## Motivation

Recursive self-improvement methods such as BaseRSI (arxiv:2611.24578) internalize harness gains into model weights round after round using self-generated supervision, but they assume each round's edit is beneficial and never verify that capability persists or compounds across rounds. Because the supervision signal is the model's own activation difference, drift and saturation can accumulate silently: a round that degrades a capability is indistinguishable from one that improves it without an external acceptance test. This structural gap — no per-round invariant that capability is non-decreasing — recurs across self-improvement loops that rely on self-generated supervision, including self-correction training (SCoRe, venue:iclr:2025:838673ec7269) and self-improvement via sharpening (venue:iclr:2025:f9cf59a8b77c), where validity of self-generated signal is assumed rather than checked.

## Key Insight

A fixed, disjoint capability suite evaluated after every ReKey round yields an estimated capability trajectory whose monotone-consistency within a tolerance band can be enforced by rollback, converting the previously unverified self-supervision loop into an explicit acceptance test that bounds drift and saturation.

## Method

**What it is.** We introduce LATCH (Ledger-Accepted Trajectory with Consistent Harnessing), a wrapper around BaseRSI's ReKey edit rounds. Inputs: a base vision-language model M_0, a harness H (fixed across all rounds), a fixed disjoint capability suite S = {(task_i, metric_i)}_{i=1..N} with N=5 tasks not used in harness construction, tolerance band τ (set per task as τ_i = z·σ_i, see calibration below), and round budget R=10. Output: a sequence of accepted models M_1,...,M_R and a capability ledger L recording per-round suite estimates (with confidence intervals) and accept/rollback decisions.

**Load-bearing assumption (stated explicitly).** LATCH assumes that per-task metric noise σ_i on the fixed suite S is smaller than the tolerance τ_i, so that the monotone-consistency test measures genuine capability drift rather than evaluation noise. This assumption fails when suite tasks are few or high-variance (σ_i ≥ τ_i), in which case the gate accepts noise-driven edits and rolls back improving ones; the calibration procedure below makes this assumption checkable before recursion begins.

**Calibration of τ (pre-recursion).** Before any ReKey round, we run a test-retest reliability study: evaluate M_0 on S twice (two independent evaluation passes with different random seeds for any stochastic components) and compute the per-task standard error σ_i as the standard deviation of per-example metric values divided by √n_i, where n_i is the number of evaluation examples for task i (we use n_i=500 per task). We set τ_i = z·σ_i with z=1.96 (95% confidence). If for any task σ_i > 0.5·(expected per-round delta), we flag that task as underpowered and either increase n_i or drop it from the acceptance test (but keep it in the ledger for reporting). The ledger stores, for each task i and round r, the point estimate c_r[i] and its 95% confidence interval [c_r^lo[i], c_r^hi[i]] computed by bootstrap (1000 resamples of the evaluation examples).

**How it works.**
```pseudocode
LATCH(M_0, H, S, τ, R=10, K=5):
  # Pre-recursion calibration
  for each task i in S:
    σ_i = std_err(metric_i on M_0, n_i=500)   # from test-retest
    τ_i = 1.96 * σ_i
  L = [] ; M = M_0
  for r in 1..R:
    # 1. Harness signal with variance-reduced activation-difference estimator
    for each block b in M:
      Δ_b = mean over K=5 harness passes of (act_b(H(x)) - act_b(x))   # ReGap signal
      Δ_b_reduced = Δ_b - running_mean(Δ_b over prior rounds)          # variance reduction
    # 2. ReKey edit: regress Δ_b_reduced into key-value neurons of block b
    M_candidate = ReKey(M, {Δ_b_reduced})
    # 3. Capability ledger evaluation on fixed disjoint suite
    for each task i in S:
      c_r[i] = metric_i(M_candidate)   # point estimate
      [c_r^lo[i], c_r^hi[i]] = bootstrap_CI(metric_i, M_candidate, 1000 resamples)
    # 4. Monotone-consistency acceptance test (calibrated)
    accept = True
    for each task i in S:
      if r > 1 and c_r^lo[i] < L[r-1]^hi[i] - τ_i:
        accept = False ; break
    if r == 1 or accept:
        M = M_candidate ; L.append({c_r, c_r^lo, c_r^hi})        # accept
    else:
        L.append(L[r-1])                        # rollback: keep prior model
        # re-derive harness signal with stronger variance reduction (K -> 2K)
        repeat step 1 with K=10 and re-run accept test once
  return M, L
```

**Why this design.** We chose a fixed disjoint capability suite over reusing harness-construction tasks because the harness signal is fit to the construction distribution, so evaluating on it would make the acceptance test circular; the cost is that suite coverage must be broad enough to detect drift on capabilities the harness does not target. We chose a tolerance band τ over strict monotonicity because per-task metric noise on a finite suite makes strict monotonicity reject beneficial edits at a high rate; the cost is that small genuine degradations within τ pass undetected. We chose rollback-and-retry with a variance-reduced estimator (K=5→10) over simply discarding the round because the ReGap signal's variance — not its mean — is often the cause of a failed edit, so re-estimating with more passes addresses the actual failure mode; the cost is up to 2× harness passes on rejected rounds. We chose a calibrated confidence-interval test over a raw point-estimate threshold because the load-bearing assumption (σ_i < τ_i) is otherwise unverified; the cost is that the test is more conservative and may reject some beneficial edits when σ_i is large, but this is preferable to accepting noise-driven edits. A domain expert would not describe LATCH as a variant of SCoRe (venue:iclr:2025:838673ec7269) or the sharpening framework (venue:iclr:2025:f9cf59a8b77c): those train a policy to self-correct or sharpen via SFT/RLHF objectives, whereas LATCH leaves the training objective untouched and adds an external acceptance invariant over a held-out suite that gates weight edits.

**Why it measures what we claim.** The capability-ledger estimate c_r[i] measures the motivation-level concept of persistent capability on task i because we assume the suite S is disjoint from harness construction and its metrics are stable under repeated evaluation; this assumption fails when S overlaps the harness distribution or when metric variance exceeds τ_i, in which case c_r reflects harness-fit performance rather than general capability. The monotone-consistency test (c_r^lo[i] ≥ L[r-1]^hi[i] − τ_i) measures bounded drift across recursion rounds because we assume per-round metric noise is below τ_i (calibrated via σ_i); this assumption fails when suite tasks are few or high-variance, in which case the test reflects noise rather than drift. The variance-reduced estimator Δ_b_reduced measures the harness-induced activation difference attributable to the current round because we assume the running mean over prior rounds captures accumulated harness signal; this assumption fails when the harness changes between rounds, in which case Δ_b_reduced reflects stale signal.

## Contribution

['LATCH, a round-level acceptance framework that wraps ReKey-style training-free edits with a fixed disjoint capability ledger and a monotone-consistency rollback rule, turning self-generated supervision into an explicit invariant-checked loop.', 'A variance-reduced ReGap estimator that subtracts a running mean of prior-round activation differences and escalates harness passes on rejection, targeting signal variance rather than signal bias as the cause of failed edits.', 'A design principle: capability persistence across recursive self-improvement rounds can be operationalized as a per-round non-decreasing constraint on a held-out suite, providing a reusable evaluation protocol for self-improvement loops beyond BaseRSI.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | Held-out capability suite S of N=5 tasks (e.g., arithmetic, string manipulation, maze solving, visual question answering, and one additional task from BaseRSI's evaluation) disjoint from harness tasks; n_i=500 examples per task | Detects drift outside harness-fit distribution; n_i chosen to yield σ_i small enough for calibration |
| Primary metric | Monotone capability retention rate across rounds: fraction of tasks where c_r^lo[i] ≥ L[r-1]^hi[i] − τ_i for all rounds r>1 | Directly measures the calibrated acceptance invariant |
| Baseline | BaseRSI ReKey, no acceptance gate | Tests whether gating itself drives retention |
| Baseline | ReKey with strict monotonicity (τ_i=0), no confidence intervals | Tests whether τ band and CI calibration prevent wasteful rollbacks |
| Baseline | ReKey with harness-task evaluation gate (point estimates, τ_i=0) | Tests circularity of harness-fit evaluation |
| Ablation-of-ours | LATCH without variance reduction (K fixed=5, no retry) | Isolates contribution of variance-reduced retry |
| Ablation-of-ours | LATCH with point-estimate threshold (no CIs, τ_i fixed at 0.01) | Isolates contribution of calibrated CI test vs raw threshold |

### Why this setup validates the claim

The central claim is that an external acceptance invariant over a disjoint suite converts BaseRSI's harness-bound edits into persistent, bounded-drift capability gains. Each baseline isolates one sub-claim. Ungated ReKey tests whether the gate is necessary at all: if ungated edits already retain capability, the gate adds nothing. Strict-monotonicity ReKey tests whether the τ tolerance band is doing real work versus simply being a permissive gate that accepts everything. Harness-task-gated ReKey tests the circularity argument: if gating on harness tasks performs equally well on the disjoint suite, then the disjointness rationale is wrong. The K-fixed ablation tests whether the variance-reduction retry mechanism, rather than the gate alone, produces the retention pattern. The point-estimate ablation tests whether the calibrated CI test (which operationalizes the load-bearing assumption σ_i < τ_i) is necessary or whether a raw threshold suffices. The monotone retention rate is the right primary metric because the claim is about bounded drift across recursion rounds, not peak single-round capability; a method could post high single-round scores while drifting, and retention rate is the only metric that distinguishes those. This combination is falsifiable because each mechanism has a designated baseline whose failure pattern would be diagnostic.

### Expected outcome and causal chain

**vs. BaseRSI ReKey, no acceptance gate** — On a case where a mid-recursion ReKey edit overfits the harness distribution and degrades a suite task, the ungated baseline commits the edit because it has no external check, so degradation compounds across rounds. Our method instead evaluates the candidate on the disjoint suite and rolls back when a task's lower confidence bound drops below the prior upper bound minus τ_i, so we expect a noticeable retention gap concentrated on suite tasks most distant from the harness distribution, with near-parity on harness-adjacent tasks.

**vs. ReKey with strict monotonicity, no τ** — On a case where a beneficial edit produces a suite metric dip within noise, strict monotonicity rejects it because it treats any dip as real, so the model stalls and loses the round's genuine gain. Our method instead accepts within τ_i (calibrated to σ_i) and keeps the improvement, so we expect strict monotonicity to show fewer accepted rounds and lower final capability, with the gap widening as suite metric variance grows.

**vs. ReKey with harness-task evaluation gate** — On a case where the harness distribution and a disjoint task diverge, the harness-gated baseline accepts edits that look good on harness tasks but silently degrade the disjoint task, because its gate is circular with the signal being internalized. Our method instead gates on the disjoint suite, so we expect the harness-gated baseline to show high harness-fit scores but a visible retention deficit on disjoint tasks, while ours holds both.

**vs. LATCH without variance reduction (K fixed=5)** — On a case where a rejected round is variance-dominated (the ReGap signal's mean is correct but its per-block variance causes a bad edit), the K-fixed ablation cannot re-estimate with more passes and must either accept the bad edit or discard the round entirely. Our method instead retries with K=10, reducing variance and often converting a rejected edit into an accepted one, so we expect the K-fixed ablation to show more rollbacks and lower final capability, with the gap largest on tasks where the harness signal is noisy.

**vs. LATCH with point-estimate threshold (no CIs, τ_i=0.01)** — On a case where σ_i > 0.01, the point-estimate threshold will accept noise-driven edits and reject improving ones at a rate determined by σ_i, because it ignores evaluation uncertainty. Our method instead uses calibrated CIs and τ_i=1.96σ_i, so we expect the point-estimate ablation to show higher variance in retention rate across seeds and a lower mean retention rate, with the gap increasing with σ_i.

### What would falsify this idea

If LATCH's retention advantage over ungated ReKey is uniform across all suite tasks rather than concentrated on tasks most distant from the harness distribution, then the disjoint-suite gating mechanism is not doing the causal work we claim, and the gain is attributable to something else. Similarly, if the K-fixed ablation matches LATCH, the variance-reduction retry claim is wrong; and if the point-estimate ablation matches LATCH, the calibrated CI test is unnecessary and the load-bearing assumption σ_i < τ_i is not binding.

## References

1. BaseRSI: Recursive Self-Improvement of a Base Vision-Language Model via Training-Free Harness Internalization
