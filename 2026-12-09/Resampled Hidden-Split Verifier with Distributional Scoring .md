# Resampled Hidden-Split Verifier with Distributional Scoring for Self-Improvement Benchmarks

## Motivation

Agent benchmarks that score a submitted method on a single hidden-input execution, as in RSI-Exam 1.0 (E1), report a point estimate of generalization and therefore cannot separate a robust improvement from a lucky draw of hidden inputs; the same one-shot verifier design underlies other executable-agent benchmarks such as Windows Agent Arena (E2) and SPA-Bench (E3), whose success-rate and resource metrics are likewise single-run aggregates. The root cause is structural rather than a tuning issue: the verifier is designed to prevent overfitting to visible inputs, but with only one hidden execution the score's sampling variance is unmeasured and the 0/60/100 calibration anchors are fixed by single runs, so the benchmark cannot distinguish an agent whose gain holds across hidden-input resamples from one whose gain is an artifact of one favorable split. This becomes a bottleneck as benchmarks move toward self-improvement loops, where the quantity of interest is not whether a metric moved but whether the improvement is stable under the hidden-input distribution.

## Key Insight

Repeated independent resampling of the hidden-input split turns the verifier's output from a point on a fixed scale into an estimate of a distribution whose dispersion is itself a measurable property of the submitted method, and anchoring the starter, reference, and ceiling as distributions on the same resampled splits makes 'robust improvement' a location-and-spread comparison rather than a single threshold crossing.

## Method

```pseudocode
INPUT: task T with starter method S, reference R, ceiling C, visible inputs V,
       hidden input pool H (disjoint from V), resample count K=32, split fraction f=0.5,
       bootstrap count B=2000, confidence level alpha=0.05, tau=0.25

PHASE 1 — Hidden-split construction (per task, fixed seed set)
  for k in 1..K:
      H_k  <- uniform_sample(H, size = f * |H|, seed = hash(T, k))   # independent draws
      H_k' <- H \ H_k                                                 # complementary half

PHASE 2 — Multi-split execution of every anchor and the submission
  for each method M in {S, R, C, submission}:
      for k in 1..K:
          s_k(M)  <- verifier_execute(M, H_k)      # primary split score
          s'_k(M) <- verifier_execute(M, H_k')     # complementary split score
      mu(M)    <- mean_k s_k(M)
      sigma(M) <- sd_k s_k(M)

PHASE 3 — Distributional normalization onto the 0/60/100 scale
  # per-split affine map so that anchor distributions, not points, define the scale
  for k in 1..K:
      a_k <- 60 / (mu_k(R) - mu_k(S))
      b_k <- -a_k * mu_k(S)
      z_k(M) <- a_k * s_k(M) + b_k
  Z(M) <- {z_k(M)}_{k=1..K}
  report (mean(Z), sd(Z), bootstrap_CI(Z, B, alpha))

PHASE 3b — Split-paired, anchor-referenced dispersion (fragility signal)
  # Assumption A (explicit): the marginal sd(Z(M)) confounds method fragility with
  # split difficulty. To isolate method-specific sensitivity, compute the paired
  # deviation from the reference on the SAME split, so split difficulty cancels.
  for k in 1..K:
      d_k(M) <- z_k(M) - z_k(R)          # paired difference on split k
  mu_d(M)   <- mean_k d_k(M)
  sigma_d(M) <- sd_k d_k(M)              # fragility signal: method-by-split interaction
  # Diagnostic for reference noise: if sd(Z(R)) > 0.5 * sd(Z(M)) for a method M,
  # flag the normalized dispersion as reference-contaminated and report sigma_d(M)
  # as the primary fragility estimate.

PHASE 4 — Robustness decision rule (closed form, no learned controller)
  # Paired test on d_k rather than unpaired comparison of marginal spreads.
  robust_gain(M) <- TRUE  iff  lower_bound_CI( mu_d(M) ) > 0
                          AND  sigma_d(M) <= sigma_d(R) * (1 + tau)   # tau = 0.25
  return per-method distribution Z(M), paired dispersion sigma_d(M), CI, and robust_gain flag
```

**What it is.** RESPLIT-V is a verifier and scoring layer that replaces the single hidden-input execution in RSI-Exam-style benchmarks with K independent hidden-split executions per method and reports each method's score as a distribution (mean, standard deviation, bootstrap confidence interval) on a per-split-normalized 0/60/100 scale, together with a closed-form robust-gain flag. The fragility signal is the split-paired dispersion sigma_d(M) = sd_k(z_k(M) - z_k(R)), which cancels split difficulty because both methods see identical hidden inputs within a split.

**Why this design.** We chose independent uniform resampling of the hidden pool over a single fixed hidden set because the quantity the benchmark claims to measure is generalization to unseen inputs, and only resampling exposes the sampling variance of that estimate, accepting the cost of K times the verifier compute. We chose per-split affine normalization against the starter and reference over normalizing once on pooled scores because a single pooled normalization would let split-to-split difficulty drift masquerade as method variance, accepting the cost that the reported scale is itself a distribution rather than a fixed number. We chose a closed-form robust-gain rule over a learned or routed decision module because the decision must be auditable and reproducible from the reported statistics alone, accepting the cost that the rule is conservative and will flag borderline methods as non-robust. We chose bootstrap confidence intervals over a parametric normal approximation because per-split scores are bounded and often skewed near the ceiling, accepting the cost of additional computation that is negligible relative to the verifier runs. We chose the paired dispersion sigma_d(M) over the marginal sd(Z(M)) because the marginal spread confounds method fragility with split difficulty, accepting the cost that the fragility signal is now relative to the reference rather than absolute. A domain expert would not describe this as a variant of Agent-as-a-Judge (E4): that work replaces human evaluation with an agentic judge over solution traces, whereas RESPLIT-V changes the sampling design of an executable verifier and leaves the judge untouched, so the two compose rather than compete.

**Why it measures what we claim.** The per-split score s_k(M) measures generalization of method M because each split is drawn independently from the hidden pool disjoint from the visible inputs the agent could self-check against; this assumption fails when the hidden pool is small or correlated with the visible inputs, in which case s_k reflects residual overfitting rather than generalization. The paired dispersion sigma_d(M) measures robustness of improvement because subtracting the reference on the same split cancels split difficulty, leaving only method-specific sensitivity to hidden-input composition; this assumption fails when the reference itself has high variance (sd(Z(R)) > 0.5 * sd(Z(M))), in which case sigma_d(M) inherits reference noise and the diagnostic flags the estimate as contaminated. The per-split normalization a_k, b_k measures position relative to the starter and reference because anchoring each split to the same two methods removes split difficulty; this assumption fails when the reference solution itself has high variance, in which case the normalized scale inherits that noise. The robust_gain flag measures whether improvement survives resampling because it requires the paired confidence-interval lower bound to exceed zero and the paired dispersion not to exceed the reference's by more than tau; this assumption fails when K is too small for the bootstrap interval to be tight, in which case the flag reflects Monte Carlo error rather than method quality.

## Contribution

(1) A variance-aware hidden-input verifier, RESPLIT-V, that executes each submitted method on K independently resampled hidden splits and reports a distributional generalization score with bootstrap confidence intervals and a closed-form robust-gain decision rule. (2) A per-split distributional recalibration of the 0/60/100 scoring scale in which the starter, reference, and ceiling are expressed as distributions rather than points, yielding a design principle for separating robust self-improvement from single-shot gains. (3) An analysis protocol that reports verifier-side sampling variance alongside agent scores, making the uncertainty of the benchmark's own measurement explicit.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | RSI-Exam 1.0 tasks with hidden pools | Provides starter/reference/ceiling anchors and disjoint hidden inputs. |
| Primary metric | Distribution of per-split normalized scores Z(M) and paired dispersion sigma_d(M) | Exposes sampling variance and cancels split difficulty. |
| Baseline | Single-run RSI-Exam scoring | Tests whether resampling reveals instability single runs hide. |
| Baseline | Point-normalized pooled scoring | Tests whether per-split normalization removes difficulty drift. |
| Baseline | Parametric normal CI on pooled scores | Tests whether bootstrap captures skewed bounded scores. |
| Baseline | Marginal sd(Z(M)) without paired subtraction | Tests whether paired dispersion isolates method fragility from split difficulty. |
| Ablation-of-ours | RESPLIT-V with K=1 and no robust flag | Isolates contribution of resampling and decision rule. |
| Ablation-of-ours | RESPLIT-V with K in {4, 8, 16, 32} | Tests cost-reduction: how dispersion and flag degrade with K. |

### Why this setup validates the claim

The central claim is that a single hidden-input execution conflates a method's generalization with the luck of one hidden draw, and that resampling the hidden pool with per-split normalization exposes a genuine distribution whose dispersion is diagnostic of fragility. The single-run RSI-Exam baseline tests the first sub-claim: if resampling matters, methods that look improved on one draw should show spread across draws, and our confidence-interval lower bound should separate robust from lucky submissions where the single run cannot. The pooled-normalization baseline tests the second sub-claim: if split difficulty drifts, normalizing once on pooled scores will inflate apparent method variance, so our per-split normalization should yield tighter, better-anchored distributions. The parametric-CI baseline tests the third: near the ceiling, bounded skewed scores should make normal intervals miscover, while the bootstrap interval should stay calibrated. The marginal-sd baseline tests the load-bearing assumption directly: if the marginal sd(Z(M)) is contaminated by split difficulty, then the paired dispersion sigma_d(M) should show a stronger relationship to whether a submission's gain survives on complementary halves, and the marginal-sd baseline should fail to separate robust from lucky submissions on tasks with high split-difficulty variance. The K=1 ablation with no flag is the load-bearing control: it removes both resampling and the decision rule, so any advantage of ours over it must come from those two mechanisms rather than from the verifier or the anchors. The K-sweep ablation tests feasibility: if the dispersion estimate and robust-gain flag degrade gracefully as K is reduced, the method is runnable at realistic budgets. The primary metric is the right one because it is exactly the quantity the benchmark claims to estimate — generalization to unseen inputs — and its dispersion is the only observable that can distinguish a robust gain from a sampling artifact.

### Expected outcome and causal chain

**vs. Single-run RSI-Exam scoring** — On a case where a submission's improvement is driven by overfitting a narrow slice of the hidden pool, the baseline executes once, lands on a favorable or unfavorable draw, and reports a single number that looks like a clean gain or loss because it never observes the other draws. Our method instead executes K independent splits and normalizes each against the same anchors, so the submission's score becomes a distribution whose spread reveals the draw dependence. We expect a noticeable gap on submissions whose single-run score sits near the reference but whose split distribution is wide, and near-parity on submissions that are genuinely stable across draws.

**vs. Point-normalized pooled scoring** — On a case where some hidden splits are systematically harder than others, the baseline pools all scores and applies one affine map, so split-to-split difficulty variation leaks into the method's reported variance and can mimic fragility or mask it. Our method instead computes a_k and b_k per split, anchoring each split to the starter and reference, so difficulty drift is absorbed before dispersion is measured. We expect our dispersion estimates to be visibly tighter and better ordered by actual method fragility than the pooled baseline's, with the divergence largest on tasks whose splits vary most in difficulty.

**vs. Parametric normal CI on pooled scores** — On a case where a submission's per-split scores cluster near the ceiling and are bounded and skewed, the baseline's normal approximation places mass outside the valid range and misstates the lower bound, so borderline methods are called robust or non-robust depending on skew rather than evidence. Our method instead bootstraps the resampled distribution, respecting the bounded skewed shape, so the lower bound reflects the actual sampling distribution. We expect the two to agree on clearly robust and clearly failing methods but to diverge on borderline submissions, where our flag should track the observed split pattern more faithfully.

**vs. Marginal sd(Z(M)) without paired subtraction** — On a case where split difficulty varies across the hidden pool, the baseline's marginal sd(Z(M)) confounds method fragility with split difficulty, so a deterministic method that is equally sensitive to all splits will show high dispersion simply because the splits differ in difficulty. Our method instead computes the paired dispersion sigma_d(M) = sd_k(z_k(M) - z_k(R)), which cancels split difficulty because both methods see identical hidden inputs within a split. We expect the paired dispersion to show a stronger rank correlation with whether a submission's gain survives on complementary halves, and the marginal-sd baseline to fail to separate robust from lucky submissions on tasks with high split-difficulty variance.

**vs. RESPLIT-V with K=1 and no robust flag** — On a case where a submission's improvement is real but small, the baseline with K=1 cannot estimate dispersion and reports a single normalized score, so it cannot distinguish a robust gain from a lucky draw. Our method with K=32 estimates the paired dispersion and applies the robust-gain rule, so it can flag borderline methods as non-robust. We expect the K=1 ablation to match our method on clearly robust and clearly failing submissions but to diverge on borderline ones, where our flag should track the observed split pattern more faithfully.

**vs. RESPLIT-V with K in {4, 8, 16, 32}** — On a case where the verifier budget is limited, the baseline with K=4 or K=8 may produce noisier dispersion estimates and less reliable robust-gain flags. Our method with K=32 provides tighter estimates. We expect the dispersion estimate and flag to degrade gracefully as K is reduced, with K=16 approaching K=32 performance and K=4 showing noticeable Monte Carlo error, justifying K=32 as the default and K=16 as a cost-reduced option.

### What would falsify this idea

If the robust-gain flag agreed with the single-run score on essentially every submission, and the paired dispersion sigma_d(M) showed no relationship to whether a submission's gain survives on complementary halves, then resampling would be measuring nothing the single run misses and the central claim would be wrong. Likewise, if per-split normalization produced dispersion indistinguishable from pooled normalization, or if the paired dispersion sigma_d(M) were indistinguishable from the marginal sd(Z(M)), the difficulty-drift and fragility-isolation arguments would be unsupported.

## References

1. RSI-Exam 1.0: Benchmarking Recursive Self-Improvement through Executable Research
