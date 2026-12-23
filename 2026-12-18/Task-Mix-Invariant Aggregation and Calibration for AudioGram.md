# Task-Mix-Invariant Aggregation and Calibration for AudioGram Auditory Evaluation

## Motivation

AudioGram evaluates 23 frontier LLMs on a fixed 618-case, 12-task text-only auditory benchmark using specialist audio evaluators and rubric-based judging, but its aggregate score is a composition-dependent average whose rank ordering is not established to be invariant under task-mix shifts (E5). The same fixed-suite aggregate assumption recurs across the Dynamic-SUPERB Phase-2 180-task benchmark and Audio Flamingo 2's LongAudioBench, where no model performs universally well and expert-annotated long-audio evaluation is reported as a single suite score (E2, E6, E4, E7). The root cause is structural: per-task scores carry different evaluator variances and different difficulty scales, so any unweighted or fixed-weight aggregation conflates task composition with model capability, and the frontier replaced one fixed suite with another rather than generalizing the aggregation operator.

## Key Insight

When per-task scores are standardized by an estimated task difficulty offset and inverse-variance weighted by paired specialist-evaluator and rubric-judge disagreement, the resulting aggregate is invariant to the task-mix weights up to a known variance floor, so rank stability under composition shifts becomes a measurable property of the aggregation operator rather than an untested assumption.

## Method

**What it is.** We introduce TAMIC (Task-mix-invariant Aggregation and Calibration), a post-hoc layer that takes as input the per-case score matrix of a model on AudioGram's 618 cases across 12 tasks, the paired specialist-audio-evaluator and rubric-judge scores for each generation case, a human-verified anchor subset of cases with repeated human ratings, and a target task-mix weight vector; it outputs a calibrated aggregate score, a per-task difficulty offset, an inverse-variance weight per task, and a rank-stability diagnostic under resampled task mixes.

**Load-bearing assumption (stated explicitly).** TAMIC assumes that the rubric-judge score variance for a task can be decomposed into a judge-noise component and a specialist-bias component, and that these two components are estimated separately rather than conflated into a single scalar disagreement. Concretely, we assume (i) repeated/perturbed rubric judging on a small anchor subset yields an estimate of judge noise, (ii) the specialist evaluator's bias relative to human-verified ratings on that anchor subset yields an estimate of specialist bias, and (iii) the two components are approximately independent so that their sum is a valid variance proxy. This assumption fails when specialist and rubric errors are correlated in the same direction, in which case the variance estimate underestimates true variance and the task is over-weighted; it also fails when the anchor subset is too small or unrepresentative to estimate either component reliably.

**How it works.**

```pseudocode
# Inputs: S[m, t, c] = score of model m on task t case c (m=1..23, t=1..12, c in C_t)
#         A[t, c] = specialist audio evaluator score, R[t, c] = rubric judge score (paired, generation tasks)
#         H[t, c] = human-verified rating (anchor subset, |H| = 120 cases across tasks)
#         R_rep[t, c, r] = rubric judge score under r=1..5 repeated/perturbed judging (anchor subset)
#         w = target task-mix weight vector (sums to 1)
# Outputs: agg[m], delta[t], v[t], RS[m], saturation_flag[t]

Phase 1 - Per-task difficulty offset (anchored to human-verified annotations):
  for each task t:
    if |H_t| >= 10:                                    # anchor-based offset
      delta_t = mean over c in H_t of (H[t,c] - mean over m of S[m,t,c])
    else:                                              # fallback to population mean
      mu_t = mean over m and c in C_t of S[m,t,c]
      delta_t = mu_t - mean over all t' of mu_t'
    saturation_flag[t] = 1 if (max_m mean_c S[m,t,c] - min_m mean_c S[m,t,c]) < 0.05 * range(S)

Phase 2 - Two-component evaluator variance (replaces single |A-R| proxy):
  for each task t with paired A,R and anchor subset H_t:
    # Judge noise from repeated/perturbed rubric judging
    var_judge[t] = mean over c in H_t of variance over r=1..5 of R_rep[t,c,r]
    # Specialist bias relative to human-verified anchor
    bias_specialist[t] = mean over c in H_t of (A[t,c] - H[t,c])
    v[t] = var_judge[t] + bias_specialist[t]^2 + 1e-6
  for regression tasks (MOS-style) with no paired judge:
    v_judge[t] = pooled variance of S[.,t,.] across models
    v[t] = v_judge[t] + 1e-6

Phase 3 - Inverse-variance reweighting and calibration:
  for each model m:
    s_cal[m,t] = mean_c (S[m,t,c] - delta_t)            # calibrated per-task score
    agg[m] = sum_t ( (w[t] / v[t]) * s_cal[m,t] ) / sum_t (w[t] / v[t])

Phase 4 - Rank-stability diagnostic:
  for b in 1..B (B=1000 bootstrap task-mix draws):
    w_b ~ Dirichlet(alpha * w)                         # perturb target mix, alpha=10
    agg_b[m] = sum_t ( (w_b[t] / v[t]) * s_cal[m,t] ) / sum_t (w_b[t] / v[t])
  RS[m] = fraction of draws in which rank(agg_b[m]) equals rank(agg[m])
  return agg, delta, v, RS, saturation_flag
```

**Why this design.** We chose inverse-variance weighting over unweighted averaging because the paired specialist-evaluator and rubric-judge scores, together with repeated rubric judging and a human-verified anchor subset, give an empirical decomposition of evaluator noise and specialist bias that is directly proportional to evaluator variance, accepting the cost that tasks with no paired judge (regression tasks) must fall back to a pooled cross-model variance proxy that is less precise. We chose a per-task difficulty offset anchored to human-verified annotations over z-scoring within each task because z-scoring would erase genuine cross-task capability differences that are the object of evaluation, accepting the cost that the offset depends on the anchor subset and the 23-model reference population and may shift when new models are added. We chose a Dirichlet bootstrap over the target task-mix weights rather than a single fixed reweighting because rank stability is a distributional property, accepting the cost of 1000 resampling passes. This is not a variant of standard benchmark aggregation such as Dynamic-SUPERB Phase-2's fixed-suite averaging (E2, E6) or Audio Flamingo 2's LongAudioBench single-score reporting (E4, E7): those methods produce one scalar under one fixed composition with no variance-aware weighting and no invariance diagnostic, whereas TAMIC couples paired-evaluator disagreement to per-task weights and reports rank stability as an explicit output.

**Why it measures what we claim.** The per-task difficulty offset delta_t measures task difficulty because the anchor-based offset across human-verified cases is assumed to be a stable task-level property independent of which models are evaluated; this assumption fails when the anchor subset is unrepresentative or when all models are near-ceiling on a task (flagged by saturation_flag[t]), in which case delta_t reflects population saturation rather than intrinsic difficulty. The inverse-variance weight w[t]/v[t] measures evaluator reliability because the two-component variance model (repeated-judge variance plus squared specialist bias) is assumed to capture the true rubric-judge variance; this assumption fails when the specialist evaluator itself is biased in the same direction as the rubric judge, in which case v[t] underestimates true variance and the task is over-weighted. The rank-stability fraction RS[m] measures task-mix invariance because Dirichlet perturbation of w is assumed to span the realistic space of composition shifts; this assumption fails when deployment mixes include task types absent from AudioGram's 12 tasks, in which case RS[m] reflects stability only within the observed task support.

## Contribution

['TAMIC, a post-hoc calibration-invariance layer that estimates per-task difficulty offsets and inverse-variance weights from paired specialist-audio-evaluator and rubric-judge disagreement and applies stratified reweighting to produce task-mix-invariant aggregate scores with an explicit rank-stability diagnostic.', 'A design principle that evaluator disagreement between paired specialist and rubric judges provides a usable per-task variance proxy for inverse-variance aggregation in audio language model evaluation, making composition-dependent rank instability an explicit, reportable quantity rather than an untested assumption.', 'An open rank-stability diagnostic protocol (Dirichlet task-mix bootstrap) applicable to any fixed-suite audio benchmark such as AudioGram, Dynamic-SUPERB Phase-2, and LongAudioBench.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | AudioGram 618 cases, 12 tasks | Matches claimed score-matrix input |
| Primary metric | Rank-stability-adjusted aggregate agreement: Kendall tau between TAMIC aggregate ranking and human-verified anchor ranking, weighted by mean RS[m] | Detects calibration and composition sensitivity |
| Baseline | Fixed-suite averaging | Tests task-mix invariance claim |
| Baseline | Unweighted task averaging | Tests variance-aware weighting claim |
| Baseline | Z-scored per-task aggregation | Tests difficulty-offset claim |
| Ablation-of-ours | TAMIC without evaluator variance (v[t]=1) | Isolates inverse-variance reweighting |
| Ablation-of-ours | TAMIC with single |A-R| proxy instead of two-component variance | Isolates variance decomposition |
| Calibration check | Correlation between |A-R| and repeated-judge variance on anchor subset; delta_t stability across 10 random 12-model subsets | Tests linking assumptions directly |

### Why this setup validates the claim

The design directly tests whether TAMIC's three mechanisms—difficulty offsetting, evaluator-variance weighting, and task-mix stability diagnostics—improve aggregation on the same 618-case, 12-task AudioGram matrix used by the source evaluation. Fixed-suite averaging tests whether a single composition hides rank changes; unweighted averaging tests whether variance-aware weighting matters; z-scored aggregation tests whether the anchored difficulty offset preserves cross-task capability differences. The ablation removes the paired specialist-rubric variance signal, so any gain that disappears isolates the weighting mechanism rather than generic rescaling. The second ablation replaces the two-component variance with the single |A-R| proxy, so any gain that disappears isolates the variance decomposition itself. The calibration check directly tests the two load-bearing assumptions: whether |A-R| predicts repeated-judge variance (correlation) and whether delta_t is stable across random 12-model reference subsets (stability coefficient). Rank-stability-adjusted aggregate agreement is the right primary metric because it jointly detects calibration error and whether model rankings survive realistic task-mix perturbation, which is the central claim. Human-verified annotations and paired evaluator scores provide the external anchor needed to falsify the mechanism.

### Expected outcome and causal chain

**vs. Fixed-suite averaging** — On a case where two models tie under AudioGram's default task mix but differ sharply on speech versus music tasks, fixed-suite averaging produces one scalar that hides the rank reversal because it uses a single fixed composition with no variance-aware weighting or invariance diagnostic. Our method instead computes per-task calibrated scores and Dirichlet-resampled task mixes, so we expect a noticeable rank-stability gap between models that look tied under the fixed suite, with parity on models whose per-task profiles are already uniform.

**vs. Unweighted task averaging** — On a generation task where the rubric judge and specialist evaluator disagree substantially, unweighted averaging gives that noisy task the same influence as a low-disagreement task, producing an aggregate dominated by evaluator noise because it ignores paired disagreement. Our method instead assigns that task a lower inverse-variance weight from the two-component variance estimate, so we expect the calibrated aggregate to shift toward the low-disagreement tasks and rank-stability to improve most on high-disagreement subsets, with little change on low-disagreement tasks.

**vs. Z-scored per-task aggregation** — On a task where all 23 reference models sit near ceiling, z-scoring rescales the tiny residual spread into a full-range score, producing an aggregate that treats saturation as a large capability difference because it erases the mean-level difficulty signal. Our method instead uses an anchored per-task difficulty offset with a saturation flag, so we expect it to preserve genuine cross-task gaps while avoiding inflated rankings on saturated tasks, showing a clear gap versus z-scoring on saturated subsets and parity on well-spread tasks.

**vs. TAMIC without evaluator variance** — On a task where repeated rubric judging shows high variance, removing evaluator variance gives that task the same weight as a low-variance task, so the aggregate is dominated by judge noise. Our method instead down-weights high-variance tasks, so we expect rank-stability to degrade when evaluator variance is removed, with the largest degradation on high-variance subsets.

**vs. TAMIC with single |A-R| proxy** — On a task where the specialist evaluator is biased relative to human ratings but the rubric judge is stable, the single |A-R| proxy conflates specialist bias with judge noise and over-weights the task. Our method instead separates the two components via repeated judging and anchor-based bias estimation, so we expect the two-component variance to produce better rank-stability on tasks where specialist bias and judge noise diverge, with parity where they coincide.

### What would falsify this idea

If TAMIC's rank-stability and calibration gains are uniform across all task subsets rather than concentrated where paired evaluator disagreement and task-mix perturbation are largest, the claimed causal mechanism is wrong. If removing evaluator variance produces no degradation relative to full TAMIC, the inverse-variance weighting claim is falsified; if the calibration check shows |A-R| does not correlate with repeated-judge variance or delta_t is unstable across reference subsets, the linking assumptions are falsified.

## References

1. Can Text-LLMs Directly Read and Write Audio? A Cross-Domain Auditory Check-up for Frontier Models
