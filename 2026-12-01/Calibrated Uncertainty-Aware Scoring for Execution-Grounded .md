# Calibrated Uncertainty-Aware Scoring for Execution-Grounded Multimodal Agent Benchmarks

## Motivation

Execution-grounded multimodal agent benchmarks such as MarrBench report a single scalar (e.g., 65.2/100) computed from fixed task-specific checkpoint weights, with no modeled estimator variance or calibration against human judgment; MMRole's reward-model point estimates share the same structural flaw. Because the scoring parameters are treated as ground truth rather than as estimated quantities, the reported ranking of ten models is indistinguishable from sampling noise and checkpoint-weight arbitrariness, and no branch of prior work provides a characterized estimator that separates true model capability from scorer variance.

## Key Insight

When per-checkpoint scores are viewed as noisy measurements of a latent task-level capability, the benchmark scalar becomes a weighted estimator whose variance decomposes into checkpoint-weight uncertainty and judge variance; calibrating the weights against held-out human rankings and propagating both variance sources yields a confidence interval that is the actual object of comparison, not the point estimate.

## Method

**What it is.** CALIBRA-SCORE takes as input the per-checkpoint raw scores produced by MarrBench's existing re-execution protocol (agent program outputs scored against hidden ground truth at 2–5 checkpoints per task), a held-out set of human or reference judgments (pairwise model rankings and per-task human scores), and outputs a calibrated per-task score with a bootstrap confidence interval, an aggregate benchmark score with a judge-variance-adjusted CI, and reliability diagnostics (intraclass correlation, weight-sensitivity curve, minimum detectable difference).

**Load-bearing assumption (stated explicitly).** The method assumes that human pairwise preferences over models can be recovered as a linear additive scoring rule in the per-checkpoint score space, i.e., that the probability model m is preferred to m' on family f is sigmoid(Σ_k w_fk (S[m,t,k] − S[m',t,k])) for some non-negative weight vector w_f summing to one. This assumption is untested in the source benchmarks: MarrBench (E6/E11) reports a single aggregate scalar per model with no per-checkpoint human annotation, and MMRole (E1/E7) uses a reward model scored against ground truth rather than decomposed human checkpoint preferences. The held-out human judgments the method requires therefore do not exist in the benchmark and must be collected; the linearity assumption is a modeling choice, not an inherited property. The method is designed to degrade gracefully to MarrBench's fixed a-priori weights if the assumption fails, via the shrinkage mechanism specified below.

**How it works.**

```pseudocode
# Phase 1: Extract raw checkpoint matrix
Input: N models x T tasks x K_t checkpoints raw scores S[m,t,k] in [0,1]
       (from MarrBench re-execution protocol; T = 54, 8 families, K_t in {2,3,4,5})

# Phase 2: Fit partially-pooled calibrated checkpoint weights per task family
# (replaces independent per-family simplex fits; single global shrinkage parameter)
For each task family f (8 families, ~7 tasks each):
    Collect held-out human/reference judgments H[f] = {(m, m', preference), human_score[m,t]}
    Let w_f^prior = MarrBench a-priori checkpoint weights for family f (fixed, known)
    Let w^global = pooled weight vector fit on all families jointly (simplex-constrained)
    Fit per-family weights w_f via penalized logistic regression:
        P(m >_f m') = sigmoid( sum_k w_fk * (S[m,t,k] - S[m',t,k]) )
    with simplex constraint sum_k w_fk = 1, w_fk >= 0, and shrinkage penalty
        lambda_shrink * || w_f - (alpha * w_f^prior + (1 - alpha) * w^global) ||^2
    where alpha in [0,1] is a single global shrinkage parameter estimated by
    leave-one-family-out cross-validation over the 8 families (grid: alpha in
    {0, 0.1, ..., 1.0}); lambda_shrink = 0.1 fixed (L2 on deviation from prior).
    Report alpha_hat and its leave-one-family-out CI (min/max over 8 folds).
    If alpha_hat = 1, the fit collapses to MarrBench fixed weights (graceful degradation).

# Phase 3: Bootstrap uncertainty quantification
For b = 1..B (B = 2000):
    Resample tasks within each family with replacement (~7 resampled units per family)
    Resample held-out judgment pairs with replacement
    Refit alpha^b and w_f^b on resampled judgments (same grid, same penalty)
    Compute per-task score: s_b[m,t] = sum_k w_fk^b * S[m,t,k]
    Compute aggregate: A_b[m] = (1/T) * sum_t s_b[m,t]

# Phase 4: Report estimator and diagnostics
Per-task: s[m,t] = mean_b s_b[m,t], CI = [quantile_2.5, quantile_97.5]
Aggregate: A[m] = mean_b A_b[m], CI = [quantile_2.5, quantile_97.5]
Judge-variance component: Var_judge[m] = var_b(A_b[m] | fixed tasks)
Task-sampling component: Var_task[m] = total_var - Var_judge[m]
Reliability: ICC = between-model variance / total variance
Weight-sensitivity: max over w in simplex neighborhood of |A[m] - A_w[m]|
Minimum detectable difference: MDD = 1.96 * sqrt(2 * pooled_var / T)
Shrinkage diagnostic: report alpha_hat and leave-one-family-out CI; alpha_hat near 1
    indicates the linear-preference assumption is not supported by the judgments.
```

**Why this design.** We chose constrained logistic regression over unconstrained linear regression for weight calibration because the simplex constraint encodes the prior that checkpoint weights are proportions of a task score, not arbitrary signed coefficients, accepting the cost that the fit is slightly biased when a checkpoint is genuinely negatively predictive. We chose partial pooling with a single global shrinkage parameter alpha (estimated by leave-one-family-out CV) over 8 independently fit simplexes because with ~7 tasks per family the independent fits are not identifiable (events-per-variable ratio far below the classical threshold), whereas a single alpha is estimable from 8 folds and degrades gracefully to MarrBench's fixed weights when alpha_hat = 1. We chose nonparametric bootstrap over a closed-form delta-method variance because the checkpoint scores are bounded in [0,1] and the aggregate is a nonlinear function of resampled weights, accepting the cost of 2000 refits per family (computationally cheap: 8 families × 2000 × small logistic fits). We chose task-level resampling rather than checkpoint-level resampling because the checkpoint scores within a task are correlated through the shared agent program, accepting the cost that with only 54 tasks the bootstrap CI is itself noisy and we report it alongside the MDD diagnostic. We chose to fit weights per task family rather than globally because the eight families have different checkpoint semantics, accepting the cost that each family has only ~7 tasks so the weight fit is regularized heavily toward the prior. A domain expert would not describe this as a variant of MarrBench because MarrBench fixes the weights a priori and reports a point estimate; CALIBRA-SCORE treats the weights as parameters to be estimated from human judgments and reports the estimator's sampling distribution, which is a different statistical object.

**Why it measures what we claim.** The calibrated weight w_fk measures the human-judgment-implied importance of checkpoint k in family f because the logistic regression assumes that pairwise human preferences are generated by a linear scoring rule in checkpoint space (assumption A); this assumption fails when human judges weight checkpoints nonlinearly (e.g., threshold or conjunctive effects, such as a task being failed if any checkpoint is zero), in which case w_fk reflects the best linear approximation to human preference rather than the true importance, and the shrinkage diagnostic alpha_hat will move toward 1 (fixed weights) because the linear fit cannot improve on the prior. The bootstrap CI width measures estimator uncertainty because resampling tasks and judgments approximates the sampling distribution of the aggregate under the assumption that tasks and judges are exchangeable; this assumption fails when task difficulty is correlated across families (e.g., all scientific-imagery tasks are harder), in which case the CI understates true uncertainty. The ICC measures the proportion of score variance attributable to model identity because it assumes a random-effects decomposition of the model × task score matrix; this assumption fails when models are not sampled from a common population (they are deliberately chosen high-effort systems), in which case ICC reflects the spread of the specific ten models rather than a population reliability. The MDD measures the smallest aggregate difference distinguishable from noise because it assumes the aggregate is approximately normal by the central limit theorem over tasks; this assumption fails with T=54 and heavy-tailed per-task scores, in which case MDD is optimistic and should be read as a lower bound.

## Contribution

['A calibrated scoring estimator (CALIBRA-SCORE) for execution-grounded multimodal agent benchmarks that replaces fixed task-specific checkpoint weights with weights fit against held-out human/reference judgments under a simplex constraint, and propagates both weight uncertainty and judge variance through a task-level nonparametric bootstrap.', 'A reliability diagnostic suite for small-task benchmarks — intraclass correlation, weight-sensitivity curve, and minimum detectable difference — that converts a benchmark scalar into a characterized estimator with reported confidence intervals and an explicit statement of which model rankings are statistically distinguishable.', "A demonstration on the MarrBench 54-task / 8-family suite that the calibrated estimator's confidence intervals change the interpretation of the reported model ranking (e.g., whether the 65.2 vs 60.2 gap is distinguishable from scorer variance), providing a reusable protocol for uncertainty-aware multimodal agent evaluation."]

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | MarrBench 54-task suite, 8 families | Matches source protocol; per-checkpoint raw scores available |
| Primary metric | Rank agreement with held-out human judgments (Spearman) | Directly tests whether calibration recovers human ordering |
| Baseline | MarrBench fixed a-priori weights | Isolates gain from learned vs. fixed checkpoint weighting |
| Baseline | Unconstrained linear weight fit | Tests whether simplex constraint matters for ranking |
| Baseline | Global-weight CALIBRA-SCORE (no family split) | Tests whether per-family weights are necessary |
| Baseline | Independent per-family simplex fit (no shrinkage) | Tests whether partial pooling is necessary at ~7 tasks/family |
| Ablation-of-ours | Point-estimate only (no bootstrap, no diagnostics) | Tests whether uncertainty reporting changes decisions |
| Ablation-of-ours | Shrinkage diagnostic (alpha_hat) reported | Tests whether linear-preference assumption is supported |

### Why this setup validates the claim

The central claim is that treating checkpoint weights as parameters estimated from human judgments, and reporting their sampling distribution, yields a benchmark score that better tracks human model rankings and is more trustworthy than MarrBench's fixed a-priori weighting. The primary metric — rank agreement with held-out human pairwise preferences — is the right detector because the whole mechanism routes through human preference: if calibrated weights do not improve agreement with human orderings, the logistic calibration assumption has failed and the method has no claim to validity. The fixed-weight baseline tests the sub-claim that learning weights beats the source protocol's hand-set weights; the unconstrained-linear baseline tests the sub-claim that the simplex constraint is doing real work rather than being cosmetic; the global-weight baseline tests the sub-claim that family-specific checkpoint semantics matter; the independent per-family baseline tests the sub-claim that partial pooling is necessary for identifiability at ~7 tasks per family. The point-estimate ablation is the diagnostic control: if removing bootstrap and diagnostics leaves rank agreement unchanged, the uncertainty machinery is not contributing to the decision-relevant signal and the added complexity is unjustified. The shrinkage diagnostic (alpha_hat) is the assumption test: if alpha_hat is near 1, the linear-preference assumption is not supported and the method correctly falls back to fixed weights. Together these form a falsifiable test: the claim predicts a specific ordering of rank agreement (ours > unconstrained > global > independent > fixed), and any collapse of that ordering, or gain spread uniformly across families rather than concentrated where checkpoint semantics diverge, disconfirms it.

### Expected outcome and causal chain

**vs. MarrBench fixed a-priori weights** — On a case where a task family's a-priori weights over-emphasize a checkpoint that human judges treat as secondary (e.g., a scientific-imagery task where stroke restoration matters more than edge detection), the baseline produces a model ordering driven by the mis-weighted checkpoint because its weights are frozen from task design rather than fit to human preference. Our method instead re-estimates weights from held-out pairwise judgments for that family because the logistic fit absorbs the human-implied importance, so we expect a visible rank-agreement gain concentrated in the families with the largest divergence between a-priori and fitted weights, and near-parity where the two agree.

**vs. Unconstrained linear weight fit** — On a case where a checkpoint is only weakly or negatively predictive within a family (e.g., a checkpoint that saturates for all high-effort models), the baseline produces unstable signed coefficients that overfit the small held-out judgment set because it has no simplex constraint and only ~7 tasks per family. Our method instead keeps weights non-negative and summing to one because the simplex encodes the proportion prior, so we expect the unconstrained fit to show higher variance across bootstrap resamples and worse held-out rank agreement, with the gap widest on the sparsest families.

**vs. Global-weight CALIBRA-SCORE (no family split)** — On a case where two families assign opposite importance to the same checkpoint index (e.g., motion estimation vs. layout parsing), the baseline produces a single compromised weight vector that averages the two semantics because it pools all judgments. Our method instead fits separate weight vectors per family because checkpoint semantics differ across the eight families, so we expect the global variant to lose rank agreement specifically on the families whose fitted weights most disagree with the pooled vector, while matching ours on families aligned with the global average.

**vs. Independent per-family simplex fit (no shrinkage)** — On a case where a family has only ~7 tasks and the held-out judgment set is sparse, the baseline produces boundary-hugging, unstable coefficients because the events-per-variable ratio is far below the classical threshold for logistic identifiability. Our method instead shrinks each family's weights toward the a-priori MarrBench weights (or a global vector) via a single alpha estimated by leave-one-family-out CV, so we expect the independent fit to show higher bootstrap variance and worse held-out rank agreement, with the gap widest on the sparsest families and smallest where alpha_hat is near 0.

### What would falsify this idea

If calibrated weights produce rank agreement with held-out human judgments that is statistically indistinguishable from MarrBench's fixed a-priori weights, or if the gain is uniform across all eight families rather than concentrated in families where fitted and a-priori weights diverge, then the central claim that human-judgment-implied weighting improves benchmark validity is wrong. A second falsifier: if the shrinkage diagnostic alpha_hat is near 1 (indicating the linear-preference assumption is not supported) yet the method still reports a rank-agreement gain, the gain is not attributable to the claimed mechanism.

## References

1. MarrBench: Can Multimodal Agents Solve Classic Vision Tasks?
