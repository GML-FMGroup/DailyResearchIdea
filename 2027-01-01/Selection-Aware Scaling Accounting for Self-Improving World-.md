# Selection-Aware Scaling Accounting for Self-Improving World-Action Models

## Motivation

DreamOne improves generalization by selecting imagined rollouts with a video-understanding success oracle and finetuning on them, while Scaling Laws for Pre-training Agents and World Models characterizes loss-versus-size power laws under a fixed offline training distribution; neither work accounts for the fact that the effective training distribution is shaped by the model's own selection oracle. Consequently, scaling coefficients measured on offline data cannot be assumed to transfer to DreamOne's test-time loop, because oracle precision/recall and distribution shift change both the effective sample size and the selected-rollout distribution in ways that existing scaling fits do not observe.

## Key Insight

The scaling behavior of a selected self-generated dataset is governed by a selection-corrected effective sample size and a reweighted rollout distribution, so power-law coefficients estimated under the oracle's acceptance rule can be re-anchored to the offline distribution rather than treated as invariant.

## Method

**What it is.** We introduce **SASCA** (Selection-Aware Scaling Coefficient Accounting), a framework that takes offline rollouts with oracle labels, a DreamOne-style success oracle with an estimated rollout-dependent selection-propensity model, and a sweep of finetuning dataset sizes, and outputs selection-corrected power-law coefficients plus an effective-sample-size curve for the self-generated distribution.

**Load-bearing assumption (stated explicitly).** SASCA assumes that the oracle's selection propensity can be written as a function of observable rollout features, q(x) = P(oracle = 1 | v, y), and that this propensity model is calibrated on a held-out labeled set. Under this assumption, inverse-propensity weights are unbiased for the offline distribution and ESS(N) is a valid x-axis for the scaling fit. The assumption fails when the oracle's precision/recall varies with task or visual context in a way the propensity model does not capture; in that case the weights reflect an average selection propensity rather than the rollout-specific one, and the fitted slope absorbs oracle miscalibration. We therefore estimate q(x) rather than a single global scalar, and we report overlap/positivity diagnostics and a cluster-robust ESS so that the independence assumption is not silently load-bearing.

**How it works.**

```pseudocode
Inputs:
  D_off = {(v_i, y_i, p_i, c_i)}  # rollout video, oracle label, offline density p_i, task/trajectory cluster id c_i
  oracle                         # DreamOne-style video-understanding success oracle
  sizes N in [N_min, ..., N_max]
  model family M(theta)

1. Estimate rollout-dependent oracle propensity on a held-out labeled calibration set
   (n_cal = 512 rollouts, stratified by task and by imagined-vs-observed flag):
     features phi(v_i) = [task embedding (16-d), visual-context embedding (16-d),
                          imagined-vs-observed flag, oracle score]
     fit logistic propensity model q_hat(x_i) = sigmoid(w^T phi(v_i) + b)
       with L2 regularization lambda = 1e-2, 5-fold cross-validation on the calibration set
     calibrate q_hat with isotonic regression on the same held-out folds
     report stratified reliability diagram (10 bins) and Brier score per task cluster
     q_prec(c) = P(y=1 | oracle=1, cluster=c), q_rec(c) = P(y=1 | oracle=0, cluster=c)
       as the cluster-level summary of the same confusion matrix

2. For each rollout i, compute inverse-propensity weight:
     w_i = 1 / q_hat(x_i) if oracle_i = 1 else 1 / (1 - q_hat(x_i))
     clip q_hat to [0.05, 0.95] and report fraction of rollouts with q_hat < 0.10
       (positivity/overlap diagnostic)
     w_i <- w_i / mean(w)          # normalize to mean 1

3. Effective sample size for the selected set S_N:
     ESS(N) = (sum_{i in S_N} w_i)^2 / sum_{i in S_N} w_i^2
     cluster-robust ESS(N): replace each w_i by the cluster sum W_c = sum_{i in c} w_i
       and compute (sum_c W_c)^2 / sum_c W_c^2, reported alongside ESS(N)

4. Re-anchored loss-size fit:
     for each N:
        train M on S_N with weighted loss L_N = sum_i w_i * l(v_i, y_i) / sum_i w_i
        record L_N, ESS(N), and cluster-robust ESS(N)
     fit log L_N = a + b * log ESS(N)  # weighted least squares, weights = ESS(N)
     report slope b with cluster-bootstrap 95% CI (1000 resamples over task clusters)

5. Distribution-shift correction:
     estimate density ratio r_i = p_self(v_i) / p_off(v_i) via a 2-layer MLP classifier
       (hidden=256, GeLU, dropout 0.1) trained on 50/50 self-vs-offline rollouts,
       with 5-fold cross-validation and isotonic calibration of the classifier score
     w_i <- w_i * r_i ; renormalize ; recompute ESS and fit
Output:
  (a, b) selection-corrected coefficients, ESS(N) curve, shift-adjusted (a', b'),
  propensity calibration diagnostics, and overlap/positivity report
```

**Why this design.** We chose inverse-propensity weighting by a rollout-dependent oracle propensity model over naive rejection sampling because the oracle's false positives and false negatives are the direct mechanism by which DreamOne's selected set departs from the offline distribution, and because a single global precision/recall pair is misspecified when the judge is context-sensitive; we accept the cost that the propensity model must be calibrated on a labeled calibration set and that misspecified propensities bias the weights. We chose ESS as the x-axis of the power-law fit over raw dataset size N because selected rollouts are correlated and non-uniformly weighted, so N overstates the information content and would reproduce the Scaling Laws branch's fixed-distribution fit; the trade-off is that ESS is a scalar summary that discards higher-order distributional structure, which is why we also report a cluster-robust ESS. We chose a density-ratio classifier for the self-vs-offline shift over assuming the shift is captured by the oracle alone, because the video-understanding oracle in DreamOne can select rollouts that are rare in the offline data even when correctly labeled; the cost is an additional classifier that can itself be miscalibrated. Unlike standard scaling-law fitting (Scaling Laws for Pre-training Agents and World Models) and unlike DreamOne's unweighted test-time finetuning, SASCA couples the oracle's propensity model to the scaling fit, so a domain expert would not describe it as a variant of either: it changes the estimand from loss-vs-N to loss-vs-selection-corrected-ESS.

**Why it measures what we claim.** The inverse-propensity weight w_i measures the inverse probability that a rollout would be selected by the oracle, because the assumption that oracle labels are conditionally independent of the rollout given the true success label and the observable features phi(v_i) makes the Horvitz-Thompson reweighting unbiased for the offline distribution; this assumption fails when the oracle's precision/recall varies with task or visual context in a way phi(v_i) does not capture, in which case w_i reflects an average selection propensity rather than the rollout-specific one. ESS(N) measures effective data size under the selected distribution because the assumption that weighted samples are independent makes Kish's formula equal to the effective number of unweighted samples; this assumption fails when rollouts share trajectories or tasks, in which case ESS overstates independent information and the cluster-robust ESS is the relevant quantity. The density ratio r_i measures distribution shift between self-generated and offline rollouts because the assumption that a calibrated binary classifier's likelihood ratio equals the density ratio makes r_i the Radon-Nikodym derivative; this assumption fails under classifier overfitting, in which case r_i reflects memorization rather than shift. The fitted slope b measures the scaling exponent of the self-generated distribution because the assumption that loss follows a power law in effective data size makes b the exponent; this assumption fails when the loss curve is still in a pre-asymptotic regime, in which case b reflects the local slope rather than the asymptotic coefficient.

## Contribution

(1) SASCA, a selection-aware effective-data accounting framework that reweights oracle-selected rollouts by estimated precision/recall and distribution-shift density ratios and fits scaling laws against effective sample size rather than raw dataset size. (2) A design principle: scaling coefficients for self-generated test-time finetuning should be reported as a function of oracle precision/recall and shift, because fixed-distribution coefficients from offline scaling studies do not transfer when the selection oracle shapes the training distribution. (3) An ESS-vs-N diagnostic curve and shift-adjusted coefficient estimator that can be applied to any oracle-filtered self-improvement loop, not only DreamOne.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | DreamOne imagined-rollout corpus + Franka manipulation rollouts | Directly matches self-generated distribution under study |
| Primary metric | Held-out loss vs. ESS slope stability | Tests corrected estimand directly |
| Baseline | Naive loss-vs-N power-law fit | Tests whether selection correction matters |
| Baseline | Unweighted DreamOne test-time finetuning | Tests oracle-selection bias effect |
| Baseline | Oracle-only shift correction (no density ratio) | Tests whether shift correction adds value |
| Baseline | Global-scalar oracle confusion reweighting | Tests whether rollout-dependent propensity matters |
| Ablation-of-ours | SASCA without oracle confusion reweighting | Isolates inverse-propensity weighting contribution |
| Ablation-of-ours | SASCA with cluster-robust ESS | Tests independence assumption in ESS |
| Diagnostic | Propensity calibration (10-bin reliability diagram, Brier score per task cluster) | Tests conditional-independence assumption |
| Diagnostic | Overlap/positivity report (fraction of rollouts with q_hat < 0.10) | Tests whether weights are well-defined |

### Why this setup validates the claim

The central claim is that scaling coefficients estimated from self-generated, oracle-selected rollouts are biased unless selection propensity and distribution shift are corrected, and that ESS is the right x-axis. The naive loss-vs-N fit baseline tests the sub-claim that raw dataset size overstates information content when selected rollouts are correlated and non-uniformly weighted; if our ESS-based fit differs systematically, that supports the estimand change. The unweighted DreamOne test-time finetuning baseline tests the sub-claim that oracle false positives and false negatives distort the learned distribution, because it uses the selected set without any propensity correction. The oracle-only shift baseline tests whether the density-ratio classifier captures residual shift that the propensity model alone misses. The global-scalar oracle confusion baseline tests the load-bearing assumption directly: if a single global q_prec/q_rec pair yields the same slope as our rollout-dependent q_hat(x), then the propensity model is not needed and the simpler scalar is sufficient; if the slopes differ, the assumption that propensity is rollout-independent is empirically false. The ablation isolates the contribution of inverse-propensity weighting, and the cluster-robust ESS ablation tests whether the independence assumption in Kish's formula is load-bearing. The primary metric—stability of the fitted slope across dataset-size sweeps and across oracle precision/recall regimes—is the right one because the claim is about coefficient estimation, not raw task performance, so a slope that shifts under selection is the direct signature of the predicted bias. The propensity calibration diagnostic (reliability diagram and Brier score per task cluster) is the direct test of the conditional-independence assumption that makes the weights unbiased; if the reliability diagram is flat and Brier scores are low across clusters, the assumption is supported, and if not, the slope estimate is known to absorb miscalibration.

### Expected outcome and causal chain

**vs. Naive loss-vs-N power-law fit** — On a case where the oracle selects a small, correlated subset of rollouts (e.g., repeated successful trajectories from one task variation), the naive fit produces an artificially steep slope because raw N counts correlated samples as independent information. Our method instead re-anchors the x-axis on ESS, which collapses the effective count for correlated rollouts, so we expect the naive slope to be noticeably steeper than the ESS-corrected slope, with the gap growing as oracle precision drops and the selected set becomes more redundant.

**vs. Unweighted DreamOne test-time finetuning** — On a case where the oracle has moderate precision and admits false-positive rollouts that are visually plausible but physically invalid, the unweighted baseline produces a loss curve that flattens prematurely because the selected set is contaminated with low-quality samples. Our method instead down-weights oracle-positive rollouts by the estimated propensity, so we expect the corrected loss curve to show a steeper, more consistent decline and a slope estimate that is stable across oracle precision levels rather than drifting with contamination rate.

**vs. Oracle-only shift correction (no density ratio)** — On a case where the video-understanding oracle correctly labels rollouts that are rare in the offline distribution (e.g., novel object configurations), the oracle-only baseline produces a slope estimate that still reflects the offline density because it cannot reweight for the self-vs-offline shift. Our method instead applies the density-ratio classifier, so we expect the shift-adjusted slope to differ from the oracle-only slope specifically on subsets where self-generated rollouts are underrepresented offline, with parity on subsets where the distributions overlap.

**vs. Global-scalar oracle confusion reweighting** — On a case where the oracle's precision varies across task clusters (e.g., high precision on tabletop pick-and-place, low precision on deformable-object tasks), the global-scalar baseline assigns the same weight to rollouts from both clusters, so its slope estimate is pulled toward the high-precision cluster and its ESS(N) curve overstates the effective count in the low-precision cluster. Our method instead uses q_hat(x) estimated from task and visual-context features, so we expect the rollout-dependent slope to differ from the global-scalar slope specifically when the per-cluster reliability diagram shows non-uniform calibration, and to agree when the reliability diagram is flat across clusters.

**vs. SASCA without oracle confusion reweighting (ablation)** — On a case where the oracle has moderate precision and admits false-positive rollouts, the ablation uses unweighted loss on the selected set, so its slope estimate drifts with contamination rate in the same way as the unweighted DreamOne baseline. Our method instead applies inverse-propensity weights, so we expect the ablation's slope to track the unweighted baseline and to differ from the full method by an amount that grows as oracle precision drops.

**vs. SASCA with cluster-robust ESS (ablation)** — On a case where selected rollouts share trajectories or task clusters, the standard Kish ESS treats them as independent and overstates the effective count, so its slope is biased toward the naive loss-vs-N slope. The cluster-robust ESS instead aggregates weights within each task/trajectory cluster before computing the effective count, so we expect the cluster-robust slope to be steeper than the standard ESS slope on clustered subsets and to converge to the standard ESS slope when clusters are singletons.

### What would falsify this idea

If the ESS-corrected slope is indistinguishable from the naive loss-vs-N slope across all oracle precision/recall regimes, then selection propensity does not materially bias the scaling fit and the central claim is wrong. Likewise, if the density-ratio correction produces no systematic difference from oracle-only correction on the shift-heavy subsets, then the shift mechanism is not operative as claimed. If the rollout-dependent propensity model produces the same slope as the global-scalar confusion baseline across all task clusters, then the load-bearing assumption of rollout-independent propensity is empirically adequate and the more complex propensity model is unnecessary.

## References

1. DreamOne: Video-Only Dreaming Enables Self-Improving Unified World-Action Models
