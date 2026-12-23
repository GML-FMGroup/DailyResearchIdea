# Calibrated Verifier Auditing for Self-Evolving Video-Language Annotation

## Motivation

Self-evolving annotation engines such as VideoFoundry treat verifier assessments of the target VideoLLM as a faithful proxy for annotation quality, so when the annotation policy shifts, the verifier can become systematically miscalibrated and the loop reinforces annotation errors instead of correcting them. The root cause is structural: the verifier is both the signal that drives policy updates and the object whose reliability is never independently audited, so distribution shift in annotation policies is never separated from genuine improvements in target-model performance. This gap recurs across agentic annotation pipelines that rely on verifier feedback without a held-out anchor, making calibration soundness the critical bottleneck for scalable video-language data annotation.

## Key Insight

A verifier's reliability under annotation-policy shift is only identifiable if its scores are periodically anchored to an independent held-out annotation-quality signal, and gating policy updates on drift-tested conformal calibration converts unexamined reinforcement into a controlled, auditable self-evolution loop.

## Method

## What it is

**CVA-VideoFoundry** (Calibrated Verifier-Audit VideoFoundry) augments VideoFoundry's collector/annotator loop with a verifier-audit layer that takes verifier scores on a held-out audit set of human- or ground-truth-annotated video clips and outputs a calibrated reliability weight per verifier, a drift flag, and a gated annotation-policy update. The load-bearing assumption is stated explicitly: the held-out audit set H is assumed exchangeable with the policy-update data, so the conformal residual quantile q_hat_t computed on H is treated as a valid calibration certificate for verifier scores on newly collected, policy-shifted videos. Because this assumption can fail under policy-induced shift, the audit layer also computes a signed residual bias and a two-sample residual-distribution diagnostic on the current update batch, and the drift gate is two-sided (quantile change plus signed bias change) so mean-preserving miscalibration is detectable.

## How it works

```pseudocode
Inputs:
  H = held-out audit set {(video_i, human_annotation_i, quality_label_i)}   # size >= 200, never used for policy updates
  V = verifier scoring function s(video, annotation) -> score in [0,1]
  A = annotator with policy pi_t
  C = collector with query set Q_t
  alpha = 0.10            # conformal miscoverage level
  tau_drift = 0.05       # max allowed calibration drift (quantile)
  tau_bias = 0.05        # max allowed absolute change in signed residual bias
  k_audit = 20            # audit cadence in policy-update steps
  w_min = 0.25            # minimum reliability weight to permit a policy update
  n_batch = 32            # fresh human-annotated clips sampled per audit round from current collector output
  p_test = 0.01           # significance level for two-sample residual-distribution test

Phase 0 - Initial anchor (t = 0):
  scores_H = { V(v_i, a_i) for (v_i, a_i, y_i) in H }
  residuals_H = { |scores_H_i - y_i| }
  signed_H = { scores_H_i - y_i }
  q_hat = Quantile(residuals_H, ceil((1-alpha)*(|H|+1)) / |H|)   # split-conformal threshold
  bias_hat = mean(signed_H)                                      # signed residual bias
  reliability_0 = 1 - mean(residuals_H) / max_residual

Phase 1 - Collect and annotate (unchanged from VideoFoundry):
  videos_t = C(Q_t)
  annotations_t = A(videos_t; pi_t)
  verifier_scores_t = V(videos_t, annotations_t)

Phase 2 - Verifier audit (every k_audit policy-update steps):
  # (a) Historical reference on fixed H
  scores_H_t = { V(v_i, a_i) for (v_i, a_i, y_i) in H }
  residuals_H_t = { |scores_H_t_i - y_i| }
  signed_H_t = { scores_H_t_i - y_i }
  q_hat_H_t = Quantile(residuals_H_t, ceil((1-alpha)*(|H|+1)) / |H|)
  bias_H_t = mean(signed_H_t)

  # (b) Fresh policy-conditioned audit batch from current collector output distribution
  #     stratified by refined query set Q_t; human-annotated on the fly
  B_t = sample_stratified(videos_t, Q_t, n=n_batch)   # fresh human labels y_B
  scores_B_t = { V(v_i, a_i) for (v_i, a_i, y_i) in B_t }
  residuals_B_t = { |scores_B_t_i - y_i| }
  signed_B_t = { scores_B_t_i - y_i }
  q_hat_B_t = Quantile(residuals_B_t, ceil((1-alpha)*(|B_t|+1)) / |B_t|)
  bias_B_t = mean(signed_B_t)

  # (c) Two-sample residual-distribution diagnostic (detects when exchangeability A breaks)
  p_val_t = two_sample_test(residuals_H_t, residuals_B_t)   # e.g. Kolmogorov-Smirnov
  exchangeability_broken_t = (p_val_t < p_test)

  # (d) Drift statistics (two-sided: quantile + signed bias)
  drift_q_t = |q_hat_B_t - q_hat| / max(q_hat, eps)
  drift_b_t = |bias_B_t - bias_hat| / max(|bias_hat|, eps)
  drift_t = max(drift_q_t, drift_b_t)
  reliability_t = 1 - mean(residuals_B_t) / max_residual

  if drift_t > tau_drift or reliability_t < w_min or exchangeability_broken_t:
      # distribution shift detected: re-anchor before any policy update
      q_hat = q_hat_B_t
      bias_hat = bias_B_t
      flag_policy_update_blocked = True
  else:
      q_hat = 0.5 * q_hat + 0.5 * q_hat_B_t      # exponential smoothing of anchor
      bias_hat = 0.5 * bias_hat + 0.5 * bias_B_t
      flag_policy_update_blocked = False

Phase 3 - Gated annotation-policy update:
  if flag_policy_update_blocked:
      pi_{t+1} = pi_t                          # freeze policy; trigger re-calibration
      Q_{t+1} = C.refine(Q_t; verifier_scores_t)   # collector may still refine queries
  else:
      # conformal-weighted policy gradient: down-weight verifier signals whose
      # scores fall outside the calibrated interval [y_i - q_hat, y_i + q_hat]
      w_t = reliability_t
      pi_{t+1} = A.update_policy(pi_t, verifier_scores_t, weight=w_t)
      Q_{t+1} = C.refine(Q_t; verifier_scores_t)

Outputs:
  pi_T (final annotation policy), Q_T (final query set),
  audit_log = {(t, q_hat_B_t, bias_B_t, drift_t, p_val_t, reliability_t, blocked)}
```

## Why this design

We chose a split-conformal anchor on a held-out audit set over an in-loop self-consistency check because the verifier is the object being audited, so any check that reuses the verifier's own scores on the policy-update data is circular and cannot detect systematic drift; the cost is that the audit set must be held out and never used for policy updates, which reduces the effective training data by |H|. We chose a hard drift gate (freeze policy when drift exceeds tau_drift) over a soft penalty because VideoFoundry's loop is iterative and a soft penalty can still accumulate miscalibrated updates across many steps; the cost is slower adaptation when the drift is transient. We chose conformal quantile re-estimation over a learned reliability head because the audit set is small and a learned head would overfit to the same distribution shift it is meant to detect; the cost is that the conformal interval assumes exchangeability between audit and update distributions, which we explicitly test via the drift statistic. We chose a rolling, policy-conditioned audit batch B_t sampled from the current collector output distribution, stratified by Q_t, because a fixed pre-shift H cannot represent the shift the gate is meant to detect; the cost is n_batch=32 fresh human labels per audit round. We chose a two-sided drift statistic (quantile plus signed residual bias) because a mean-preserving bias can leave q_hat flat; the cost is an extra bias threshold tau_bias. This is not a variant of VideoFoundry's verifier-feedback refinement: VideoFoundry uses verifier assessments directly as the policy-update signal, whereas CVA-VideoFoundry makes the verifier's calibration state an explicit, audited quantity that can block updates, a structural change that domain experts would recognize as an audit layer rather than a hyperparameter tweak.

## Why it measures what we claim

The conformal quantile q_hat_B_t measures verifier calibration under the current annotation policy because it is computed as the (1-alpha) empirical quantile of absolute residuals between verifier scores and human quality labels on a fresh batch B_t sampled from the current collector output distribution, stratified by Q_t; this assumes B_t is exchangeable with the policy-update data, and this assumption fails when the collector's refined queries induce a shift not represented in B_t, in which case q_hat_B_t reflects the audit-batch residual distribution rather than the true update-distribution calibration. The drift statistic drift_t measures distribution shift in verifier reliability because it tracks the relative change in q_hat and in signed residual bias across audit rounds, under the assumption that a stable q_hat and stable bias imply a stable verifier-policy relationship; this assumption fails when a shift affects higher moments but not the quantile or mean, in which case drift_t reflects quantile and mean stability rather than full calibration stability. The reliability weight w_t measures the trustworthiness of verifier signals for policy updates because it is derived from the calibrated residual distribution on B_t, under the assumption that lower mean residual implies higher fidelity of verifier scores to human annotation quality; this assumption fails when the verifier is systematically biased in a direction that preserves mean absolute residual, in which case w_t reflects residual magnitude rather than directional fidelity. The two-sample residual-distribution test p_val_t measures whether the exchangeability assumption linking H to the current update distribution still holds because it compares residuals_H_t and residuals_B_t; this assumption fails when the test lacks power at small n_batch, in which case p_val_t reflects sampling noise rather than true distributional divergence. The policy-update gate measures whether self-evolution is safe to continue because it blocks updates when drift_t exceeds tau_drift, w_t falls below w_min, or exchangeability_broken_t is true, under the assumption that these thresholds separate benign from harmful drift; this assumption fails when harmful drift is gradual and stays below thresholds, in which case the gate reflects threshold compliance rather than true safety.

## Contribution

(1) A calibrated verifier-audit layer (CVA-VideoFoundry) that introduces held-out conformal anchoring and drift-gated policy updates into VideoFoundry's self-evolving annotation loop. (2) A design principle showing that verifier reliability under annotation-policy shift must be treated as an auditable, drifting quantity rather than a fixed assumption, with a concrete gating mechanism that freezes policy updates when calibration drifts. (3) An audit protocol and logging schema for tracking verifier calibration across self-evolution rounds, enabling post-hoc diagnosis of annotation-quality degradation.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | VideoFoundry six-benchmark suite | Matches original multi-domain collection-and-annotation setting |
| Dataset (audit) | Existing human-annotated subsets of LongVideoBench and SUTD-TrafficQA | Builds H without new label collection |
| Primary metric | Held-out annotation quality (human-rated) | Directly tests policy quality, not verifier self-agreement |
| Secondary metric | Audit-label cost per unit annotation quality | Reports cost-quality trade-off for practitioners |
| Baseline | VideoFoundry | Tests whether audit layer adds value over verifier-feedback loop |
| Baseline | Fixed-policy agentic pipeline | Tests whether gating beats non-adaptive annotation policies |
| Baseline | Verifier-confidence thresholding | Tests whether conformal audit beats naive score filtering |
| Ablation-of-ours | CVA-VideoFoundry without drift gate | Isolates the role of the hard block on updates |
| Ablation-of-ours | CVA-VideoFoundry with fixed pre-shift H only (no rolling B_t) | Isolates the role of the policy-conditioned audit batch |
| Ablation-of-ours | CVA-VideoFoundry without signed-bias term | Isolates the role of two-sided drift detection |
| Controlled test | Synthetic-shift injection (known fraction of systematically biased annotations) | Grounds q_hat_t and drift_t in known ground truth |

### Why this setup validates the claim

The central claim is that making verifier calibration an explicit, audited quantity—rather than using verifier scores directly as a policy-update signal—prevents miscalibrated self-evolution and improves the quality of automatically generated video-language annotations. The six-benchmark VideoFoundry suite is the right dataset because it spans diverse domains (robotics, medical, general video) where distribution shift between collected videos and the target benchmark is the exact condition under which verifier calibration should degrade. Comparing against VideoFoundry isolates the contribution of the audit layer; comparing against a fixed-policy pipeline tests whether adaptive refinement is even needed; comparing against verifier-confidence thresholding tests whether the conformal quantile adds anything beyond a simple score cutoff. The ablation without the drift gate is the decisive control: if the gate is doing the work, removing it should reproduce the baseline's failure pattern on shift-heavy subsets while leaving stable subsets unchanged. The ablation with fixed pre-shift H only tests the load-bearing exchangeability assumption directly: if the rolling policy-conditioned batch B_t is what detects shift, removing it should make the gate blind on domain-shift subsets. The synthetic-shift injection provides a known ground truth for the calibration statistic: injecting a known fraction of systematically biased annotations should produce a monotonic response in q_hat_t and drift_t, grounding the audit in controlled evidence rather than relying solely on the exchangeability assumption. Human-rated annotation quality is the right primary metric because it is the ground truth the verifier is supposed to approximate; verifier scores themselves would be circular. Together these choices form a falsifiable test: the method should win specifically where verifier reliability drifts, and should show parity where it does not.

### Expected outcome and causal chain

**vs. VideoFoundry** — On a case where the collector's refined queries pull in videos from a domain underrepresented in the verifier's original assessment distribution, VideoFoundry continues updating its annotation policy using verifier scores that are now systematically miscalibrated, so the policy drifts toward whatever the verifier over-rewards. Our method instead detects the shift through the conformal quantile change and signed-bias change on the fresh policy-conditioned audit batch B_t and freezes the policy update until re-anchoring, so we expect a noticeable quality gap concentrated on the domain-shift benchmarks and near-parity on the stable general-video benchmarks.

**vs. Fixed-policy agentic pipeline** — On a case where the target benchmark requires annotation conventions the initial policy handles poorly, the fixed-policy baseline never adapts and produces consistently mediocre annotations regardless of how much video it collects. Our method instead allows policy updates whenever the audit confirms verifier reliability is stable, so we expect our method to match the fixed policy on stable domains and clearly outperform it on domains where the initial policy is weak but the verifier is trustworthy.

**vs. Verifier-confidence thresholding** — On a case where the verifier is confidently wrong—assigning high scores to annotations that violate human quality labels—thresholding accepts those annotations because it only inspects the verifier's own confidence. Our method instead compares verifier scores against held-out human labels and derives a calibrated residual quantile and signed bias, so miscalibrated high-confidence signals are down-weighted or blocked. We expect the gap to appear specifically on subsets where verifier confidence and human quality diverge, with parity where confidence is well-calibrated.

**vs. CVA-VideoFoundry without drift gate** — On a case where the collector's refined queries induce a domain shift, the no-gate ablation continues updating the policy with miscalibrated verifier scores, reproducing the VideoFoundry failure pattern. Our method blocks the update when drift_t exceeds tau_drift or exchangeability_broken_t is true, so we expect the full method to outperform the no-gate ablation specifically on shift-heavy subsets and to match it on stable subsets.

**vs. CVA-VideoFoundry with fixed pre-shift H only** — On a case where the collector's refined queries pull in a new domain, the fixed-H ablation computes q_hat_t on the stale pre-shift audit set, so q_hat_t can remain flat while the verifier is badly miscalibrated on the new domain and the gate reports no drift. Our method samples a fresh policy-conditioned audit batch B_t from the current collector output distribution, so we expect the full method to detect the shift and block harmful updates where the fixed-H ablation does not.

**vs. CVA-VideoFoundry without signed-bias term** — On a case where the verifier over-rewards a new domain's annotation style while keeping mean absolute residual constant, the no-bias ablation sees a flat q_hat_t and permits the harmful update. Our method tracks signed residual bias and blocks when drift_b_t exceeds tau_bias, so we expect the full method to detect mean-preserving miscalibration that the quantile-only gate misses.

### What would falsify this idea

If the audit-gated method shows a uniform gain across all benchmarks and subsets rather than concentrating on domain-shift and verifier-miscalibration cases, or if removing the drift gate produces no degradation relative to the full method, or if the synthetic-shift injection fails to produce a monotonic response in q_hat_t and drift_t, then the claimed mechanism—calibration-aware gating—is not what is producing the improvement and the central claim is wrong.

## References

1. VideoFoundry: A Self-Evolving Agentic Data Engine for Scalable Video Collection and Annotation
