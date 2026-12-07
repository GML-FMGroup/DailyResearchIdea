# Compute-Accounted Step-Adaptive Supervision for Rollout-Distribution Matching

## Motivation

Existing diffusion fine-tuning methods that align sampling states to data, such as DaRo (The True Teacher Is Data: Matching Diffusion Rollouts to Data Distributions), supervise every rollout step with a frozen-encoder energy-distance loss but provide no accounting of how many target samples, rollout steps, or encoder forward passes are needed to achieve a given distribution shift; SaRA similarly optimizes a sparse weight matrix without bounding the sample complexity of its task-specific objective. Structurally, the field lacks a cost-aware stopping rule that ties per-step supervision to a measurable marginal contribution to the distributional discrepancy, so compute is spent uniformly across steps regardless of whether a step's rollout states are already aligned. This shared residual gap across both branches means fine-tuning either branch remains a compute-unaccounted procedure rather than a principled, budget-aware one.

## Key Insight

The per-step energy-distance gap between rollout-state features and equally noised target features is a sufficient statistic for the marginal distributional benefit of supervising that step, so a threshold on its reduction rate yields a step-adaptive supervision schedule whose total encoder cost is controlled by the sum of per-step marginal gains rather than by the number of rollout steps.

## Method

**What it is.** We introduce CASM (Compute-Accounted Step-adaptive Matching), a wrapper around DaRo-style rollout-distribution matching that takes as input a pre-trained diffusion model, a target image set of size N, two independently trained frozen visual encoders f1 and f2 (e.g., CLIP ViT-L/14 and DINOv2 ViT-L/14), a total encoder-forward budget B, and outputs a trained model plus a per-step supervision mask and a certified per-step distribution-shift certificate. CASM decides, per rollout step, whether to spend encoder forward passes and a gradient update, and it reports a compute-accounted empirical certificate that the cumulative matched distribution shift scales with the sum of accepted per-step gains divided by the square root of N. The load-bearing assumption is stated explicitly: the per-step energy distance E_s = ED(f(x_s), f(D_s)) in a frozen encoder's feature space is a monotone, unbiased sufficient statistic for the marginal distributional benefit of supervising rollout step s, so that a threshold on E_s/E_s_pilot correctly identifies which steps are worth spending encoder forwards on. To make this assumption verifiable rather than assumed, CASM replaces the single-encoder energy distance with a two-encoder agreement criterion and replaces the point-estimate pilot ratio with a bootstrap confidence interval on E_s/E_s_pilot.

**How it works.**

```pseudocode
Input: student model M, target images D (|D|=N), frozen encoders f1, f2, budget B (encoder forwards)
Hyperparams: window W=5, threshold tau=0.02 (relative marginal-gain rate), min_steps=3, max_steps=K=50,
             pilot subsample n0=64, bootstrap resamples B_boot=200, confidence level 0.95,
             agreement tolerance delta=0.15 (max allowed relative disagreement between encoders)
Initialize: active_mask = {all steps}, gain_history = {}

Phase 1: Pilot calibration (cost: W * |D| * 2 encoder forwards, one per encoder)
  For each of W random rollout steps s in [1..K]:
    Sample rollout states x_s from M; noise D to level s -> D_s
    Compute E_s^(1) = ED(f1(x_s), f1(D_s)) on a fixed subsample of size n0=64
    Compute E_s^(2) = ED(f2(x_s), f2(D_s)) on the same subsample
    Compute agreement a_s = |E_s^(1) - E_s^(2)| / max(E_s^(1), E_s^(2), 1e-8)
    If a_s > delta: mark step s as encoder-disagreement; exclude from pilot ranking and set E_s_pilot = max(E_s^(1), E_s^(2))
    Else: set E_s_pilot = (E_s^(1) + E_s^(2)) / 2
  Sort steps by E_s_pilot; set pilot_rank[s] = rank

Phase 2: Cost-aware step-adaptive training
  spent = W * |D| * 2
  For epoch in 1..T:
    For step s in order of decreasing pilot_rank:
      if spent + 2 * n_s > B: mark s inactive; continue
      Sample batch of rollout states x_s (size n_s = min(256, remaining budget // 2))
      Noise fresh target batch D_s (size n_s)
      Compute E_s^(1) = ED(f1(x_s), f1(D_s)); E_s^(2) = ED(f2(x_s), f2(D_s)); spent += 2 * n_s
      Compute agreement a_s = |E_s^(1) - E_s^(2)| / max(E_s^(1), E_s^(2), 1e-8)
      If a_s > delta: skip gradient update for step s; record encoder-disagreement flag; continue
      Compute E_s = (E_s^(1) + E_s^(2)) / 2
      Compute bootstrap 95% CI [L_s, U_s] on E_s / E_s_pilot via B_boot=200 resamples of the n_s paired feature sets
      If s not in active_mask and L_s > tau: reactivate s
      If U_s < tau and len(gain_history[s]) >= min_steps:
        mark s inactive; record certificate C_s = E_s / E_s_pilot
      Else:
        Apply step-local gradient of E_s to M (only step s parameters); record E_s in gain_history[s]
  Return M, active_mask, certificates {C_s}, encoder-disagreement flags

Phase 3: Compute-accounted certificate aggregation
  Report total encoder forwards spent, per-step C_s, encoder-disagreement flags, and the aggregate
  R = (1/K) * sum_s C_s * sqrt(n_s / N)
  as the empirical matched-shift-to-cost ratio.
```

**Why this design.** We chose a pilot calibration pass over an online-only marginal-gain estimate because the pilot gives a stable reference E_s_pilot against which the relative threshold tau is meaningful, accepting the cost that W*|D|*2 forwards are spent before any training gradient. We chose a relative threshold on E_s/E_s_pilot rather than an absolute energy-distance cutoff because absolute energy distances are scale-dependent across encoders and target sets, accepting the cost that a poorly calibrated pilot (small W) can mis-rank steps. We chose step-local gradient updates (inherited from DaRo) over full-rollout backpropagation because it keeps the per-step cost O(n_s) encoder forwards and avoids the memory blowup of differentiating through K steps, accepting the cost that cross-step interactions are not optimized jointly. We chose a reactivation rule over a one-shot pruning of steps because rollout distributions drift during training, accepting the cost that reactivated steps consume budget late in training. We chose a two-encoder agreement criterion over a single frozen encoder because a single encoder can collapse distinct rollout states to similar features (e.g., a texture-biased encoder ignoring layout), accepting the cost that each step evaluation now requires two encoder forwards instead of one. We chose a bootstrap confidence interval on E_s/E_s_pilot over a point-estimate ratio because the pilot estimate with n0=64 is high-variance, accepting the cost that each step evaluation requires B_boot=200 resamples of the n_s paired feature sets (negligible relative to the encoder forward cost). A domain expert would not describe CASM as a variant of DaRo because DaRo has no stopping rule, no budget, no encoder-agreement check, and no certificate; CASM's contribution is the cost-accounted, threshold-driven supervision schedule, not the matching loss itself.

**Why it measures what we claim.** The per-step energy distance E_s = (ED(f1(x_s), f1(D_s)) + ED(f2(x_s), f2(D_s)))/2 measures the marginal distributional benefit of supervising step s because the assumption that the frozen encoders' token-feature distributions are sufficient statistics for the rollout-state distribution at that noise level makes energy distance in feature space monotone in the true state-distribution discrepancy, and the two-encoder agreement criterion (a_s <= delta=0.15) ensures that a step is only supervised when both encoders agree on the discrepancy; this assumption fails when both encoders collapse distinct states to similar features (e.g., both texture-biased), in which case E_s reflects feature-space mismatch rather than true distributional shift, and the encoder-disagreement flag is reported as a diagnostic. The relative threshold tau on E_s/E_s_pilot measures whether a step's remaining discrepancy is negligible because the assumption that the pilot estimate E_s_pilot is an unbiased reference for the step's initial discrepancy makes the ratio a normalized gain rate; this assumption fails when the pilot sample n0=64 is too small relative to the step's variance, in which case the ratio reflects sampling noise rather than true marginal gain, and the bootstrap 95% CI [L_s, U_s] on the ratio makes this failure visible: a step is deactivated only when U_s < tau, so sampling noise that inflates the ratio's variance widens the CI and prevents premature deactivation. The aggregate R = (1/K) sum_s C_s sqrt(n_s/N) measures the cost-accounted matched shift because the assumption that per-step energy distances concentrate at rate 1/sqrt(n_s) (a standard empirical-process assumption for the energy-distance statistic) makes the sum of normalized certificates a compute-weighted discrepancy proxy; this assumption fails when target images are not representative of the rollout distribution, in which case R reflects target-set bias rather than matched shift, and we report the fitted exponent from the log-log E_s versus n_s plot as an empirical check on the 1/sqrt(n_s) rate.

## Contribution

['A compute-accounted, step-adaptive supervision schedule (CASM) for rollout-distribution matching that couples a relative marginal-gain threshold to a total encoder-forward budget and produces a per-step activation mask.', 'A per-step empirical certificate C_s = E_s / E_s_pilot and an aggregate compute-accounted ratio R that reports matched distribution shift per encoder forward, enabling budget-aware comparison across fine-tuning runs.', 'A reactivation rule that adapts the supervision mask to rollout-distribution drift during training, distinguishing CASM from static step selection.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Target image sets on Qwen-Image / HunyuanImage-3.0 | Matches DaRo's reported black-box generators and target-set setting |
| Primary metric | Matched-shift-to-cost ratio R at fixed encoder-forward budget B | Directly measures the compute-accounted claim, not just quality |
| Baseline | DaRo (uniform all-step rollout matching) at the same total encoder-forward budget B | Tests whether adaptive step selection beats uniform supervision at matched compute |
| Baseline | Random step-subset schedule at budget B (uniformly sample active steps until budget exhausted) | Tests whether any budget-aware scheduling suffices, isolating the pilot-relative statistic |
| Baseline | Teacher-based post-training | Tests whether data-only matching avoids teacher-distribution lock-in |
| Baseline | Reward-based post-training | Tests whether distribution matching beats scalar reward guidance |
| Ablation-of-ours | CASM with fixed absolute threshold (no pilot ratio) | Isolates the relative-threshold calibration sub-claim |
| Ablation-of-ours | CASM with single encoder f1 only (no two-encoder agreement) | Isolates the encoder-agreement sub-claim |
| Ablation-of-ours | CASM with point-estimate pilot ratio (no bootstrap CI) | Isolates the bootstrap-CI sub-claim |

### Why this setup validates the claim

The central claim is that CASM spends a fixed encoder-forward budget more effectively than uniform rollout-distribution matching by concentrating supervision where per-step discrepancy remains high, and that this concentration is visible as a higher matched-shift-to-cost ratio R. DaRo at the same budget B is the right primary baseline because it shares CASM's loss and step-local gradient structure, so any gap must come from the adaptive schedule rather than from the matching objective itself — this isolates the schedule sub-claim. The random step-subset schedule at budget B is the decisive control for the novelty claim: it holds the budget and the step-local gradient structure fixed and varies only the step-selection rule, so a gap between CASM and this baseline attributes the effect to the pilot-relative marginal-gain statistic rather than to budget accounting alone. Teacher-based and reward-based baselines test the orthogonal sub-claim that data-only matching avoids the teacher-distribution and reward-hacking failure paths; if CASM beats them but only matches DaRo, the schedule contribution is unproven. The fixed-absolute-threshold ablation is the decisive control for the calibration sub-claim: it holds the matching loss, budget, and reactivation rule fixed and varies only the pilot-relative calibration, so a gap between CASM and this ablation attributes the effect to the tau ratio rather than to budget accounting alone. The single-encoder and point-estimate-pilot ablations isolate the two robustness repairs: a gap between CASM and the single-encoder ablation attributes the effect to the encoder-agreement criterion, and a gap between CASM and the point-estimate-pilot ablation attributes the effect to the bootstrap CI. R is the correct primary metric because it normalizes matched shift by encoder forwards, so a method that simply spends more compute cannot win; only a method that spends compute on higher-gain steps can. Quality and diversity are secondary readouts that confirm R is not being gamed by degenerate matching. To ground the aggregation formula, we plot E_s versus n_s on log-log axes for a fixed step across multiple target sets and encoders and report the fitted exponent with a 95% confidence interval; the 1/sqrt(n_s) concentration claim predicts a slope of -0.5, and a fitted slope outside [-0.7, -0.3] would indicate that R's normalization is mis-specified.

### Expected outcome and causal chain

**vs. DaRo (uniform all-step rollout matching at budget B)** — On a case where the target set has strong style signal concentrated in early-to-mid noise levels while late steps already match the pre-trained model, DaRo spends equal encoder forwards on all K steps, so late steps consume budget on near-zero marginal gain and the per-step losses are dominated by low-information steps. CASM's pilot ranking flags those late steps as low-discrepancy and its tau threshold deactivates them, redirecting the freed budget to the high-gain mid steps. We expect a visible gap in R at matched total budget, concentrated on target sets with heterogeneous per-step difficulty, with near-parity on homogeneous target sets where all steps carry similar discrepancy.

**vs. Random step-subset schedule at budget B** — On a case where per-step discrepancy is heterogeneous, the random schedule spends budget on a uniformly random subset of steps, so its expected R is a budget-weighted average of per-step gains and it cannot concentrate on the high-gain steps. CASM's pilot ranking and tau threshold concentrate budget on the steps with the largest E_s/E_s_pilot, so its R should exceed the random schedule's R by an amount that grows with the variance of per-step discrepancy across steps. We expect the gap to be largest on target sets with heterogeneous per-step difficulty and to shrink toward zero on homogeneous target sets, where the random schedule is already near-optimal.

**vs. Teacher-based post-training** — On a case where the target image set departs from the teacher's output distribution (e.g., a distinctive illustration style absent from the teacher's training mix), teacher-based post-training pulls the student toward the teacher's scores, so the student reproduces teacher-typical textures and the output distribution stays anchored near the teacher rather than the target. CASM derives supervision only from target images, so its gradient at each active step pushes rollout-state feature distributions toward noised target distributions directly. We expect CASM to show a larger shift toward the target distribution and higher sample diversity than teacher-based post-training, with the gap widening as the target set moves further from the teacher's distribution.

**vs. Reward-based post-training** — On a case where the reward model is a proxy that under-rewards rare but valid target modes, reward-based post-training collapses toward the high-reward mode, so diversity drops while image quality scores stay high. CASM's energy-distance objective matches the full feature distribution rather than a scalar, so mode coverage is preserved by construction at active steps. We expect CASM to match reward-based post-training on quality while retaining substantially more sample diversity, and to show this divergence most clearly on target sets with multi-modal content where the reward proxy is most misspecified.

**vs. CASM with fixed absolute threshold (no pilot ratio)** — On a case where the frozen encoder's feature scale differs from the pilot run's encoder (e.g., a different encoder family with larger feature norms), an absolute energy-distance cutoff is either too loose or too tight, so the ablation either never deactivates steps (wasting budget) or deactivates everything early (starving training). The pilot-relative tau normalizes by E_s_pilot, so the same tau is meaningful across encoders and target scales. We expect CASM to show a stable R across encoder choices while the ablation's R swings widely, with the gap largest on the encoder whose scale is furthest from the calibration assumption.

**vs. CASM with single encoder f1 only (no two-encoder agreement)** — On a case where f1 is texture-biased and collapses distinct rollout states to similar features, the single-encoder ablation's E_s reflects feature-space mismatch rather than true distributional shift, so its tau threshold deactivates steps that actually carry high marginal gain. CASM's two-encoder agreement criterion flags such steps (a_s > delta=0.15) and excludes them from deactivation, so its R should be higher on target sets where f1's feature geometry is misaligned with layout/semantic state differences. We expect the gap to be largest on target sets with strong layout variation and smallest on texture-dominated target sets where both encoders agree.

**vs. CASM with point-estimate pilot ratio (no bootstrap CI)** — On a case where the pilot sample n0=64 is small relative to a step's variance, the point-estimate ratio E_s/E_s_pilot is noisy, so the ablation deactivates high-gain steps prematurely when the ratio happens to fall below tau by sampling noise. CASM's bootstrap 95% CI [L_s, U_s] deactivates a step only when U_s < tau, so it is robust to this noise. We expect CASM to show a higher R than the point-estimate ablation on target sets with high per-step variance, with the gap shrinking as n0 grows.

### What would falsify this idea

If CASM's gain over DaRo in R is uniform across target sets rather than concentrated on sets with heterogeneous per-step difficulty, then the adaptive schedule is not doing what the causal story claims and the gain is attributable to budget accounting rather than step selection. Likewise, if CASM with a fixed absolute threshold matches CASM with the pilot-relative tau on every encoder, the relative-threshold calibration sub-claim is falsified; if CASM with a single encoder matches CASM with two-encoder agreement on every target set, the encoder-agreement sub-claim is falsified; and if the fitted log-log slope of E_s versus n_s is outside [-0.7, -0.3], the 1/sqrt(n_s) concentration assumption underlying R is falsified.

## References

1. The True Teacher Is Data: Matching Diffusion Rollouts to Data Distributions
