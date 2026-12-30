# Anytime-Valid Adaptive Validation for Language-Agent Self-Improvement

## Motivation

Across adaptive evaluation for language agents, the recurring structural gap is that data-dependent stopping and budget allocation are decoupled from sequential-inference validity: Ruler-SI's learned stopping gate and noise-calibrated allocation are empirical heuristics with no anytime-valid error or coverage control, while fixed-horizon statistical guidance such as Adding Error Bars to Evals and confidence-interval methods such as Cer-Eval assume a predetermined sample size and so lose their guarantees when an optimizer stops early or reallocates evaluation tasks. The root cause is that the gate is not constructed as a test martingale or e-process, so optional-stopping validity is never established and the error rate can inflate under adaptive sampling.

## Key Insight

The same nonnegative wealth process that certifies an anytime-valid comparison can also serve as the controller's stopping statistic, because stopping when the e-process crosses a threshold makes the stopping time itself a valid rejection event and lets remaining budget be directed by the confidence-sequence width that the process induces.

## Method

## Anytime-Valid Adaptive Validation (AVAV)

**(A) What it is.** AVAV is a drop-in replacement for Ruler-SI's learned stopping gate and score-difference allocation rule. It takes as input a stream of paired candidate-vs-incumbent evaluation outcomes on adaptively chosen validation tasks, a candidate index set, a target error level $\alpha$, and a token budget $B$; it outputs, for each candidate, an accept/reject decision with a valid sequential $p$-value and a confidence interval for the paired performance gap whose coverage holds at the realized (data-dependent) stopping time.

**Load-bearing assumption (stated explicitly).** The anytime-valid guarantee holds only if the paired outcome stream $d_t$ for a candidate remains conditionally mean-nonpositive under $H_0$ ($E[d_t \mid \mathcal{F}_{t-1}] \le 0$) even though the task $t$ is chosen by an adaptive allocation rule driven by the candidate's own accumulated wealth and confidence-sequence width, so that $W_c$ is a genuine nonnegative supermartingale under the null. To keep this assumption true, AVAV decouples the sampling distribution from the candidate's own wealth: validation tasks are drawn from a fixed, pre-specified task distribution $P_{\text{task}}$ that does not depend on $W_c$ or $n_c$, and the width signal is used only to decide how many draws to take from that fixed distribution, never which tasks to draw. The symmetric early-rejection rule is not claimed to certify $H_0$; it is replaced by a separately derived lower-confidence-bound test from a two-sided confidence sequence on the gap.

**(B) How it works.**

```pseudocode
# Per candidate c, maintain a betting-based e-process over paired outcomes
# d_t in {+1, -1, 0} = (candidate correct) - (incumbent correct) on task t
# Null hypothesis H0: E[d_t | F_{t-1}] <= 0  (candidate not better)
# Sampling rule: task t is drawn i.i.d. from a fixed, pre-specified task
# distribution P_task that is independent of W_c and n_c (decoupled from wealth).

init for each candidate c:
    W_c = 1.0                      # e-process wealth, starts at 1
    n_c = 0                        # tasks evaluated for c
    r_c = 0.5                      # running estimate of E[d | H0-alt], clipped to [0.1, 0.9]
    alpha_c = alpha / K            # Bonferroni over K active candidates
    tau_c = 1 / alpha_c            # rejection threshold for W_c
    # Two-sided confidence sequence on the gap, inverted from the e-process:
    #   CS_c = [gap_hat_c - half_width_c, gap_hat_c + half_width_c]
    #   half_width_c = sqrt( 2 * log(1 / alpha_c) / n_c )   # betting-CS width
    # Lower-confidence-bound test for early rejection of a candidate:
    #   reject candidate (accept H0) only if the LOWER endpoint of CS_c is <= 0
    #   and the upper endpoint is < delta_target, i.e. the CS excludes any
    #   improvement of at least delta_target at level alpha_c.

loop until budget B exhausted or all candidates decided:
    # 1. Allocation driven by confidence-sequence width, not score difference
    for each undecided candidate c:
        # Predictable bet from past data only (never peeks at t)
        lambda_c = clip(r_c / (1 - r_c) - 1, -0.8, 0.8)
        # Width of the anytime-valid confidence sequence on the gap
        half_width_c = sqrt( 2 * log(1 / alpha_c) / n_c )  # from betting CS
    pick c* = argmax_c half_width_c / cost_per_task(c)   # most uncertain per token

    # 2. Sample one validation task t for c* from the FIXED distribution P_task
    #    (independent of W_c and n_c; the allocation rule chooses the candidate,
    #     not the task distribution)
    d_t = evaluate(c*, incumbent, task_t ~ P_task)
    n_c* += 1

    # 3. Update the e-process with a predictable betting fraction
    W_c* = W_c* * (1 + lambda_c * d_t)
    r_c* = (1 - 1/n_c*) * r_c* + (1/n_c*) * (d_t + 1) / 2

    # 4. Stopping gate IS the e-process crossing (anytime-valid by construction)
    if W_c* >= tau_c:
        REJECT H0 for c*  -> accept candidate (false-accept <= alpha_c at ANY stopping time)
    # Early rejection of a candidate uses a separately derived lower-confidence-bound
    # test from the two-sided CS, NOT the symmetric W_c <= 1/tau_c rule:
    if upper_endpoint(CS_c*) < delta_target and lower_endpoint(CS_c*) <= 0 and n_c* >= n_min:
        ACCEPT H0 for c*  -> reject candidate early (false-reject controlled by the CS level)
    if half_width_c* < delta_target:
        mark c* decided with the current confidence-sequence interval

return per-candidate decisions, sequential p-values 1/W_c, and CS intervals
```

**(C) Why this design.** We chose a betting-based e-process over a learned neural stopping gate (as in Ruler-SI) because a learned gate's threshold is fit on calibration data and carries no guarantee once the evaluation stream itself is adaptively sampled; the e-process is a nonnegative martingale under the null by construction, so Ville's inequality makes the rejection event valid at every data-dependent stopping time, accepting the cost that the gate is less flexible than a learned classifier. We chose confidence-sequence width over Ruler-SI's empirical score-difference heuristic as the allocation signal because width is the quantity that actually shrinks with informative samples and directly reflects remaining decision uncertainty, accepting the cost of a slightly more conservative allocation near the decision boundary. We chose predictable betting fractions (computed from past outcomes only) over a fixed or oracle-tuned $\lambda$ because predictability is the condition that keeps $W_c$ a martingale under adaptive task selection, accepting the cost of slower wealth growth than an oracle bet. We decoupled the task-sampling distribution from the candidate's own wealth because the martingale property requires the null distribution of $d_t$ to be invariant to the sampling rule; the allocation rule therefore chooses which candidate to evaluate, not which task distribution to draw from, accepting the cost that the width signal cannot preferentially target hard tasks. This differs structurally from Cer-Eval, which derives fixed-horizon sample-complexity bounds for a pre-specified estimator, and from Adding Error Bars to Evals, which plans a fixed experiment size; neither produces a stopping rule that remains valid when the optimizer itself decides when to stop.

**(D) Why it measures what we claim.** The e-process wealth $W_c$ measures evidence against the null that the candidate is no better than the incumbent because, under the assumption that the predictable bet $\lambda_c$ is $\mathcal{F}_{t-1}$-measurable and $E[d_t \mid \mathcal{F}_{t-1}] \le 0$ under $H_0$, $W_c$ is a nonnegative supermartingale with $W_0=1$, so $P(\sup_t W_c \ge 1/\alpha_c) \le \alpha_c$; this assumption fails when the validation tasks are adversarially correlated with the candidate's own training data (benchmark contamination), in which case $W_c$ reflects contamination-driven agreement rather than genuine capability gain. The confidence-sequence half-width measures the remaining decision uncertainty for a candidate because, under the assumption that paired outcomes are conditionally independent given the task distribution and the betting sequence is predictable, the inverted e-process yields an interval with coverage $1-\alpha_c$ at every stopping time; this assumption fails when evaluation noise is heavy-tailed or task difficulty drifts across the adaptive stream, in which case the width reflects variance misspecification rather than true uncertainty. The allocation rule (width per token) measures where additional budget is most decision-relevant because, under the assumption that cost per task is roughly stationary across candidates, width reduction per token is monotone in information gain; this assumption fails when some candidates require far more expensive agent rollouts, in which case the rule under-allocates to expensive-but-informative candidates. The lower-confidence-bound early-rejection test measures whether a candidate can be certified as not better than the incumbent because, under the assumption that the two-sided CS has coverage $1-\alpha_c$ at the realized stopping time, the event that the CS upper endpoint falls below $\delta_{\text{target}}$ while the lower endpoint is $\le 0$ is a valid rejection of the alternative; this assumption fails when the CS is inverted from a misspecified wealth process, in which case early rejection reflects a miscalibrated interval rather than a certified non-improvement.

**(E) Verification.** Baselines: Ruler-SI's learned gate and score-difference allocation, fixed-budget evaluation, native validation, and prior statistical tests reported in Ruler-SI. Metrics: realized false-accept and false-reject rates at the actual stopping time, empirical coverage of the reported confidence intervals, evaluation-token reduction, and matched-budget test-set gain. Ablations: replace the e-process gate with Ruler-SI's learned gate while keeping CS-width allocation; replace CS-width allocation with score-difference allocation while keeping the e-process gate; replace predictable bets with a fixed $\lambda$; replace the fixed task distribution $P_{\text{task}}$ with a wealth-dependent task sampler to test the load-bearing assumption directly. Falsification: if realized false-accept rate at the stopping time exceeds $\alpha$ across seeds, or if CS coverage falls below nominal, the anytime-validity claim is refuted; if AVAV matches Ruler-SI's token savings only by losing matched-budget test-set gain, the allocation redesign is not justified.

## Contribution

(1) AVAV, a validation controller in which the stopping gate is a betting-based e-process and budget allocation is driven by confidence-sequence width, so accept/reject decisions and reported intervals remain valid at data-dependent stopping times. (2) A design principle showing that coupling the stopping statistic and the allocation signal through a single martingale wealth process removes the decoupling between empirical gating and sequential inference that characterizes Ruler-SI. (3) A plug-in interface compatible with existing self-improvement optimizers that exposes sequential p-values and anytime-valid confidence intervals alongside token-budget accounting.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | Ruler-SI self-improvement benchmarks | Matched setting for baseline comparison |
| Dataset | GEPA and STOP-style scaffolding tasks | Tests guarantee beyond one optimizer's noise profile |
| Primary metric | Realized false-accept rate at stopping | Directly tests anytime-validity claim |
| Secondary metric | Empirical CS coverage at stopping | Tests confidence-sequence validity |
| Secondary metric | Evaluation-token reduction | Tests budget efficiency |
| Secondary metric | Matched-budget test-set gain | Tests capability preservation |
| Baseline | Ruler-SI learned gate | Tests statistical validity versus adaptive gate |
| Baseline | Fixed-budget evaluation | Tests token efficiency under matched budget |
| Baseline | Native validation | Tests whether adaptive stopping preserves gains |
| Baseline | Prior statistical tests (Ruler-SI) | Tests against existing sequential tests |
| Ablation-of-ours | CS-width allocation replaced by score-difference allocation | Isolates allocation redesign contribution |
| Ablation-of-ours | E-process gate replaced by Ruler-SI learned gate | Isolates gate contribution |
| Ablation-of-ours | Predictable bets replaced by fixed $\lambda$ | Isolates predictability requirement |
| Ablation-of-ours | Fixed $P_{\text{task}}$ replaced by wealth-dependent sampler | Directly tests load-bearing assumption |

### Why this setup validates the claim

The design tests three separable sub-claims. Comparing against Ruler-SI's learned gate isolates whether replacing a fit-on-calibration stopping rule with an e-process actually delivers stopping-time validity: since the learned gate's threshold is calibrated offline and then applied to an adaptively sampled stream, any excess in realized false-accept rate above nominal is direct evidence that the guarantee is not inherited. Fixed-budget evaluation and native validation test the efficiency and capability-preservation claims respectively, ensuring AVAV's validity is not purchased by spending more tokens or by accepting weaker candidates. The ablation is the key discriminator: if swapping CS-width allocation for score-difference allocation under the same e-process gate leaves performance unchanged, then the allocation redesign is decorative and the contribution reduces to the gate alone. The wealth-dependent-sampler ablation directly tests the load-bearing assumption: if realized false-accept rate inflates when the task distribution depends on $W_c$, the decoupling is necessary and the assumption is empirically load-bearing. Realized false-accept rate at the realized stopping time is the right primary metric because it is exactly the quantity the anytime-valid claim asserts, and it is observable without knowing the true candidate quality—unlike test-set gain, which confounds validity with optimization luck. We pre-register the stopping-time false-accept estimation procedure: 20 seeds per setting, exact binomial confidence intervals on the realized rate, and a power analysis showing the experiment can detect a 5-percentage-point excess in false-accept rate at the available token budget.

### Expected outcome and causal chain

**vs. Ruler-SI learned gate** — On a case where the optimizer has already consumed most of the budget and the remaining candidates are close in quality, the learned gate produces a stop decision whose threshold was fit on calibration data drawn under a different sampling distribution, so its nominal error level is not preserved when the stream is adaptively selected and its realized false-accept rate drifts above target. Our method instead maintains a nonnegative supermartingale under the null with predictable bets and a fixed task distribution, so Ville's inequality bounds the rejection probability at every data-dependent stopping time. We expect a visible gap in realized false-accept rate concentrated on the close-candidate, late-budget subset, with near-parity on the easy, well-separated subset.

**vs. Fixed-budget evaluation** — On a case where a clearly inferior candidate is encountered early, fixed-budget evaluation continues spending tokens on it until the predetermined budget is exhausted, producing wasted evaluation tokens and no earlier decision. Our method instead lets the lower-confidence-bound test from the two-sided CS reject the candidate as soon as the CS excludes any improvement of at least $\delta_{\text{target}}$, so unpromising candidates are dropped early and the saved budget is redirected to closer comparisons. We expect a noticeable token reduction on the subset containing many clearly inferior candidates, with matched-budget test-set gain preserved or improved because the reallocated budget goes to decision-relevant comparisons.

**vs. Native validation** — On a case where evaluation noise varies across benchmarks, native validation applies a single fixed acceptance criterion and therefore either over-evaluates noisy candidates or accepts candidates whose apparent gain is fluctuation. Our method instead scales its evidence accumulation to observed paired outcomes through the betting fraction and the confidence-sequence width, so candidates requiring more tasks receive more budget while candidates needing few receive few. We expect comparable test-set gains to native validation at substantially lower evaluation tokens, with the largest savings on low-noise benchmarks where decisions converge quickly.

**vs. Prior statistical tests (Ruler-SI)** — On a case where the optimizer stops early or reallocates evaluation tasks, prior statistical tests assume a predetermined sample size and lose their guarantees under optional stopping. Our method instead constructs the gate as an e-process, so the stopping time itself is a valid rejection event. We expect prior tests to show inflated false-accept rates under adaptive sampling while AVAV stays at or below nominal.

### What would falsify this idea

If realized false-accept rate at the stopping time exceeds the nominal level across seeds, or if confidence-sequence coverage falls below nominal, the anytime-validity claim is refuted. If AVAV's token savings match Ruler-SI only by losing matched-budget test-set gain, or if the ablation shows no difference between CS-width and score-difference allocation, the allocation redesign is not justified. If the wealth-dependent-sampler ablation shows no inflation in false-accept rate, the decoupling assumption is not load-bearing and the fixed-$P_{\text{task}}$ design is unnecessary.

## References

1. Ruler-SI: Noise-Calibrated Adaptive Validation for Agent Self-Improvement
2. Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations
3. GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning
