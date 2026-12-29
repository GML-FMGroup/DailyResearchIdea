# Cross-Reader Calibrated Reader Outcome Rewards for Consequence Prediction

## Motivation

Reader Outcome Rewards (ROR), as introduced in Decision Assistants, treat a reader model's answers to verifiable forecasting questions as a reward proxy for long-form consequence predictions, but the mapping from reader answers to real-world outcomes is never checked for invariance across reader models or decision-instance strata. Because the reward is computed through a single reader branch, any reader-specific answerability bias or stratum-dependent miscalibration is silently absorbed into the consequence predictor's training signal, so the predictor can be optimized toward what a particular reader can answer rather than toward outcome likelihoods. This is a structural proxy-validity gap in the frontier ROR step itself, not a downstream tuning issue.

## Key Insight

If the reward-to-outcome mapping is estimated jointly across multiple independent readers and instance strata on held-out outcomes, then reader-answerable projections become identifiable as stratum-specific miscalibration components and can be removed by reweighting, leaving a supervision signal whose invariance across readers is an empirical property of the mapping rather than an assumption.

## Method

## Cross-Reader Calibrated ROR (CRC-ROR)

**(A) What it is.** CRC-ROR is a calibration audit and training constraint for Reader Outcome Rewards. Inputs are a set of decision instances with long-form consequence predictions, a panel of independent reader models that answer verifiable forecasting questions from those predictions, and held-out real-world outcomes; outputs are per-(reader, stratum) calibration diagnostics and a reweighted ROR supervision signal used to post-train the consequence predictor.

**Load-bearing assumption (stated explicitly).** CRC-ROR assumes that the reader-to-outcome mapping f_{r,s} is identifiable from held-out real-world outcome folds in every (reader, stratum) cell, so that cross-reader disagreement Delta_s and inverse-variance weight w_d reflect reader-specific answerability bias rather than sampling noise or shared pretraining bias. This assumption is load-bearing because the entire audit and reweighting signal is defined through f_{r,s}. It is checked, not assumed: Phase 2 reports the effective sample size n_{r,s} (number of held-out outcome events per cell) and the posterior credible interval on Delta_s, and Phase 3's gate g_s is computed from the credible interval rather than the point estimate, so cells with scarce outcomes are downweighted in proportion to their uncertainty. The assumption is also bounded in time: f_{r,s} is estimated on a frozen predictor snapshot and re-fit on a fixed schedule, so the mapping is not silently redefined by the policy it supervises.

**(B) How it works.**

```pseudocode
# Phase 1: Multi-reader elicitation
for each decision instance d in D:
    c_d = consequence_predictor(d)              # long-form prediction
    for each reader r in R (|R| = 5 independent models):
        a_{d,r} = reader_answer(r, c_d, forecasting_questions(d))  # verifiable answer
        y_d = held_out_real_world_outcome(d)                         # binary/ordinal outcome

# Phase 2: Stratified calibration audit (partial-pooling, not per-cell isotonic)
strata S = {personal, public, scientific} x {low, medium, high complexity}
# Hierarchical monotone calibration model, fit on a frozen predictor snapshot:
#   logit P(y_d = 1 | a_{d,r}, s) = alpha_s + beta_s * g(a_{d,r}) + u_r + v_{r,s}
#   where g is a monotone basis (isotonic or monotone spline), u_r ~ N(0, sigma_u^2),
#   v_{r,s} ~ N(0, sigma_v^2) are reader and reader-by-stratum random effects with
#   shrinkage priors (sigma_u, sigma_v ~ HalfNormal(1.0)); alpha_s, beta_s are
#   stratum-level fixed effects. Fit by MAP/Laplace on held-out outcome folds.
for each (r, s) in R x S:
    fit f_{r,s}: a_{d,r} -> P(y_d = 1 | a_{d,r}, s)  # posterior mean of the hierarchical model
    report n_{r,s} (held-out outcome events in cell), ECE_{r,s}, slope_{r,s}
    # invariance diagnostic: cross-reader disagreement on f_{r,s}
    Delta_s = max_{r,r'} |f_{r,s}(a) - f_{r',s}(a)| averaged over a-grid
    # posterior uncertainty on Delta_s from the hierarchical fit (Laplace covariance)
    CI_s = 95% credible interval on Delta_s

# Phase 3: Reweighted ROR supervision
for each instance d in stratum s:
    # reader-consensus outcome likelihood, calibration-corrected
    p_hat_d = mean_{r in R} f_{r,s}(a_{d,r})
    # inverse-variance weight from cross-reader agreement
    w_d = 1 / (Var_{r}(f_{r,s}(a_{d,r})) + eps)   # eps = 1e-6
    # stratum-level reliability gate: downweight strata by posterior uncertainty on Delta_s
    # g_s = exp(-lambda * Delta_s_upper) where Delta_s_upper is the upper bound of CI_s
    g_s = exp(-lambda * Delta_s_upper)            # lambda = 1.0
    ROR_cal(d) = g_s * w_d * log p_hat_d

# Phase 4: Constrained post-training
loss = -E_d[ ROR_cal(d) ] + beta * KL(policy || base)   # beta = 0.01
# constraint: per-stratum reward variance across readers must not exceed tau
if Var_r(ROR_cal(d)) > tau: reweight w_d <- w_d * (tau / Var_r)
# calibration map f_{r,s} is frozen during each post-training epoch and re-fit
# every K = 5 epochs on the current predictor snapshot (off-policy refresh schedule)
```

**(C) Why this design.** We chose a panel of five independent reader models over a single reader because the invariance diagnostic Delta_s is only identifiable with at least two readers, accepting the cost of 5x reader inference; we chose a hierarchical partial-pooling calibration model over per-cell isotonic maps because reader-answer-to-outcome mappings are monotone but not necessarily linear and per-cell isotonic regression overfits when held-out outcomes are scarce, accepting the cost of a shrinkage prior and Laplace approximation; we chose inverse-variance reweighting over hard filtering of high-disagreement instances because filtering discards scarce real-world-outcome data, accepting the cost that noisy instances still contribute with reduced weight; and we chose a per-stratum reliability gate g_s computed from the posterior credible interval on Delta_s over a global gate because the audit's purpose is to expose stratum-specific miscalibration without letting sampling noise in small strata drive the gate, accepting the cost that small strata get noisier Delta_s estimates and are therefore downweighted more conservatively. A domain expert would not describe this as a variant of Decision Assistants' ROR because the core operation—jointly estimating and constraining the reader-to-outcome mapping across readers and strata—does not exist in the single-reader ROR pipeline; nor is it a variant of standard calibration (e.g., temperature scaling) because the calibration target is the reward-to-outcome mapping, not model confidence.

**(D) Why it measures what we claim.** The computational quantity Delta_s (max cross-reader disagreement in calibrated outcome probability) measures reader-answerability bias because, under the assumption that all readers receive the same consequence prediction and identical forecasting-question phrasings and differ only in their answer-elicitation behavior, disagreement in calibrated outcome probability reflects reader-specific projection rather than prediction quality; this assumption fails when readers are systematically exposed to different forecasting question phrasings, in which case Delta_s reflects question-format sensitivity instead. The quantity w_d (inverse cross-reader variance) measures consequence-prediction reliability because, under the assumption that independent readers' errors are uncorrelated conditional on the prediction, low variance indicates the prediction constrains the outcome likelihood; this assumption fails when readers share a common pretraining bias, in which case w_d reflects shared-reader consensus rather than prediction quality. The quantity g_s (stratum reliability gate) measures stratum-level proxy validity because, under the assumption that held-out outcome folds are representative of the stratum and n_{r,s} is large enough for the hierarchical fit to be stable, high Delta_s indicates the ROR proxy is invalid in that stratum; this assumption fails when held-out outcomes are scarce in a stratum, in which case g_s reflects sampling noise rather than miscalibration—which is why g_s is computed from the upper credible bound Delta_s_upper rather than the point estimate.

## Contribution

(1) CRC-ROR, a cross-reader, instance-stratified calibration audit and reweighting framework for Reader Outcome Rewards that estimates reward-to-outcome mappings jointly across reader models and decision-instance strata and converts cross-reader disagreement into a supervision constraint. (2) A design principle: reader-answerable projections in ROR are identifiable as stratum-specific cross-reader calibration disagreement, and inverse-variance reweighting plus a stratum reliability gate reduces their influence without discarding outcome-labeled instances. (3) A diagnostic protocol (per-(reader, stratum) isotonic calibration maps, ECE, slope, and Delta_s) for auditing whether a reader-based reward proxy is invariant across readers and strata.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Decision Assistants instances (subset with ≥ n_min held-out outcomes per stratum; n_min from power analysis) | Real-world outcomes, three strata, forecasting questions |
| Primary metric | Held-out outcome log-loss | Directly scores calibrated outcome likelihood |
| Baseline | Single-reader ROR | Isolates multi-reader calibration benefit |
| Baseline | Uncalibrated multi-reader ROR | Isolates calibration map contribution |
| Baseline | Reader-filtered ROR | Isolates soft reweighting over hard filtering |
| Baseline | Per-cell isotonic CRC-ROR (no partial pooling) | Isolates hierarchical shrinkage contribution |
| Ablation-of-ours | CRC-ROR without gate g_s | Isolates stratum reliability gating |
| Ablation-of-ours | CRC-ROR with point-estimate Delta_s gate | Isolates posterior-uncertainty-aware gating |
| Diagnostic | Delta_s, ECE_{r,s}, n_{r,s}, CI_s | Audit quantities reported per (reader, stratum) |

### Why this setup validates the claim

The central claim is that jointly calibrating and constraining the reader-to-outcome mapping across readers and strata yields a better consequence predictor than the single-reader ROR pipeline. The dataset choice matters because its held-out real-world outcomes let us score the predictor's implied outcome likelihood directly, rather than scoring agreement with reader answers, which is exactly the quantity CRC-ROR is supposed to correct; the subset restriction and power analysis ensure each (reader, stratum) cell has enough outcome events for the hierarchical calibration model to be identifiable, which is the load-bearing assumption stated in the method. The single-reader ROR baseline tests whether the multi-reader panel adds anything beyond the original pipeline; the uncalibrated multi-reader baseline tests whether calibration, not merely reader count, drives gains; the reader-filtered baseline tests whether soft inverse-variance weighting beats discarding high-disagreement instances; the per-cell isotonic baseline tests whether partial pooling is what makes the calibration identifiable under scarce outcomes; and the two gate ablations test whether the stratum reliability gate and its posterior-uncertainty-aware form carry signal or are decorative. Held-out outcome log-loss is the right primary metric because it penalizes confident wrong outcome predictions and rewards calibration, so a method that merely reshuffles reader consensus without improving outcome-mapping validity will not improve it.

### Expected outcome and causal chain

**vs. Single-reader ROR** — On a case where the single reader's answer-elicitation behavior systematically projects the consequence prediction onto the outcome scale—say, a scientific decision where the reader over-weights a salient mechanism—the baseline produces a confident but biased reward because one reader's mapping is never checked. Our method instead estimates f_{r,s} per reader on held-out folds and averages calibration-corrected likelihoods, so a single reader's projection is diluted and flagged by Delta_s. We expect a noticeable log-loss gap concentrated in high-complexity scientific and public strata, with near-parity on personal low-complexity instances where reader mapping is stable.

**vs. Uncalibrated multi-reader ROR** — On a case where readers agree in raw answer space but their shared answer scale is nonlinearly related to outcomes—e.g., ordinal answers compressed near the middle—the baseline produces a miscalibrated consensus reward because it averages raw answers without a monotone outcome mapping. Our method instead fits the hierarchical monotone f_{r,s} per stratum and averages calibrated probabilities, correcting the nonlinearity before aggregation. We expect the largest gain on strata where raw-answer-to-outcome curves are steepest, and parity where the mapping is already near-linear.

**vs. Reader-filtered ROR** — On a case where cross-reader disagreement is moderate and the instance carries scarce real-world outcome data, the baseline produces a discarded instance or an arbitrary hard cut because it filters on disagreement rather than weighting by it. Our method instead keeps the instance with inverse-variance weight w_d, so noisy instances contribute proportionally rather than being lost. We expect better log-loss in small strata where filtering removes too much data, with parity in large strata where filtering is harmless.

**vs. Per-cell isotonic CRC-ROR** — On a case where a (reader, stratum) cell has few held-out outcome events, the per-cell isotonic baseline produces a step function whose cross-reader disagreement Delta_s is dominated by label noise, so its gate g_s downweights the wrong strata and its calibration map overfits. Our method instead shares strength across readers and strata via the hierarchical model, so Delta_s and CI_s are estimated with shrinkage and the gate reflects miscalibration rather than sampling noise. We expect the largest log-loss gap in the smallest n_{r,s} cells, and parity where n_{r,s} is large.

**vs. CRC-ROR without gate g_s** — On a case where one stratum has high Delta_s (invalid ROR proxy) and another has low Delta_s, the no-gate ablation applies the same weight to both, so the invalid stratum's biased reward leaks into post-training. Our method instead multiplies by g_s = exp(-lambda * Delta_s_upper), downweighting high-Delta_s strata. We expect the gap to scale with the spread of Delta_s across strata, and to vanish when Delta_s is uniform.

**vs. CRC-ROR with point-estimate Delta_s gate** — On a case where a small stratum has a noisy point estimate of Delta_s that is high by chance, the point-estimate gate over-downweights a valid stratum. Our method instead gates on the upper credible bound Delta_s_upper, so uncertain strata are downweighted conservatively rather than arbitrarily. We expect the gap to be concentrated in small-n_{r,s} strata.

### What would falsify this idea

If the gain over single-reader ROR is uniform across strata rather than concentrated where Delta_s is high, or if the no-gate ablation matches full CRC-ROR everywhere, then the calibration-and-invariance mechanism is not what produces the improvement and the central claim is wrong. Likewise, if held-out outcome log-loss improves while Delta_s and w_d remain unchanged, the diagnostics are not measuring the claimed quantities; and if the per-cell isotonic baseline matches CRC-ROR, the hierarchical partial-pooling repair is not doing the work the load-bearing assumption requires.

## References

1. Decision Assistants
