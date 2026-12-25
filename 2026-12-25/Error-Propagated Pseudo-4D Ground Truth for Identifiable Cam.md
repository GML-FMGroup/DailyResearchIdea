# Error-Propagated Pseudo-4D Ground Truth for Identifiable Camera-Redirection Evaluation

## Motivation

Reference-based video-generation evaluation increasingly relies on constructed pseudo-ground-truth references, but the construction pipeline's own errors are silently absorbed into the reported score. RetakeBench exemplifies this structural problem: its training-free pipeline reconstructs each source video as a 4D scene and completes the moving subject to obtain pseudo-4D ground truth, then reports camera accuracy and object fidelity as if that ground truth were exact, so a low score cannot be attributed to the generation model rather than to reconstruction or completion artifacts. The same gap recurs across branches—distribution metrics such as FVD/JEDi and LLM-judge benchmarks such as Video-Bench and GRADEO report scalar quality without decomposing evaluator-side error—making generation quality and evaluator error unidentifiable from a single number.

## Key Insight

Because the pseudo-4D reference is itself a deterministic function of the source video and a known reconstruction/completion pipeline, perturbing that pipeline along its own error modes yields a reference-induced score distribution whose spread is a directly estimable, identifiable error term, turning a single unidentifiable score into a signal-plus-error decomposition.

## Method

## EPC-Retake (Error-Propagated Calibrated Retake Evaluation)

**(A) What it is.** EPC-Retake takes a source monocular dynamic video, a target camera trajectory, and a candidate redirected video, and outputs an error-decomposed evaluation report: a corrected camera-accuracy score, a corrected object-fidelity score, per-source error bounds and confidence intervals, and a calibration map from raw scores to held-out true scores. It does not change how redirected videos are generated; it changes what a reference-referenced score is allowed to mean.

**Load-bearing assumption (stated explicitly).** The spread and ensemble-mean deviation induced by perturbing the pseudo-4D pipeline's enumerable knobs (seed, depth scale, completion mask, trajectory interpolation) is treated as a faithful, unbiased proxy for the true reference-construction error, so that `var_a`/`var_f` and the bias term can be interpreted as identifiable evaluator error terms rather than as artifacts of the chosen perturbation distribution. This assumption is not self-verifying: perturbations measure sensitivity to the perturbed parameters, not distance to ground truth, and any error shared by the nominal pipeline and every perturbed variant is invisible to the ensemble. EPC-Retake therefore reports the perturbation spread only as a lower bound on evaluator uncertainty and adds an externally anchored bias estimate (Phase 3b) plus an explicit domain-gap check (Phase 4b) that bounds the claim to the perturbation modes and occlusion regimes actually covered by controls.

**(B) How it works.**

```pseudocode
INPUT: source video V_s, target trajectory T, candidate video V_g
PIPELINE P = (4D reconstruction R, moving-subject completion C)

# Phase 1: reference ensemble by structured perturbation of P
# K=32 variants (raised from 8 so that var_a has usable sampling precision;
# 32 variants x 83 cases = 2,656 renders, feasible with cached R intermediates)
for k in 1..K (K=32):
    theta_k ~ PerturbationDistribution  # seed (uniform over 32 seeds),
                                      # depth scale (log-normal, sigma=0.05 around nominal),
                                      # completion mask jitter (dilate/erode 1-3 px),
                                      # trajectory interpolation noise sigma_T=2% of path length
    G_k = P(V_s; theta_k)             # pseudo-4D ground truth variant
    ref_k = render(G_k, T)            # reference frames along T

# Phase 2: per-variant metric evaluation
for k in 1..K:
    a_k = CameraAccuracy(V_g, ref_k, T)   # trajectory-following error
    f_k = ObjectFidelity(V_g, ref_k)      # subject-preservation error

# Phase 3: error decomposition (bias-variance split over pipeline variants)
mu_a = mean_k(a_k);  var_a = var_k(a_k)          # reference-induced spread (lower bound)
mu_f = mean_k(f_k);  var_f = var_k(f_k)
# sensitivity proxy: deviation of ensemble mean from the nominal (unperturbed) pipeline output
sens_a = |mu_a - a_nominal|;  sens_f = |mu_f - f_nominal|
# NOTE: sens_a/sens_f measure sensitivity to the perturbed knobs, NOT distance to truth;
# shared systematic error is unidentifiable from perturbations alone.

# Phase 3b: externally anchored bias estimate (replaces self-referential bias proxy)
# Controls: 24 multi-view clips re-rendered along held-out trajectories
#         + 24 synthetic scenes with known 4D geometry, degraded to match the
#           real-domain reconstruction error profile (matched on depth-scale error
#           and completion-mask IoU against the 24 multi-view clips)
for each control c:
    bias_c = |score(P(V_s; theta_nominal), T) - score(truth_c, T)|
fit a per-case bias prior: bias_hat(V_s) = g(occlusion_fraction, subject_visibility,
                                            trajectory_extremity)  # 3-feature linear model
# g is fit on the 48 controls by least squares; transferred to real cases as a prior
bias_a = bias_hat(V_s);  bias_f = bias_hat(V_s)   # reported with control-set residual SD

# Phase 4: calibration layer fit on held-out controls
# controls = the same 48 controls (24 multi-view + 24 synthetic), split 32 fit / 16 held-out
fit isotonic regression  cal_a: raw camera score -> true camera score
fit isotonic regression  cal_f: raw fidelity score -> true fidelity score
# residual variance of calibration = irreducible evaluator error floor
# validity restricted to the score range and occlusion regime covered by controls

# Phase 4b: domain-gap check
# Compare the perturbation-induced reference distribution (K=32 per case) against
# the distribution of references from an independent reconstruction/completion
# pipeline on the same 24 multi-view clips; report a quantitative overlap statistic
# (e.g., 1-Wasserstein distance on depth-scale and mask-IoU summaries).
# If overlap is low, restrict the claimed error term to the named perturbation modes.

# Phase 5: report
score_a = cal_a(mu_a);  score_f = cal_f(mu_f)
# bootstrap over {a_k} (1,000 resamples) with calibration residual (95%)
# plus a variance-of-variance bootstrap CI on var_a itself (1,000 resamples)
CI_a = bootstrap over {a_k} with calibration residual (95%)
CI_f = bootstrap over {f_k} with calibration residual (95%)
return {score_a, score_f, bias_a, bias_f, sens_a, sens_f, var_a, var_f, CI_a, CI_f,
        var_a_CI, var_f_CI, domain_gap_stat}
```

**(C) Why this design.** We chose a deterministic structured perturbation ensemble over a learned uncertainty head because the pseudo-4D pipeline's error sources (reconstruction seed, depth scale, completion mask, trajectory interpolation) are explicitly enumerable and their effect on the metric is what we want to isolate, accepting the cost that we capture only these named error modes and not arbitrary pipeline failures. We chose isotonic regression over a parametric calibration model because the relationship between raw and true scores is monotone but not assumed linear, accepting the cost that isotonic regression needs held-out controls and cannot extrapolate beyond their score range. We chose to report bias and variance separately rather than a single confidence interval because a systematic reconstruction bias and a random completion variance have different remedies (pipeline improvement versus more samples), accepting the cost of a richer report that is harder to summarize as one number. We raised K from 8 to 32 and added a variance-of-variance bootstrap because with K=8 the per-source variance estimate is dominated by Monte Carlo noise rather than pipeline error, accepting the cost of 4x more renders (mitigated by caching reconstruction intermediates and perturbing only completion/render stages where possible). We replaced the self-referential bias proxy with an externally anchored estimate because |mu_a - a_nominal| is structurally blind to error shared by the nominal pipeline and every perturbed variant, accepting the cost that the anchored estimate depends on a small control set whose domain gap must be measured and reported. This is structurally different from FVD/JEDi distribution-distance correction (Beyond FVD) and from LLM-judge calibration (GRADEO, Video-Bench): those calibrate a scalar evaluator against human ratings, whereas EPC-Retake perturbs the reference-construction pipeline itself and propagates that perturbation through the metric, so the error term is generated by the evaluator's own mechanism rather than estimated from a separate rating dataset.

**(D) Why it measures what we claim.** The per-variant spread `var_a`/`var_f` measures reference-induced evaluator uncertainty because the perturbation distribution is applied only to the pseudo-4D pipeline and the candidate video is held fixed, so any score variation across k is attributable to the reference; this assumption fails when a perturbation changes the rendered reference in a way that is not representative of real pipeline error (e.g., an unrealistic depth scale), in which case the spread reflects perturbation-design artifacts rather than true reconstruction uncertainty — and it fails more fundamentally when error is shared across all variants, in which case the spread is only a lower bound on evaluator uncertainty. The sensitivity proxy `|mu_a - a_nominal|` measures sensitivity to the perturbed knobs, not distance to ground truth; this assumption fails when the nominal pipeline is biased in the same direction as the ensemble, in which case the proxy underestimates true bias, which is why the anchored `bias_a`/`bias_f` from Phase 3b is reported alongside it. The isotonic calibration map measures the mapping from raw to true score because held-out controls provide known ground truth and monotonicity is assumed between raw and true scores; this assumption fails when the raw score saturates (e.g., all candidates near the ceiling), in which case the calibrated score reflects the calibration set's range rather than the candidate's true quality, so validity is restricted to the control-covered score range and occlusion regime. The confidence interval measures the combined reference-uncertainty and calibration-residual uncertainty because it bootstraps over the ensemble and adds the calibration residual variance; this assumption fails when the calibration residual is heteroscedastic across score ranges, in which case the interval is mis-sized at the extremes, so coverage diagnostics are reported per regime rather than as a single isotonic fit.

## Contribution

(1) EPC-Retake, a reference-construction perturbation and error-propagation framework that converts RetakeBench's single pseudo-4D-referenced score into an identifiable signal-plus-error decomposition with per-source bias, variance, and confidence intervals. (2) A calibration layer fit on held-out real multi-view and synthetic known-truth controls that maps raw camera-accuracy and object-fidelity scores to calibrated scores and exposes the irreducible evaluator error floor. (3) An error-decomposition protocol that separates reconstruction/completion error from generation quality, providing a template for error-decomposable evaluation in other reference-based video-generation benchmarks.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | RetakeBench 83 real dynamic cases | Object-centric extreme-viewpoint redirection with pseudo-4D references |
| Control set | 24 multi-view clips + 24 synthetic scenes with known 4D truth (32 fit / 16 held-out) | Anchors bias and calibration; power analysis for rank-correlation test |
| Primary metric | Rank correlation with held-out true scores | Detects calibration gain beyond raw score ordering |
| Secondary metric | Interval coverage per occlusion regime; variance-of-variance CI on var_a | Tests whether reported uncertainty is well-sized |
| Baseline | Raw camera accuracy / object fidelity | Uncalibrated nominal-pipeline scores |
| Baseline | CLIP, FID/FVD, VBench | Comparative metrics shown to reward trajectory misses |
| Baseline | GRADEO / Video-Bench judge calibration | Scalar evaluator calibration without reference perturbation |
| Ablation-of-ours | EPC-Retake without perturbation ensemble | Isolates calibration from reference-error propagation |
| Ablation-of-ours | EPC-Retake with self-referential bias proxy (|mu - a_nominal|) | Tests whether anchored bias estimate adds value |
| Ablation-of-ours | EPC-Retake with K=8 vs K=32 | Tests whether ensemble-size uncertainty dominates bounds |

### Why this setup validates the claim

The central claim is that reference-construction error, not candidate quality alone, corrupts reference-referenced retake scores, and that perturbing the pseudo-4D pipeline exposes and corrects that error. RetakeBench is the right testbed because it is the only source here with real dynamic videos, extreme target trajectories, and an explicit pseudo-4D ground-truth construction whose seeds, depth scale, completion masks, and trajectory interpolation are enumerable — exactly the error modes EPC-Retake perturbs. Raw camera accuracy and object fidelity test the sub-claim that nominal-pipeline scores are miscalibrated; CLIP/FID/FVD/VBench test the sub-claim that these metrics reward trajectory misses and subject distortion; GRADEO/Video-Bench test whether scalar judge calibration alone, without perturbing the reference, can recover the same ordering. The ablation removes the ensemble and keeps isotonic calibration, so any remaining gain over raw scores is attributable to calibration, and any extra gain of full EPC-Retake is attributable to reference-error propagation. The anchored-bias ablation tests whether replacing the self-referential proxy with a control-set-anchored estimate changes per-case error bounds, and the K=8 vs K=32 ablation tests whether ensemble-size Monte Carlo noise dominates the reported intervals. Rank correlation with held-out true scores is the right primary metric because the claim is about score meaning and ordering, not about producing a new generation model; a calibration map that improves ranking on cases where the reference is unstable is the direct observable signature of the mechanism. The 48-control set (32 fit / 16 held-out) is sized so that the rank-correlation test has adequate power at the observed effect sizes, and the domain-gap statistic bounds the claim to the perturbation modes and occlusion regimes actually covered.

### Expected outcome and causal chain

**vs. Raw camera accuracy / object fidelity** — On a case where the source video has a partially occluded moving subject and the target trajectory sweeps to an extreme viewpoint, the nominal pseudo-4D pipeline completes the subject with a plausible but wrong depth scale, so the rendered reference places the subject at the wrong image location and the raw camera-accuracy score penalizes a candidate that actually followed the trajectory. Our method instead renders K=32 perturbed references, observes large `var_a` and a systematic `bias_a` between ensemble mean and nominal output, and reports a calibrated score plus a wide interval. We expect raw scores to show near-random ordering against held-out truth on occluded-subject cases, while EPC-Retake shows a clear rank-correlation gain concentrated on those cases and parity on clean, fully visible ones.

**vs. CLIP, FID/FVD, VBench** — On a case where the candidate ignores the target trajectory but produces a visually plausible video of the same subject, CLIP and FID/FVD score it highly because they measure semantic and distributional similarity rather than camera following, and VBench rewards perceptual quality without object-centric trajectory checks. Our method instead evaluates against perturbed references rendered along T, so a trajectory miss produces large camera-accuracy error across all K variants regardless of visual plausibility, and the calibrated score drops. We expect these baselines to rank trajectory-missing candidates above trajectory-following ones on a substantial subset, while EPC-Retake reverses that ordering, with the largest disagreement on extreme-viewpoint cases and little difference on mild trajectories.

**vs. GRADEO / Video-Bench judge calibration** — On a case where the pseudo-4D reference is systematically biased because the completion mask leaks background into the moving subject, a judge-based calibrated evaluator still sees the same biased reference and assigns a confident but wrong score, because its calibration was fit against human ratings of the biased reference rather than against reference-construction error. Our method instead perturbs the mask and depth scale, so the biased reference appears as one variant among K and the resulting spread and anchored bias estimate flag the case as low-confidence. We expect judge calibration to improve average alignment but to remain overconfident on reference-biased cases, whereas EPC-Retake shows smaller errors and wider, better-sized intervals exactly on those cases.

**vs. EPC-Retake without perturbation ensemble** — On a case where the nominal reference is biased in the same direction as the ensemble, the ablation's isotonic calibration can still improve average ranking by absorbing some bias, but it cannot distinguish a candidate that followed a wrong reference from one that genuinely missed the trajectory, because it has no per-case uncertainty signal. Our method instead exposes `bias_a`/`var_a` per source and reports calibrated scores with intervals, so the same case is flagged rather than silently corrected. We expect the ablation to match EPC-Retake on clean cases but to lose rank correlation and interval coverage on reference-unstable cases, which is the diagnostic separation between calibration alone and reference-error propagation.

**vs. EPC-Retake with self-referential bias proxy** — On a case where the nominal pipeline and every perturbed variant share the same subject misplacement, the self-referential proxy `|mu_a - a_nominal|` collapses toward zero while the true error is maximal. Our method instead anchors bias against the 48-control set and transfers it as a per-case prior conditioned on occlusion fraction, subject visibility, and trajectory extremity, so the shared-bias case is flagged. We expect the anchored estimate to raise per-case error bounds on shared-bias cases while leaving clean cases unchanged, and we report the domain-gap statistic to bound the claim to the perturbation modes covered by controls.

**vs. EPC-Retake with K=8** — On a case with a 2% trajectory-noise sigma, K=8 yields a variance estimate dominated by Monte Carlo noise, so the reported interval is mis-sized. Our method uses K=32 and reports a variance-of-variance bootstrap CI on `var_a` itself, so the interval reflects ensemble-size uncertainty. We expect K=32 to reduce interval mis-sizing relative to K=8, with the largest improvement on cases where `var_a` is small.

### What would falsify this idea

If EPC-Retake's gain over raw scores and over judge calibration is uniform across all cases rather than concentrated on cases with high reference-induced spread or occlusion, then the improvement is not coming from reference-error propagation and the central claim is wrong. Likewise, if the ablation without the perturbation ensemble matches full EPC-Retake everywhere, the ensemble contributes nothing and the method reduces to ordinary isotonic calibration; and if the anchored bias estimate does not change per-case bounds relative to the self-referential proxy, the shared-bias repair adds nothing.

## References

1. Can Video Models Retake Dynamic Scenes from Extreme Viewpoints?
