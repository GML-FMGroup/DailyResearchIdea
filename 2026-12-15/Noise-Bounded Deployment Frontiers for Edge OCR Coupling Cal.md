# Noise-Bounded Deployment Frontiers for Edge OCR: Coupling Calibrated Crop Label Uncertainty, Model Capacity, and Measured Latency

## Motivation

OpenOCRv2's data engine assumes that consensus among three heterogeneous annotators produces reliable recognition crops and that scaling such data plus efficient task-specific models jointly suffices for edge deployment, yet its abstract reports neither per-crop label-noise bounds nor measured accuracy, latency, or language coverage on constrained hardware (E3, E5). Structurally, consensus agreement is not a calibrated error bound: annotator disagreement is script- and degradation-dependent, so a single global filtering threshold silently trades away low-resource scripts while leaving residual label noise that interacts with model capacity and quantized inference cost in ways no existing OCR pipeline measures. The field therefore lacks an explicit, measurable frontier that ties data-label fidelity to deployment constraints rather than assuming they co-improve.

## Key Insight

Because per-crop label-error bounds, model capacity, and measured edge latency are jointly constrained by the same crop-level data-quality and architecture choices, the achievable accuracy-latency-language-coverage region is a Pareto frontier that can be estimated directly by enumerating coupled (label-bound, capacity) configurations rather than assumed from data scale.

## Method

**What it is.** NOB-Front (Noise-Bounded Frontier) takes as input an OpenOCRv2-style crop pool with per-crop annotator outputs, a family of task-specific detection/recognition architectures with capacity knobs, and a target edge device, and outputs a measured Pareto set of (accuracy, p95 latency, per-language coverage) operating points annotated with the label-noise bound each point was trained and filtered under.

**Load-bearing assumption (stated explicitly).** The label-bound axis is valid only if the per-crop quantity u_c is monotone in and predictive of the crop's actual transcription error, so that filtering at u_c <= tau selects a genuinely lower-error training set. This requires (A) that annotator errors are conditionally independent given the true transcription within each (script, degradation) stratum, and (B) that the held-out split used for recalibration has unbiased labels. It fails (F) when all three annotators share a systematic misread on a degraded glyph, in which case u_c reflects agreement rather than error. NOB-Front therefore measures the gap between u_c and true error directly on a human-audited gold subset per stratum and reports the frontier as a function of the audited error rate as well as of u_c; if no per-stratum gold audit is available, the label-bound axis is dropped and the contribution reduces to the measured latency-capacity frontier.

**How it works.**

```pseudocode
# Phase 0: per-stratum gold audit (tests assumption A; no test-set leakage)
for each stratum s = (script, blur/contrast bucket):
    G_s = human_audit(sample(D_s, n=300 crops, stratified by vote pattern))  # true transcriptions
    # direct error-rate regression on vote pattern + degradation features
    err_hat(c) = fit_logistic_regression(features=[vote_agreement_count, min_pairwise_edit_dist,
                                                    blur_score, contrast_score, script_id],
                                         labels=1[t_c != consensus(c)], data=G_s,
                                         l2=1.0, class_weight='balanced')
    # shared-bias diagnostic: fraction of unanimous-vote crops that are wrong in G_s
    bias_s = mean(1[t_c != consensus(c)] for c in G_s if unanimous(c))

# Phase 1: calibrated per-crop label-noise bounds (no model log-probs used)
for each crop c with annotator transcriptions {t_1,t_2,t_3}:
    # Dawid-Skene style confusion estimation, stratified by (script, degradation bucket)
    pi_hat = fit_annotator_confusion(crops, strata=(script, blur/contrast bucket), em_iters=10)
    # posterior over the true transcription given the three annotator votes
    p_true(t | t_1,t_2,t_3) = normalize( prior(t) * prod_i pi_hat[i, t_i | t] )
    u_c = 1 - max_t p_true(t | votes)          # per-crop label-error bound in [0,1]
    # held-out calibration of the bound itself (no test-set leakage)
    u_c = conformal_recalibrate(u_c, heldout_split, alpha=0.1)  # per-stratum quantile mapping
    # agreement-aware correction: down-weight unanimous-vote crops in high-degradation strata
    if unanimous(c) and bias_s > 0.05:
        u_c = max(u_c, err_hat(c))             # floor by audited error-rate regression
    # report calibration gap: Spearman(u_c, 1[t_c != consensus(c)]) on G_s

# Phase 2: coupled configuration grid (label bound x capacity), no free router
for tau in label_bound_thresholds:            # e.g. {0.05,0.10,0.20,0.35}
    D_tau = {c : u_c <= tau}                  # filtered training set at this bound
    for k in capacity_levels:                 # width/depth/input-resolution knobs of one model family
        theta = train(task_specific_ocr_model(D_tau, capacity=k, epochs=E))
        q_theta = int8_quantize(theta, calibration=D_tau.calib_split)
        for lang in target_languages:
            acc[tau,k,lang] = evaluate(q_theta, D_tau.test[lang])
        latency[tau,k] = measure_p95_ms(q_theta, device=edge_device, warmup=50, runs=500)
        coverage[tau,k] = fraction_of_target_languages_with_acc >= acc_min

# Phase 3: Pareto extraction and reporting
P = pareto_nondominated(points=(acc, latency, coverage), maximize=(acc,coverage), minimize=latency)
report P with (tau, k, u_c distribution, per-language acc, audited error rate of D_tau) for each point
```

**Why this design.** We chose an explicit Dawid-Skene confusion model stratified by script and degradation bucket over a single global consensus-agreement threshold because agreement frequency is not an error rate and varies systematically across scripts, accepting the cost that annotator independence must be approximated per stratum. We chose a held-out conformal recalibration of the per-crop bound over treating the posterior directly as a probability because the posterior is only as calibrated as the confusion estimate, accepting the cost of a held-out split and a per-stratum quantile map. We chose to enumerate a coupled (label-bound threshold, capacity) grid and measure latency on the actual device over fitting a surrogate latency predictor because deployment latency under int8 quantization is not reliably predictable from FLOPs, accepting the cost of a larger measurement budget. We chose a per-stratum gold audit and an agreement-aware floor on u_c over trusting the posterior alone because unanimous annotator agreement on a degraded glyph is the documented failure mode of agreement-based weak supervision, accepting the cost of 300 audited crops per stratum. This is not a variant of OpenOCRv2's consensus-filtering data engine (E3, E5): OpenOCRv2 selects consensus transcriptions at a single operating point and reports no label-noise bound, capacity coupling, or measured edge frontier, whereas NOB-Front makes the label bound an explicit axis that jointly determines which crops train which capacity level and which measured latency/coverage point results. It is also not a retrieval or confidence-gating scheme: no model self-confidence is used to route or abstain; the bound is computed from annotator confusion structure independent of the OCR model.

**Why it measures what we claim.** The per-crop quantity u_c measures the label-error bound of a training crop because the stratified Dawid-Skene posterior plus conformal recalibration assumes annotator errors are conditionally independent given the true transcription within each (script, degradation) stratum; this assumption fails when annotators share a systematic bias (e.g., all three misread the same degraded glyph), in which case u_c reflects annotator agreement rather than true error and the frontier's label-bound axis is optimistic — which is why the per-stratum gold audit and the agreement-aware floor are reported alongside it. The threshold tau measures the label-fidelity regime under which a model is trained because filtering at u_c <= tau assumes the calibrated bound is monotone in actual crop error; this assumption fails when recalibration strata are too coarse, in which case tau reflects a mixture of error rates across scripts. The measured p95 latency measures edge deployment cost because int8 quantization plus on-device timing assumes the calibration split is representative of deployment inputs; this assumption fails under distribution shift in image resolution or script mix, in which case latency reflects the calibration distribution rather than the deployed one. The per-language accuracy and coverage measure multilingual capability because per-language evaluation assumes each language's test set is representative; this assumption fails for low-resource scripts with small test sets, in which case coverage reflects test-set size rather than true script performance.

## Contribution

['NOB-Front, a coupled constraint framework that computes calibrated per-crop label-noise bounds from stratified annotator confusion and enumerates (label-bound threshold, model capacity) configurations to produce a measured accuracy-latency-language-coverage Pareto frontier on a specified edge device.', 'A design principle that label-noise bounds must be treated as an explicit axis coupled to model capacity and measured quantization-aware latency rather than as a single global consensus filter, because the same crop-quality choices jointly determine data fidelity and deployment cost.', 'An open protocol and reporting format for edge OCR deployment frontiers that records per-stratum bound calibration, per-language coverage, and on-device p95 latency for each frontier point.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | OpenOCRv2-style crop pool with annotator outputs | Provides per-crop annotator votes and degradation strata |
| Dataset (validation) | Per-stratum human-audited gold subset, n=300 crops/stratum, stratified by vote pattern | Directly tests whether u_c tracks true crop error |
| Dataset (synthetic) | Semi-synthetic pool with known ground-truth labels and injected correlated annotator errors (correlation ρ ∈ {0, 0.3, 0.6}) | Tests bound calibration under controlled shared bias |
| Primary metric | Accuracy at fixed p95 latency | Captures accuracy-latency tradeoff on target device |
| Secondary metric | Spearman correlation between u_c and audited crop error, per stratum | Quantifies whether the bound ranks crops by error |
| Secondary metric | Audited error rate of D_tau per stratum | Reports the frontier as a function of true error, not only u_c |
| Baseline | OpenOCRv2 consensus filtering | Tests whether explicit noise bounds improve over single-threshold filtering |
| Baseline | Global agreement threshold | Tests whether script/degradation stratification matters |
| Baseline | FLOPs-based latency predictor | Tests whether measured on-device latency is necessary |
| Ablation-of-ours | No conformal recalibration | Tests whether bound calibration drives the frontier |
| Ablation-of-ours | No agreement-aware floor (posterior only) | Tests whether the shared-bias correction drives the frontier |

### Why this setup validates the claim

The central claim is that making per-crop label-noise bounds an explicit, calibrated axis jointly with model capacity yields a better-measured and better-performing accuracy–latency–coverage frontier on an edge device than consensus filtering at a single operating point. The OpenOCRv2-style crop pool is the right dataset because it supplies exactly the three-annotator structure the Dawid-Skene bound requires, stratified by script and degradation, and because OpenOCRv2 is the closest prior system. The per-stratum gold audit is the right validation because the load-bearing assumption is that u_c is monotone in true crop error, and only a labeled subset can test that directly; the semi-synthetic pool with injected correlated annotator errors isolates the same assumption under controlled shared bias, where the true error rate of every crop is known. The consensus-filtering baseline tests the sub-claim that a single agreement threshold conflates agreement with error across strata; the global-threshold baseline isolates the value of stratification; the FLOPs-based predictor tests whether on-device int8 latency measurement is necessary rather than a surrogate. The no-recalibration and no-floor ablations isolate whether conformal recalibration and the agreement-aware correction, rather than the raw posterior, produce the frontier. Accuracy at fixed p95 latency is the right primary metric because the claim is about deployment operating points, not raw accuracy in isolation: if the bound axis is informative, the frontier should shift upward at matched latency, and that shift is directly observable as higher accuracy at the same measured latency.

### Expected outcome and causal chain

**vs. OpenOCRv2 consensus filtering** — On a degraded script stratum where all three annotators frequently agree on the same misread glyph, the baseline accepts that crop as clean because agreement is high, so its training set contains systematically biased labels and its frontier at low latency is trained on corrupted supervision. Our method instead assigns that crop a high u_c because the stratified confusion model, conformal recalibration, and the agreement-aware floor from the gold audit expose the shared-bias pattern, so it filters or downweights the crop at low tau. We expect a noticeable accuracy gap at matched p95 latency concentrated in degraded and low-resource script strata, with parity on clean, high-agreement strata, and we expect the audited error rate of D_tau to fall monotonically as tau decreases.

**vs. Global agreement threshold** — On a case where a script has naturally low annotator agreement but low actual error, the global threshold discards many correct crops, shrinking the training set and hurting coverage for that script, while on a high-agreement script with systematic bias it retains wrong labels. Our method instead stratifies confusion estimation by script and degradation bucket, so tau is applied to a calibrated per-stratum bound rather than raw agreement. We expect coverage gains on low-agreement scripts and accuracy gains on high-agreement-but-biased scripts, with the frontier dominating the global-threshold frontier across most operating points.

**vs. FLOPs-based latency predictor** — On a case where int8 quantization changes the effective latency ordering of two capacity levels because of memory-bound layers, the FLOPs predictor ranks the larger model as slower and selects the wrong operating point, so the reported frontier includes points that do not actually meet the latency target on the device. Our method instead measures p95 latency on the target edge device after int8 quantization for every (tau, k) point, so the Pareto set contains only measured-feasible points. We expect the measured frontier to exclude several FLOPs-predicted points and to show a different capacity choice at the latency-constrained end, with the gap largest at the lowest latency budgets.

**vs. No conformal recalibration (ablation)** — On a case where the Dawid-Skene posterior is overconfident because annotator independence is violated in a degradation stratum, the uncalibrated bound assigns low u_c to genuinely noisy crops, so filtering at tau retains them and the trained model degrades. Our method instead recalibrates u_c on a held-out split per stratum, so the bound reflects observed error rates rather than raw posterior confidence. We expect the ablated frontier to be worse specifically at low tau and in strata with strong annotator dependence, while the recalibrated frontier recovers accuracy at those same operating points.

**vs. No agreement-aware floor (ablation)** — On a case where all three annotators unanimously misread the same degraded glyph, the posterior-only bound assigns the crop the lowest u_c in its stratum, so it is retained preferentially at every tau. Our method instead floors u_c by the audited error-rate regression on vote pattern and degradation features, so unanimous-vote crops in high-bias strata receive a bound consistent with their observed error. We expect the ablated frontier to be worse in exactly the strata where the gold audit reports bias_s > 0.05, and we expect Spearman(u_c, true error) on the gold subset to be higher for the floored bound than for the posterior-only bound.

### What would falsify this idea

If the measured frontier shows no accuracy gain over consensus filtering at matched p95 latency on the strata where the bound is supposed to matter (degraded and low-resource scripts), or if the gains are uniform across all strata rather than concentrated where annotator agreement diverges from error, then the label-bound axis is not informative and the central claim is wrong. Likewise, if the no-recalibration or no-floor ablation matches the full method, or if Spearman(u_c, audited error) on the gold subset is near zero or negative, then the calibrated bound is not tracking true crop error and the label-bound axis must be dropped.

## References

1. OpenOCRv2 Technical Report: Towards the 2.0 Era of Open-Source General OCR Systems
