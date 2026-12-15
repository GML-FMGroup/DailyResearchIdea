# Calibrated Latent-Truth Labeling with Confidence-Weighted OCR Training

## Motivation

OpenOCRv2's data engine selects majority-vote consensus transcriptions from three heterogeneous annotators, but agreement is not correctness: systematic annotator biases and correlated errors on degraded or multilingual crops can produce confident wrong labels at scale, with no per-crop confidence or disagreement diagnostics propagated to recognition training. This structural gap—treating consensus as ground truth without an explicit error model—means 60M+ recognition crops carry unverified label noise that can silently cap downstream accuracy and confound accuracy–latency–language-coverage trade-offs on edge devices.

## Key Insight

A Dawid–Skene latent-truth model identifies annotator error rates and per-crop transcription probabilities from disagreement patterns alone, so disagreement becomes a calibrated uncertainty signal rather than a failure to be voted away.

## Method

**What it is.** CalibDS is a two-stage pipeline that replaces OpenOCRv2's majority-vote consensus selector with a Dawid–Skene-style latent-truth estimator over the three heterogeneous annotators, producing per-crop transcription confidences and disagreement diagnostics, and then propagates those confidences into recognition training via confidence-weighted cross-entropy. Inputs are aligned annotator predictions at the text-instance level and a small human-verified gold subset (stratified sample of 5–10k crops, sampling protocol documented and stratum definitions pre-registered); outputs are calibrated per-crop labels with confidence scores and a noise-aware recognition model.

**Load-bearing assumption (stated explicitly).** The estimator assumes that, within each script/degradation stratum, the three annotators' transcription errors are conditionally independent given the true transcription, and that each annotator's error matrix is stationary within the stratum. This assumption is load-bearing because it is what makes the per-annotator error matrices identifiable from disagreement patterns and what makes the posterior confidence monotone in true correctness probability. It is also the assumption most likely to fail: two annotators can share a systematic bias on the same degradation type (e.g., both misread a low-contrast diacritic), which is a direct violation of conditional independence. We therefore (i) estimate a per-stratum annotator-correlation parameter from the gold subset, (ii) run a disagreement-based identifiability check, and (iii) gate the confidence signal on that check so that the independence claim is not on the load-bearing path when it is violated.

**How it works.**

```pseudocode
# Stage 0: Gold subset and stratum definitions (pre-registered)
# gold subset G: stratified sample of 5-10k crops, stratified by (script, degradation_bin)
# stratum s = (script, degradation_bin); degradation_bin in {clean, low_contrast, blur, low_res}
# pre-register: stratum definitions, ECE threshold 0.05, w_min=0.1, w_max=1.0, max 20 iters, tol 1e-4

# Stage 1: Latent-truth estimation (per language/script stratum)
for stratum s in {script, degradation_bin}:
    initialize annotator error matrices E_a (a=1..3) from gold subset G_s
    # E_a[t, y] = P(annotator a outputs y | true transcription t), smoothed with +1 Laplace
    # estimate per-stratum annotator-correlation parameter rho_s from pairwise error
    # correlation on G_s: rho_s = mean over pairs (a,b) of corr(1[y_a != t], 1[y_b != t])
    # on gold crops in stratum s; bootstrap 1000 resamples for 95% CI on E_a and rho_s
    repeat until convergence (max 20 iters, tol 1e-4):
        # E-step: posterior over true transcription t for each crop i
        for each crop i with annotator predictions (y_1, y_2, y_3):
            P(t | y_1,y_2,y_3) ∝ P(t) * Π_a P(y_a | t, E_a)
            # P(t) from empirical transcription prior in stratum
        # M-step: update E_a from expected counts
        E_a[t, y] = Σ_i P(t_i=t | y_i) * 1[y_{a,i}=y] / Σ_i P(t_i=t | y_i)
    # Identifiability check (disagreement-based):
    # if rho_s > 0.3 (95% CI excludes 0) OR all three annotators agree on >95% of G_s
    # crops while gold accuracy on those crops < 0.9, flag stratum s as correlated-error regime
    # In flagged strata: for crops where all three annotators agree, set c_i to the
    # stratum's empirically measured consensus-error rate (1 - gold accuracy on
    # all-agree gold crops in s) rather than the near-1 posterior; propagate this
    # stratum-level noise bound into the loss weight instead of the per-crop posterior.
    # Calibration check on held-out gold subset (20% of G_s, stratified):
    # reliability diagram + expected calibration error (ECE) per stratum
    # if ECE > 0.05, apply isotonic regression to map raw posterior -> calibrated confidence
    # (isotonic fit on the 80% calibration split, ECE reported on the 20% held-out split)
    output: for each crop i, argmax_t P(t|y_i) as label, c_i = calibrated max posterior
    output: disagreement diagnostic d_i = 1 - max_a agreement fraction, plus entropy H(P(t|y_i))
    # normalization-aware disagreement: d_i computed after applying a fixed
    # Unicode/LaTeX normalization (NFC, whitespace collapse, equivalent-symbol map)
    # to all annotator outputs before comparison, so formatting differences do not
    # inflate d_i

# Stage 2: Confidence-weighted recognition training
for each training batch B:
    loss = Σ_{i in B} w(c_i) * CE(recognizer(x_i), label_i)
    where w(c) = clip(c, w_min=0.1, w_max=1.0)  # floor prevents discarding hard examples
    # in flagged correlated-error strata, replace c_i with the stratum-level
    # consensus-error-derived confidence for all-agree crops before computing w(c_i)
    # optional noise-robust variant: symmetric cross-entropy with weight w(c_i)
    update recognizer parameters

# Stage 3: Edge-device evaluation
for each deployment config (model size, quantization, language set):
    measure accuracy on gold subset, mean latency, language coverage
    stratify accuracy by disagreement bin d_i and confidence bin c_i
    report accuracy-latency-coverage frontier with label-noise bound per stratum
    # distribution-shift check: compare confidence histograms and disagreement rates
    # between gold subset and full crop distribution per stratum; if the gold-vs-full
    # disagreement-rate gap exceeds 0.05, report the shift and apply importance
    # reweighting of gold crops by inverse stratum-frequency ratio before calibration
```

**Why this design.** We chose a Dawid–Skene latent-truth estimator over majority vote because majority vote treats annotator agreement as a sufficient statistic for correctness, which fails when two annotators share a systematic bias (e.g., both misread a degraded diacritic); the latent-truth model explicitly estimates per-annotator error rates and conditions on disagreement, accepting the cost that it requires a small gold subset for initialization and assumes conditional independence of annotator errors given the true transcription. We chose confidence-weighted cross-entropy with a confidence floor over hard sample filtering because discarding low-confidence crops would shrink the multilingual training distribution and bias coverage toward high-resource scripts, accepting the cost that noisy low-confidence crops still contribute gradient signal. We chose isotonic regression on the held-out gold subset over raw posterior probabilities because Dawid–Skene posteriors are only calibrated under its independence assumption, accepting the cost that isotonic mapping is stratum-specific and must be refit when annotator composition changes. We chose to stratify by script and degradation bin rather than fit one global model because annotator error rates are strongly script-dependent, accepting the cost of reduced sample size per stratum. We chose to gate the confidence signal on a disagreement-based identifiability check and a per-stratum correlation parameter because the independence assumption is load-bearing and can fail on exactly the degradation types that motivate the method, accepting the cost that flagged strata receive a coarser stratum-level confidence rather than a per-crop posterior. This is not a variant of majority-vote consensus or standard label smoothing: the mechanism estimates a generative error model whose parameters are identified from disagreement structure, and the confidence signal is calibrated against human-verified labels rather than derived from model log-probabilities.

**Why this measures what we claim.** The per-crop posterior confidence c_i measures transcription correctness probability because the Dawid–Skene generative model assumes annotator errors are conditionally independent given the true transcription and that each annotator's error matrix is stationary within a stratum; this assumption fails when annotators share correlated errors on a specific degradation type (e.g., all three fail on low-contrast Arabic diacritics), in which case c_i reflects consensus among similarly-biased annotators rather than true correctness probability — which is why we estimate rho_s and gate c_i on the identifiability check. The disagreement diagnostic d_i measures label uncertainty because high disagreement is more likely when annotator error rates are non-trivial and the true transcription is ambiguous; this assumption fails when annotators disagree due to formatting or normalization differences rather than genuine transcription ambiguity, in which case d_i reflects representation inconsistency rather than label noise — which is why d_i is computed after fixed Unicode/LaTeX normalization. The confidence-weighted loss weight w(c_i) measures the expected reliability of the training signal because calibrated confidence is monotone in correctness probability by construction of the isotonic mapping; this assumption fails when the gold subset is not representative of the full crop distribution (e.g., gold crops are cleaner), in which case w(c_i) reflects calibration on an easier distribution and over-weights noisy crops — which is why we run the gold-vs-full confidence-histogram and disagreement-rate shift check and apply importance reweighting when the gap exceeds 0.05. The stratified accuracy-by-disagreement-bin metric measures the label-fidelity invariant because if confidence is calibrated, accuracy should increase monotonically with c_i and decrease with d_i; this assumption fails when the recognizer itself has script-specific biases that confound the relationship, in which case the metric reflects recognizer capacity rather than label quality.

## Contribution

(1) A calibrated latent-truth labeling pipeline (CalibDS) that replaces majority-vote consensus with a Dawid–Skene-style estimator producing per-crop transcription confidences and disagreement diagnostics, with stratum-specific isotonic calibration against a human-verified gold subset. (2) A confidence-weighted recognition training objective that propagates calibrated label confidences into OCR training with a confidence floor, preserving multilingual coverage while down-weighting unreliable labels. (3) A stratified evaluation protocol that couples label-fidelity diagnostics (accuracy by disagreement and confidence bin) to measured accuracy–latency–language-coverage on edge devices, exposing where label noise binds the deployment frontier.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | OpenOCRv2 data engine crops, gold-verified subset (5–10k stratified sample) | Multilingual crops with three-annotator disagreement structure |
| Primary metric | Label-fidelity accuracy by confidence/disagreement bin | Tests calibration directly, not raw recognition score |
| Baseline | OpenOCRv2 majority-vote consensus | Isolates latent-truth estimation benefit |
| Baseline | Unweighted cross-entropy on consensus labels | Isolates confidence-weighting benefit |
| Baseline | General VLM zero-shot recognition | Tests against hallucination-prone generalist |
| Baseline | Confident Learning / Cleanlab on the same crops | Strong generic noisy-label baseline |
| Baseline | Co-teaching / symmetric cross-entropy noise-robust loss | Strong generic noise-robust loss baseline |
| Ablation-of-ours | Global (unstratified) Dawid–Skene, no isotonic | Isolates stratification and calibration steps |
| Ablation-of-ours | No correlation gate (independence-only Dawid–Skene) | Isolates the identifiability gate |
| Ablation-of-ours | No normalization-aware disagreement | Isolates normalization step |
| Diagnostic | Annotator error-matrix stability (bootstrap 95% CI on E_a, rho_s) | Tests conditional-independence assumption |
| Diagnostic | Gold-vs-full confidence histogram and disagreement-rate shift | Tests gold-subset representativeness |
| Diagnostic | Count of crops with materially changed labels (|Δlabel| > 0) | Makes scale of impact concrete |

### Why this setup validates the claim

The central claim is that replacing majority-vote consensus with a stratified latent-truth estimator, and propagating calibrated confidence into the recognition loss, yields labels whose correctness probability is recoverable from the confidence score and a recognizer that is more accurate precisely where annotators disagree. The majority-vote baseline tests the first sub-claim: if our posterior confidence tracks human-verified correctness better than vote agreement does, the accuracy-by-confidence-bin curve must be steeper and the accuracy-by-disagreement-bin curve must degrade more gracefully than the vote-based curve. The unweighted cross-entropy baseline tests the second sub-claim: with identical labels, only the confidence-weighted loss differs, so any gain is attributable to weighting rather than to better labels. The Confident Learning / Cleanlab and co-teaching / symmetric cross-entropy baselines test whether the OCR-specific stratification by script and degradation bin buys anything over generic noisy-label methods on the same crops. The global unstratified ablation tests whether script- and degradation-stratified error estimation and isotonic calibration are doing the work, since it removes exactly those two mechanisms while keeping the generative model. The no-correlation-gate ablation tests whether the identifiability gate is doing the work in correlated-error strata. The error-matrix stability diagnostic (bootstrap 95% CI on E_a and rho_s, plus a pairwise error-correlation test on gold crops) directly tests the load-bearing conditional-independence assumption, and the gold-vs-full shift diagnostic tests the representativeness assumption. Label-fidelity accuracy stratified by confidence and disagreement bins is the right primary metric because it directly measures the quantity the method claims to produce — calibrated correctness probability — and because it is sensitive to the predicted failure mode (consensus among similarly biased annotators), which aggregate recognition accuracy would average away.

### Expected outcome and causal chain

**vs. OpenOCRv2 majority-vote consensus** — On a low-contrast crop where two annotators both misread a degraded diacritic and the third is correct, majority vote selects the wrong transcription with full implicit confidence because agreement is treated as a sufficient statistic for correctness. Our method instead estimates per-annotator error rates within the degradation stratum, so the dissenting annotator's prediction receives non-trivial posterior mass and the crop's confidence drops below one. We expect a clear separation in accuracy-by-disagreement bins: near-parity in the high-agreement bin, but a noticeable gain in the mid-disagreement bin, where majority vote is most often wrong and our posterior is most informative. In strata flagged as correlated-error regimes, we expect the gate to lower confidence on all-agree crops to the stratum's measured consensus-error rate, so the accuracy-by-confidence curve remains calibrated there rather than overconfident.

**vs. Unweighted cross-entropy on consensus labels** — On the same degraded crop, the unweighted baseline trains the recognizer with full gradient on a mislabeled target, because every crop contributes equally regardless of consensus reliability. Our method instead down-weights the crop by its calibrated confidence, with a floor that keeps it contributing, so the recognizer is not pushed toward a systematically biased transcription. We expect the weighted model to show lower error on the low-confidence and high-disagreement subsets while staying at parity on the high-confidence subset, i.e. a gain concentrated where the predicted label-noise failure mode lives.

**vs. General VLM zero-shot recognition** — On a dense multilingual document crop, the general VLM tends to hallucinate fluent but absent text and to mislocalize characters, because it was not trained on task-specific recognition crops. Our method instead supplies a confidence-calibrated, annotator-consensus label set that the recognizer is trained on with reliability weighting, so the recognizer learns transcription rather than language prior completion. We expect the largest gap on script strata with high annotator disagreement and low-resource coverage, and near-parity on clean high-resource crops where the VLM already succeeds.

**vs. Confident Learning / Cleanlab** — Confident Learning estimates label noise from the recognizer's own predicted probabilities and flags likely mislabeled examples, but it does not model annotator error rates or propagate a calibrated per-crop confidence into the loss. We expect our method to match or exceed Cleanlab on high-resource clean strata, and to exceed it on low-resource and degraded strata where the recognizer's own predictions are unreliable and the annotator disagreement structure is the more informative signal. We also expect our accuracy-by-confidence-bin curve to be steeper than Cleanlab's, because Cleanlab's confidence is derived from the recognizer rather than calibrated against human-verified labels.

**vs. Co-teaching / symmetric cross-entropy noise-robust loss** — These methods reduce the effect of noisy labels through loss robustness or sample selection, but they do not produce a calibrated correctness probability and they do not use the annotator disagreement structure. We expect our method to show a larger gain specifically in the mid- and high-disagreement bins, where the annotator structure is informative, and to be at parity in the high-confidence bin where both methods see clean labels. We also expect our method to report a calibrated confidence that these baselines do not provide, which is the quantity the primary metric measures.

### What would falsify this idea

If the accuracy-by-confidence-bin curve is no steeper than the majority-vote agreement curve, or if the confidence-weighted loss produces gains that are uniform across disagreement bins rather than concentrated in the mid- and high-disagreement bins, then the central claim — that latent-truth estimation and calibrated confidence recover correctness probability and target label noise — is wrong. A further falsifier is the unstratified ablation matching the full method, which would show that stratification and isotonic calibration are not the mechanisms responsible; and if the no-correlation-gate ablation matches the full method in flagged correlated-error strata, the identifiability gate is not doing the work it was added to do.

## References

1. OpenOCRv2 Technical Report: Towards the 2.0 Era of Open-Source General OCR Systems
