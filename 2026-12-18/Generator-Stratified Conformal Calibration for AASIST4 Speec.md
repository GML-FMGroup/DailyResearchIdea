# Generator-Stratified Conformal Calibration for AASIST4 Speech Deepfake Detection

## Motivation

AASIST4 reports strong pooled EER (4.05% across 15 public benchmarks) but treats detection as fixed-threshold classification, so its confidence scores are neither calibrated nor reliable when the test distribution shifts to unseen generator families, adversarial filtering, or unit-selection artifacts—the exact failure modes its own study identifies as remaining hard. This is a structural gap, not a tuning issue: large-scale training and a stronger W2V-BERT 2.0 front-end improve average discrimination but provide no mechanism that ties the detector's confidence to the probability of correctness under a shifted distribution, and no prior audio-deepfake work (including the frequency-debiasing and robust-training lines represented in the supplied evidence) supplies a calibrated, shift-aware confidence head.

## Key Insight

Calibration error under generator shift is a property of the conditional distribution of correctness given the embedding, not of average EER, so a conformal head fit on generator-stratified held-out folds with shift-aware temperature scaling and a reliability penalty on the W2V-BERT 2.0 + AASIST graph embedding can enforce calibrated confidence across unseen-generator, adversarial-filtering, and unit-selection shifts where pooled-EER optimization cannot.

## Method

**What it is.** We introduce **GSC-Cal** (Generator-Stratified Conformal Calibration), a post-hoc calibration and reliability layer attached to a frozen AASIST4 detector. Its inputs are the frozen detector's W2V-BERT 2.0 front-end embedding, its AASIST graph-back-end logit, and a generator-stratified held-out fold; its outputs are a shift-aware calibrated probability, a conformal prediction set, and a reliability score used for selective prediction.

**Load-bearing assumption (stated explicitly).** GSC-Cal assumes that an unseen test generator can be assigned to a training generator stratum by nearest-centroid matching in W2V-BERT 2.0 embedding space, and that the assigned stratum's temperature T(g) and conformal quantile q_g then transfer to that unseen generator's logit-scale drift and error distribution. This assumption is load-bearing and is not guaranteed: AASIST4's own study identifies unseen generator families, adversarial filtering, and unit selection as the residual hard cases, and ILLUSION reports limited generalization to zero-day attacks. Conformal coverage is distribution-free only under exchangeability, so for a test generator not exchangeable with any training fold the guarantee degrades to the nearest-centroid stratum's coverage. We therefore make the assumption explicit, gate on it at test time, and validate it directly in the experiment rather than asserting it.

**How it works.**

```pseudocode
# Phase 0: freeze AASIST4 (W2V-BERT 2.0 front-end + scaled AASIST graph back-end)
#   Single released checkpoint is reused for all folds (no per-fold retraining);
#   folds are used only to collect held-out calibration data.
#   Compute: 1 forward pass per held-out utterance, ~8 GPU-hours total on 1x A100-80GB.

# Phase 1: build generator-stratified held-out folds
for each generator family g in training corpora (42 corpora, 26k hours):
    hold out all utterances from g -> fold F_g
    # cap each fold at 20,000 utterances (stratified by label) to bound cost
    collect (embedding e, logit z, label y, generator_id g) on F_g
    # also collect a held-out mixture M of 50,000 utterances spanning all generators
    # plus synthetic shift perturbations (channel, codec, unit-selection, adversarial
    # filtering) used to validate T(g) on non-exchangeable data

# Phase 2: fit shift-aware temperature scaling + reliability head on held-out folds
#   Inputs per sample: e in R^d (W2V-BERT 2.0 embedding, d=1024), z (AASIST logit), g (generator id)
#   Reliability head r_phi(e) -> scalar in [0,1], a 2-layer MLP (d=1024 -> 256 -> 1, GeLU, dropout 0.1)
#   Shift-aware temperature: T(g) = T0 * exp(w^T h(g)), h(g) = mean embedding of generator g
#       T0 initialized to 1.0, w initialized to 0; fitted by NLL on held-out folds
#   Calibrated probability: p_hat = sigmoid( z / T(g) )
#   Reliability penalty: L_rel = E[ (r_phi(e) - 1[y == argmax p_hat])^2 ]
#   Calibration loss: L_cal = E[ NLL(p_hat, y) ] + lambda * L_rel   (lambda = 0.1)
#   Optimizer: AdamW, lr=1e-3, weight_decay=1e-2, 20 epochs, batch size 256
#   Conformal quantile: for each held-out fold F_g, compute nonconformity
#       s_i = 1 - p_hat(y_i | e_i, z_i, g_i)
#       q_g = (1-alpha) quantile of {s_i} on F_g   (alpha = 0.1)
#   Aggregate q = median_g q_g  (generator-stratified conformal threshold)
#   Novelty gate: for each generator centroid c_g, compute d_g = ||e - c_g||_2;
#       d_min = min_g d_g; gate threshold tau_d = 95th percentile of d_min on held-out folds
#       if d_min > tau_d: sample is not confidently attributable to a training stratum
#       -> use widened threshold q_novel = max_g q_g and abstain (selective_score = 0)

# Phase 3: test-time inference under shift
for test sample (e, z, g_unknown):
    # g_unknown: estimate generator cluster via k-means on held-out generator mean embeddings
    #            (k = number of training generator families; nearest centroid -> g_hat)
    T_hat = T(g_hat)
    p_hat = sigmoid(z / T_hat)
    r_hat = r_phi(e)
    conformal_set = {y : 1 - p_hat(y) <= q}   # binary: include class if nonconformity <= q
    selective_score = p_hat * r_hat            # reliability-weighted confidence
    # selective prediction: abstain if max(p_hat, 1-p_hat) * r_hat < tau (tau = 0.8)
    # or if d_min > tau_d (novelty gate)
```

**Why this design.** We chose generator-stratified held-out folds over random k-fold splits because random splits leak generator-specific artifacts (e.g., the leading-silence shortcut documented in the audio-visual deepfake literature) into calibration, which would make the conformal quantile optimistic under unseen-generator shift; the cost is that each fold sees fewer generator families and the temperature estimate T(g) is noisier for rare generators. We chose a shift-aware temperature T(g) parameterized by generator mean embeddings over a single global temperature because a global scalar cannot absorb the systematic logit-scale drift that AASIST4 exhibits across generator families, accepting the cost that T(g) must extrapolate to unseen generators via nearest-centroid assignment. We chose a reliability head r_phi(e) trained with a squared-error penalty on correctness over a pure conformal set because conformal coverage alone does not rank samples by trustworthiness for selective prediction, accepting the cost that r_phi can overfit to held-out generator embeddings and must be regularized by weight decay. Unlike **FreqDebias** (which debiases frequency components during training) or **F-SAT** (which adds adversarial training on high-frequency components), GSC-Cal does not modify the detector's representation or training objective; it post-hoc enforces a distributional invariant—that calibrated confidence and conformal coverage hold per generator stratum—which those methods do not produce. A domain expert would not describe GSC-Cal as a variant of FreqDebias because its load-bearing object is the conditional correctness distribution given the frozen embedding, not the frequency spectrum of the input.

**Why it measures what we claim.** The calibrated probability p_hat = sigmoid(z / T(g)) measures the probability that the detector's prediction is correct under generator shift because the generator-stratified temperature assumption states that logit scale drift is approximately constant within a generator family and captured by T(g); this assumption fails when an unseen generator induces a non-monotone logit distortion (e.g., adversarial filtering that flips confidence without changing embedding geometry), in which case p_hat reflects a rescaled but still miscalibrated score. The conformal quantile q_g measures distribution-free coverage under the exchangeability assumption within each held-out fold; this assumption fails when the test generator is not exchangeable with any training fold (zero-day attacks), in which case coverage degrades to the nearest-centroid stratum's coverage. The reliability score r_phi(e) measures the conditional probability of correctness given the W2V-BERT 2.0 + AASIST embedding because the squared-error penalty on held-out folds makes r_phi an estimate of P(correct | e); this assumption fails when the embedding is not sufficient for correctness (e.g., unit-selection artifacts that leave the embedding unchanged), in which case r_phi reflects embedding-region base rates rather than sample-specific reliability. The selective score p_hat * r_hat measures the joint reliability of confidence and correctness because it multiplies two conditionally independent estimates; this assumption fails when calibration error and embedding-region error are correlated (e.g., adversarial filtering simultaneously inflates p_hat and r_hat), in which case the product overstates trustworthiness. The novelty gate d_min > tau_d measures whether the test embedding is attributable to a training generator stratum because tau_d is the 95th percentile of held-out nearest-centroid distances; this assumption fails when an unseen generator's embedding lands inside a training stratum's radius (e.g., a codec-shifted variant of a seen generator), in which case the gate passes and the stratum's T(g) and q_g are applied without a validity guarantee.

## Contribution

(1) GSC-Cal, a post-hoc generator-stratified conformal calibration and reliability framework for frozen AASIST4 detectors that outputs shift-aware calibrated probabilities, conformal prediction sets, and a reliability score for selective prediction. (2) A design principle showing that calibration under generator shift must be enforced per generator stratum rather than globally, because global temperature scaling cannot absorb generator-specific logit drift. (3) A reliability-penalized conformal head that couples embedding-level correctness estimation with distribution-free coverage, enabling selective-risk evaluation beyond pooled EER.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | AASIST4 15-benchmark suite | Broad generator, language, and channel shift coverage |
| Primary metric | Selective accuracy at fixed coverage | Tests reliability-ranked abstention under shift |
| Secondary metrics | ECE, conformal coverage at alpha=0.1, set size, AUROC of r_phi vs correctness | Directly tests calibration, coverage, and reliability claims |
| Baseline 1 | AASIST4 raw logits | Measures uncalibrated detector confidence |
| Baseline 2 | Global temperature scaling | Tests generator-stratified calibration necessity |
| Baseline 3 | Standard split conformal | Tests generator-stratified quantile necessity |
| Baseline 4 | Per-generator Platt scaling | Isolates novel contribution vs simple per-generator calibration |
| Ablation-of-ours | GSC-Cal without reliability head | Isolates selective-ranking contribution |
| Ablation-of-ours | GSC-Cal without novelty gate | Isolates gate contribution under zero-day shift |
| Diagnostic | Nearest-centroid assignment accuracy vs true generator stratum | Tests the load-bearing assignment assumption |
| Diagnostic | Per-generator logit-scale drift (mean |z| per family) | Tests whether T(g) has a real target to absorb |
| Diagnostic | Conditional independence test: correlation between calibration error and r_phi error | Tests the product-score assumption |

### Why this setup validates the claim

The AASIST4 15-benchmark suite is the right stress test because it spans unseen generators, languages, and channels—exactly the shift regimes where calibration and conformal coverage are claimed to break. AASIST4 raw logits test whether post-hoc calibration is needed at all; global temperature scaling tests whether a single scalar suffices when generator families induce different logit-scale drift; standard split conformal tests whether generator-stratified quantiles are needed for coverage under shift; per-generator Platt scaling tests whether the novel contribution is the conformal/stratified construction rather than per-generator recalibration alone. The ablation without the reliability head isolates whether the selective score's ranking gain comes from the reliability estimate rather than calibration alone, and the ablation without the novelty gate isolates whether the gate is doing work under zero-day shift. The three diagnostics directly test the load-bearing assumptions: nearest-centroid assignment accuracy tests whether unseen generators are attributable to training strata, per-generator logit-scale drift tests whether T(g) has a real target to absorb, and the conditional-independence test tests whether the product score p_hat * r_hat is justified. Selective accuracy at fixed coverage is the correct primary metric because it directly measures the decision quality of the abstention layer: a method can improve calibration without improving selective prediction, and this metric exposes that distinction. Together these choices form a falsifiable test of the central claim that generator-stratified calibration and reliability ranking improve trustworthy selective prediction under shift.

### Expected outcome and causal chain

**vs. AASIST4 raw logits** — On a case where an unseen generator produces systematically inflated logit magnitudes, the baseline produces overconfident wrong predictions because its softmax/sigmoid scores are uncalibrated and its confidence does not reflect generator-specific drift. Our method instead rescales the logit by a generator-stratified temperature estimated from held-out folds, because T(g) absorbs the family-level logit-scale shift, so we expect a noticeable selective-accuracy gain concentrated on unseen-generator benchmarks and near-parity on in-distribution benchmarks.

**vs. Global temperature scaling** — On a case where two generator families induce opposite logit-scale drift, the baseline produces a compromise temperature that leaves one family overconfident and the other underconfident because a single scalar cannot represent family-specific drift. Our method instead assigns T(g) via nearest-centroid generator assignment, because the temperature is conditioned on the estimated generator stratum, so we expect a clear gap on the family with the larger drift and parity on families whose drift matches the global average.

**vs. Standard split conformal** — On a case where the calibration fold is dominated by one generator family and the test sample comes from a rare family, the baseline produces a conformal set whose coverage is optimistic for the rare family because exchangeability fails across generator strata. Our method instead computes per-generator quantiles and aggregates them, because the threshold respects stratum-level exchangeability, so we expect coverage closer to the nominal level on rare-generator subsets and a modest widening of set size on the dominant family.

**vs. Per-generator Platt scaling** — On a case where a generator family's logit distribution is non-Gaussian or has a different error structure than a sigmoid fit assumes, the baseline produces a miscalibrated probability because Platt scaling fits only a two-parameter sigmoid per family without a distribution-free coverage guarantee. Our method instead combines per-generator temperature with a generator-stratified conformal quantile, because the quantile provides coverage without a parametric assumption, so we expect a coverage gap on non-Gaussian families and parity on Gaussian-like families.

**vs. GSC-Cal without reliability head** — On a case where the embedding region is ambiguous but the calibrated probability is moderately confident, the ablation produces the same selective score as calibrated confidence alone and therefore abstains less often on unreliable samples because it lacks a correctness-ranking signal. Our method instead multiplies confidence by r_phi(e), because the reliability head estimates P(correct | e) from held-out folds, so we expect higher selective accuracy at the same coverage, with the gain concentrated on embedding-ambiguous samples rather than uniformly across all samples.

**vs. GSC-Cal without novelty gate** — On a case where a zero-day generator's embedding lies outside the training stratum radii, the ablation applies the nearest-centroid stratum's T(g) and q_g without a validity guarantee and produces overconfident predictions with degraded coverage. Our method instead widens the conformal set and abstains when d_min > tau_d, because the gate detects non-attributable samples, so we expect higher coverage and lower selective accuracy loss on zero-day benchmarks at the cost of reduced coverage on those benchmarks.

### What would falsify this idea

If the selective-accuracy gain over global temperature scaling is uniform across generator families rather than concentrated on families with the largest logit-scale drift, or if standard split conformal already achieves nominal coverage on rare-generator subsets, then the generator-stratified mechanism is not doing the claimed work and the central claim is wrong. Additionally, if nearest-centroid assignment accuracy on unseen generators is near chance, or if the novelty gate fires on most zero-day samples (making the method abstain rather than detect), then the load-bearing assignment assumption is falsified and the method's coverage guarantee is vacuous in the shifted regime it claims to solve.

## References

1. AASIST4: A Large-Scale Study of Speech Deepfake Detection across Foundation Models, Data and Benchmarks
