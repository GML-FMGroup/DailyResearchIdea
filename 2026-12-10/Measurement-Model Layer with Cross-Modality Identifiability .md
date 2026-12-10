# Measurement-Model Layer with Cross-Modality Identifiability for Facial Physiological State Inference

## Motivation

Benchmarks such as PsyPhys-Bench treat contact-sensor physiological labels as fixed ground truth attached to face images, so the facial-to-physiological mapping is estimated as a single-modality regression and its identifiability is never tested; the reported r ≤ 0.17 cannot distinguish a model that fails to perceive physiology from a channel in which physiological state is simply not identifiable from the face. This structural flaw recurs across affective-computing benchmarks (e.g., VidEmo's Emo-CFG and D2SP's DFER evaluation) where latent affective/physiological state is scored against fixed labels without a measurement model, making low correlation uninterpretable. PsyPhys-Bench's own text-probe result—that supplying measured heart rate as text fixes recent-exercise recognition—concretely shows the failure is in the feature-to-state channel, not the reasoning stage, yet the benchmark has no instrument for separating those two error sources.

## Key Insight

A latent physiological state is identifiable from facial features exactly to the extent that its estimate is invariant across independent measurement channels, so cross-modality invariance is both the test of identifiability and the constraint that makes the facial-to-state mapping estimable.

## Method

```pseudocode
# MILE: Measurement-model Identifiability Layer for facial physiological Estimation
Inputs: face image x, contact-sensor label y_contact, auxiliary modality a (e.g., PPG waveform), subject id s
Outputs: latent state estimate z_hat, calibration-identifiability decomposition (E_model, V_nonid), identifiability verdict

Phase 0 — Calibration split and channel-covariance estimation:
  # Split subjects into calibration (20% of subjects, stratified by dataset) and test (80%)
  # On calibration split, fit per-channel noise variances (sigma_face^2, sigma_contact^2, sigma_aux^2)
  #   and a shared-artifact factor rho via maximum likelihood under the model:
  #   z_c = z + b_shared + eps_c, where b_shared ~ N(0, tau^2) is a subject-specific shared bias,
  #   eps_c ~ N(0, sigma_c^2) is channel-specific noise, and c in {face, contact, aux}.
  # Estimate tau^2 and sigma_c^2 by EM on the calibration split (10 iterations, convergence tol=1e-4).
  # Compute partial correlation of residuals (z_c - z_hat) given z_hat for each channel pair;
  #   flag pairs with |partial corr| > 0.3 as non-independent (e.g., rPPG-derived aux, shared lighting).
  # Exclude flagged pairs from the invariance score and from E_model/V_nonid decomposition.

Phase 1 — Measurement model (per item):
  z_face   = f_theta(x)            # facial encoder: ResNet-50 backbone, 2-layer MLP head (hidden=256, GeLU), outputs mean+logvar
  z_contact= g_phi(y_contact)      # contact-sensor encoder: 2-layer MLP (hidden=128, GeLU), outputs mean+logvar
  z_aux    = h_psi(a)              # auxiliary-modality encoder: 1D-CNN (3 conv layers, kernel=5, channels=64) + MLP (hidden=128), outputs mean+logvar
  # shared latent z ~ N(mu, sigma^2); each channel is a noisy view of z with shared bias b_shared

Phase 2 — Cross-modality invariance criterion (net of shared artifact):
  # For each pair (c1,c2) in {(face,contact),(face,aux),(contact,aux)} not flagged in Phase 0:
  #   Compute residual after projecting out estimated shared component:
  #   r_c = mu_c - (tau^2 / (tau^2 + sigma_c^2)) * (mu_c - mu_bar), where mu_bar = mean(mu_c)
  #   d(c1,c2) = || r_c1 - r_c2 ||^2 / (sigma_c1^2 + sigma_c2^2 - 2*tau^2)   # Mahalanobis-style discrepancy
  invariance_score = max_pair d(c1,c2)   # worst-case channel disagreement among independent pairs

Phase 3 — Calibration-identifiability decomposition:
  # Fit measurement model on calibration split (20% of subjects)
  # E_model and V_nonid computed on test split using calibration-estimated parameters
  E_model  = E[ (z_hat - z_true)^2 | invariance_score <= tau ]   # error where channels agree
  V_nonid  = Var[ z_hat | invariance_score > tau ]                # variance attributable to channel disagreement
  identifiability_ratio = E_model / (E_model + V_nonid)
  # tau set to 75th percentile of invariance_score on calibration split

Phase 4 — Multimodal disambiguation probe:
  # At test time, if invariance_score > tau, constrain facial estimate by auxiliary channel
  # Only use auxiliary channels not flagged as non-independent in Phase 0
  z_hat = argmin_z [ (z - z_face)^2/sigma_face^2 + lambda * (z - z_aux)^2/sigma_aux^2 ]
  # closed-form weighted average; lambda=1 by default, tuned on calibration split over {0.5, 1.0, 2.0}

Return z_hat, (E_model, V_nonid, identifiability_ratio), invariance_score
```

**Why this design.** We chose a generative measurement model with per-channel noise over a single regression head because the benchmark's single-modality observation model cannot distinguish model failure from channel non-identifiability, accepting the cost that we must estimate per-channel variances and therefore need repeated or multi-channel observations per subject. We chose a worst-case (max) cross-channel discrepancy over an average because identifiability requires that *no* independent channel disagrees systematically, accepting the cost of higher variance in the invariance score on small calibration splits. We chose a closed-form weighted-average disambiguation probe over a learned fusion network because the probe must be auditable as a constraint on the facial mapping rather than a new predictor, accepting the cost that it cannot exploit nonlinear cross-channel interactions. This is not a variant of standard multimodal fusion (e.g., the late-fusion or adapter designs used in EmoEdit or the VLM-alignment in KCDP): those methods combine channels to improve prediction, whereas MILE uses channel disagreement as the *diagnostic* that separates error sources, and the fusion step is gated by that diagnostic rather than trained end-to-end.

**Why this measures what we claim.** The identifiability ratio E_model/(E_model+V_nonid) measures the fraction of facial-estimate error attributable to model failure rather than channel non-identifiability because we assume that conditional on the invariance score being below tau, all channels are noisy views of the same latent state, so residual error is model error; this assumption fails when the auxiliary modality shares a subject-specific artifact with the face channel (e.g., both driven by lighting), in which case the ratio reflects shared artifact rather than identifiability. The invariance score max_pair d(c1,c2) measures cross-modality identifiability because we assume that independent channels (contact sensor, PPG) are conditionally independent given the latent state; this assumption fails when the auxiliary channel is itself derived from the face (e.g., rPPG from video), in which case the score reflects within-modality noise rather than cross-modality invariance. The disambiguation probe's constraint weight lambda measures how much the facial mapping is corrected by an independent channel because we assume the auxiliary channel is unbiased for the latent state; this assumption fails when the auxiliary sensor has calibration drift, in which case the probe imports that drift into z_hat rather than correcting the facial estimate. To make the conditional-independence assumption testable, Phase 0 computes partial correlations of residuals given z_hat on the calibration split and flags channel pairs with |partial corr| > 0.3 as non-independent; flagged pairs are excluded from the invariance score and from the E_model/V_nonid decomposition, so the ratio is reported net of shared artifact.

## Contribution

['A measurement-model layer (MILE) that treats latent physiological state as an unobserved variable with per-channel noise and replaces single-modality regression scoring with a cross-modality invariance criterion.', "A calibration-identifiability decomposition that separates facial-estimate error into model-failure and non-identifiable-channel variance, turning the benchmark's uninterpretable r ≤ 0.17 into a diagnostic of which error source dominates.", 'A multimodal disambiguation probe that uses an independent physiological channel to constrain the facial-to-state mapping only when the invariance criterion flags non-identifiability.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | PsyPhys-Bench (21 datasets, 6 signals) | Multi-channel facial+physiological items with contact ground truth |
| Primary metric | Identifiability ratio on disagreement subset | Directly isolates error attributable to non-identifiability |
| Baseline | Single-modality regression head | Tests whether channel disagreement adds diagnostic signal |
| Baseline | Late-fusion multimodal predictor | Tests whether gated diagnostic beats trained fusion |
| Baseline | KCDP-style VLM-alignment fusion | Tests whether prediction-oriented alignment conflates error sources |
| Ablation-of-ours | MILE with mean-discrepancy instead of max | Tests necessity of worst-case invariance criterion |
| Ablation-of-ours | MILE without Phase 0 partial-correlation gate | Tests whether excluding non-independent pairs is necessary to avoid inflated identifiability ratio |

### Why this setup validates the claim

The central claim is that channel disagreement is a *diagnostic* separating model error from non-identifiability, not merely a fusion signal. PsyPhys-Bench is the right substrate because it pairs face images with contact-sensor labels and auxiliary physiological signals per subject, so independent channels exist and the identifiability decomposition is computable. The single-modality baseline tests the sub-claim that a lone regression head cannot distinguish its own failure from channel ambiguity: if its errors are uniform across the invariance-score spectrum, disagreement carries no diagnostic information and our premise collapses. The late-fusion baseline tests whether the *gating* matters versus simply combining channels; it will predict well but cannot attribute error, so it should show no separation between E_model and V_nonid. The KCDP-style alignment baseline tests whether prediction-oriented fusion conflates the two error sources. The mean-discrepancy ablation tests whether worst-case invariance is required: if averaging pairs performs equally, our worst-case argument is unnecessary. The no-gate ablation tests whether the Phase 0 partial-correlation gate is necessary: if removing it does not change the identifiability ratio on rPPG-derived or lighting-shared items, the conditional-independence assumption is not load-bearing in practice. The identifiability ratio is the correct metric because it is the quantity the method claims to estimate; a uniform gain on any other metric would not confirm the diagnostic separation.

### Expected outcome and causal chain

**vs. Single-modality regression head** — On a case where dim lighting degrades the face image while the contact sensor stays clean, the baseline produces a confident but wrong facial estimate because it has no second channel to reveal that its input, not its mapping, is at fault. Our method instead flags high invariance_score and routes the estimate through the auxiliary channel, so we expect the baseline's error to be concentrated in the high-disagreement subset while our error stays flat there, producing a visible gap on that subset and parity elsewhere.

**vs. Late-fusion multimodal predictor** — On a case where both face and auxiliary channels share a subject-specific lighting artifact, the baseline produces a fused prediction that inherits the shared bias because its end-to-end training treats agreement as evidence of correctness. Our method instead reports a low invariance_score yet attributes the residual to shared artifact via the calibration split, so we expect the baseline to show improved raw accuracy but no separation between E_model and V_nonid, while ours shows a clear identifiability ratio drop precisely on artifact subjects.

**vs. KCDP-style VLM-alignment fusion** — On a case where the auxiliary channel is a rPPG signal derived from video, the baseline produces an inflated agreement score because its alignment objective rewards representational consistency between channels that are not conditionally independent. Our method instead detects the within-modality correlation during calibration (Phase 0 partial-correlation gate) and excludes that pair, so we expect the baseline to report high identifiability on rPPG-derived items while ours reports lower identifiability there and higher on genuinely independent contact-sensor items.

**vs. MILE without Phase 0 partial-correlation gate** — On a case where the auxiliary channel is rPPG-derived, the no-gate variant includes the correlated pair in the invariance score, inflating agreement and thus the identifiability ratio. Our full method excludes the pair, so we expect the no-gate variant to report a higher identifiability ratio on rPPG-derived items than the full method, with the gap concentrated on items where the partial correlation exceeds 0.3.

### What would falsify this idea

If our identifiability-ratio gain is uniform across the invariance-score spectrum rather than concentrated on the high-disagreement subset, the diagnostic separation claim is wrong. Equally, if the mean-discrepancy ablation matches the max-discrepancy version, the worst-case invariance argument is unnecessary and the central mechanism is unsupported.

## References

1. PsyPhys-Bench: Can Vision-Language Models Perceive Psychological and Physiological States from Faces?
