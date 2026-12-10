# Modality-Counterfactual Invariance Testing for Facial Physiological Estimation Benchmarks

## Motivation

PsyPhys-Bench establishes that 31 VLMs estimate physiological states from faces at near-chance correlation (r ≤ 0.17) against contact-sensor labels, yet its scoring is purely correlational: it never asks whether the facial channel alone constrains the latent physiological state, nor whether the contact-sensor label it treats as ground truth is itself modality-invariant. This is the meta-level gap recurring across affective-computing trees — EmoEdit, VidEmo, and D2SP all evaluate a target signal against a single privileged channel without a calibration-identifiability criterion, so a model can score well by exploiting channel-specific shortcuts (skin-tone, lighting, or annotation artifacts) that do not track the latent state. The root cause is structural: correlation against one sensor cannot distinguish 'the face carries the state' from 'the face and the sensor share a confound,' and no existing benchmark operationalizes that distinction.

## Key Insight

If a facial physiological estimate is genuinely calibrated to the latent state rather than to channel-specific confounds, then swapping the auxiliary physiological channel between modality-consistent and modality-inconsistent pairings must leave the facial estimate invariant — an invariance that correlation-with-one-sensor scoring cannot test and that any shortcut-exploiting estimator will violate.

## Method

**What it is.** MACI (Modality-Anchored Calibration Identifiability) is an evaluation protocol plus a scalar score that turns a facial-physiology benchmark into a calibration-identifiability test. Inputs: a set of facial items each paired with an auxiliary non-facial channel (contact-sensor time series) and a VLM estimator. Outputs: per-item facial estimates under matched and mismatched auxiliary channels, and a MACI score measuring how much the facial estimate drifts when the auxiliary channel is decorrelated from the face.

**Load-bearing assumption (stated explicitly).** MACI presumes that the VLM estimator f can be made to condition on an auxiliary contact-sensor channel aux_j while holding the face face_i fixed, and that a genuinely calibrated estimator treats this auxiliary channel as a separable conditioning input whose influence on the facial estimate is zero when the face alone is informative. This assumption is not established for PsyPhys-Bench-style VLMs, which are evaluated as face-only perceivers (r ≤ 0.17). MACI therefore includes a mandatory anchor-injection validation gate (Step 0) that must pass before any drift is interpreted as calibration failure; if the gate fails, MACI reports 'anchor-injection unverified' and no MACI score is computed.

**How it works.**

```pseudocode
# Inputs: items I = {(face_i, aux_i, y_i)}; VLM estimator f; anchor model g
# Hyperparameters: K=5 permutation draws; tau=0.1 drift tolerance; alpha=0.05 test level
#   anchor-injection gate: dose-response slope beta must satisfy |beta| > 0 and p < 0.05
#   g-error cutoff: items with held-out |yhat_aux_i - y_i| > 0.15 are excluded
#   covariate-balance gate: standardized mean difference (SMD) < 0.1 on face-quality/lighting/skin-tone covariates between M and U

0. ANCHOR-INJECTION VALIDATION GATE (must pass before Steps 1-6)
   for each item i:  yhat_face_i(aux_i) = f(face_i, aux_i)   # inject the item's own anchor
                     yhat_face_i(null)  = f(face_i, empty)  # no anchor
   fit a per-item dose-response: regress yhat_face_i(aux_i) on yhat_aux_i = g(aux_i)
       across items; record slope beta and its p-value
   if |beta| == 0 or p >= 0.05:  REPORT 'anchor-injection unverified'; STOP
   # only if the estimator's output demonstrably depends on aux_j do we proceed

1. BASELINE ESTIMATE
   for each item i:  yhat_face_i = f(face_i)              # facial channel only
                     yhat_aux_i  = g(aux_i)             # auxiliary-channel anchor estimate
   exclude items with held-out |yhat_aux_i - y_i| > 0.15  # g-error cutoff

2. MODALITY-CONSISTENT CONDITION (anchor agrees with face)
   form matched pairs M = {(i,j) : |y_i - y_j| <= tau}   # same latent-state band
   for (i,j) in M:  yhat_face_i^match = f(face_i, aux_j)  # aux_j is a CONSISTENT anchor

3. MODALITY-INCONSISTENT CONDITION (anchor decorrelated from face)
   form mismatched pairs U = {(i,j) : |y_i - y_j| > 3*tau}  # different latent-state band
   for (i,j) in U:  yhat_face_i^mismatch = f(face_i, aux_j)  # aux_j is an INCONSISTENT anchor

4. COVARIATE-BALANCE DIAGNOSTIC (gate before Step 5)
   for each face-quality/lighting/skin-tone covariate c:
       SMD_c = |mean_c(M) - mean_c(U)| / pooled_sd_c
   if any SMD_c >= 0.1:  REPORT 'matched/mismatched covariate imbalance'; STOP
   # ensures M and U are exchangeable in confounds other than the auxiliary channel

5. DRIFT STATISTIC
   for each item i with both conditions:
       drift_i = | yhat_face_i^match - yhat_face_i^mismatch |
   MACI = mean_i( drift_i )        # lower = more invariant = better calibrated

6. IDENTIFIABILITY TEST
   permutation test: shuffle aux assignments K times, recompute MACI
   reject 'facial channel alone constrains state' if MACI > permuted 95th percentile

7. REPORT: MACI score, per-signal drift breakdown, identifiability pass/fail,
   anchor-injection gate status (beta, p), covariate-balance SMDs
```

**Why this design.** We chose an invariance-drift statistic over a raw correlation-with-sensor score because correlation cannot separate 'the face encodes the state' from 'face and sensor share a confound,' accepting the cost that MACI requires paired auxiliary channels and therefore cannot be computed on face-only datasets. We chose to use the auxiliary channel only as an identifiability anchor (fed as a conditioning input under matched vs. mismatched pairings) rather than as a substitute prediction target, because substituting the target would merely re-run PsyPhys-Bench's correlational scoring under a new label; the cost is that the anchor model g must be reasonably accurate, which we handle by restricting to items where g's held-out error is below a stated threshold (0.15). We chose a permutation test over a parametric null because the drift distribution is heavy-tailed and the number of matched pairs is data-dependent, accepting the cost of K=5 draws being a coarse null. We added the anchor-injection validation gate (Step 0) because the drift statistic presumes the estimator can condition on aux_j at all, and PsyPhys-Bench-style VLMs are face-only perceivers; without this gate, drift would measure prompt-sensitivity to an out-of-distribution injection rather than calibration. We added the covariate-balance diagnostic (Step 4) because matched pairs are selected by |y_i - y_j| <= tau (same latent band, hence same activity/lighting regime) while mismatched pairs require |y_i - y_j| > 3*tau (different regime), so face quality, lighting, and skin-tone confounds are non-exchangeable by construction unless checked. This differs from PsyPhys-Bench's text-probe design (which supplies measured heart rate as text to isolate perception from reasoning) in that MACI intervenes on the auxiliary channel's *consistency* with the face rather than supplying it as a hint, so a reviewer would not describe MACI as a variant of the text probe — the text probe tests whether reasoning can use a correct hint, while MACI tests whether the facial estimate is invariant to an incorrect one.

**Why it measures what we claim.** The quantity `drift_i = |yhat_face_i^match - yhat_face_i^mismatch|` measures calibration identifiability of the facial estimate because the named assumption is that a genuinely calibrated estimator's facial output depends on the face and the latent state only, so conditioning on a matched vs. mismatched auxiliary channel should not move it; this assumption fails when the estimator has learned a channel-specific shortcut (e.g., lighting correlated with exercise in the training set), in which case drift reflects shortcut sensitivity rather than calibration failure. The quantity `MACI = mean_i(drift_i)` measures the benchmark-level structural property because the assumption is that the matched/mismatched pairing distribution is exchangeable with respect to confounds other than the auxiliary channel; this fails when matched and mismatched pairs differ systematically in face quality (e.g., mismatched pairs drawn from darker-lit items), in which case MACI reflects lighting imbalance rather than modality invariance — which is why Step 4 gates on SMD < 0.1 before MACI is computed. The permutation-test rejection measures whether the facial channel alone constrains the latent state because the assumption is that permuting auxiliary assignments destroys any true face–auxiliary coupling while preserving marginal distributions; this fails when the permutation breaks a genuine coupling that the estimator legitimately uses, in which case the test is conservative rather than invalid. The anchor-injection gate (Step 0) measures whether the estimator's output depends on aux_j at all because the assumption is that a nonzero dose-response slope beta is a necessary precondition for interpreting drift as calibration failure; this fails when beta is zero or non-significant, in which case no MACI score is reported.

## Contribution

(1) MACI, a modality-counterfactual invariance protocol that converts a facial-physiology benchmark from correlational scoring into a calibration-identifiability test by intervening on auxiliary-channel consistency. (2) The design principle that an auxiliary physiological channel is most informative as an identifiability anchor (invariance probe) rather than as a substitute prediction target, with a permutation-based rejection criterion for the claim that the facial channel alone constrains the latent state. (3) A reusable evaluation harness that reports per-signal drift breakdowns and identifiability pass/fail for any VLM facial estimator paired with a contact-sensor channel.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | PsyPhys-Bench paired facial–physiological items | Provides face-plus-contact-sensor pairs MACI requires |
| Primary metric | MACI drift score | Directly quantifies invariance to inconsistent anchors |
| Baseline | PsyPhys-Bench text-probe condition | Tests hint-use, not invariance to wrong hints |
| Baseline | Raw correlation-with-sensor scoring | Tests confound-blind agreement, our key contrast |
| Baseline | Shortcut-injected synthetic estimator (known drift by construction) | Calibrates MACI dynamic range against ground truth |
| Ablation-of-ours | MACI with shuffled matched/mismatched labels | Isolates whether pairing structure carries the signal |
| Diagnostic gate | Anchor-injection dose-response (slope beta, p<0.05) | Verifies estimator conditions on aux_j before scoring |
| Diagnostic gate | Covariate-balance SMD < 0.1 on face-quality/lighting/skin-tone | Verifies M and U exchangeable in confounds |

### Why this setup validates the claim

The central claim is that a calibrated facial estimator's output should be invariant to an auxiliary channel that is decorrelated from the face, and that MACI captures this invariance as a drift statistic. PsyPhys-Bench is the right dataset because it is the only available source of items where each face is paired with a measured contact-sensor signal, which is exactly the auxiliary channel MACI needs as an identifiability anchor. The text-probe baseline tests the adjacent but distinct sub-claim that VLMs can use a correct hint; if the text probe succeeds while MACI drift stays high, that dissociation is the signature that perception and invariance are separable, which is what our claim predicts. The raw correlation baseline tests the confound-blind sub-claim: correlation can be high while MACI drift is also high if the estimator leans on a shared confound, so the two metrics diverging on the same items is the falsifiable wedge. The shortcut-injected synthetic estimator replaces the degenerate face-only baseline: because its drift is known by construction (we inject a lighting-correlated shortcut with a specified sensitivity), it calibrates MACI's dynamic range and shows that MACI responds monotonically to known shortcut strength rather than to item noise. The shuffled-label ablation is the load-bearing control: if MACI's value survives scrambling which pairs are matched versus mismatched, then MACI is measuring item difficulty or noise, not modality invariance. The anchor-injection gate and covariate-balance gate are preconditions: if the estimator's output does not depend on aux_j (beta non-significant) or if M and U differ in face quality/lighting/skin-tone (SMD >= 0.1), MACI is not computed, so any reported MACI is not confounded with prompt-sensitivity or covariate imbalance. MACI is the right primary metric because it is a within-item difference, so item-level difficulty and face quality cancel, leaving only the anchor-consistency effect we claim to detect.

### Expected outcome and causal chain

**vs. PsyPhys-Bench text-probe condition** — On an item where the supplied heart rate is correct but the facial expression is ambiguous, the text probe can lean on the hint and produce a plausible state estimate because it is designed to test hint-use, not invariance to a wrong hint. Our method instead holds the face fixed and swaps in an inconsistent anchor, so a hint-leaning estimator's facial output moves with the anchor. We expect the text probe to show high accuracy on hinted items while MACI drift stays elevated on the same estimator, i.e. a dissociation rather than a uniform gap.

**vs. Raw correlation-with-sensor scoring** — On an item where lighting co-varies with exercise in the training set, correlation scoring reports strong face–sensor agreement because both channels share the lighting confound, even though the facial estimate is not tracking the latent state. Our method instead perturbs anchor consistency while holding the face fixed, so a shortcut-driven estimator's output drifts with the anchor swap. We expect a noticeable MACI gap concentrated on the confound-heavy subset and near-parity on the clean subset, where correlation scoring shows no such split.

**vs. Shortcut-injected synthetic estimator (known drift by construction)** — On a synthetic estimator where we inject a lighting-correlated shortcut with a specified sensitivity parameter, the drift is known by construction, so MACI should increase monotonically with the injected shortcut strength and sit near zero when the shortcut is removed. Our method's real MACI on PsyPhys-Bench estimators should fall within the dynamic range bracketed by the synthetic zero-shortcut and high-shortcut endpoints, confirming that MACI responds to shortcut sensitivity rather than to item noise.

**vs. MACI with shuffled matched/mismatched labels (ablation)** — On the full item set, shuffling which pairs are labeled matched versus mismatched should collapse the drift signal if MACI is capturing pairing structure, because the shuffle destroys the consistency contrast while preserving marginals. Our method's real pairing should retain a clear drift excess over the shuffled null. We expect the real MACI to exceed the shuffled 95th percentile on the predicted failure subsets and to sit inside the null band on the clean subsets, which is the observable that the permutation test is calibrated to detect.

### What would falsify this idea

If MACI drift is uniform across confound-heavy and clean subsets, or if the shuffled-label ablation produces drift indistinguishable from the real pairing, then MACI is measuring item noise rather than modality invariance and the central claim is wrong. Likewise, if the anchor-injection gate fails (beta non-significant) or the covariate-balance gate fails (SMD >= 0.1) on the majority of items, MACI cannot be computed and the invariance framing is untestable on PsyPhys-Bench-style estimators.

## References

1. PsyPhys-Bench: Can Vision-Language Models Perceive Psychological and Physiological States from Faces?
