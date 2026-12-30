# Sufficiency-Certified Compressed Change Models via Invariant Decision Probes

## Motivation

Compressed change representations such as ChangeJEPA predict only a handful of task-relevant scalars and are guaranteed to suffice for optimal planning only on a restricted class of geometric tasks, while broader JEPA-style world models (DINO-WM, Dreamer) inherit an untested assumption that their compressed prediction targets retain all decision-relevant information. The root cause is structural: compression is trained by prediction loss alone, which can discard non-geometric or multi-object change factors that do not reduce prediction error but do alter optimal action rankings, and no existing method certifies that the compressed vector is sufficient for the downstream decision rather than merely predictive of the next observation. This gap recurs across model-based RL branches that rely on latent prediction targets, so the field needs an empirical sufficiency certificate that is checked against decision outcomes, not assumed from the prediction objective.

## Key Insight

A compressed change vector is decision-sufficient exactly when a decision probe trained on it is invariant to nuisance transformations that leave the optimal action ranking unchanged, so invariance of the probe under nuisance perturbations is an observable, falsifiable certificate of sufficiency that prediction loss alone cannot provide.

## Method

## Sufficiency-Certified Change Representation (SCCR)

**(A) What it is.** SCCR takes RGB observation pairs and candidate action sequences, produces a compressed change vector z (2–8 scalars per horizon, as in ChangeJEPA), and outputs a sufficiency certificate: a scalar invariance gap and a decision-agreement score that jointly certify whether z preserves the information needed to rank actions. It is trained jointly with a lightweight decision probe and a nuisance perturbation operator, and at planning time it ranks candidates by predicted change-to-goal match only when the certificate passes.

**Load-bearing assumption (stated explicitly).** The certificate is valid only if the nuisance operator N is label-preserving: for every perturbation N it applies, the true optimal action ranking on (N(o_t), o_g) equals the ranking on (o_t, o_g). This is an assumption, not a fact, and it is checked rather than asserted: on a held-out labeled subset of 512 (o_t, a_{t:t+H}, o_g) tuples we measure, per perturbation type, the fraction of perturbations for which the oracle planner's top-1 action is unchanged (the rank-preservation rate). Perturbation types with rank-preservation rate < 0.90 are discarded from N; types in [0.90, 0.95) are kept with weight equal to their measured rate; types ≥ 0.95 are kept at weight 1.0. The certificate is therefore a bound over the enumerated, empirically verified perturbation family, not a claim of sufficiency against all possible decision-relevant factors.

**(B) How it works.**

```pseudocode
# Inputs: offline RGB trajectories {(o_t, a_t, o_{t+1})}, goal image o_g
# Hyperparameters: K=4 probe ensemble (bootstrap resamples), eps_nuis=0.05, lambda_inv=1.0,
#   lambda_agree=0.5, tau_cert=0.02, labeled subset size L=512, rank-preservation threshold rho=0.90

Phase 1: Compressed change encoder
  z = ChangeEncoder(o_t, a_{t:t+H})        # 2-8 scalars per horizon, trained by change-prediction MSE

Phase 2: Decision probe (lightweight, 2-layer MLP, 64 hidden units, GeLU)
  q_k = Probe_k(z) for k in 1..K          # predicts action-ranking score / value of candidate
  # Probe trained on offline data with TD-style target: q_target = r + gamma * max_a' Probe(z')
  # K=4 probes trained on bootstrap resamples of the offline data; ensemble variance is reported
  # alongside the certificate so the K=4 vs K=8 compute trade-off is measurable.

Phase 3: Nuisance perturbation operator N (verified, not assumed label-preserving)
  # Candidate perturbation types: color jitter, background swap, distractor insertion,
  # object-identity swap for non-task objects, small viewpoint shifts.
  # Verification on the labeled subset of L=512 tuples:
  #   for each perturbation type p: rho_p = fraction of tuples where oracle top-1 action is unchanged
  #   keep p iff rho_p >= rho=0.90; weight w_p = 1.0 if rho_p >= 0.95 else rho_p
  #   report the per-type rho_p table; discard types below threshold
  z_nuis = ChangeEncoder(N(o_t), a_{t:t+H})

Phase 4: Joint training objective
  L = L_change_prediction(z, delta_obs)
    + lambda_inv * mean_k || Probe_k(z) - Probe_k(z_nuis) ||^2
    + lambda_agree * mean_k || Probe_k(z) - Probe_k(z_nuis_decision_consistent) ||^2
  # z_nuis_decision_consistent is the encoding under a nuisance transform that preserves
  # the optimal action ranking (verified by a held-out oracle planner on the labeled subset)
  # Invariance terms are weighted by w_p per perturbation type.

Phase 5: Certificate computation (at test time)
  inv_gap = mean_k || Probe_k(z) - Probe_k(z_nuis) ||^2
  agree = fraction of candidate action pairs where argmax Probe(z) == argmax oracle_ranking
  # agree is defined against oracle rankings on the labeled subset (not the full-state model),
  # with a coverage check: report the fraction of test samples whose nearest labeled-subset
  # neighbor is within a stated feature distance; samples outside coverage are flagged.
  certificate = (inv_gap < tau_cert) AND (agree > 0.95)
  # tau_cert is calibrated on the labeled subset by sweeping tau in [0.005, 0.05] and selecting
  # the value maximizing oracle agreement; report the calibration curve and the empirical
  # false-certification rate (certified samples whose oracle agreement < 0.95).

Phase 6: Planning
  if certificate:
      rank candidates by || z_candidate - z_goal ||
  else:
      fall back to full-state model ranking and flag the sample as non-certified
```

**(C) Why this design.** We chose an ensemble of K=4 small MLP probes over a single large value head because the ensemble variance provides a direct estimate of probe uncertainty on the compressed vector, accepting the cost of 4x probe compute at test time in exchange for a certificate that does not rely on a single network's calibration; K=4 rather than K=8 is used because the certificate variance across K is reported and the smaller ensemble keeps test-time cost tractable. We chose explicit nuisance perturbations (color jitter, distractor insertion, object-identity swap) over learned adversarial perturbations because the former are label-preserving by construction on the geometric task class and therefore give a clean invariance signal, accepting the cost that they may miss nuisance factors outside the specified operator family; this cost is made visible by reporting the per-type rank-preservation rate and discarding types below 0.90. We chose to gate planning on the certificate with a fallback to full-state ranking rather than always using the compressed vector, because a failed certificate should not silently degrade decisions, accepting the cost of occasional expensive full-state planning. We chose joint training of the change encoder and probe rather than post-hoc probing because post-hoc probes cannot influence the encoder to retain decision-relevant factors, accepting the cost of a more coupled optimization. A domain expert would NOT describe this as a variant of ChangeJEPA: ChangeJEPA trains the encoder by change-prediction loss alone and assumes sufficiency from a geometric-task theorem, whereas SCCR introduces a nuisance-invariance certificate that is computed and enforced at test time and can falsify sufficiency on non-geometric or multi-object changes; nor is it a variant of DINO-WM, which optimizes actions against goal features without any decision-sufficiency probe or invariance check.

**(D) Why this measures what we claim.** The invariance gap `inv_gap` measures decision sufficiency because the nuisance operator N is constructed to preserve the optimal action ranking on the labeled subset, so a probe whose output is unchanged under N is using only decision-relevant factors; this assumption fails when N inadvertently changes the optimal ranking (e.g., a distractor insertion that occludes a task-relevant object), in which case `inv_gap` reflects probe sensitivity to a genuine decision change rather than nuisance. We operationalize this by reporting the per-perturbation-type rank-preservation rate rho_p on the L=512 labeled subset and discarding types with rho_p < 0.90, so the certificate is a bound over the verified perturbation family only. The decision-agreement score `agree` measures whether the compressed vector preserves the action ranking that the oracle planner would produce because the oracle planner is treated as the reference decision function on the held-out labeled subset; this assumption fails when the labeled subset is not representative of test-time nuisance factors, in which case `agree` reflects in-distribution agreement only. We operationalize this with a coverage check and a calibration curve of tau_cert versus oracle agreement, reporting the empirical false-certification rate. The ensemble variance across K=4 probes measures probe uncertainty on z because the K probes are trained on bootstrap resamples of the offline data; this assumption fails when the offline data is too small for bootstrap diversity, in which case ensemble variance reflects optimization noise rather than epistemic uncertainty. The certificate threshold `tau_cert` measures the boundary of acceptable sufficiency because it is calibrated on the labeled subset to maximize agreement with oracle rankings; this assumption fails when the labeled subset is not representative of test nuisance factors, in which case the threshold reflects in-distribution calibration only.

## Contribution

(1) A sufficiency-certified compressed change representation (SCCR) that couples a change encoder with an ensemble decision probe and a nuisance perturbation operator to produce a test-time invariance certificate for decision sufficiency. (2) A design principle showing that nuisance invariance of a decision probe, rather than prediction loss alone, is the observable quantity that separates decision-sufficient compression from merely predictive compression. (3) A certificate-gated planning procedure with an explicit fallback to full-state ranking when sufficiency cannot be certified.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | TwoR + D4RL AntMaze | Long-horizon visual goal tasks with nuisance variation |
| Primary metric | Certified planning success rate | Measures decision quality only when certificate passes |
| Baseline 1 | ChangeJEPA | Tests whether certificate adds value over change-prediction alone |
| Baseline 2 | DINO-WM | Tests our method against feature-space goal optimization |
| Baseline 3 | Full-state model ranking | Tests whether compression preserves full-state decision quality |
| Ablation-of-ours | SCCR without certificate gate | Isolates the contribution of test-time certification |
| Ablation-of-ours | SCCR with unverified N (all perturbation types kept) | Isolates the effect of rank-preservation verification |
| Ablation-of-ours | SCCR with K=8 probes | Tests the K=4 vs K=8 compute trade-off |
| Diagnostic metric | Per-type rank-preservation rate rho_p on L=512 labeled subset | Verifies the load-bearing nuisance assumption |
| Diagnostic metric | Calibration curve of tau_cert vs oracle agreement; false-certification rate | Verifies the certificate threshold is calibrated |
| Diagnostic metric | Certificate coverage (fraction of test samples within labeled-subset coverage) | Checks representativeness of the labeled subset |

### Why this setup validates the claim

The central claim is that a compressed change vector can be trusted for action ranking only when a test-time sufficiency certificate passes, and that gating on this certificate improves decisions over always-compressed or uncompressed alternatives. TwoR and D4RL AntMaze supply long-horizon, goal-image tasks where change-to-goal ranking is the natural decision rule and where nuisance factors such as color, distractors, and viewpoint shifts can be injected without changing the optimal ranking. ChangeJEPA is the right baseline for the first sub-claim because it assumes sufficiency from change-prediction alone; if our certificate adds nothing, SCCR should match it everywhere. DINO-WM tests the second sub-claim: whether a decision-sufficiency probe and invariance check outperform feature-space goal optimization when nuisance factors are present. Full-state ranking is the reference decision function, so agreement with it is the natural target. Certified planning success rate is the right primary metric because it counts only decisions the method itself certifies, making silent degradation visible rather than hidden in an average. The no-certificate ablation isolates whether the gate, not the encoder, produces the predicted gains. The unverified-N ablation and the per-type rank-preservation table directly test the load-bearing assumption that N is label-preserving: if discarding low-rho_p perturbation types changes certified success, the assumption is doing causal work and must be reported. The tau_cert calibration curve and false-certification rate test whether the threshold is calibrated rather than arbitrary, and the coverage diagnostic tests whether the labeled subset is representative of test-time nuisance effects. The K=8 ablation reports certificate variance across K to justify the K=4 compute choice.

### Expected outcome and causal chain

**vs. ChangeJEPA** — On a case where a distractor object is inserted near the goal region, ChangeJEPA produces a change vector that encodes the distractor's appearance because its change-prediction loss treats all pixel changes as equally relevant; ranking then favors action sequences that move the distractor rather than the task object. Our method instead computes an invariance gap under the same perturbation and, when the probe output shifts, withholds certification and falls back to full-state ranking. We expect a noticeable success gap on the nuisance-heavy subset, with near-parity on clean geometric tasks where ChangeJEPA's sufficiency assumption holds. We also expect the per-type rank-preservation table to show rho_p ≥ 0.90 for color jitter and background swap, and lower rho_p for distractor insertion near the goal region, which is why that type is reweighted or discarded.

**vs. DINO-WM** — On a case where the goal image contains an object identity not seen in offline trajectories, DINO-WM optimizes action sequences against pre-trained patch features and can match surface appearance while missing the task-relevant change, producing plausible but wrong action rankings. Our method instead ranks candidates by predicted change-to-goal match only after the probe ensemble and nuisance operator confirm that the compressed vector preserves the ranking, and otherwise defers to full-state ranking. We expect SCCR to show a clear advantage on unseen-object and distractor subsets, with parity on standard layouts.

**vs. Full-state model ranking** — On a case where the full-state model is inaccurate on an unseen multi-object configuration, full-state ranking produces a wrong reference ranking, and any compressed method that agrees with it inherits the error. Our method instead flags low certificate agreement and reports the sample as non-certified rather than silently trusting either ranker. We expect SCCR's certified subset to show higher success than full-state ranking on those configurations, while the non-certified flag concentrates exactly on the cases where the two rankers disagree. Because `agree` is defined against oracle rankings on the labeled subset rather than against the full-state ranker, the calibration curve of tau_cert versus oracle agreement and the false-certification rate are reported to show the certificate is not merely agreeing with a second wrong ranker.

### What would falsify this idea

If SCCR's gain over ChangeJEPA is uniform across clean and nuisance-heavy subsets rather than concentrated where the certificate fails, or if the no-certificate ablation matches SCCR on nuisance-heavy tasks, then the certificate is not doing the causal work claimed and the central sufficiency argument is wrong. If the per-type rank-preservation table shows most perturbation types fall below rho_p = 0.90, or if the false-certification rate is high on the labeled subset, then the nuisance operator is not label-preserving and the certificate is not a valid sufficiency signal.

## References

1. ChangeJEPA: Learning and Planning in the Space of Changes
2. DINO-WM: World Models on Pre-trained Visual Features enable Zero-shot Planning
3. Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture
4. Dream to Control: Learning Behaviors by Latent Imagination
