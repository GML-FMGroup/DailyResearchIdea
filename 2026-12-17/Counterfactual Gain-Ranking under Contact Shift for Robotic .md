# Counterfactual Gain-Ranking under Contact Shift for Robotic Lumbar Ultrasound

## Motivation

Across robotic ultrasound, sim-to-real shift in probe-tissue contact and acoustic quality is treated as a nuisance the policy can absorb, so learned view-selection signals are never validated against the real observations they are meant to rank; SCOUT is the concrete instance, training and evaluating its supervised pose-history motion ranker only on replayed simulated lumbar anatomies while real paired HUS/RUS acquisitions with CT ground truth remain unused for ranker validation. This is structural rather than a tuning gap: the training label is a signed localization-error reduction that depends on the contact and acoustic conditions at the candidate view, so when those conditions shift the ranker's ordering can invert even if its average error looks acceptable.

## Key Insight

A candidate view's counterfactual localization-error reduction is informative for real acquisition only through a contact-invariant component, so ranking under a worst-case distribution over contact and acoustic perturbations at each candidate pose yields an ordering whose agreement with real paired HUS/RUS error reductions does not depend on the simulator's contact model.

## Method

**What it is.** CIGR (Contact-Invariant Gain Ranking) takes SCOUT's inputs — pose history, candidate next pose, slice overlap, and the fixed localizer's current estimate — and outputs a scalar counterfactual gain score per candidate view. Training labels come from replayed candidates in a contact-randomized simulator built on SonoGym and the paired HUS/RUS lumbar dataset; validation is ranking agreement against observed error reductions on real paired acquisitions with CT ground truth.

**Load-bearing assumption (stated explicitly).** CIGR's worst-case quantile q_i and its invariance penalty are only meaningful for real acquisitions if the contact/acoustic perturbation distribution sampled by SonoGym's physics and generative models — and the contact descriptors derived from it — spans the real probe-tissue contact regimes of the paired HUS/RUS lumbar acquisitions. This is a transferability assumption about the simulator's perturbation envelope, not a property of the simulator itself: SonoGym models acoustic propagation and anatomy from CT-derived 3D models, not operator-applied probe pressure, gel coupling, or tissue deformation, and real robotic US contact is a closed-loop, non-stationary state (loss of contact/gaps are actively detected and corrected) rather than a draw from a fixed randomization distribution. CIGR therefore does not assume this coverage silently: Phase 0 measures it, and Phase 2 restricts the worst-case quantile to the measured real support with an explicit out-of-support flag.

**How it works.**

```pseudocode
INPUT: dense lumbar scans D (12 simulated / 63 real subjects), localizer L (fixed, frozen),
       contact simulator S (SonoGym physics + generative), ranker f_theta (geometric scorer),
       budget B=6 views, epsilon=0.1, K=8 perturbations, lambda=0.5, beta=0.9,
       calibration split C = 16 of 63 real subjects (held out from all validation reporting)

PHASE 0 — measure real contact/acoustic support (calibration, no training)
  for each real acquisition in C:
      for each synchronized probe pose p (3D positioning data) and its 2D US frame:
          d_real(p) = [contact_angle, image_quality/confidence, shadow_statistic,
                       probe-to-surface distance, frame-to-frame intensity variance]
  fit a 2-component Gaussian mixture G_real on {d_real(p)} (full covariance, 5 dims)
  for each simulated perturbation draw (c_k, a_k) from S:
          d_sim(k) = same 5 descriptors computed from the simulated frame/pose
  coverage_gap = 1 - mean_k [ G_real(d_sim(k)) > tau_density ], tau_density = 5th percentile
                 of G_real evaluated on held-out real descriptors
  fit a logistic domain classifier D_cal: d -> {sim, real} on {d_sim, d_real};
      report AUC(D_cal) as the quantitative coverage diagnostic
  define support mask M(pc) = 1 if the candidate pose's real descriptor statistics
      (nearest-neighbor distance to C in the 5-dim descriptor space) fall inside the
      simulated envelope, else 0

PHASE 1 — replay and counterfactual gain labels (per dense scan, per starting pose)
  for each starting pose p0 in D:
      e0 = L(scan(p0))                      # L4 reference estimate
      for each candidate next pose pc within reach of p0:
          for k in 1..K:
              (contact c_k, acoustic a_k) ~ S(anatomy of subject, pc)   # domain-randomized
              e_k = L(scan(pc; c_k, a_k))
              g_k = ||e0 - e_true|| - ||e_k - e_true||   # signed error reduction, CT truth
          store candidate features x = [pose_history, pc, overlap(p0,pc)] and multiset {g_k}
          store support flag M(pc) from Phase 0

PHASE 2 — risk-sensitive invariance-regularized ranking loss
  for each minibatch of (x_i, {g_ik}, M_i):
      s_i = f_theta(x_i)                                  # scalar gain score
      # risk-sensitive term: penalize worst-case conditional quantile of gain,
      # restricted to the measured real support (M_i = 1); out-of-support candidates
      # are flagged and excluded from the quantile, not silently scored
      q_i = Quantile_{1-beta}({g_ik : M_i = 1})           # 90th-percentile gain over perturbations
      L_risk = sum_i M_i * max(0, margin - s_i + q_i)     # hinge: score must track worst-case gain
      # adversarial domain-invariant ranking term, applied within geometry-matched strata
      # so L_inv cannot be satisfied by discarding pose information
      stratum_i = bin(pose_geometry(x_i))                 # 8 bins on candidate pose angle/distance
      d_i = DomainDiscriminator(contact_descriptor(c_k, a_k))   # predicts perturbation domain
      L_inv = -lambda * mean_i log(1 - d_i(f_theta(x_i))) # gradient-reversal: features invariant to contact domain
      # pairwise ranking consistency across perturbations
      L_rank = sum_{i,j} 1[g_i > g_j] * max(0, margin - s_i + s_j)
      update theta by grad(L_risk + L_rank + L_inv)

PHASE 3 — real-data validation (no retraining)
  for each real paired HUS/RUS acquisition with CT ground truth (excluding C):
      for each observation t in 1..B:
          compute s_i = f_theta(x_i) for all candidate next poses
          select argmax_i s_i, acquire, update localizer estimate
          record predicted gain s_i and observed gain g_real_i = err_before - err_after
          record M_i and the out-of-support flag for the selected candidate
  report Spearman rho(s, g_real), Kendall tau, and localization error at B=6,
  stratified by M_i = 1 vs M_i = 0, plus the coverage_gap and AUC(D_cal) diagnostics
```

**Why this design.** We chose a risk-sensitive quantile hinge over a mean-squared gain regressor because the motivation is ranking stability under contact shift, not average gain accuracy: averaging over perturbations lets a candidate with high mean but catastrophic worst-case gain outrank a robust one, which is exactly the inversion seen when SCOUT's gain supervision is transferred to real contact. We chose an adversarial domain-invariant ranking loss over simply augmenting with more random contact samples because augmentation only widens the training distribution while invariance forces the score to be a function of pose-geometry and slice overlap rather than contact descriptors, accepting the cost that invariance may discard genuinely informative contact cues (e.g., a candidate that is only good under firm contact). We chose to freeze SCOUT's localizer and scorer architecture and change only the training objective and label distribution because the claim is about the ranking signal's sim-to-real invariance, not about representation capacity; this keeps the comparison to SCOUT's gain supervision clean, at the cost that any localizer-induced label noise is inherited unchanged. We added the Phase 0 calibration and the geometry-stratified invariance penalty because the load-bearing assumption — that SonoGym's perturbation envelope spans real contact — is testable on the paired data and, if false, the quantile and discriminator would be regularizing against a fictitious domain partition; the calibration makes that assumption measurable rather than asserted. This is not a variant of SCOUT's gain supervision or of SonoGym's simulation: SCOUT trains a ranker on a single simulated contact condition and never tests rank agreement on real data, and SonoGym supplies the simulator but no invariance-regularized ranking objective or real paired validation protocol.

**Why it measures what we claim.** The risk-sensitive quantile q_i measures worst-case counterfactual gain under contact/acoustic perturbation because the simulator's domain randomization is assumed to cover the real contact distribution of the paired HUS/RUS acquisitions; this assumption fails when real probe-tissue contact includes regimes absent from SonoGym's physics and generative models (e.g., operator-applied pressure or coupling gel artifacts), in which case q_i reflects the simulator's perturbation envelope rather than real contact risk — which is why Phase 0 reports coverage_gap and AUC(D_cal) and Phase 2 restricts q_i to the measured support M_i = 1. The adversarial invariance penalty L_inv measures contact-invariance of the gain score because the domain discriminator is trained on the same perturbation descriptors used to generate the labels; this assumption fails when contact descriptors are correlated with pose geometry (a candidate pose that is only reachable at steep contact angles), in which case L_inv penalizes geometry rather than contact and the score loses genuine pose information — which is why L_inv is applied within geometry-matched strata and why we report the correlation between discriminator outputs and pose features. The Spearman rank correlation between predicted s_i and observed real gain g_real_i measures sim-to-real transfer of the ranking signal because the real acquisitions share the CT-derived ground truth used for simulated labels; this assumption fails when the real localizer's error is dominated by segmentation failures unrelated to view choice, in which case the correlation reflects localizer noise rather than ranking quality — which is why the correlation is reported stratified by support flag and alongside localization error at B=6.

## Contribution

(1) A contact-invariant counterfactual gain-ranking framework (CIGR) that augments SCOUT's supervised pose-history motion ranker with a domain-randomized acoustic-contact simulator and a risk-sensitive quantile plus adversarial domain-invariant ranking loss, producing per-candidate gain scores that are stable across contact and acoustic perturbations. (2) A real-data validation protocol that measures rank correlation between predicted counterfactual gain and observed localization-error reduction on paired HUS/RUS lumbar acquisitions with CT ground truth, converting the previously untested sim-to-real ranking signal into a measurable quantity. (3) An analysis of which contact descriptors drive rank inversion, identifying the contact regimes under which simulated gain supervision is and is not a valid proxy for real acquisition.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|------|--------|-----------------------|
| Dataset | Paired HUS/RUS lumbar dataset with CT (63 subjects; 16-subject calibration split C held out from validation) | Real paired acquisitions with CT ground truth |
| Primary metric | Spearman rank correlation on real gains, stratified by support flag M_i | Directly tests sim-to-real ranking transfer |
| Baseline 1 | SCOUT gain supervision | Tests whether our objective beats single-contact training |
| Baseline 2 | Random scanning | Tests whether gain ranking beats uninformed selection |
| Baseline 3 | Atlas guidance | Tests whether learned ranking beats spatial prior |
| Baseline 4 | Contact-augmented SCOUT (same K=8 contact randomization, mean-squared gain loss, no invariance term) | Tests whether invariance adds beyond data augmentation |
| Ablation-of-ours | CIGR without invariance term | Isolates contribution of contact-invariant ranking |
| Diagnostic | coverage_gap and AUC(D_cal) between simulated and real contact descriptors | Quantifies the load-bearing coverage assumption |

### Why this setup validates the claim

The central claim is that CIGR's risk-sensitive, contact-invariant ranking objective produces a gain score that transfers from contact-randomized simulation to real paired HUS/RUS acquisitions better than SCOUT's single-contact gain supervision. The paired lumbar dataset with CT ground truth is the only available source of real observed error reductions, so it is the right validation target: it lets us compute the observed gain g_real_i for each selected candidate and correlate it with the predicted score s_i. SCOUT's gain supervision is the critical baseline because it shares our localizer, scorer architecture, and gain-supervision framing, differing only in training objective and label distribution; if our method beats it on rank agreement, the improvement is attributable to the objective rather than capacity. The contact-augmented SCOUT baseline is the critical control for the invariance term: it sees the same K=8 contact-randomized perturbations but uses a mean-squared gain loss without the invariance penalty, so any gap between it and CIGR isolates the invariance term rather than the wider training distribution. Random scanning and atlas guidance bracket the lower end, testing whether learned ranking adds anything over uninformed or prior-driven selection. The Spearman correlation is the right primary metric because the claim is about ordering candidates by expected gain, not about absolute gain accuracy; a method could improve mean error while still misranking, and rank correlation detects exactly the predicted effect. The ablation without the invariance term isolates whether contact-invariance, rather than risk-sensitivity alone, drives any observed transfer. The coverage_gap and AUC(D_cal) diagnostics are reported first, because the load-bearing assumption is that SonoGym's perturbation envelope spans real contact; if coverage_gap is large or AUC(D_cal) is near 1, the quantile and discriminator are operating on a fictitious domain partition and the transfer claim is not supported regardless of the Spearman result.

### Expected outcome and causal chain

**vs. SCOUT gain supervision** — On a case where the starting pose is reachable only under steep contact angles and the localizer's error reduction depends on firm coupling, SCOUT's ranker produces an inverted ordering because it was trained on a single simulated contact condition and never saw the contact-induced gain variance. Our method instead penalizes worst-case quantile gain and forces the score to be invariant to contact descriptors, so it down-weights candidates whose gain is fragile under contact shift. We expect a noticeable Spearman gap concentrated on acquisitions with high contact-angle variability, with parity on acquisitions where contact is uniform.

**vs. Random scanning** — On a case where the target anatomy is offset from the initial view and several candidate poses are geometrically similar, random scanning produces near-chance ordering because it has no mechanism to relate pose geometry and slice overlap to expected error reduction. Our method instead scores candidates using pose history, overlap, and the frozen localizer's estimate, so it concentrates selection on views that reduce localization error. We expect a clear rank-correlation advantage across most acquisitions, with the gap largest when the initial error is large and candidate poses are clustered.

**vs. Atlas guidance** — On a case where the subject's anatomy deviates from the population atlas, atlas guidance produces a systematically wrong ordering because its spatial prior ignores the individual's current localizer estimate and observed slice content. Our method instead conditions on the fixed localizer's current estimate and candidate-specific overlap, so it adapts the ranking to the individual scan. We expect our method to outperform atlas guidance on acquisitions with larger anatomical deviation, while approaching parity on subjects close to the atlas.

**vs. Contact-augmented SCOUT** — On a case where the same K=8 contact perturbations are available to both methods, contact-augmented SCOUT averages the gain over perturbations and can still rank a high-mean, fragile candidate above a robust one, whereas CIGR's quantile hinge penalizes the worst-case gain and its invariance term removes contact-descriptor dependence. We expect CIGR to beat contact-augmented SCOUT specifically on the high-contact-variability subset, with near-parity where contact is uniform; if the two are indistinguishable, the invariance term adds nothing beyond data augmentation and the ablation result is reported as such.

### What would falsify this idea

If CIGR's Spearman advantage over SCOUT is uniform across all acquisitions rather than concentrated on the high-contact-variability subset where the predicted failure mode occurs, or if the no-invariance ablation matches CIGR's real-data rank correlation, then the claimed contact-invariance mechanism is not what drives transfer and the central claim is wrong. Additionally, if Phase 0 reports a large coverage_gap or AUC(D_cal) near 1, the load-bearing assumption that SonoGym's perturbation envelope spans real contact is false and the transfer claim is not supported.

## References

1. SCOUT: Task-Driven Robotic Ultrasound Scanning for Anatomical Target Localization
2. A large, paired dataset of robotic and handheld lumbar spine ultrasound with ground-truth CT benchmarking
3. SonoGym: High Performance Simulation for Challenging Surgical Tasks with Robotic Ultrasound
