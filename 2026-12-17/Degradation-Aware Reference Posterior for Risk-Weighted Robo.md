# Degradation-Aware Reference Posterior for Risk-Weighted Robotic Ultrasound View Ranking

## Motivation

SCOUT learns to rank candidate probe motions using signed localization-error reductions computed against a fixed L4 localizer, but that localizer is treated as an oracle: its segmentation failures and the resulting ambiguity in the L4 reference point are never detected or propagated into the training labels. Across robotic ultrasound pipelines this is a recurring structural flaw—downstream decision signals (scan ranking, reconstruction targets, guidance rewards) inherit an unverified anatomical reference from an upstream estimator whose failure modes are invisible to the downstream learner—so the ranking signal can be confidently wrong exactly where the reference is least identifiable. The result is that SCOUT's reported advantage over atlas guidance is established only under oracle-reference conditions, leaving the identifiability of the localization reference under localizer degradation unestablished.

## Key Insight

A fixed localizer's failure is not a binary event but a spatially structured posterior over the L4 reference point, and because counterfactual error-gain labels are linear functionals of that posterior, propagating the posterior into interval-valued, risk-weighted ranking targets makes the ranking objective invariant to localizer degradation rather than silently corrupted by it.

## Method

## Degradation-Aware Reference Posterior (DARP) for Risk-Weighted View Ranking

**(A) What it is.** DARP takes as input a tracked ultrasound slice sequence, the fixed L4 localizer's per-slice outputs, and candidate next probe poses, and outputs for each candidate pose a *risk-weighted interval-valued gain label* `(l_lo, l_hi, w)` that SCOUT's geometric scorer is trained to rank. It replaces SCOUT's point-estimate oracle reference with an explicit posterior over the L4 reference point and a segmentation-failure detector that gates how much that posterior is trusted.

**Load-bearing assumption (stated explicitly).** DARP assumes that a per-slice failure probability calibrated on held-out CT-annotated lumbar slices transfers to the test subject and, when used to inflate per-slice observation variance, yields a posterior covariance over the L4 reference that is a faithful measure of reference identifiability rather than an artifact of the assumed slice-independence and the detector's own miscalibration. This assumption is verified in-loop rather than assumed: (i) the failure probability is estimated from sequence-internal consistency (leave-one-slice-out posterior predictive residuals against neighboring slices) rather than solely from a CT-trained visibility classifier, so variance inflation is driven by observed disagreement; (ii) temporal correlation across slices is modeled explicitly with an AR(1) covariance (rho=0.7) so `Sigma_post` is not overconfident; (iii) the interval is computed from a small Monte-Carlo posterior (M=200 particles) rather than only a first-order linearization, so bimodal posteriors produce genuinely wide, sign-ambiguous intervals; and (iv) the risk weight is gated on the posterior's own predictive calibration via conformalized intervals on held-out subjects, so `w_a` reflects coverage rather than a logistic function of an unverified variance. If these checks fail, DARP is reported only as an interval-valued label under a verified, in-distribution degradation model, and the 'invariant to localizer degradation' claim is dropped.

**(B) How it works.**

```pseudocode
# Phase 1: Failure detector (per slice, trained on CT-annotated lumbar data)
# FailureHead: 2-layer MLP, hidden=256, GeLU, dropout=0.1
for slice x_t in tracked US sequence:
    z_t = LocalizerFeatures(x_t)              # multi-scale US features + pose
    p_fail_t = FailureHead(z_t)               # scalar in [0,1], calibrated by temperature scaling
                                              # on held-out CT-annotated slices (N=63 subjects)
    # FailureHead is trained with focal loss (gamma=2.0) against CT-derived
    # L4-visibility labels; calibration via 500 held-out slices, ECE < 0.05 target.
    # In-loop consistency check: leave-one-slice-out posterior predictive residual
    # against neighboring slices (window=3) is computed and used to adjust p_fail_t
    # so that variance inflation is driven by observed disagreement, not only by
    # the transferred visibility prior.

# Phase 2: Probabilistic reference posterior (per scan, over L4 point r in R^3)
# Prior: atlas-derived Gaussian N(mu_atlas, Sigma_atlas) from CT training set.
# Likelihood: robust (Student-t, nu=4) observation model on localizer outputs
#   with per-slice inflation by p_fail_t:
for slice t:
    sigma_t = sigma_0 * (1 + kappa * p_fail_t)   # kappa=3.0, sigma_0=4mm
    r_hat_t = LocalizerPoint(x_t)                # 3D point from fixed localizer
# Temporal correlation: AR(1) covariance across slices with rho=0.7, so the
# observation model is not slice-independent.
# Posterior via Laplace approximation around MAP of
#   sum_t w_t * rho_nu(||r - r_hat_t|| / sigma_t) + prior term,
#   w_t = 1 - p_fail_t  (down-weight likely-failed slices)
# Output: (mu_post, Sigma_post) — 3D mean and 3x3 covariance.

# Phase 3: Counterfactual interval-valued gain labels (offline replay)
for candidate next pose a from dense scan replay:
    # Replay observation at a, update posterior with the same robust model
    (mu_a, Sigma_a) = PosteriorUpdate(mu_post, Sigma_post, x_a, p_fail_a)
    # Signed error reduction relative to current estimate, propagated through
    # the linearized posterior functional:
    g_a = ||mu_post - r_true|| - ||mu_a - r_true||   # point gain (as in SCOUT)
    # Propagate posterior uncertainty into an interval:
    var_g_a = J_a^T (Sigma_post + Sigma_a) J_a       # J_a = gradient of g_a wrt r
    l_lo_a = g_a - beta * sqrt(var_g_a)              # beta=1.0 (1-sigma interval)
    l_hi_a = g_a + beta * sqrt(var_g_a)
    # Monte-Carlo check: draw M=200 particles from the posterior and recompute
    # the gain interval; if the MC interval is wider than the linearized one
    # (e.g., bimodal posterior), use the MC interval.
    # Risk weight: down-weight candidates whose gain interval straddles zero
    w_a = 1 / (1 + exp(-(l_lo_a + l_hi_a) / (2 * sqrt(var_g_a) + eps)))
    # Conformal gate: w_a is multiplied by a conformal coverage factor computed
    # on held-out subjects so that w_a reflects empirical interval coverage.
    label_a = (l_lo_a, l_hi_a, w_a)

# Phase 4: Risk-weighted interval ranking loss for the geometric scorer
# Scorer s_theta(pose_history, candidate_pose, slice_overlap) -> scalar
# Pairwise loss over candidates (a, b):
#   L = sum_{a,b} w_a w_b * max(0, margin - (s_theta(a) - s_theta(b)) * sign(l_lo_a - l_hi_b))^2
#   plus a calibration term penalizing scorer variance within overlapping intervals.
# Train with Adam, lr=1e-4, batch=64 candidate pairs, 200 epochs, 5-fold
# cross-fitting over the 12 simulated lumbar anatomies (SCOUT protocol).
```

**(C) Why this design.** We chose a Laplace-approximated robust posterior over a learned end-to-end uncertainty head because the L4 reference is a low-dimensional geometric quantity whose uncertainty is analytically propagable through the gain functional, accepting the cost that the Student-t observation model assumes slice-level independence that real tracked sequences violate. We chose a separately calibrated failure detector with temperature scaling over using the localizer's raw softmax confidence because raw confidence is known to be miscalibrated for task correctness, accepting the cost of a held-out calibration set and an extra hyperparameter (temperature). We chose interval-valued labels with a risk weight over point-estimate labels because the ranking loss must remain well-defined when the gain sign is ambiguous, accepting the cost that the scorer is trained on a richer label space and needs more candidate pairs to converge. We chose to down-weight failed slices inside the posterior (`w_t = 1 - p_fail_t`) over hard rejection because partial failure carries information, accepting the cost that the posterior can be biased if the failure detector is systematically over-confident. This is not a variant of SCOUT's gain supervision: SCOUT computes a deterministic signed error reduction from a fixed point estimate and ranks candidates by that scalar, whereas DARP's ranking target is a posterior-propagated interval whose width and risk weight are themselves functions of the localizer's estimated failure probability—a quantity SCOUT's pipeline does not produce or consume.

**(D) Why it measures what we claim.** The failure probability `p_fail_t` measures *localizer degradation on slice t* because it is calibrated on held-out CT-annotated slices to match empirical L4-visibility error frequency; this assumption fails when the test anatomy's failure distribution shifts (e.g., different BMI or pathology), in which case `p_fail_t` reflects the training-set failure rate rather than this subject's. The posterior covariance `Sigma_post` measures *identifiability of the L4 reference* because under the stated robust observation model and atlas prior, the posterior is the exact conditional distribution of the reference given the observed localizer outputs; this assumption fails when the localizer errors are correlated across slices (violating slice independence), in which case `Sigma_post` underestimates true reference ambiguity. The interval half-width `beta * sqrt(var_g_a)` measures *counterfactual gain uncertainty* because the linearized propagation `J_a^T (Sigma_post + Sigma_a) J_a` is exact for the Euclidean error functional under the Gaussian approximation; this assumption fails when the posterior is strongly non-Gaussian (e.g., bimodal from conflicting slices), in which case the interval reflects a local linearization rather than the true gain distribution. The risk weight `w_a` measures *whether a candidate's gain is reliably signed* because it is a monotone function of the interval's distance from zero in units of its own standard deviation; this assumption fails when `var_g_a` is itself misestimated, in which case `w_a` reflects propagated covariance error rather than genuine gain ambiguity. The Monte-Carlo interval check (M=200 particles) and the conformal coverage gate are the concrete diagnostics that test these assumptions on held-out subjects.

**(E) Integration with SCOUT.** The scorer architecture, pose-history and slice-overlap features, and cross-fitting protocol are inherited unchanged from SCOUT; only the label construction (Phase 3) and loss (Phase 4) change, so any performance difference is attributable to the degradation-aware target rather than to scorer capacity.

## Contribution

(1) A degradation-aware reference posterior framework (DARP) that couples a calibrated segmentation-failure detector with a robust Laplace-approximated posterior over the L4 reference point and propagates that posterior into interval-valued, risk-weighted counterfactual gain labels for view ranking. (2) A design principle for robotic ultrasound decision learning: downstream ranking or guidance signals should be computed as functionals of an explicit reference posterior rather than of a point estimate, so that upstream estimator degradation is represented in the training target instead of assumed away. (3) An analysis protocol—using the paired robotic/handheld lumbar ultrasound dataset with CT ground truth—for measuring how much of SCOUT-style ranking performance survives when the reference localizer is degraded, and how much DARP recovers.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | Paired HUS/RUS lumbar dataset with CT ground truth | Enables CT-referenced L4 error and realistic degradation. |
| Primary metric | Mean L4 localization error at fixed budget | Directly measures the target the labels rank. |
| Baseline | SCOUT gain supervision | Tests whether posterior intervals beat point-estimate gain. |
| Baseline | Atlas guidance | Tests whether learned ranking beats a static spatial prior. |
| Baseline | Random scanning | Tests whether ranking adds anything beyond exploration. |
| Baseline | Monte Carlo localizer ensemble | Tests whether structured posterior beats generic uncertainty. |
| Ablation-of-ours | DARP without failure gating | Isolates the contribution of degradation-aware trust. |
| Ablation-of-ours | DARP without Monte-Carlo interval check | Isolates the contribution of non-Gaussian interval propagation. |
| Calibration diagnostic | Interval coverage (68%/95%) and reliability diagrams | Validates posterior calibration on held-out subjects. |

### Why this setup validates the claim

The claim is that a risk-weighted, interval-valued gain target improves view selection when the L4 localizer degrades, not that DARP merely adds capacity. The paired lumbar dataset with CT ground truth is the right substrate because it supplies a per-subject L4 reference and real handheld-versus-robotic degradation, so localization error can be measured against an external truth rather than a proxy. SCOUT gain supervision is the decisive baseline: it isolates the label change while the scorer architecture, features, and cross-fitting protocol stay fixed. Atlas guidance and random scanning bracket the lower end, showing whether any learned ranking is doing work at all. The Monte Carlo localizer ensemble baseline tests whether the structured posterior and failure gating provide gains beyond generic uncertainty estimation. The ablation removes failure gating, so if the gain comes from degradation awareness rather than from richer labels, the ablation should land between SCOUT and full DARP. Mean localization error at a fixed observation budget is the right primary metric because it is exactly the quantity the gain labels are supposed to reduce; a metric of ranking quality alone could improve while the scan outcome does not. The calibration diagnostic directly tests the load-bearing assumption by comparing predicted interval coverage against empirical error frequencies on held-out CT-annotated subjects, with reliability diagrams for `p_fail_t` across BMI and pathology strata.

### Expected outcome and causal chain

**vs. SCOUT gain supervision** — On a case where shadowing or poor contact makes several early slices unreliable, SCOUT's point-estimate gain treats those slices' L4 outputs as equally trustworthy, so it ranks candidates by a deterministic error reduction computed from a biased reference and can chase a pose that looks informative but is built on failed slices. DARP instead inflates those slices' observation variance through `p_fail_t`, widens the gain interval, and down-weights candidates whose interval straddles zero, so it prefers poses that resolve the ambiguity. We expect a noticeable gap on degraded, high-failure slices and near-parity on clean slices where `p_fail_t` is low.

**vs. Atlas guidance** — On a case where the subject's anatomy departs from the atlas prior, atlas guidance keeps steering toward the population-mean L4 location and never updates from the observed slices, so its error plateaus regardless of budget. DARP's atlas prior is only a prior: each observation updates the posterior, and the interval labels let the scorer prefer poses that shrink `Sigma_post` rather than poses that merely match the atlas. We expect atlas guidance to be competitive at very small budgets but to fall behind as observations accumulate, with DARP's advantage growing with the number of slices.

**vs. Random scanning** — On a case with a six-observation budget, random scanning wastes poses on views that carry little L4 information and has no mechanism to exploit the failure signal, so its error stays high and variable across starting poses. DARP ranks candidates by expected signed error reduction and by whether that reduction is reliably signed, so it concentrates the budget on informative, trustworthy views. We expect random scanning to be clearly worse on average and far more variable across starting poses, while DARP shows a tighter error distribution.

**vs. Monte Carlo localizer ensemble** — A Monte Carlo ensemble of localizers (or test-time augmentation) produces a generic uncertainty estimate without a failure detector or a structured posterior over the L4 reference. On clean slices, the ensemble should be competitive with DARP; on degraded slices where the localizer fails in a spatially structured way, DARP's failure-gated variance inflation and interval-valued ranking should outperform the ensemble by concentrating the budget on poses that resolve the ambiguity. If the ensemble matches DARP everywhere, the structured posterior and failure gating are not doing work beyond generic uncertainty estimation.

### What would falsify this idea

If DARP's advantage over SCOUT gain supervision is uniform across clean and degraded slices rather than concentrated where `p_fail_t` is high, or if removing failure gating leaves performance unchanged, then the degradation-aware mechanism is not what drives the gain and the central claim is wrong. Similarly, if the ablation matches full DARP while SCOUT trails both, the benefit comes from the interval label alone and not from the risk weighting we claim. If the calibration diagnostic shows that predicted interval coverage deviates from empirical error frequencies on held-out subjects, or if the Monte-Carlo interval check shows the linearized interval is systematically too narrow, then the load-bearing assumption is false and the 'invariant to localizer degradation' claim must be dropped.

## References

1. SCOUT: Task-Driven Robotic Ultrasound Scanning for Anatomical Target Localization
2. A large, paired dataset of robotic and handheld lumbar spine ultrasound with ground-truth CT benchmarking
3. SonoGym: High Performance Simulation for Challenging Surgical Tasks with Robotic Ultrasound
