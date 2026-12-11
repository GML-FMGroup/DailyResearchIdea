# Tolerance-Certified Spatial Predicates for Sim-to-Real Robot Code Generation

## Motivation

Code-generating robot agents such as PyRUA-Coder 1.0 are trained exclusively in simulation, and the spatial predicates inside their generated code (relative poses, contact conditions) are treated as exact, whereas real perception noise makes any fixed numeric predicate either brittle or vacuously satisfied; RoboTwin and HumanoidGen likewise assume annotated spatial relations faithfully encode real-world constraints, so no existing system carries a guarantee that a code fragment's spatial semantics survive the sim-to-real gap. Structurally, the failure arises because the code representation has no notion of a predicate's admissible operating interval — the semantics are point-valued in a setting where the ground truth is interval-valued — so a simulator-trained agent cannot distinguish a predicate that is robust from one that merely happened to be satisfied in simulation. The open bottleneck is therefore a contract that binds generated spatial predicates to calibrated real-world tolerance bounds rather than to simulated point estimates.

## Key Insight

If each spatial predicate in generated code is required to hold with margin over an interval estimated from real perception-noise statistics rather than at a simulated point value, then sim-to-real transfer of the code's spatial semantics becomes a checkable invariance condition on that interval, and predicates that fail it are identifiable before deployment rather than after.

## Method

**What it is.** We introduce CERTIS (Certified Spatial-Relation Contract), a calibration-and-rewrite layer attached to a code-generating robot agent. Inputs: a generated code fragment with spatial predicates, a simulator-provided spatial-relation annotation, and a real-world perception-noise calibration set. Outputs: a certificate per predicate (a tolerance interval on the relative pose / contact quantity) plus a rewritten predicate that is invariant inside its interval, or a rejection flag if no such interval exists.

**Load-bearing assumption (stated explicitly).** The certificate's interval is a valid coverage guarantee only if the calibration residuals are representative of execution-time noise and the interval construction yields finite-sample marginal coverage. We therefore replace the parametric first-order Gaussian propagation with a distribution-free conformal calibrator over the paired (sim_gt, real_est) residuals, which does not assume independence, Gaussianity, or linearity. The certificate is then a conformal interval with a marginal coverage guarantee at level 1-alpha, and we report empirical coverage on held-out scenes as a first-class result rather than an assumption.

**How it works.**

```pseudocode
# Phase 1: predicate extraction
P = extract_spatial_predicates(code)      # each p: (frame_a, frame_b, quantity q, op, threshold t)

# Phase 2: noise calibration (perception channel) — conformal
for each channel c in {depth, segmentation, pose_est}:
    sample N=200 paired (sim_gt, real_est) observations from calibration scenes
    compute residual r_c = real_est - sim_gt for each pair
    fit a joint residual model: multivariate Gaussian (mu_c, Sigma_c) for reference,
      but the certificate uses split-conformal: hold out 50% of pairs as calibration set,
      compute nonconformity scores s_i = |r_i - mu_c| / sigma_c (or Mahalanobis for joint),
      set conformal quantile q_hat = the ceil((n+1)(1-alpha))-th smallest score, alpha=0.05
    -> per-channel conformal radius R_c = q_hat * sigma_c (or joint Mahalanobis radius)
    -> compose channel radii into per-quantity radius R_q via first-order propagation of radii
       (conservative: R_q = sum_c |d q / d c| * R_c), no independence assumption needed for coverage

# Phase 3: certificate construction
for p in P:
    delta_q = R_q                  # conformal radius at 95% marginal coverage
    interval_p = [t - delta_q, t + delta_q]
    margin_p   = |q_observed_sim - t| - delta_q
    if margin_p <= 0: flag p as UNCERTIFIED
    else: certificate[p] = (interval_p, margin_p)

# Phase 4: invariant rewrite
for p in P with certificate:
    replace threshold t by the interval-valued predicate
      q in [t - delta_q, t + delta_q]  ->  q >= t + delta_q   (conservative side chosen by contact sign)
    record certificate alongside the code line

# Phase 5: contract check at execution
at each execution, recompute q from real perception;
  contract holds iff q falls in interval_p for all certified p
  on violation -> report which predicate broke and its margin
```

Hyperparameters: alpha=0.05 (95% marginal coverage), N=200 calibration pairs per channel (split 50/50 into fit and conformal sets), split-conformal calibration with nonconformity score s = |r - mu| / sigma (or Mahalanobis for joint channels), first-order propagation of conformal radii (no independence assumption for coverage), conservative-side rewrite determined by the sign of the contact normal.

**Why this design.** We chose interval-valued predicates over point-valued ones because the ground truth in sim-to-real is interval-valued by construction (perception noise), accepting the cost that certified predicates are strictly more conservative and may reject some tasks that would in fact succeed. We chose a distribution-free conformal calibration of per-channel noise over an end-to-end learned noise model because the conformal interval has a finite-sample marginal coverage guarantee that does not assume independence, Gaussianity, or linearity, and it is auditable without real-world labels for the target task, accepting the cost that correlated channel errors are handled conservatively by radius propagation rather than modeled explicitly. We chose an explicit conservative-side rewrite over leaving the original threshold untouched because a certificate that does not change the executed predicate is only diagnostic, accepting the cost that the rewritten code may fail on borderline tasks the original would pass. We chose per-predicate rejection flags over a global accept/reject of the whole fragment because long-horizon fragments contain many predicates and a single global verdict hides which spatial relation is uncalibrated. Unlike retrieval-style tool-selection baselines (Gorilla, Toolformer) or the simulation-only PyRUA-Coder agent, CERTIS does not select or generate a different action; it computes a quantity — the calibrated margin — that no retrieval or generation baseline computes, and it is not a variant of those systems because the output is a certificate over an interval, not a chosen action.

**Why it measures what we claim.** The calibrated margin `margin_p = |q_observed_sim - t| - delta_q` measures sim-to-real invariance of predicate p because we assume the real-world quantity q deviates from its simulated value by at most the conformal radius R_q at 95% marginal coverage under the fitted residual model; this assumption fails when the calibration scenes are not representative of execution scenes (distribution shift), in which case the margin reflects an optimistic lower bound on deviation rather than a 95% guarantee. The interval width `delta_q` measures the admissible operating range of a spatial predicate because we assume the conformal radius propagated through the first-order sensitivity of q to each channel is a conservative bound on the true nonlinear range for the small perturbations typical of tabletop manipulation; this assumption fails for large pose errors where the linearization breaks, in which case the interval reflects a linearized approximation rather than the true nonlinear range. The rejection flag measures uncalibrated spatial semantics because we assume a predicate whose margin is non-positive cannot be certified from the available calibration data; this assumption fails when calibration data is unrepresentative of the test scene, in which case the flag reflects data coverage rather than genuine uncalibratedness. The contract check at execution measures whether the deployed code respects its certificate because we assume real perception at execution time is drawn from the same noise distribution as the calibration set; this assumption fails under distribution shift (new lighting, new objects), in which case a violation reflects distribution shift rather than a certificate defect. We report empirical coverage on held-out scenes to verify that the nominal 95% interval achieves 90-98% empirical coverage, grounding delta_q in measured coverage rather than an assumed linearization.

## Contribution

['A calibration-and-rewrite layer (CERTIS) that attaches interval-valued spatial-relation certificates to generated robot-manipulation code, with per-channel noise propagation and conservative-side predicate rewriting.', 'A design principle: sim-to-real transfer of code semantics can be made a checkable invariance condition on calibrated predicate intervals, giving an explicit rejection signal for predicates whose simulated margin is smaller than the perception-noise bound.', 'A certificate-aware execution check that localizes contract violations to specific spatial predicates and their margins, enabling targeted repair of individual code lines rather than whole-fragment regeneration.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | RoboTwin dual-arm manipulation benchmark | Real-world-aligned sim-to-real gap with spatial predicates |
| Primary metric | Contract-violation rate on certified predicates | Directly measures whether certificates hold at execution |
| Co-primary metric | Task success rate | Measures conservativeness cost of rewrites |
| Baseline | PyRUA-Coder 1.0 code agent | Generation-only agent with no calibration layer |
| Baseline | Uncalibrated point-threshold code agent | Isolates effect of interval rewrites from code quality |
| Baseline | Diagnostic-only CERTIS (no rewrite) | Tests whether rewriting, not just flagging, drives gains |
| Ablation-of-ours | CERTIS with Monte-Carlo noise propagation | Tests first-order propagation assumption |
| Ablation-of-ours | CERTIS with parametric Gaussian interval (no conformal) | Tests whether conformal coverage matters |
| Ablation-of-ours | CERTIS with calibration budget N in {20, 50, 100, 200, 500} | Characterizes data requirements and low-budget operating point |

### Why this setup validates the claim

The central claim is that a calibrated, interval-valued spatial predicate with a conservative rewrite makes generated manipulation code survive sim-to-real perception noise better than point-threshold code. The dataset matters because RoboTwin provides paired simulated and real-world spatial annotations, which is exactly the quantity CERTIS certifies; a purely simulated benchmark would make the noise model untestable. The primary metric, contract-violation rate on certified predicates, is the right detector because it directly measures whether the interval the method computed actually contains real-world execution quantities — a method that produces useless intervals will show violations regardless of task success. The co-primary metric, task success rate, measures the conservativeness cost of rewrites, so the certificate's trade-off is quantified rather than hidden. The PyRUA-Coder baseline tests whether raw code generation already achieves low violation rates, isolating the contribution of calibration from generation quality. The uncalibrated point-threshold baseline tests the specific sub-claim that interval rewriting, not merely code correctness, reduces violations. The diagnostic-only ablation tests whether rewriting changes behavior or whether the certificate is inert. The Monte-Carlo ablation tests the first-order propagation assumption, so an observed degradation would localize the failure to linearization rather than to the certificate concept. The parametric Gaussian ablation tests whether the conformal coverage guarantee is load-bearing, and the calibration-budget sweep characterizes the method's data requirements and identifies a low-budget operating point.

### Expected outcome and causal chain

**vs. PyRUA-Coder 1.0 code agent** — On a case where a reflective object causes depth and pose estimates to co-vary and a grasp predicate sits near its threshold, the PyRUA-Coder agent produces code that passes in simulation but executes a point threshold that real perception crosses, because its mechanism has no notion of calibrated margin and treats the simulated quantity as ground truth. Our method instead widens that predicate to its conservative side and records the margin, so we expect a noticeable drop in contract-violation rate on reflective/near-threshold subsets but near parity on well-separated predicates where margins are large. We also expect a small drop in task success rate on borderline tasks due to conservativeness, which we report as the cost side of the Pareto curve.

**vs. Uncalibrated point-threshold code agent** — On a case where a placement predicate is generated with a tight tolerance that the original generator happened to satisfy in simulation, the uncalibrated agent re-executes the same point threshold and violates it under ordinary perception noise because it never estimated the noise scale. Our method rewrites the threshold to `q >= t + delta_q` using the conformal radius, so the executed predicate is invariant inside its interval; we expect fewer violations concentrated on predicates whose simulated margin was smaller than the calibrated delta, with no change on predicates whose margin already exceeded delta. Task success rate may decrease slightly on borderline tasks, which we quantify.

**vs. Diagnostic-only CERTIS (no rewrite)** — On a case where a certified predicate is flagged with a positive margin but the executed code still uses the original threshold, the diagnostic-only variant reports the certificate yet violates at execution because the certificate never altered the predicate. Our method applies the conservative-side rewrite, so execution respects the interval; we expect the diagnostic variant to show violation rates close to the uncalibrated baseline while our method shows a clear gap, confirming that rewriting rather than flagging carries the effect.

**vs. CERTIS with Monte-Carlo noise propagation** — On a case where channel errors are correlated (reflective surfaces), the Monte-Carlo propagation may produce wider intervals than first-order radius propagation, leading to more conservative rewrites and lower violation rates but also lower task success rate. We expect the first-order radius propagation to be slightly optimistic on correlated channels, showing higher violation rates on reflective subsets but better task success rate; the comparison localizes the effect of linearization.

**vs. CERTIS with parametric Gaussian interval (no conformal)** — On a case where residuals are heavy-tailed, the parametric Gaussian interval will under-cover, leading to higher violation rates than the conformal version. We expect the conformal version to achieve empirical coverage in the 90-98% range on held-out scenes, while the parametric version may show coverage below 90%, confirming that the conformal guarantee is load-bearing.

**vs. CERTIS with calibration budget N in {20, 50, 100, 200, 500}** — We expect interval width to decrease with N, and violation rate to decrease accordingly, with diminishing returns beyond N=200. A low-budget operating point (e.g., N=50) may achieve acceptable violation rates, characterizing the method's data requirements.

### What would falsify this idea

If contract-violation rates are uniform across predicate subsets rather than concentrated where calibrated margins are small (reflective surfaces, near-threshold predicates), the claim that the calibrated margin measures sim-to-real invariance is wrong. If the Monte-Carlo ablation matches first-order propagation exactly on all subsets, the linearization assumption is not load-bearing and the certificate adds no measurable value over a simpler noise estimate. If the conformal version does not achieve empirical coverage above 90% on held-out scenes, the certificate's coverage guarantee is invalid.

## References

1. PyRUA-Coder 1.0: Towards a Real-Time Open-World Robot-Use Agent
