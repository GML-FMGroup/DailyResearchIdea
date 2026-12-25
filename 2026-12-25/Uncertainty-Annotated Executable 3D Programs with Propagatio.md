# Uncertainty-Annotated Executable 3D Programs with Propagation-Aware Spatial Evaluation

## Motivation

Existing spatial-coding pipelines, including Spatial Coding First Exam, represent a VLM's reconstruction of a scene as a point-estimate executable 3D program and evaluate geometric fidelity only at that single geometry. This makes the representation structurally incapable of distinguishing a confident, well-calibrated reconstruction from one whose metric errors are concentrated in task-critical elements: a small depth error on a manipulated object can invert a grasp or collision decision, yet the benchmark reports only aggregate AbsRel and δ_1 and a binary downstream success rate. The same point-estimate treatment recurs in explicit-representation approaches such as SpatialReasoner, so uncertainty is discarded at the interface before any planner can consume it.

## Key Insight

If each geometric element of an executable 3D program carries an error bound that is calibrated against held-out ground-truth geometry and the planner is a deterministic function of that program, then the planner's success probability is a deterministic pushforward of the per-element error distribution, so calibration of the program's uncertainty and calibration of the downstream task-success estimate are the same property measured at two points of one chain.

## Method

## U3DP: Uncertainty-Annotated Executable 3D Programs

**(A) What it is.** U3DP takes a single uncalibrated RGB image and a VLM-produced executable 3D program, and returns the same program with every geometric element (object pose, extent, support plane, free-space region, and the derived grasp/placement target) annotated by a per-element confidence and a metric error bound. A propagation-aware evaluation protocol then pushes those annotations through a fixed deterministic planner to produce a predicted task-success probability, and scores both the element-level calibration and the success-probability calibration.

**Load-bearing assumption (stated explicitly).** The protocol assumes that, within each (element type, image-condition) stratum, the VLM's geometric residuals are exchangeable, approximately Gaussian, and block-diagonally independent across elements, so that a closed-form first-order pushforward of those covariances through the planner's active predicates yields a calibrated task-success probability and a valid variance-share attribution of failures. This assumption is not asserted as true; it is tested directly by the diagnostics in step 5(e) and by the stratum-mismatch and correlated-error experiments in the evaluation, and the protocol reports coverage and attribution error explicitly rather than assuming them.

**(B) How it works.**

```pseudocode
INPUT: image I, VLM program P = (elements e_1..e_n, relations R, plan pi)
OUTPUT: annotated program P~, predicted success probability p_hat, calibration report

1. PARSE(P) -> elements e_i with typed geometry g_i (pose, extent, plane, region)
   and a symbolic dependency graph G over the elements used by plan pi.

2. PROBE CALIBRATION SET (held-out, disjoint from test scenes):
   For each element type t and each image-condition stratum s (indoor / driving /
   tabletop; near / mid / far; occluded / unoccluded), collect residual vectors
       r_i = g_i^pred - g_i^gt
   from the calibration split only. Pre-register a minimum of 50 residuals per
   (t, s) cell; cells below 50 are pooled upward to the coarser stratum and the
   pooling is recorded. Fit one residual model per (t, s):
       r_i ~ N(mu_{t,s}, Sigma_{t,s})   (full 6-DoF covariance for poses,
                                        1-D for extents and plane offsets).
   This is a closed-form empirical Gaussian, not a learned head.

3. ANNOTATE(P): for each element e_i, emit
       conf_i   = 1 - erf( ||mu_{t,s}|| / (sqrt(2) * trace(Sigma_{t,s})^0.5) )
       bound_i  = k * sqrt( diag(Sigma_{t,s}) )      with k = 2.0 (95% interval)
   and attach the covariance Sigma_i to the element node.

4. PROPAGATE(P~, pi): run the deterministic planner pi on the nominal geometry
   to obtain the nominal plan and the set of active geometric predicates
   A = {a_1..a_m} (clearance, support, reachability, collision margin).
   For each predicate, linearize at the nominal solution:
       a_j(g) ~ a_j(g_nom) + J_j * delta_g ,   delta_g ~ N(0, blockdiag(Sigma_i))
   giving a_j ~ N(a_j^nom, J_j Sigma J_j^T).
   Assume predicate independence across distinct elements (stated in D).
   Predicted success probability:
       p_hat = prod_{j in A} Phi( a_j^nom / sqrt(J_j Sigma J_j^T) )
   where Phi is the standard normal CDF. No sampling, no learned planner head.
   Boundary flag: if |a_j^nom| < 2 * sqrt(J_j Sigma J_j^T) for any j, the plan is
   flagged as boundary and reported separately in all metrics.

5. EVALUATE(P~, p_hat, ground truth):
   (a) Element calibration: expected calibration error of bound_i coverage
       against true residual magnitude, bucketed by confidence decile.
   (b) Bound sharpness: mean bound_i / true error (lower is tighter at equal coverage).
   (c) Success-probability calibration: Brier score and reliability diagram of
       p_hat against binary planner success in Sim2Sim2Sim and Real2Sim2Real.
   (d) Propagation attribution: for each failed plan, report the element whose
       J_j Sigma J_j^T contributed the largest share of the failing predicate's
       variance, and check whether that element's true error exceeded its bound.
   (e) Assumption diagnostics: per (t, s) cell, Shapiro-Wilk p-value on each
       residual coordinate and a QQ-plot; a held-out stratum-shift test in which
       coverage is measured on a deliberately mismatched stratum (e.g., occluded
       test scenes scored with the unoccluded Sigma); and a synthetic
       correlated-error experiment in which residuals are drawn with a shared
       support-plane factor and the variance-share attribution is compared
       against a counterfactual re-simulation attribution (re-run the planner
       with element i's residual set to zero and measure the change in predicate
       margin).
```

**(C) Why this design.** We chose closed-form empirical Gaussian residuals per (element type, image-condition stratum) over a learned uncertainty head because the calibration split is small and a learned head would inherit the VLM's own miscalibration, which is precisely the quantity under test; the cost is that residuals with heavy tails are under-covered at the 95% level, which we accept because the protocol reports coverage explicitly rather than assuming it. We chose deterministic first-order propagation through the planner's active predicates over Monte-Carlo rollouts because the planner is a fixed differentiable-enough geometric routine, so the Jacobian is exact at the nominal solution and the resulting p_hat is reproducible and attributable; the cost is that near a predicate boundary the linearization is optimistic, which we accept because boundary cases are flagged and reported separately. We chose to score both element-level coverage and downstream success-probability calibration rather than only Brier score because a single downstream number cannot tell whether a miscalibration came from the VLM's geometry or from the propagation step; the cost is a longer evaluation protocol. This is not a variant of Spatial Coding First Exam's point-estimate benchmark nor of SpatialReasoner's explicit 3D representation: those works emit and score a single geometry, whereas U3DP changes the program interface itself so that every element carries a covariance and the benchmark scores the pushforward of that covariance through the planner, a quantity neither prior system computes.

**(D) Why it measures what we claim.** The element-level coverage quantity measures the calibration of the VLM's geometric uncertainty because the assumption that residuals within an (element type, image-condition) stratum are exchangeable with a Gaussian shape makes the empirical interval's coverage equal to the nominal 95% level; this assumption fails when a test scene contains an element type or occlusion regime absent from the calibration split, in which case coverage reflects the stratum-matching quality rather than the model's true uncertainty. The predicted success probability p_hat measures the planner's true success probability because the assumption that the planner's active predicates are locally linear in the element geometry and independent across distinct elements makes the product of normal CDFs equal to the probability that all predicates hold; this assumption fails when two predicates share an element (e.g., a grasp clearance and a support predicate on the same object) or when the nominal solution sits on a predicate boundary, in which case p_hat reflects the linearization error rather than the true success probability. The propagation-attribution share measures which element's uncertainty is responsible for a failed plan because the assumption that predicate variance decomposes additively over element covariances makes the largest variance contribution the dominant error source; this assumption fails when two elements' errors are correlated through a shared support plane, in which case the attribution reflects the block-diagonal approximation rather than the true causal element. The assumption diagnostics in step 5(e) operationalize these three failure modes directly: Shapiro-Wilk and QQ plots test the Gaussian shape, the stratum-shift test measures how much coverage depends on stratum matching, and the synthetic correlated-error experiment measures attribution error against a counterfactual re-simulation reference.

## Contribution

(1) U3DP, an uncertainty-annotated executable 3D program interface in which every geometric element carries a per-element confidence and a metric error bound derived from held-out residual calibration, together with a deterministic first-order propagation procedure that maps those bounds to a planner task-success probability. (2) A propagation-aware evaluation protocol that jointly scores element-level bound coverage and sharpness, downstream success-probability calibration, and per-element attribution of plan failures, establishing that geometric uncertainty calibration and downstream success calibration are two measurements of one chain rather than independent targets. (3) A design principle for spatial-coding benchmarks: uncertainty must be attached at the program-element level and scored after propagation, because aggregate geometric metrics cannot reveal whether errors concentrate in task-critical elements.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | Spatial Coding First Exam scenes | Same executable-program interface, downstream planner tasks |
| Primary metric | Success-probability calibration (Brier) | Scores the pushforward, not just geometry |
| Baseline | Point-estimate VLM program | Isolates value of covariance annotation |
| Baseline | Learned uncertainty head | Tests whether empirical residuals beat VLM-inherited calibration |
| Baseline | Monte-Carlo planner rollouts | Tests whether closed-form propagation suffices |
| Ablation-of-ours | Block-diagonal covariance removed | Tests independence assumption in propagation |
| Diagnostic | Stratum-mismatch coverage test | Separates stratum matching from residual model |
| Diagnostic | Shapiro-Wilk / QQ per (t, s) cell | Tests Gaussianity of residuals directly |
| Diagnostic | Synthetic correlated-error attribution | Quantifies attribution error under violated independence |

Calibration split: pre-registered minimum of 50 residuals per (element type, image-condition) cell, with a power analysis over the expected Brier gap to fix the number of calibration scenes before test evaluation; cells below 50 are pooled upward and the pooling is recorded. All metrics are reported separately for boundary-flagged and non-boundary plans.

### Why this setup validates the claim

The central claim is that annotating each program element with a calibrated covariance and pushing it through the fixed planner yields a success probability that is both calibrated and attributable, which a point-estimate program cannot provide. Using Spatial Coding First Exam scenes keeps the input and planner fixed, so any gain is attributable to the uncertainty interface rather than to a different task or reconstruction pipeline. The point-estimate baseline tests the sub-claim that covariance annotation adds information beyond nominal geometry; the learned-head baseline tests the sub-claim that empirical stratum residuals avoid inheriting the VLM's miscalibration; the Monte-Carlo baseline tests whether the closed-form first-order pushforward is adequate. Brier score is the right primary metric because it jointly penalizes overconfidence and underconfidence in the predicted task-success probability, which is exactly the quantity U3DP claims to produce; element-level coverage and bound sharpness are diagnostics that explain where a Brier gap originates, not competing primary metrics. The ablation removes the independence assumption, so if the gain survives without block-diagonal structure the propagation claim is weakened. The stratum-mismatch test, the Gaussianity diagnostics, and the synthetic correlated-error experiment make the load-bearing assumption measurable rather than asserted: they report how much of the calibration gain comes from stratum matching, whether residuals are Gaussian, and how far variance-share attribution departs from a counterfactual re-simulation reference when errors are correlated.

### Expected outcome and causal chain

**vs. Point-estimate VLM program** — On a tabletop scene where a grasp target sits near a support-plane boundary, the point-estimate baseline emits a single pose and a success flag, so when the true pose is off by a few centimeters it cannot signal that the plan is fragile and its Brier score is dominated by confident wrong predictions. Our method attaches the stratum covariance to that pose, so the grasp-clearance predicate's variance inflates and p_hat drops toward the boundary; we expect a clear Brier gap concentrated on near-boundary and far-depth subsets, with parity on easy centered scenes.

**vs. Learned uncertainty head** — On an indoor scene with heavy occlusion, the learned head is trained on the VLM's own residuals and inherits its systematic underconfidence, so it reports tight bounds that are violated at test time. Our method fits residuals per element type and image-condition stratum from a held-out split, so the occlusion stratum carries its own wider Sigma and the bound covers the true error; we expect better coverage and sharper bounds specifically in the occlusion stratum, and a smaller Brier gap on unoccluded scenes where both approaches agree. The stratum-mismatch diagnostic quantifies how much of this coverage advantage is attributable to stratum matching rather than to the residual model itself.

**vs. Monte-Carlo planner rollouts** — On a maze-navigation case with several active clearance predicates, Monte-Carlo rollouts give a success probability but no per-element attribution and are noisy at small sample counts, so failed plans cannot be traced to a geometry element. Our method linearizes each predicate at the nominal solution and decomposes variance over element covariances, so the failing predicate's dominant contributor is identified; we expect comparable Brier scores to Monte-Carlo but a clear advantage in attribution accuracy on failed plans, with the gap shrinking on boundary cases flagged separately. The synthetic correlated-error experiment reports the attribution error of the variance-share rule against a counterfactual re-simulation reference, so the attribution advantage is bounded by a measured quantity rather than assumed.

### What would falsify this idea

If U3DP's Brier gain over the point-estimate baseline is uniform across easy and near-boundary subsets rather than concentrated where predicate variance is large, the covariance is not doing the claimed work and the interface change is cosmetic. If the learned-head baseline matches or beats U3DP on coverage in the occlusion stratum, the empirical-stratum residual model is not avoiding VLM-inherited miscalibration, which is the core mechanism claim. If the Gaussianity diagnostics reject normality in most (t, s) cells, the stratum-shift test shows coverage collapsing under mismatch, or the synthetic correlated-error experiment shows variance-share attribution diverging from the counterfactual reference, the load-bearing assumption is refuted and the protocol must be reported as a diagnostic rather than a calibrated success-probability estimator.

## References

1. Spatial Coding First Exam: Evaluating Native Spatial Coding of VLMs in Metric Space
