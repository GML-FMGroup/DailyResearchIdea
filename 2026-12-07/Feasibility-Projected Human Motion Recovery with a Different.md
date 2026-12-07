# Feasibility-Projected Human Motion Recovery with a Differentiable Robot Dynamics Certificate

## Motivation

ExecHMR and its ancestor line (GENMO, and the HMR pipelines evaluated in E3/E8) treat bidirectional kinematic alignment as a training-time residual-matching objective, so recovered motion is optimized to be *similar* to executable motion in a shared kinematic space rather than *guaranteed* feasible at inference. The root cause is structural: kinematic alignment has no term that is a function of the robot's torque, velocity, and contact limits, so the loss can be minimized while the output trajectory still violates the dynamic feasibility envelope; ExecHMR's 86.0% execution success (E3) is precisely the residual 14% of trajectories that slipped through because nothing at inference checked them. Across the recovery literature this same gap recurs — methods recover plausible global trajectories (E1, E2, E5) or environment-consistent estimates (E4, E7) but never certify that the recovered plan lies inside a controller's feasible set.

## Key Insight

A recovered trajectory is robot-executable if and only if its projection onto the robot's dynamic feasibility envelope is a fixed point of that projection, which turns runtime feasibility from a soft training residual into a per-trajectory constraint-satisfaction certificate that can be checked and enforced in a single inference pass.

## Method

**What it is.** Feasibility-Projected HMR (FPH) wraps a trained ExecHMR backbone with a differentiable projection layer: it takes the recovered world-frame human trajectory and outputs a trajectory that is a fixed point of projection onto the robot's dynamic feasibility envelope, together with a scalar certificate margin per trajectory. The certificate margin is accompanied by a calibrated success probability and a conformal guarantee, obtained by fitting an explicit mapping from the margin (plus trajectory features) to observed closed-loop controller success on a held-out calibration set of controller rollouts.

**How it works.**

```pseudocode
INPUT: monocular video V, ExecHMR backbone B_theta, differentiable
       dynamics model D_phi (torque/velocity/contact limits), step size eta=0.01,
       calibration set C of N_cal=512 trajectories with closed-loop success labels,
       trajectory feature extractor F (max torque, max velocity, min contact margin,
       mean acceleration, clip length), conformal miscoverage alpha=0.1

1. X0 = B_theta(V)                      # recovered human trajectory, T frames
2. X_robot = retarget(X0)               # map to robot joint/contact space
3. for k in 1..K (K=8):                 # projected-gradient iterations
4.     tau, v, c = D_phi(X_robot)       # forward dynamics: torques, vel, contacts
5.     g = grad_X [ max(0, tau-tau_max) + max(0, v-v_max)
                     + max(0, -c) ]      # violation subgradient
6.     X_robot = Proj_env( X_robot - eta * g )   # Euclidean projection
7.     if ||X_robot - X_robot_prev|| < 1e-4: break
8. certificate_margin = max violation at convergence
9. features = F(X_robot, certificate_margin)
10. p_success = sigma( MLP_cal(features) )   # 2-layer MLP, hidden=64, ReLU, trained on C
11. q_alpha = conformal_quantile( {1 - p_success_i for i in C}, alpha )
12. OUTPUT: X_robot, certificate_margin, p_success, q_alpha
```

`Proj_env` enforces joint limits and contact non-penetration in closed form; `D_phi` is trained jointly with `B_theta` under the existing bidirectional alignment loss plus a feasibility-violation penalty. Inference remains single-pass (K fixed iterations, no search). The calibration MLP and conformal quantile are fit once on held-out controller rollouts and do not alter the projection operator or the backbone.

**Why this design.** We chose a *projection operator* over a *post-hoc simulator filter* because a filter can only accept or reject a trajectory, and rejecting 14% of outputs (the ExecHMR residual, E3) is not a recovery method — it is a failure mode; projection instead returns the nearest feasible trajectory, accepting the cost that the projected motion may deviate from the human pose prior. We chose a *differentiable* dynamics model over a black-box simulator because the certificate margin must be a differentiable function of the recovered trajectory during joint training, accepting the cost that `D_phi` is an approximation whose feasibility claims are only as good as its fit. We chose *fixed K projected-gradient steps* over an unrolled optimization-to-convergence because single-pass inference latency is a hard constraint for ExecHMR's deployment, accepting the cost that the certificate is exact only for trajectories that converge within K steps. A domain expert would not describe this as a variant of ExecHMR: ExecHMR's bidirectional alignment is a *training-time* residual term with no inference-time feasibility operator, whereas FPH adds a constraint-satisfaction projection whose fixed-point property is the certificate itself — the mechanism is a runtime operator, not a loss term. The calibration layer is not a new mechanism; it is the explicit statement that the raw margin is a surrogate quantity, and it converts that quantity into an empirically calibrated success probability with a stated coverage level.

**Why it measures what we claim.** The certificate margin measures *runtime feasibility* because the named assumption is that the differentiable dynamics model `D_phi` is a faithful surrogate for the true controller's torque/velocity/contact limits on the tested distribution; this assumption fails when `D_phi` is queried on out-of-distribution poses (e.g., climbing or off-ground motions, E2), in which case the margin reflects surrogate-model error rather than true infeasibility. The fixed-point residual `||X_robot - Proj_env(X_robot)||` measures *executability* because the assumption is that the feasibility envelope is convex in the retargeted joint space, making the projection a contraction whose fixed points are exactly the feasible set; this fails when contact constraints are non-convex (multi-contact climbing), in which case the residual reflects local-optimum trapping rather than genuine infeasibility. The per-trajectory margin measures *certification coverage* because the assumption is that a margin below threshold implies controller success; this fails when the controller's closed-loop behavior diverges from the open-loop dynamics model, in which case the margin reflects open-loop feasibility only. The calibrated success probability `p_success` measures *closed-loop executability* because the assumption is that the mapping from (margin, trajectory features) to observed controller success is stable on the tested distribution; this assumption fails when the calibration set is not representative of the test distribution (e.g., different robot or contact regime), in which case `p_success` reflects calibration-set bias rather than true success likelihood. The conformal quantile `q_alpha` measures *coverage* because the assumption is exchangeability between calibration and test trajectories; this fails under distribution shift, in which case the guarantee is void and only the raw margin is reported.

## Contribution

(1) A differentiable feasibility-projection layer that converts a recovered human trajectory into a fixed point of projection onto the robot's dynamic feasibility envelope, yielding a per-trajectory certificate margin at single-pass inference cost. (2) A joint training scheme that couples ExecHMR's bidirectional alignment loss with a feasibility-violation penalty through a differentiable dynamics surrogate, establishing that feasibility can be enforced at inference rather than only approximated at training. (3) An empirical study of the certificate margin's calibration against closed-loop controller execution success and its degradation under non-convex contact regimes.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | 3DPW, EMDB, RICH test videos | Same distribution as ExecHMR's reported execution success |
| Primary metric | Robot execution success rate | Directly tests executability, not just pose accuracy |
| Secondary metric | Calibration of `p_success` vs. closed-loop success (AUROC, reliability curve, conformal coverage) | Tests whether the certificate predicts real execution |
| Baseline | ExecHMR | Tests whether projection adds value over training-time alignment |
| Baseline | GENMO | Tests whether feasibility projection beats a non-HMR generation prior |
| Baseline | Post-hoc simulator filter (ExecHMR + reject) | Tests projection against accept/reject filtering |
| Ablation-of-ours | FPH with K=1 and no feasibility penalty | Isolates the projection loop from the joint-training term |
| Ablation-of-ours | FPH with raw margin only (no calibration MLP, no conformal) | Isolates the calibration layer from the projection operator |

### Why this setup validates the claim

The central claim is that a runtime feasibility projection, not a training-time alignment residual, is what converts recovered human motion into robot-executable trajectories. ExecHMR is the right primary baseline because it shares our backbone and differs only in mechanism: it optimizes executability as a loss term, while we enforce it as an inference-time operator. If our gain over ExecHMR is real, it must appear on exactly the cases where ExecHMR's residual is nonzero at inference — the roughly 14% of trajectories it produces that the controller rejects. GENMO tests a stronger alternative: whether a generative motion prior that never saw these videos can already produce feasible motion, which would undercut the need for projection entirely. The post-hoc filter baseline is the critical control, because the idea's core argument is that projection beats rejection; if filtering ExecHMR's output matches our success rate, the projection machinery is unjustified. Execution success is the right metric because it is the downstream quantity the certificate claims to predict; pose-accuracy metrics would not distinguish a feasible trajectory from an accurate-but-infeasible one. The calibration metrics are essential because the certificate's validity is an empirical question: we fit the calibration MLP and conformal quantile on a held-out set of 512 controller rollouts (disjoint from test) and report AUROC of `p_success` against actual closed-loop success, a reliability curve, and empirical coverage of the conformal interval at alpha=0.1. The K=1, no-penalty ablation isolates whether gains come from the iterative projection or merely from the added training penalty, which is the mechanism the idea actually defends. The raw-margin-only ablation isolates whether the calibration layer adds predictive value beyond the bare surrogate margin.

### Expected outcome and causal chain

**vs. ExecHMR** — On a case where the recovered trajectory contains a fast direction change that the controller cannot track at its torque limit, ExecHMR produces a pose-accurate but infeasible motion because its bidirectional alignment is a training-time residual with no inference-time correction. Our method instead projects the retargeted trajectory onto the feasible envelope, returning the nearest executable motion because the projected-gradient step directly reduces torque and velocity violations. We expect a noticeable gap concentrated on the subset of clips with high dynamic content, with near-parity on slow, quasi-static motions. We further expect the calibrated `p_success` to have AUROC ≥ 0.80 against closed-loop success on this subset, whereas the raw margin alone will have lower AUROC, demonstrating that the calibration layer corrects surrogate error.

**vs. GENMO** — On a case where the video shows an unusual limb configuration absent from GENMO's motion prior, GENMO produces a plausible but mismatched motion because it generates from a prior rather than conditioning on the observed trajectory. Our method instead starts from the video-conditioned ExecHMR recovery and only moves it as far as feasibility requires, because the projection is anchored to the recovered trajectory. We expect our advantage to be largest on clips whose motion departs from common locomotion, and to shrink toward parity on standard walking clips. On these clips, we expect the conformal interval to maintain its nominal 90% coverage, confirming that the certificate's uncertainty is not inflated by distribution shift within the test set.

**vs. Post-hoc simulator filter** — On a case where ExecHMR's output is marginally infeasible, the filter rejects the whole trajectory because it can only accept or reject, discarding an otherwise usable recovery. Our method instead returns the nearest feasible trajectory, preserving most of the pose content because projection moves the motion minimally rather than discarding it. We expect our success rate to exceed the filter's by roughly the fraction of rejected-but-recoverable trajectories, with the gap widening as the infeasibility becomes milder. The filter baseline has no calibrated success probability, so its accept/reject decision corresponds to a hard threshold; our calibrated `p_success` should allow a finer trade-off, and we will report the success rate at matched rejection rates to make the comparison fair.

### What would falsify this idea

If our gain over ExecHMR is uniform across all clips rather than concentrated on high-dynamic and marginally-infeasible subsets, the projection mechanism is not doing the causal work and the improvement is attributable to the added training penalty instead. Equally fatal: if the post-hoc filter matches our success rate, projection offers no advantage over rejection and the certificate's fixed-point framing is unjustified. Additionally, if the calibrated `p_success` fails to achieve AUROC significantly above 0.5 or the conformal intervals do not achieve nominal coverage, the certificate is not a trustworthy predictor of closed-loop success and the calibration claim is falsified.

## References

1. ExecHMR: Transition-Aware Recovery of Robot-Executable Human Motion with Bidirectional Alignment
