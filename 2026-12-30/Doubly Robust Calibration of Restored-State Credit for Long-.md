# Doubly Robust Calibration of Restored-State Credit for Long-Horizon Agentic RL

## Motivation

Across the surrogate-credit lineage—PURE's min-form process reward, VinePPO's Monte-Carlo value estimates, RICL's in-context advantage, and FocalRL's rubric-scored local repairs—credit signals are produced by a proxy that is never checked against the true future-return distribution, so calibration and shift-invariance of the resulting advantage remain unestablished. FocalRL structurally compounds this: its action-specific credit is estimated only from bounded local continuations sampled after restoring an interaction state, so any state-restoration error and any distribution mismatch between rubric-scored local groups and outcome-scored full trajectories enter the advantage uncorrected. Because the policy gradient weights these advantages directly, surrogate miscalibration is not a diagnostic nuisance but a bias in the update direction itself, and no existing method separates restoration noise from surrogate-to-return distribution shift.

## Key Insight

The bias of a restored-state surrogate advantage decomposes into a state-restoration nuisance term and a surrogate-to-return distribution mismatch term, and each term is separately identifiable from logged full-trajectory outcomes, so an inverse-propensity correction plus a restoration-error penalty plus an explicit calibration loss can drive both to zero without trusting the surrogate's absolute scale.

## Method

## DR-Focal: Doubly Robust, Restoration-Aware Credit Estimation

**(A) What it is.** DR-Focal takes FocalRL's identified error actions, restored interaction states, rubric-scored local continuation groups, and outcome-scored full-trajectory groups, and outputs a calibrated per-action advantage $\hat{A}^{\text{DR}}_t$ for policy optimization. It augments the existing surrogate with an inverse-propensity-weighted (IPW) outcome correction and a restoration-error penalty, then fits a monotone calibration map from surrogate credit to true full-trajectory return. The load-bearing assumption is stated explicitly: the behavior-policy propensity $\hat{q}(a_t \mid \hat{s}_t)$ estimated from logged actions is treated as a valid propensity model for the locator-selected error actions, so that $w_t = 1/\hat{q}$ reweights the rubric-scored local continuation distribution onto the full-trajectory outcome distribution and the residual $w_t(y_t - C_{\text{loc}}(t))$ removes first-order shift bias. Because the locator is a learned, outcome-conditioned selector that picks consequential errors in failed trajectories, the distribution of $(\tau_i, t)$ in $E$ is not the behavior-policy distribution; DR-Focal therefore makes this assumption explicit and adds a concrete overlap/misspecification diagnostic (Phase 2b) rather than claiming unverified unbiasedness.

**(B) How it works.**

```pseudocode
INPUT: policy pi_theta; locator L; rubric generator R; restoration operator Restore(s_t, a_t)
       full trajectories tau_i ~ pi with outcome reward R_out(tau_i) in {0,1}
       error set E = L(tau_i)  # (trajectory, action index t, rubric r)
       propensity model q_hat(a | s)  # behavior-policy estimate: 2-layer MLP, hidden=256, GeLU,
                                      # trained by behavior cloning on logged (s_t, a_t) pairs,
                                      # 3 epochs, Adam lr=3e-4, batch=256
       calibration map g_phi (monotone, 1-D)  # phi init: identity
       hyperparams: K=8 local continuations, H=32 steps, lambda_rest=0.1,
                    lambda_cal=0.5, clip=5.0, alpha=0.05, ess_min=50

PHASE 1 - Restoration and local sampling (inherited from FocalRL)
  for each (tau_i, t, r) in E:
      s_hat_t = Restore(s_t, a_t)          # restored interaction state
      delta_t = || s_hat_t - s_t ||_2       # restoration-error signal (state distance)
      sample K bounded local continuations {c_k}_{k=1..K} ~ pi_theta(. | s_hat_t), length <= H
      score each c_k against rubric r  ->  rho_k in [0,1]
      local surrogate credit:  C_loc(t) = mean_k rho_k
      local group advantage:   A_loc(t) = (rho_k - mean_j rho_j) / (std_j rho_j + 1e-6)

PHASE 2 - Doubly robust correction against full-trajectory outcomes
  # outcome-scored full trajectories provide the target distribution
  for each (tau_i, t, r) in E:
      # propensity of the restored action under the behavior policy
      p_t = clip(q_hat(a_t | s_hat_t), alpha, 1-alpha)
      # IPW outcome correction: reweight full-trajectory outcomes by inverse
      # propensity of the restored action to correct distribution shift
      w_t = 1.0 / p_t
      y_t = R_out(tau_i)                    # full-trajectory outcome
      # residual (doubly robust) correction term
      DR_t = w_t * (y_t - C_loc(t))
      # restoration-error penalty: down-weight credit when restoration is noisy
      pen_t = lambda_rest * delta_t * (1.0 - C_loc(t))
      # combined action-specific advantage
      A_DR(t) = A_loc(t) + clip(DR_t, -clip, clip) - pen_t

PHASE 2b - Overlap and misspecification diagnostic (explicit, per error action)
  # effective sample size of the IPW weights over the error set E
  ESS = (sum_t w_t)^2 / sum_t w_t^2
  # propensity histogram: fraction of error actions with p_t <= alpha (clipped)
  frac_clipped = mean_t 1[p_t <= alpha]
  # direct outcome model m_psi(s_hat_t) fit on logged (s_hat_t, y_t) pairs
  # (2-layer MLP, hidden=256, GeLU, 3 epochs, Adam lr=3e-4)
  # report DR sensitivity: |mean_t DR_t - mean_t (y_t - m_psi(s_hat_t))|
  if ESS < ess_min or frac_clipped > 0.10:
      # outside support: down-weight rather than clip
      w_t = w_t * (ESS / ess_min)   # uniform rescale, preserves relative weights
      flag_t = 1                     # logged for reporting
  else:
      flag_t = 0

PHASE 3 - Surrogate-to-true-return calibration
  # collect (C_loc(t), y_t) pairs across all error actions
  fit g_phi by minimizing:
      L_cal(phi) = mean_t ( g_phi(C_loc(t)) - y_t )^2
                   + lambda_cal * mean_t ( g_phi(C_loc(t)) - C_loc(t) )^2
  # monotone projection: enforce g_phi non-decreasing via isotonic regression
  # applied to the fitted map (no free monotonicity penalty needed)
  A_cal(t) = g_phi(A_DR(t))               # calibrated action-specific advantage

PHASE 4 - Policy optimization
  # combine rubric-scored local groups and outcome-scored full-trajectory groups
  L_policy = - mean_t [ min( r_t(theta) * A_cal(t),
                             clip(r_t(theta), 1-eps, 1+eps) * A_cal(t) ) ]
             + L_cal(phi)   # calibration loss kept live during training
  update theta and phi jointly
OUTPUT: calibrated action-specific advantage A_cal(t) and updated policy pi_theta
```

**(C) Why this design.** We chose a doubly robust residual correction $w_t(y_t - C_{\text{loc}}(t))$ over a pure IPW reweighting because pure IPW has high variance whenever the behavior propensity $p_t$ is small at identified error states, accepting the cost that the correction relies on $C_{\text{loc}}$ being a reasonable baseline; the residual form keeps variance bounded while still removing first-order shift bias. We chose an explicit restoration-error penalty $\lambda_{\text{rest}}\delta_t(1-C_{\text{loc}}(t))$ over discarding high-$\delta_t$ samples because discarding would bias the error set toward easily restorable states, accepting the cost that the penalty introduces a tunable $\lambda_{\text{rest}}$ that must be set per environment. We chose a monotone isotonic calibration map $g_\phi$ over a free neural calibration head because credit should be rank-preserving in true return—a free head can invert rankings and corrupt the policy gradient—accepting the cost that a monotone map cannot represent non-monotone surrogate pathologies. We chose to keep $L_{\text{cal}}$ live during training rather than fitting $g_\phi$ once, because the policy drifts and the surrogate-to-return relationship shifts with it, accepting the cost of an extra optimization loop per update. A domain expert would not describe DR-Focal as a variant of VinePPO or PURE: VinePPO replaces the value network with unbiased Monte-Carlo estimates but never corrects for the distribution shift between local rollouts and full trajectories, and PURE changes the aggregation form (min vs. sum) but leaves the surrogate uncalibrated against true returns; DR-Focal's load-bearing object is the residual correction plus monotone calibration map, neither of which those methods contain. The overlap diagnostic in Phase 2b is included because the locator's selection makes the error set off-policy by construction; the diagnostic makes the support violation visible (ESS and clipped fraction) rather than silently clipping at $\alpha=0.05$.

**(D) Why it measures what we claim.** The quantity $w_t = 1/\hat{q}(a_t \mid \hat{s}_t)$ measures distribution-shift correction between rubric-scored local groups and outcome-scored full trajectories because the assumption that the behavior policy $\hat{q}$ is a valid propensity model makes inverse-propensity weighting an unbiased reweighting of the local distribution onto the full-trajectory distribution; this assumption fails when the locator selects error actions that are off-policy relative to the logged behavior policy, in which case $w_t$ reflects propensity misestimation rather than genuine shift correction. The quantity $\delta_t = \|\hat{s}_t - s_t\|_2$ measures state-restoration noise because the assumption that state distance is a monotone proxy for restoration-induced return error makes the penalty track the nuisance term; this assumption fails when the restored state differs from the true state in task-irrelevant dimensions, in which case $\delta_t$ reflects irrelevant state drift rather than credit-relevant restoration error. The quantity $g_\phi(C_{\text{loc}}(t)) - y_t$ measures surrogate-to-true-return miscalibration because the assumption that the fitted monotone map is identified from the logged $(C_{\text{loc}}, y)$ pairs makes the residual equal to calibration error; this assumption fails when the logged pairs are dominated by easy trajectories where the surrogate is already accurate, in which case the residual reflects class imbalance rather than calibration failure on hard error states. The quantity $A_{\text{DR}}(t)$ measures action-specific credit because the assumption that the doubly robust residual removes first-order bias makes it equal to the ideal action-specific advantage; this assumption fails when both the propensity model and the local surrogate are misspecified, in which case $A_{\text{DR}}(t)$ reflects the product of their errors. The quantity $\text{ESS} = (\sum_t w_t)^2 / \sum_t w_t^2$ and $\text{frac\_clipped}$ measure overlap between the error set and the behavior policy because the assumption that the error set lies within the behavior policy's support makes ESS large and the clipped fraction small; this assumption fails when the locator selects off-support actions, in which case ESS and the clipped fraction reflect support violation rather than genuine shift correction.

## Contribution

(1) DR-Focal, a doubly robust, restoration-aware credit estimator that couples rubric-scored local repair groups with outcome-scored full trajectories through an inverse-propensity-weighted residual correction and a restoration-error penalty, producing an action-specific advantage whose bias sources are separately identified. (2) A monotone surrogate-to-true-return calibration map fitted live during training, which enforces rank-preservation between surrogate credit and true return and yields a calibrated advantage distribution aligned with the full-trajectory outcome distribution. (3) A design principle that restoration noise and surrogate-to-return distribution shift must be corrected as distinct terms rather than absorbed into a single point estimate, with the propensity and restoration-error quantities serving as explicit, auditable diagnostics of when the correction is trustworthy.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | Long-horizon agentic tasks with sparse outcome reward | Matches the claimed credit-assignment regime |
| Primary metric | Held-out success rate at matched training accuracy | Measures credit quality beyond fitting |
| Baseline | GRPO | Trajectory-level advantage; no action-specific credit |
| Baseline | FocalRL | Same local-repair backbone; no DR or calibration |
| Baseline | VinePPO | Monte Carlo value estimates; no shift correction |
| Ablation-of-ours | DR-Focal without IPW correction | Isolates the doubly robust residual term |
| Ablation-of-ours | DR-Focal without restoration-error penalty | Isolates the restoration nuisance term |
| Ablation-of-ours | DR-Focal without calibration map | Isolates the monotone calibration term |
| Diagnostic | ESS and clipped-fraction of IPW weights on error set | Tests the load-bearing propensity assumption |
| Diagnostic | $\delta_t$ vs. actual return error scatter | Tests the state-distance-as-restoration-error assumption |

### Why this setup validates the claim

The central claim is that a doubly robust residual correction plus a monotone calibration map yields better action-specific credit than either trajectory-level advantage (GRPO) or local rubric repair alone (FocalRL), and that this improvement is not merely the benefit of Monte Carlo value estimation (VinePPO). The sparse-outcome long-horizon setting is the right dataset because it is precisely where trajectory-level advantages are uninformative: many actions share one outcome, so GRPO cannot distinguish consequential errors from harmless steps. FocalRL is the critical baseline because it shares our restoration and local-sampling backbone; any gain over it must come from the correction and calibration, not from local rollouts per se. VinePPO tests whether our advantage comes simply from better value estimation rather than distribution-shift correction. The ablation without IPW isolates the residual term's contribution; the ablation without the restoration-error penalty isolates the nuisance term; the ablation without the calibration map isolates the monotone calibration term. Held-out success at matched training accuracy is the right metric because it detects genuine credit quality: a method can fit training returns while assigning credit to the wrong actions, and that pathology shows up as worse generalization per unit of training performance, not as a training-loss difference. The two diagnostics directly test the load-bearing assumptions: ESS and clipped fraction of the IPW weights on the error set test whether the behavior-policy propensity is valid on the locator-selected error actions (the assumption that $w_t$ reweights the local distribution onto the full-trajectory distribution), and the $\delta_t$ vs. actual return error scatter tests whether state distance is a monotone proxy for restoration-induced return error.

### Expected outcome and causal chain

**vs. GRPO** — On a case where a long trajectory fails after one consequential early error followed by many harmless steps, GRPO produces an identical trajectory-level advantage for the error action and the harmless actions because it assigns one outcome signal to the whole trajectory. Our method instead isolates the error action via the locator, restores its state, and assigns it a calibrated negative advantage through the residual correction, while harmless actions receive near-zero credit. We expect a noticeable gap on long failed trajectories with a small number of critical errors, with near-parity on short or easily solved trajectories.

**vs. FocalRL** — On a case where the locator's rubric-scored local continuations are systematically more optimistic than full-trajectory outcomes, FocalRL produces inflated credit for the repaired action because its local surrogate is never corrected against the outcome distribution. Our method instead subtracts the propensity-weighted residual between full-trajectory outcome and local surrogate, pulling the action's advantage back toward the true return. We expect FocalRL to over-credit repaired actions and our method to show higher held-out success specifically on error states where local and full-trajectory scores diverge most.

**vs. VinePPO** — On a case where local Monte Carlo estimates are computed under the current policy but compared against logged full-trajectory outcomes from a shifted behavior policy, VinePPO produces biased value estimates because it never corrects the distribution shift between local rollouts and full trajectories. Our method instead reweights the outcome residual by the inverse propensity of the restored action, removing first-order shift bias while keeping variance bounded through the residual form. We expect our gain to concentrate on error states with low behavior propensity, where VinePPO's estimates are most biased.

**vs. DR-Focal without IPW correction** — On a case where the locator selects error actions that are off-policy relative to the logged behavior policy, the ablated method uses the local surrogate $C_{\text{loc}}(t)$ without the residual correction, so its advantage retains the surrogate-to-return distribution mismatch. We expect the full method to outperform the ablation specifically on error states with low behavior propensity, and the two to match on error states with high propensity where the shift is small.

**vs. DR-Focal without restoration-error penalty** — On a case where state restoration is noisy ($\delta_t$ large), the ablated method assigns full credit to the restored-state surrogate without down-weighting, so restoration noise enters the advantage uncorrected. We expect the full method to outperform the ablation specifically on error states with high $\delta_t$, and the two to match on error states with low $\delta_t$.

**vs. DR-Focal without calibration map** — On a case where the surrogate credit $C_{\text{loc}}(t)$ is systematically miscalibrated in scale relative to true return, the ablated method uses $A_{\text{DR}}(t)$ directly without the monotone map $g_\phi$, so the policy gradient is weighted by an uncalibrated advantage. We expect the full method to outperform the ablation specifically on error states where the calibration residual $g_\phi(C_{\text{loc}}(t)) - y_t$ is largest, and the two to match where the surrogate is already calibrated.

### What would falsify this idea

If the gain over FocalRL is uniform across all error states rather than concentrated on states where local and full-trajectory scores diverge, or if the ablated method without IPW correction matches the full method, then the doubly robust correction is not doing the claimed work and the central claim is wrong. Additionally, if the overlap diagnostic shows ESS below $\text{ess\_min}=50$ or clipped fraction above 0.10 on the error set while the full method still shows a gain, then the gain cannot be attributed to valid propensity reweighting and the load-bearing assumption is falsified.

## References

1. Focal Credit Assignment for Ultra Long-Horizon Agentic Reinforcement Learning
