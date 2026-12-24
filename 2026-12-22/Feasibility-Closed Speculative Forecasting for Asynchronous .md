# Feasibility-Closed Speculative Forecasting for Asynchronous Vision-Language Manipulation

## Motivation

Asynchronous vision-language-action execution, exemplified by AsyncRUA's Speculative Forecasting in Keep Moving, Robot, lets a robot begin executing a forecast end-effector command before the refreshed observation or full VLM inference is available. Structurally, the forecast action set is open: the method assumes the forecast command is executable and provides neither a state-conditioned validity predicate nor a repair map, so errors in dynamic scenes are discovered only after the robot has already moved. This is the same gap that action-chunk smoothing and flow-based generators leave open—they treat validity as a property of the learned action distribution rather than an explicit constraint that can be checked and closed under the current state.

## Key Insight

If the forecast action set is made closed under a state-conditioned feasible-region predicate by projecting every forecast command onto that region before execution, then asynchronous execution can preserve motion continuity without ever exposing the robot to an unverified command, because the projected command is by construction in the feasible set for the refreshed observation.

## Method

**What it is.** Feasibility-Closed Speculative Forecasting (FCSF) takes as input the current observation $o_t$, robot state $s_t$, language instruction $l$, the currently executing command $a_t$, and the VLM's forecast command $\hat{a}_{t+1}$ produced while $a_t$ executes. It outputs an executable command $a^*_{t+1}$ that is guaranteed to lie in the state-conditioned feasible end-effector region $\mathcal{F}(o_t, s_t, l)$, together with a closure flag and the projection distance used for diagnostics. The load-bearing assumption is stated explicitly: the signed-distance field built from the refreshed depth observation and robot state is treated as a faithful, timely, and conservative representation of the true state-conditioned feasible end-effector set, so that Euclidean nearest-point projection onto its zero sublevel set yields a command that is genuinely collision-free and reachable at execution time. This assumption is made operational by the depth-calibrated uncertainty margin and the convergence certificate below; when it fails (noisy or occluded depth, or non-convergent projection), the closure flag reflects sensor error or optimizer residual rather than true feasibility.

**How it works.**

```pseudocode
# Inputs: o_t (camera views), s_t (robot state), l (instruction),
#         a_t (executing command), a_hat (VLM forecast command)
# Hyperparameters: delta_max (max allowed projection distance, 0.02 m),
#                  k_retry (max re-forecasts, 2), eps (closure tolerance, 1e-3 m),
#                  margin (depth-calibrated clearance margin, per-pixel sigma propagated),
#                  n_iter (projected-gradient iterations, 20), step (fixed step size, 0.01)

1. F_t = FeasibleRegion(o_t, s_t, l)          # state-conditioned feasible EEF region
   # SDF built from refreshed depth; per-pixel depth variance sigma_p calibrated on 512
   # held-out depth frames against ground-truth collision/reachability labels; the SDF is
   # inflated by margin = 2 * sigma propagated to EEF clearance; unobserved/occluded
   # voxels are marked infeasible rather than free.
2. d = dist(a_hat, F_t)                       # unsigned distance to feasible set
3. if d <= delta_max:
4.     a_star = a_hat                       # forecast already feasible
5.     closed = True
6. else:
7.     a_star = Project(a_hat, F_t)          # nearest feasible command (Euclidean in EEF space)
8.     closed = (dist(a_star, F_t) <= eps) and (clearance(a_star) > margin)
   # closure check after projection: post-projection distance to the SDF zero set AND
   # verified clearance above the depth-calibrated margin
9.     # optional repair loop: request re-forecast conditioned on projection residual
10.    for i in 1..k_retry:
11.        if closed and d <= delta_max: break
12.        a_hat = VLM_forecast(o_t, s_t, l, residual=a_star - a_hat)
13.        a_star = Project(a_hat, F_t)
14.        d = dist(a_hat, F_t)
15.        closed = (dist(a_star, F_t) <= eps) and (clearance(a_star) > margin)
16. execute a_star while VLM processes next observation
17. return a_star, closed, d
```

FeasibleRegion is instantiated as a signed-distance field over the end-effector workspace built from the refreshed depth observation and robot state: collision-free against the observed scene, within joint/reach limits, and consistent with the language-referenced target region when the instruction names one. The SDF is inflated by a depth-calibrated uncertainty margin (per-pixel depth variance $\sigma_p$ calibrated on 512 held-out frames against ground-truth collision and reachability labels, propagated to EEF clearance as $\text{margin} = 2\sigma$), and unobserved/occluded voxels are treated as infeasible rather than free. Project is the Euclidean nearest-point projection onto the zero sublevel set of that field, computed by a short projected-gradient iteration (fixed step size 0.01, 20 iterations); the projection reports its residual and a conservative Lipschitz/step bound as a convergence certificate, and the region computation is budgeted and its latency measured so it can be subtracted from the continuity claim. The closure rule is the post-projection distance check in line 8 together with the verified clearance check (clearance > margin); a command is only released for execution when `closed` is true. If `closed` remains false after `k_retry`, the system falls back to the synchronous safe command (hold position) rather than executing an unverified forecast.

**Why this design.** We chose an explicit geometric feasible-region predicate over a learned validity classifier because the predicate can be evaluated on the refreshed observation before execution and yields a projection map, whereas a classifier gives only a scalar score with no repair direction—accepting the cost that the region must be constructed from depth and kinematics rather than learned end-to-end. We chose nearest-point projection over re-forecasting as the primary repair because projection is deterministic and cheap, accepting the cost that it may move the command away from the VLM's intended semantics when the forecast is far outside the region; the residual-conditioned re-forecast loop is a bounded secondary repair (k_retry=2) rather than the main mechanism. We chose a hard closure rule (release only when post-projection distance is below eps and clearance exceeds the calibrated margin) over a soft penalty because the asynchronous loop's safety argument depends on the executed command being in the feasible set by construction, accepting the cost of occasional hold-position fallbacks. Unlike AsyncRUA's Speculative Forecasting, which executes the forecast command directly and relies on the VLM's implicit accuracy, FCSF changes the action surface itself: the forecast is never the executed command—its projection is—so a domain expert would not describe this as a variant of AsyncRUA but as adding a state-conditioned closure operator to the asynchronous loop.

**Why it measures what we claim.** The projection distance $d = \text{dist}(\hat{a}, \mathcal{F}_t)$ measures forecast infeasibility under the refreshed observation because the signed-distance field is assumed to be a faithful geometric representation of the collision-free, reachable end-effector set; this assumption fails when depth is noisy or occluded, in which case $d$ reflects sensor error rather than true infeasibility. The closure flag measures state-conditioned validity of the released command because post-projection distance below eps together with clearance above the calibrated margin is assumed equivalent to membership in $\mathcal{F}_t$; this assumption fails when the projection iteration does not converge or the SDF is biased, in which case the flag reflects optimizer residual or sensor error rather than feasibility. The residual-conditioned re-forecast measures whether the VLM can be steered toward the feasible set because the residual is assumed to carry actionable semantic correction; this assumption fails when the forecast error is due to stale observation rather than command semantics, in which case the residual reflects observation lag. Motion continuity is measured by idle control steps and mean episode time, which measure reduced waiting only under the assumption that projection does not introduce its own latency; this fails when the region computation dominates the loop, in which case the metric reflects compute cost rather than continuity.

## Contribution

(1) A feasibility-closed speculative forecasting framework that couples an asynchronous VLM forecast loop to an explicit state-conditioned feasible-region predicate with a nearest-point projection and a hard closure rule, so every executed command is in the feasible set by construction. (2) A residual-conditioned re-forecast repair mechanism that uses the projection residual as a semantic correction signal to the VLM, together with a bounded fallback policy. (3) A design principle for asynchronous vision-language manipulation: validity must be a state-conditioned constraint with a repair map, not a property of the learned action distribution.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | SimplerEnv and OVMM manipulation benchmarks with depth and contact-rich scenes | Refreshed depth enables feasible-region construction |
| Primary metric | Success rate under perturbation and clutter | Detects feasibility failures directly |
| Baseline | AsyncRUA | Tests direct execution of unverified forecasts |
| Baseline | Synchronous VLM agent | Tests waiting and settling costs |
| Baseline | Re-forecast without projection | Tests projection versus semantic repair |
| Ablation-of-ours | FCSF without closure check | Isolates hard feasibility guarantee |
| Diagnostic | SDF false-positive/false-negative rate vs. ground-truth collision/reachability labels on 512 held-out frames | Validates the load-bearing SDF assumption |
| Diagnostic | Projection convergence rate and residual vs. Lipschitz/step bound | Validates the closure flag's equivalence to feasibility |
| Diagnostic | Semantic drift (task-relevant object displacement) caused by projection | Grounds the claim that projection preserves intent |
| Diagnostic | Region-computation and projection latency budget | Separates continuity gains from compute cost |

### Why this setup validates the claim

The central claim is that executing only a projected, state-conditioned feasible forecast preserves asynchronous motion benefits while preventing infeasible actions. The AsyncRUA baseline tests the first half: it executes the raw forecast, so any advantage of FCSF on collision-prone or reach-limited cases must come from feasibility closure rather than from speculation itself. The synchronous VLM baseline tests the second half: it is safe but slow, so FCSF must retain its success rate while recovering idle-step and episode-time reductions. The re-forecast-without-projection baseline isolates whether nearest-point projection adds value beyond asking the VLM again. The ablation without the closure check isolates the contribution of the hard release rule. Success rate under perturbation and clutter is the right primary metric because the predicted failure mode is infeasible execution, which should appear as task failure, not merely as slower motion; idle steps and episode time are secondary diagnostics of continuity. The diagnostic rows directly test the load-bearing assumption: the SDF false-positive/false-negative rate against ground-truth collision and reachability labels on 512 held-out frames measures whether the depth-derived SDF is a faithful representation, the projection convergence rate and residual against the Lipschitz/step bound measure whether the closure flag reflects feasibility rather than optimizer residual, semantic drift measures whether projection preserves intent, and the latency budget measures whether continuity gains survive region-computation cost.

### Expected outcome and causal chain

**vs. AsyncRUA** — On a case where the forecast points through an occluded obstacle or just beyond reach, AsyncRUA executes the raw command because it trusts the VLM's implicit accuracy, producing a collision, a stalled controller, or an aborted grasp. Our method computes the signed-distance field from refreshed depth, inflates it by the calibrated uncertainty margin, treats unobserved voxels as infeasible, and projects the forecast into the feasible set before release, so the same instance yields a collision-free reachable command. We expect a noticeable success-rate gap concentrated on cluttered and reach-boundary subsets, with near parity on open, uncluttered scenes.

**vs. Synchronous VLM agent** — On a case requiring several short end-effector motions, the synchronous baseline waits for each VLM decode and settles at every intermediate target, producing many idle control steps and long episode times even when the task succeeds. Our method executes the projected forecast while the VLM processes the next observation, so motion continues without the settle-and-wait cycle. We expect comparable success rates but a clear reduction in idle steps and mean episode time, with the largest time gains on multi-step tasks, after subtracting the measured region-computation and projection latency.

**vs. Re-forecast without projection** — On a case where the forecast is infeasible because of a stale observation, the re-forecast baseline repeatedly samples from the same stale context and can remain infeasible or drift semantically, producing unstable commands and occasional hold fallbacks. Our method projects directly onto the current feasible region, giving a deterministic repair that does not depend on the VLM correcting itself. We expect fewer fallbacks and higher success on stale-observation cases, while the residual-conditioned re-forecast remains a bounded secondary repair.

### What would falsify this idea

If FCSF's success-rate gain over AsyncRUA is uniform across all subsets rather than concentrated on collision-prone and reach-boundary cases, or if the no-closure ablation matches FCSF's success rate, then the claimed feasibility-closure mechanism is not what produces the effect. If the SDF false-positive rate against ground-truth labels is high or the projection convergence rate is low, the load-bearing assumption is unsupported; if FCSF also fails to reduce idle steps relative to the synchronous baseline after subtracting measured latency, the continuity claim is unsupported.

## References

1. Keep Moving, Robot
