# Invariant-Preserving Recursive Belief Refinement for Scene-Program World Models

## Motivation

World models in robotics (DreMa, EnerVerse, Mundo) reconstruct a latent scene state from context views or offline data, but they update that state open-loop or chunk-wise: after an action is executed and its outcome is observed, there is no mechanism that revises the latent scene program while keeping previously certified layout and contact invariants intact. Mundo's editable scene program is built by a vision-language agent and numerically fitted before execution, so an unexpected contact or slip during rollout cannot feed back into the program without either discarding the fitted structure or silently violating the geometric/physical constraints that made the proxy executable. The structural root cause is that the scene state is a one-shot fitted artifact rather than a state estimate closed under action-conditioned observation.

## Key Insight

A scene program is a constraint system, not a point estimate: if each observation update is projected onto the manifold of programs that still satisfy the previously certified layout and contact invariants, then belief refinement becomes a constrained recursive estimation problem whose correction is uniquely determined by the active constraint set rather than by an unconstrained re-fit.

## Method

**What it is.** SCIP (Scene-Constraint Invariant Projection) is a recursive filter over Mundo-style scene programs. Inputs: an initial scene program P0 (object layout, physical parameters, contact set, certified by Mundo's VLM-plus-numerical-fitting pipeline), a stream of (action a_t, observation o_t) pairs. Output: a refined program P_t at each step, plus a calibrated residual r_t and an active-constraint set A_t that together decide whether to accept, refine, or re-certify.

**How it works.**

```pseudocode
# P = (X, Theta, C): X object poses/layout, Theta physical params (mass, friction, restitution),
# C certified contact/geometric invariants. V(P) = invariant violation magnitude.
# Hyperparams: tau_accept=0.02 (accept residual), tau_reject=0.15 (re-certify trigger),
#              kappa=0.7 (invariant weight), n_proj=5 (projection iterations), sigma_obs=0.01
#              n_calib=20 (calibration steps for renderer bias), beta=0.9 (bias EMA decay)

P0, A0 = certify(program_from_context_views)      # inherited from Mundo's fitting
b_0 = 0                                           # renderer-bias estimate (per-pixel, proxy-frame space)
for t in 1..T:
    # 1. action-conditioned prediction through the executable program
    P_pred = execute(P_{t-1}, a_t)                # physics step: motion + contact
    # 2. raw observation residual in proxy-frame space
    r_raw = render(P_pred) - o_t                  # proxy frames vs observed frame
    # 3. renderer-bias calibration: subtract EMA of accepted-step residuals
    r_t = r_raw - b_{t-1}                         # calibrated residual used for thresholding
    # 4. constrained refinement: minimize calibrated residual subject to invariants in A_{t-1}
    P_t = argmin_P  ||render(P) - o_t - b_{t-1}||^2 / (2*sigma_obs^2) + kappa * V(P)
          s.t.      V(P) <= V(P_{t-1})            # invariant non-regression
          for n_proj iterations: project onto A_{t-1} constraints (layout, contact)
    # 5. invariant re-certification: check which constraints still hold under P_t
    A_t, violations = recheck_invariants(P_t)
    if ||r_t|| < tau_accept:
        accept P_t; A_t = A_{t-1}                  # no structural change
        b_t = beta * b_{t-1} + (1-beta) * r_raw    # update bias from accepted step
    elif ||r_t|| < tau_reject:
        accept P_t; A_t = A_t                      # local refinement, keep certs
        b_t = beta * b_{t-1} + (1-beta) * r_raw    # update bias from accepted step
    else:
        # structural surprise: re-open only the violated constraints, re-fit locally
        A_t = A_t \ violated; P_t = local_refit(P_t, violated)
        re-certify A_t against P_t
        b_t = b_{t-1}                              # do not update bias on rejected step
    P_{t-1} <- P_t
```

The filter has four coupled quantities: the calibrated residual r_t (what the world did that the program did not predict, after removing the estimated renderer bias), the invariant violation V(P) (how much the correction would break certified structure), the active-constraint set A_t (which invariants are load-bearing), and the renderer-bias estimate b_t (an exponential moving average of raw residuals from accepted steps, initialized to zero and updated only when a step is accepted). The projection step is a constrained least-squares solve over the differentiable program parameters, so the correction is pulled toward the constraint manifold rather than toward an unconstrained re-fit. The bias term b_t is estimated online from the first n_calib=20 accepted steps (or fewer if the episode ends sooner) and then held with EMA decay beta=0.9; it captures per-pixel appearance mismatch between the proxy renderer and the real camera under the current scene and lighting, so that appearance error cannot masquerade as structural surprise.

**Why this design.** We chose a constrained projection over Mundo's unconstrained re-fit because an unconstrained update can satisfy the new observation while silently moving objects through each other or breaking a contact that the policy depends on, accepting the cost that the projection may be infeasible when the true outcome genuinely violates an invariant. We chose invariant non-regression (V(P) <= V(P_{t-1})) over a soft penalty alone because a soft penalty can trade an invariant violation for a smaller pixel residual, accepting the cost that a genuinely wrong certification cannot be corrected without the explicit re-certify branch. We chose a three-way accept/refine/re-certify decision on the calibrated residual magnitude over a single always-refine loop because always-refining drifts the program under sensor noise, accepting the cost that two thresholds must be tuned per sensor regime. We chose local re-fitting of only the violated constraints over re-running Mundo's full VLM layout recovery because full recovery is expensive and discards correct structure, accepting the cost that a locally re-fitted program may be inconsistent with a constraint that was never checked. We chose an explicit online renderer-bias calibration term over thresholding the raw proxy-frame residual because the proxy renderer's appearance error is a first-order term (Mundo separates the coarse geometric proxy from appearance-bearing images; DreMa motivates its design by hallucination and unrealistic behaviors; EnerVerse needs a 4D Gaussian Splatting data engine to reduce the sim-to-real gap), accepting the cost that the bias estimate lags true appearance changes and must be re-estimated after a lighting shift. A domain expert would not describe this as 'Mundo plus a Kalman filter': a Kalman filter propagates a Gaussian over a fixed state space, whereas here the state space itself (which objects and contacts exist) changes via the re-certification branch, and the correction is a constrained projection onto a combinatorial constraint set, not a covariance-weighted linear update.

**Why this measures what we claim.** The calibrated residual r_t measures action-conditioned surprise because the proxy-frame difference between the executed program's prediction and the observation, after subtracting the EMA of accepted-step residuals, is nonzero exactly when the program's dynamics diverge from the world under that action; this assumption fails when the proxy renderer's appearance error is nonstationary (e.g., a lighting shift or a newly visible reflective surface) so that b_{t-1} no longer captures it, in which case r_t reflects rendering mismatch rather than dynamics error and the filter may enter the re-certify branch spuriously. The invariant violation V(P) measures preservation of certified scene structure because the constraint set encodes layout and contact facts that were numerically verified at certification time; this assumption fails when a certified constraint was itself wrong, in which case V(P) penalizes the correct correction and the re-certify branch is what recovers. The active-constraint set A_t measures which structural commitments are load-bearing for the current belief because constraints are dropped only when their violation is observed, not when they are merely uncertain; this assumption fails when a constraint is violated by an unobserved action, in which case A_t overstates the certified structure. The accept/refine/re-certify thresholds operationalize the claim that belief refinement is closed under action-conditioned observation because they force every observed outcome to either be absorbed into the program or to trigger structural revision, never to be ignored; this assumption fails when the observation is uninformative (occlusion), in which case the filter correctly falls back to prediction but the closure claim is vacuous for that step.

## Contribution

(1) SCIP, an invariant-preserving recursive filter that wraps an executable scene program in a constrained projection with an explicit invariant re-certification branch, making the latent scene state closed under action-conditioned observation. (2) A design principle: separating the correction magnitude (residual) from the structural revision decision (invariant violation) yields a filter whose state-space can grow and shrink, unlike fixed-state recursive estimators. (3) An analysis of when constrained projection is preferable to unconstrained re-fitting as a function of observation noise and constraint density, derived from controlled perturbation experiments on the proxy program.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | Mundo-style multi-view manipulation scenes with contact-rich interactions, plus a MuJoCo tabletop fixture with a differentiable renderer (pre-certified program set of 50 scenes, 10 rollouts each) | Provides certified programs plus observed rollouts to test refinement; the MuJoCo fixture isolates the projection-and-recertify claim from the full Mundo VLM pipeline |
| Primary metric | Action-conditioned rollout fidelity under held-out actions (mean squared error between predicted and observed object poses over a 10-step horizon) | Directly detects dynamics divergence the filter claims to fix |
| Secondary metric | Residual decomposition: fraction of ||r_t|| attributable to renderer appearance vs dynamics, estimated by rendering the ground-truth state through the same proxy | Validates that r_t isolates dynamics divergence |
| Baseline | Mundo unconstrained re-fit | Tests whether constraint projection beats free re-fitting |
| Baseline | DreMa digital-twin imitation pipeline | Tests whether online refinement beats static twin replay |
| Baseline | EnerVerse video-diffusion world model | Tests whether explicit programs beat implicit video prediction |
| Ablation-of-ours | SCIP without re-certification branch (always refine) | Isolates the structural-revision mechanism |
| Ablation-of-ours | SCIP without renderer-bias calibration (raw r_raw thresholding) | Isolates the calibration mechanism and tests the load-bearing assumption |

### Why this setup validates the claim

The central claim is that SCIP keeps a Mundo-style scene program faithful to the world under action by absorbing observation residuals through a constrained projection while revising structure only when residuals are large. The Mundo unconstrained re-fit baseline tests the projection sub-claim: if constraint projection is doing work, unconstrained re-fitting should satisfy residuals at the cost of breaking certified contacts and layout, showing up as worse rollout fidelity on contact-rich subsets. The DreMa and EnerVerse baselines test the broader claim that an explicitly certified, recursively refined program is a better world model than a static digital twin or an implicit video predictor; they should fail precisely on the instances where structure must be revised online. The ablation without re-certification isolates the structural-revision branch: without it, a genuinely wrong certification can never be corrected, so the ablation should degrade exactly on structural-surprise instances. The ablation without renderer-bias calibration tests the load-bearing assumption directly: if appearance error dominates the raw residual, this ablation should spuriously enter the re-certify branch and strip correct constraints, showing up as worse rollout fidelity on scenes with textured or reflective surfaces and lighting shifts. The residual decomposition metric provides a direct empirical check that the calibrated residual r_t is dominated by dynamics error rather than appearance error. Held-out action-conditioned rollout fidelity is the right metric because it measures the quantity the filter optimizes — the program's ability to predict consequences of actions it did not observe — rather than proxy appearance, which the renderer can inflate.

### Expected outcome and causal chain

**vs. Mundo unconstrained re-fit** — On a case where a robot nudges one object into another, breaking a previously certified non-penetration contact, the unconstrained re-fit lowers pixel residual by sliding the object through the neighbor because its objective has no constraint term. Our method instead projects the correction onto the certified contact manifold, keeping the neighbor fixed and attributing the residual to the pushed object's pose and friction, so we expect a clear gap on contact-rich rollouts with parity on free-space motion.

**vs. DreMa digital-twin imitation pipeline** — On a case where the real scene drifts from the twin (object mass differs, a support surface shifts), DreMa's static twin keeps predicting the original dynamics because it never updates from live observations. Our method instead absorbs the residual into physical parameters through the projection step, so we expect SCIP to retain rollout fidelity after drift while DreMa degrades monotonically with drift magnitude, with the gap concentrated in the post-drift segment.

**vs. EnerVerse video-diffusion world model** — On a case requiring exact 3D grounding of a contact (which face touches which), the video model produces plausible but physically inconsistent frames because its implicit scene state lacks certified contact structure. Our method instead executes an explicit program whose contact set is verified, so we expect SCIP to win on contact-precision rollouts while EnerVerse remains competitive on appearance-heavy free-space prediction.

**vs. SCIP without re-certification** — On a case where the initial certification is wrong (a constraint that never held), the always-refine ablation keeps penalizing the correct correction because it can never drop the bad constraint. Our method instead re-opens only the violated constraint and locally re-fits, so we expect the ablation to fail specifically on mis-certified instances while matching full SCIP elsewhere.

**vs. SCIP without renderer-bias calibration** — On a case with textured or reflective surfaces and a lighting shift, the raw residual r_raw is dominated by appearance error, so the uncalibrated ablation spuriously enters the re-certify branch and strips correct constraints. Our method instead subtracts the EMA bias b_t, so we expect the uncalibrated ablation to degrade on appearance-heavy scenes while full SCIP remains stable, and the residual decomposition to show that calibrated r_t is dominated by dynamics error.

### What would falsify this idea

If SCIP's gain over the unconstrained re-fit is uniform across all subsets rather than concentrated on contact-rich and post-drift instances where the predicted failure mode occurs, the constraint-projection mechanism is not the cause of any improvement. Likewise, if the re-certification ablation matches full SCIP on mis-certified scenes, the structural-revision claim is wrong. If the renderer-bias calibration ablation matches full SCIP on appearance-heavy scenes, the load-bearing assumption that r_t isolates dynamics divergence is false.

## References

1. Mundo: Towards Customizable World Models
