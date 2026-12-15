# Transfer-Closed Fail-to-Pass Verification for Procedural Robot Environments

## Motivation

Existing procedural-grounding systems such as PhysHow certify generated environments entirely inside simulation: the fail-to-pass predicate checks that the goal is unmet at rest and that a simulated closed-loop expert reaches it in sampled scenes, but it never observes the dynamics or sensor noise under which the resulting subgoal and safety-constraint policy will actually run. This structural gap means simulator diagnostics are treated as a sufficient proxy for physical procedure validity, so a policy that passes every simulated check can still fail on hardware because contact, friction, and sensing residuals shift the goal predicate across the rest boundary. The field's trajectory toward guide-to-environment generation therefore cannot certify any generated procedure without a verification predicate that couples simulation diagnostics to measured real-world calibration residuals.

## Key Insight

A generated procedure is transfer-closed exactly when its subgoal and safety-constraint policy satisfies a fail-to-pass predicate under a dynamics-and-noise perturbation set anchored to measured real-world calibration residuals, because that set is the smallest environment family consistent with the hardware's observed residual envelope and therefore makes simulation-only success insufficient for certification.

## Method

# TC-F2P: Transfer-Closed Fail-to-Pass verification harness
INPUT: guide g, simulator S, real-robot/hardware-in-the-loop rig R,
       calibration budget B_cal, acceptance budget B_acc, residual quantile q=0.95

PHASE 1 - SIMULATOR PROCEDURE (inherited from PhysHow)
  env <- coding_agent(g)                      # scene, subgoals+safety constraints, interaction rules
  repeat:
    diag <- S.diagnostics(env, n_scenes=256)
    env  <- coding_agent.revise(env, diag)
  until physio_fail_to_pass(env)               # goal unmet at rest AND closed-loop expert reaches goal

PHASE 2 - CALIBRATION RESIDUAL MEASUREMENT
  # Load-bearing assumption (stated explicitly): the empirical covariance of state,
  # contact/friction, and sensor residuals measured on R during nominal calibration
  # rollouts is treated as a stationary, multivariate-normal, and complete
  # characterization of the dynamics-and-noise perturbation family under which the
  # generated subgoal/safety policy must succeed. This assumption is what licenses
  # the 0.95 Mahalanobis ball as a certificate of transfer; it is tested in the
  # calibration-stability experiment (payload/wear drift, B_cal sweep).
  D_cal <- R.collect(B_cal rollouts, env, perturbations=nominal)
  for each rollout r in D_cal:
    rho_x(r)  <- ||x_R(r) - x_S(r)||_2                  # state residual
    rho_f(r)  <- ||f_R(r) - f_S(r)||_2                  # contact/friction residual
    rho_s(r)  <- ||s_R(r) - s_S(r)||_2                  # sensor-noise residual
  Sigma_cal <- empirical_covariance([rho_x, rho_f, rho_s])
  Delta_cal <- { delta : ||delta||_{Sigma_cal^{-1}} <= chi2_inv(q, df=3) }

PHASE 3 - TRANSFER-CLOSED PREDICATE
  for each delta in Delta_cal (sample 64, stratified by Mahalanobis radius):
    S_delta <- S.with_perturbation(delta)               # domain-randomized dynamics + sensor noise
    rest_ok  <- not goal_met(S_delta, policy=identity, scenes=64)
    expert_ok <- all(goal_met(S_delta, policy=closed_loop_expert, scenes=64))
    safety_ok <- all(safety_constraints_hold(S_delta, policy=closed_loop_expert))
  transfer_closed <- rest_ok AND expert_ok AND safety_ok

  if not transfer_closed:
    # residual-guided revision: attribute failure to the dominant residual axis
    axis <- argmax_k mean_failure_contribution(delta_k)
    env  <- coding_agent.revise(env, diagnostics=(axis, failing_scenes))
    goto PHASE 1

PHASE 4 - REAL-WORLD VALIDATION GATE
  D_acc <- R.collect(B_acc rollouts, env, perturbations=hardware_noise)
  real_f2p <- (goal_unmet_at_rest(D_acc)) AND (expert_reaches_goal(D_acc))
               AND (safety_constraints_hold(D_acc))
  accept env iff transfer_closed AND real_f2p
OUTPUT: certified env + subgoal/safety-constraint policy + residual envelope Sigma_cal

**What it is.** TC-F2P is a cross-domain verification harness that takes a guide-derived procedural environment and its subgoal/safety-constraint policy and returns a certification decision plus the calibrated residual envelope under which the certification holds. It extends PhysHow's simulation-only physical fail-to-pass check with a perturbation set anchored to measured hardware residuals and a bounded real-robot validation gate.

**Why this design.** We chose to anchor the perturbation set to an empirically measured residual covariance rather than to hand-specified domain randomization because unanchored randomization can be either too narrow (false certification) or too wide (rejecting valid procedures), accepting the cost that calibration rollouts must be collected per hardware platform. We chose a Mahalanobis-ball quantile (q=0.95) over a fixed box because the three residual axes are correlated through contact dynamics, accepting the cost of estimating a full covariance from a limited calibration budget. We chose to attribute transfer failures to the dominant residual axis and feed that attribution back into the coding agent's revision loop rather than retrying blindly, accepting the cost of an extra simulator pass per revision. We chose a bounded real-world gate (B_acc rollouts) as the final acceptance step rather than relying on the simulator predicate alone, accepting hardware cost in exchange for closing the sim-to-real loop; unlike PhysHow's purely simulated fail-to-pass check, or a generic domain-randomization wrapper, the certification decision here is a function of measured hardware residuals and is therefore not reproducible by any simulation-only verifier.

**Why it measures what we claim.** The Mahalanobis radius of each sampled perturbation delta measures the plausibility of a dynamics/noise condition under the hardware's observed residual envelope because the assumption that calibration residuals are stationary and multivariate-normal makes the chi-squared quantile an exact coverage statement; this assumption fails when hardware wear or payload changes shift the residual distribution, in which case the radius reflects a stale calibration rather than current transfer risk. The rest_ok predicate measures the non-triviality of the generated procedure because the assumption that a stationary policy cannot accidentally satisfy the goal makes goal-unmet-at-rest equivalent to requiring genuine action; this assumption fails when the goal predicate is loose enough to be satisfied by initial state, in which case rest_ok reflects predicate laxity rather than task difficulty. The expert_ok and safety_ok predicates measure transfer-closed solvability because the assumption that the closed-loop expert is a sufficient proxy for any competent policy makes expert success equivalent to policy-certifiable solvability; this assumption fails when the expert exploits simulator-specific dynamics not present under delta, in which case the predicate reflects expert robustness rather than general policy transferability. The real_f2p gate measures physical validity because the assumption that the bounded acceptance rollouts sample the hardware noise distribution representatively makes empirical success equivalent to certified real-world fail-to-pass; this assumption fails when B_acc is too small to cover rare contact modes, in which case the gate reflects a favorable sample rather than physical validity.

## Contribution

(1) A transfer-closed fail-to-pass verification harness (TC-F2P) that couples simulator diagnostics with a Mahalanobis-calibrated real-world residual envelope and a bounded hardware validation gate, producing a certification decision that simulation-only checks cannot make. (2) A residual-axis attribution mechanism that routes transfer failures back into the coding agent's revision loop, turning the calibration residual into an actionable revision signal rather than a post-hoc rejection. (3) A certified-environment dataset and residual-envelope protocol that records, for each accepted procedure, the hardware residual covariance under which its fail-to-pass predicate was verified.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | PhysHow-Studio guides + hardware residual logs | Instruction-derived procedures paired with measured platform residuals |
| Primary metric | Certified transfer-closed success rate | Measures validity of certified envelopes, not raw policy score |
| Baseline | PhysHow simulation-only fail-to-pass | Tests whether simulation-only certification suffices |
| Baseline | Unanchored domain randomization wrapper | Tests whether measured residual anchoring matters |
| Baseline | No real-world acceptance gate | Tests whether bounded hardware gate closes loop |
| Ablation-of-ours | Fixed box perturbation, no Mahalanobis calibration | Isolates covariance-anchored envelope contribution |
| Ablation-of-ours | Calibration-stability sweep (payload/wear drift, B_cal ∈ {64, 128, 256, 512, 1024}) | Tests the stationarity assumption behind Sigma_cal |
| Ablation-of-ours | Expert-sufficiency check (expert vs. held-out competent policy under delta) | Tests the expert_ok assumption |

### Why this setup validates the claim

The central claim is that certification of a guide-derived procedural environment should be a function of measured hardware residuals, not simulation-only plausibility. PhysHow's simulation-only fail-to-pass baseline tests the sub-claim that simulation validation alone is insufficient: if it certifies environments that later fail on hardware, the need for transfer closure is demonstrated. The unanchored domain-randomization baseline tests whether the residual anchoring itself matters, since it can be simultaneously too narrow and too wide. The no-real-world-gate baseline tests whether the bounded hardware acceptance step adds information beyond the simulator predicate. The fixed-box ablation isolates whether the Mahalanobis covariance structure, rather than perturbation magnitude alone, drives the effect. The calibration-stability sweep directly probes the load-bearing assumption that Sigma_cal is stationary: by re-measuring residuals after payload changes and simulated wear and reporting false-certification rate as a function of B_cal, it shows whether the 0.95 Mahalanobis ball remains a valid certificate or becomes a stale one. The expert-sufficiency check probes the assumption that the closed-loop expert is a sufficient proxy for any competent policy by comparing expert success under delta against a held-out competent policy. Certified transfer-closed success rate is the right primary metric because it counts only environments that pass both the transfer-closed predicate and the real-world gate, directly operationalizing the claim; raw policy success would conflate environment validity with policy quality. Together these form a falsifiable test: if all baselines match our certified rate, the residual-anchored harness adds nothing.

### Expected outcome and causal chain

**vs. PhysHow simulation-only fail-to-pass** — On a case where a guide-derived environment passes simulation fail-to-pass but the hardware exhibits contact-friction residuals outside the simulator's nominal dynamics, the baseline certifies the environment because its predicate never queries measured hardware residuals. Our method instead samples perturbations from the calibrated Mahalanobis ball and revises the environment when the dominant residual axis breaks expert solvability, so we expect a noticeable gap on contact-heavy procedures but near-parity on quasi-static pick-and-place subsets where simulation and hardware residuals are small.

**vs. Unanchored domain randomization wrapper** — On a case where hand-specified randomization is either too narrow to cover a rare contact mode or too wide to admit any valid procedure, the baseline produces false certification or excessive rejection because its perturbation set is not tied to observed hardware residuals. Our method instead anchors the perturbation set to the empirical residual covariance and its 0.95 quantile, so we expect higher certified success on procedures with correlated contact-friction and sensor-noise residuals, with the gap concentrated where the residual axes are strongly correlated rather than uniform across all tasks.

**vs. No real-world acceptance gate** — On a case where the simulator predicate passes under sampled perturbations but the hardware's rare contact modes fall outside the sampled envelope, the baseline accepts the environment because it never executes bounded hardware rollouts. Our method instead requires the real fail-to-pass gate before acceptance, so we expect fewer certified-but-physically-invalid environments and a modest reduction in accepted count, with the improvement concentrated on procedures whose failure modes are rare under simulation but reachable on hardware.

**vs. Fixed box perturbation ablation** — On a case where the three residual axes are strongly correlated through contact dynamics, the fixed-box ablation samples perturbations that are individually plausible but jointly outside the observed residual envelope, so it either over-rejects valid procedures or under-covers correlated failure modes. Our method instead uses the full empirical covariance, so we expect the gap to grow with the empirical correlation strength and to vanish when residuals are near-isotropic.

**vs. Calibration-stability sweep** — On a case where payload changes or hardware wear shift the residual distribution, the stationarity assumption behind Sigma_cal fails and the 0.95 Mahalanobis ball becomes a stale certificate. We expect false-certification rate to rise with drift magnitude and to fall as B_cal increases from 64 to 1024, with the largest sensitivity at small B_cal where the covariance estimate is noisy.

**vs. Expert-sufficiency check** — On a case where the closed-loop expert exploits simulator-specific dynamics not present under delta, expert_ok overstates transfer-closed solvability. We expect a held-out competent policy to fail on a non-trivial fraction of environments that the expert passes, with the gap concentrated on procedures whose contact modes are underrepresented in the expert's training distribution.

### What would falsify this idea

If our certified transfer-closed success rate is uniform across subsets rather than concentrated on contact-heavy and correlated-residual procedures where the predicted failure modes occur, or if the fixed-box ablation matches our Mahalanobis-anchored variant, then the central claim that measured residual covariance drives certification is wrong. Likewise, if the simulation-only baseline matches our rate on hardware, the transfer-closure mechanism adds no value; and if the calibration-stability sweep shows false-certification rate is insensitive to payload/wear drift and B_cal, the stationarity assumption behind Sigma_cal is not load-bearing in practice.

## References

1. PhysHow: Grounding Procedural Knowledge into Physical Experience
