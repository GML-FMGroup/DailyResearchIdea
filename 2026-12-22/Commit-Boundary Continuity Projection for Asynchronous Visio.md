# Commit-Boundary Continuity Projection for Asynchronous Vision-Language Robot Manipulation

## Motivation

Asynchronous vision-language-action loops such as AsyncRUA in Keep Moving, Robot overlap speculative command decoding with execution, but when a forecast command is superseded by a revised command the commit boundary is unconstrained: the revised end-effector command can differ arbitrarily from the command already in progress, producing a velocity jump and jerk spike that the asynchronous loop never enforces against. Existing smoothness evaluations measure this post hoc rather than making continuity a property of the loop, so the structural gap is that the transition surface where forecast and revised commands meet has no invariant, even though that surface is exactly where speculative execution and closed-loop correction are coupled.

## Key Insight

A commit boundary is a single point where two admissible command streams meet, so projecting the revised command onto the set of trajectories that are velocity- and jerk-continuous with the command already executing converts smoothness from a post-hoc outcome metric into a feasibility constraint that any supersession must satisfy before execution.

## Method

**What it is.** Commit-Boundary Continuity Projection (CBCP) is a boundary controller that sits between an asynchronous vision-language-action loop and the robot's low-level controller. Its inputs are the currently executing end-effector command stream (the active speculative command and the controller's reference state at the commit instant), the revised command produced by the VLM when a new observation arrives, and a short horizon of the remaining forecast command. Its output is a single revised command sequence that is executed only after it has been projected onto the set of trajectories whose position, velocity, and jerk at the commit boundary match the active stream within tolerance.

**Load-bearing assumption (stated explicitly).** CBCP's invariant is enforced in the low-level controller's reference space, not in measured pose space. We assume that the commit-boundary state (x0, v0, a0) is a faithful estimate of the physically executing stream's instantaneous position, velocity, and acceleration, so that a quintic projection matching those derivatives produces a velocity- and jerk-continuous transition rather than a smooth-looking command that the controller re-discretizes into a discontinuity. This assumption is false if the commit instant falls inside the controller's interpolation/smoothing interval and backward finite differences of measured pose alias the true velocity. We therefore extract (x0, v0, a0) from the controller's internal reference at the commit instant when that reference is exposed, and otherwise from an identified controller model (below); if neither is available, the invariant is stated as a command-space constraint with a measured mapping to executed jerk.

**How it works.**

```pseudocode
# Called at every supersession event: a revised VLM command r arrives
# while speculative command s is executing.
CBCP(active_stream s, revised_command r, measured_state x, measured_vel v,
     horizon H=8, dt=0.02, v_tol=0.02, j_tol=0.5, w_jerk=0.3,
     controller_ref=None, controller_model=None):

  0. CONTROLLER-AWARE BOUNDARY MODEL (calibration, run once per controller/payload)
     # Identify the low-level controller's interpolation/smoothing kernel from
     # logged command-vs-executed trajectories (>=200 logged segments, 1 kHz
     # executed-pose logging, 50 Hz command logging).
     #   - Fit a linear time-invariant kernel K (FIR, order <= 8) mapping the
     #     command stream to executed EEF pose by least squares on the logs.
     #   - Estimate the kernel's effective smoothing horizon H_kernel (the lag at
     #     which the impulse response falls below 5% of peak).
     #   - Set H = max(8, ceil(2 * H_kernel / dt)) so the projection horizon
     #     exceeds the controller's smoothing kernel.
     #   - Set (v_tol, j_tol) from the controller's reference-space limits:
     #     v_tol = 0.02 * v_max_ref, j_tol = 0.5 * j_max_ref, where v_max_ref and
     #     j_max_ref are the 99th-percentile reference velocity and jerk observed
     #     in the calibration logs for the current payload/configuration.
     #   - Online, re-estimate j_max_ref from a rolling window of the last 200
     #     executed jerk samples and rescale j_tol if the estimate drifts >20%.

  1. BOUNDARY EXTRACTION
     # State of the stream that is already physically in progress.
     if controller_ref is not None:
         x0, v0, a0 = controller_ref[t_commit]        # controller's internal reference
     elif controller_model is not None:
         x0, v0, a0 = controller_model.reference_at(t_commit)  # from fitted kernel K
     else:
         x0   = x                                   # measured EEF pose at commit instant
         v0   = v                                   # measured EEF velocity at commit instant
         a0   = finite_diff(v, dt)                  # measured acceleration (backward diff)
         # Command-space mode: record the measured mapping from command jerk to
         # executed jerk from the calibration logs and report it alongside results.
     s_rem = s[t_commit : t_commit + H]   # remaining forecast commands

  2. CANDIDATE CONSTRUCTION
     # Revised stream: r followed by the forecast tail, re-timed to H steps.
     r_seq = resample(r, H, dt)
     # Blend weight profile: minimum-jerk quintic from 0 to 1 over H steps.
     beta  = quintic_min_jerk(H, dt)     # beta[0]=0, beta[H-1]=1, zero end derivs

  3. CONTINUITY PROJECTION (closed-form, per step k)
     # Project r_seq onto the affine set of trajectories consistent with
     # (x0, v0, a0) at k=0, minimizing weighted jerk energy.
     for k in 0..H-1:
         c_k = (1 - beta[k]) * s_rem[k] + beta[k] * r_seq[k]
     # Enforce boundary derivatives exactly at k=0 by solving the
     # 3x3 linear system for the quintic coefficients (x0, v0, a0 fixed).
     c = solve_quintic_boundary(c, x0, v0, a0, dt)
     # Jerk-aware correction: penalize discrete third difference above j_tol.
     for k in 1..H-2:
         j_k = (c[k+1] - 3*c[k] + 3*c[k-1] - c[k-2]) / dt**3
         if |j_k| > j_tol:
             c[k] += -w_jerk * sign(j_k) * (|j_k| - j_tol) * dt**3

  4. FEASIBILITY GATE
     # Accept projected stream only if boundary velocity and jerk are inside
     # tolerance; otherwise fall back to the active stream for one step.
     v_boundary = finite_diff(c[0], x0, dt)
     j_boundary = finite_diff(c[1], c[0], v0, dt)
     if |v_boundary - v0| <= v_tol and |j_boundary| <= j_tol:
         return c                       # commit projected stream
     else:
         return s_rem[0:1]              # hold active stream, retry next step
```

**Why this design.** We chose a closed-form quintic minimum-jerk projection over a learned boundary policy because the commit boundary is a low-dimensional constraint surface (position, velocity, acceleration at one instant) where an analytic projection is exact and introduces no training distribution to drift under distribution shift, accepting the cost that the smoother cannot exploit task semantics and must rely on the VLM's revised command for intent. We chose to project the revised command rather than to slow or pause the robot at supersession because pausing reintroduces exactly the idle control steps that AsyncRUA's speculative forecasting was designed to eliminate, accepting the cost that the first few projected steps may deviate from the VLM's raw revised command. We chose a hard feasibility gate with fallback to the active stream over always accepting the projection because an unbounded jerk correction could otherwise produce a command that is smooth but far from the revised intent, accepting the cost that some supersessions are deferred by one control step. We chose to extract the boundary state from the controller's reference (or an identified controller model) rather than from backward finite differences of measured pose because the invariant is only meaningful in the space the controller actually tracks, accepting the cost of a one-time calibration per controller and payload. This is not a variant of AsyncRUA's speculative forecasting: AsyncRUA overlaps decoding and execution and measures idle steps and episode time, whereas CBCP introduces an invariant on the supersession surface itself and is defined only at the commit boundary where AsyncRUA has no mechanism.

**Why it measures what we claim.** The boundary velocity residual |v_boundary - v0| measures commit-boundary velocity continuity because we assume the controller-reference state at the commit instant is a faithful estimate of the physical stream's instantaneous velocity; this assumption fails when the commit instant falls inside a controller interpolation interval and the reference is unavailable, so finite differences alias the true velocity, in which case the residual reflects sampling phase rather than a physical discontinuity. The boundary jerk j_boundary measures commit-boundary smoothness because we assume the discrete third difference over the projected horizon is a faithful proxy for the continuous jerk experienced by the robot; this assumption fails when the projection horizon H is shorter than the controller's smoothing kernel, in which case the metric reflects horizon truncation rather than executed jerk, which is why H is set to at least twice the calibrated kernel horizon. The feasibility-gate acceptance rate measures how often supersession can be committed without violating the invariant because we assume the tolerance pair (v_tol, j_tol) is set from the robot's actuator limits; this assumption fails when actuator limits vary with payload or configuration, in which case the acceptance rate reflects a mismatched tolerance rather than the intrinsic difficulty of the supersession, which is why tolerances are calibrated per payload and rescaled online from recent executed jerk.

## Contribution

(1) Commit-Boundary Continuity Projection (CBCP), a boundary controller that enforces velocity and jerk continuity as a feasibility constraint at the instant a speculative command is superseded by a revised vision-language command in an asynchronous manipulation loop. (2) A design principle that smoothness in speculative asynchronous robot control should be enforced at the commit boundary through an analytic minimum-jerk projection with a feasibility gate, rather than measured post hoc on episode trajectories. (3) An analysis of the trade-off between boundary continuity tolerance and commitment rate, characterizing when a supersession can be committed without violating actuator limits.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | AsyncRUA manipulation benchmarks (SimplerEnv, OVMM, plus the three benchmarks in Keep Moving, Robot) | Matches the supersession regime CBCP targets |
| Dataset (generalization) | CoT-VLA and TraceVLA asynchronous loops on SimplerEnv | Tests the invariant beyond AsyncRUA |
| Primary metric | Success rate at matched episode time | Isolates continuity gain from speed-accuracy tradeoff |
| Secondary metric | Boundary velocity residual and boundary jerk at supersession, logged at 1 kHz executed pose | Directly measures the invariant CBCP enforces |
| Secondary metric | Feasibility-gate acceptance rate | Measures how often supersession commits without deferral |
| Baseline | Synchronous VLM policy | Represents stop-and-settle behavior CBCP avoids |
| Baseline | AsyncRUA speculative forecasting | Tests whether CBCP adds beyond overlap-only design |
| Baseline | AsyncRUA with pause-at-supersession | Isolates projection versus simply pausing |
| Baseline | AsyncRUA with command-space-only projection (no controller-aware boundary model) | Isolates the controller-aware boundary extraction |
| Ablation-of-ours | CBCP without boundary projection | Tests whether quintic continuity projection is necessary |
| Ablation-of-ours | CBCP with H fixed at 8 and tolerances fixed at (0.02, 0.5) | Tests whether kernel-calibrated H and tolerances matter |

### Why this setup validates the claim

The design forms a falsifiable test because each baseline removes one ingredient of the central claim. The synchronous policy tests whether continuity at supersession matters at all; AsyncRUA tests whether overlapping decoding and execution is sufficient without a boundary invariant; the pause variant tests whether CBCP's projection adds value beyond simply avoiding idle steps at commit; the command-space-only baseline tests whether controller-aware boundary extraction changes executed continuity. The ablation removes the quintic projection while keeping the asynchronous loop and feasibility gate, so any gap between full CBCP and the ablation is attributable to the boundary projection itself rather than to timing or gating. Success rate at matched episode time is the right primary metric because CBCP's predicted effect is not raw speed but preserving task success while eliminating the settle-and-wait penalty; a metric that rewarded speed alone could be gamed by aggressive, unsafe commands, while success alone would miss the continuity claim. The 1 kHz executed-pose logging validates the finite-difference jerk proxy against true continuous jerk, and the controller-kernel calibration validates the boundary extraction assumption. Together, these choices make the predicted pattern—gains concentrated at supersession-heavy, perturbation-heavy moments—directly observable and falsifiable.

### Expected outcome and causal chain

**vs. Synchronous VLM policy** — On a case where the VLM revises its command mid-motion after a new observation, the synchronous baseline stops the end-effector, waits for inference, and restarts from near-zero velocity, producing idle control steps and lost episode time because it has no mechanism to keep the stream alive across supersession. Our method instead projects the revised command onto the boundary-consistent trajectory set, preserving position, velocity, and acceleration at the commit instant because the quintic projection enforces those derivatives exactly. We expect a clear success-rate advantage at matched episode time, concentrated on tasks with frequent mid-motion revisions, with parity on tasks where supersession rarely occurs.

**vs. AsyncRUA speculative forecasting** — On a case where the forecast command is executing and the VLM returns a substantially different revised command, AsyncRUA can switch streams at the commit instant without constraining the boundary, producing a velocity or jerk discontinuity that the low-level controller must absorb, because its mechanism overlaps decoding and execution but defines no invariant on the supersession surface. Our method instead solves the boundary-constrained quintic and gates acceptance on velocity and jerk tolerances, so the revised intent is blended in only through a smooth, feasible transition. We expect fewer boundary discontinuities and a measurable success-rate edge on perturbation-heavy subsets, while matching AsyncRUA on smooth, low-revision tasks.

**vs. AsyncRUA with pause-at-supersession** — On a case where supersession arrives during fast motion, the pause variant halts the end-effector to avoid the discontinuity, reintroducing the idle steps and settling delay that speculative forecasting was meant to remove, because pausing trades continuity for safety. Our method instead keeps the robot moving by projecting the revised command through a minimum-jerk blend that starts from the measured state, so continuity is preserved without a stop. We expect the pause variant to recover smoothness but lose episode time and success at matched time, while CBCP retains both, with the largest gap on tasks requiring sustained motion through frequent revisions.

**vs. AsyncRUA with command-space-only projection** — On a case where the commit instant falls inside the controller's interpolation interval, the command-space-only baseline extracts (x0, v0, a0) from backward finite differences of measured pose, so the projected stream matches aliased derivatives and the controller re-filters the boundary, because the invariant is enforced in the wrong space. Our method instead extracts the boundary state from the controller's reference or identified kernel model and sets H above the kernel horizon, so the enforced derivatives correspond to the stream the controller actually tracks. We expect the command-space-only baseline to show elevated executed jerk at the boundary and a smaller success gain, confirming that controller-aware boundary extraction is load-bearing.

**vs. CBCP without boundary projection** — On a case where the revised command arrives with a large velocity mismatch, the ablation blends the streams without enforcing boundary derivatives, so the first projected steps carry a jerk spike that the controller smooths or rejects, because it lacks the quintic boundary solve and jerk-aware correction. Our method instead fixes position, velocity, and acceleration at k=0 and penalizes third differences above tolerance, so the transition stays within actuator limits. We expect the ablation to show elevated boundary jerk and more gate rejections, translating into a smaller but nonzero success gain over AsyncRUA, confirming that the projection—not merely the asynchronous loop—drives the effect.

**vs. CBCP with fixed H and tolerances** — On a case where the controller's smoothing kernel is longer than 8 steps or the payload changes the actuator limits, the fixed-parameter variant either truncates the projection horizon or gates against mismatched tolerances, because it does not calibrate to the deployed controller. Our method instead sets H from the identified kernel and rescales tolerances from recent executed jerk, so the invariant remains meaningful across controllers and payloads. We expect the fixed-parameter variant to show higher gate rejection rates and lower success on payload-varied trials, confirming that calibration is necessary for the invariant to hold.

### What would falsify this idea

If CBCP's gain over AsyncRUA is uniform across all task subsets rather than concentrated on supersession-heavy and perturbation-heavy cases, or if the no-projection ablation matches full CBCP on boundary jerk and success, then the central claim that boundary continuity projection is the causal mechanism would be wrong. Likewise, if the feasibility gate rejects supersessions so often that CBCP degenerates to the pause variant, or if the command-space-only baseline matches full CBCP on executed jerk, the invariant would be impractical or the controller-aware boundary extraction would not be load-bearing.

## References

1. Keep Moving, Robot
