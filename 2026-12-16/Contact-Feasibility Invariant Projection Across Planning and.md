# Contact-Feasibility Invariant Projection Across Planning and Execution for Dexterous Manipulation

## Motivation

Existing physics-aware dexterous manipulation methods enforce contact feasibility only locally: DexGrasp Anything embeds physical constraints in grasp-pose sampling, and DexHandDiff adds dynamics-model guidance at planning time, but neither maintains a shared feasibility condition once poses are sequenced into multi-step contact-rich execution or handed from the motion-generation layer to the contact-execution layer. The root cause is structural: friction cones, normal-force limits, and penetration margins are coupled through object dynamics and contact mode switches, so a sequence of individually feasible poses can become infeasible after integration, and the System 1/System 0 interface described by the hierarchical survey has no certificate that this has not happened.

## Key Insight

A single differentiable contact-feasibility set shared by the planner and the executor, together with a per-step projection onto that set, makes feasibility a maintained invariant of the closed-loop trajectory rather than a property checked only at sampling time.

## Method

## Contact-Feasibility Invariant Projection (CFIP)

**(A) What it is.** CFIP is a constraint-projection layer that wraps a physics-aware grasp/pose generator and an interaction-aware diffusion planner and sits on the System 1/System 0 boundary. Its inputs are the planned action chunk (hand joint targets and object-relative goals) and the current estimated contact state (contact normals, per-finger normal forces, penetration depths, friction coefficients); its outputs are a projected action chunk and a per-step feasibility certificate (max constraint residual, active constraint set, recovery latency, and a model-relative calibration flag).

**(B) How it works.**

```pseudocode
# Feasibility set F is shared by planner and executor
# Load-bearing assumption (stated explicitly): the residuals R are computed through a
# differentiable contact model whose Jacobian J = dR/da is valid within a 5-step rollout
# and across contact-mode switches; when this assumption is violated (mode switch makes J
# stale), CFIP falls back to a conservative model-free clamp and flags the certificate as
# model-relative rather than physically certified.

def define_F(friction_mu, f_max, pen_margin, cone_angle):
    # per contact c: normal force f_n >= 0, tangential force f_t
    # friction cone: ||f_t|| <= friction_mu * f_n
    # force limit:    f_n <= f_max
    # penetration:    -pen_margin <= depth <= pen_margin
    return F

def detect_mode_switch(contact_state_prev, contact_state_curr, thresh=0.05):
    # contact onset/loss: |f_n_curr - f_n_prev| > thresh or contact set changes
    return bool(contact_set_changed or force_jump > thresh)

def CFIP_step(a_plan, contact_state, F, alpha=0.5, max_iter=8, eps=1e-3,
              trust_region=0.05, line_search_steps=4):
    a = a_plan
    mode_switch = detect_mode_switch(contact_state_prev, contact_state)
    if mode_switch:
        # freeze J at the pre-switch contact state; do not trust linearization
        J_valid = False
    else:
        J_valid = True
    for k in range(max_iter):
        # 1. forward-dynamics rollout of the action chunk (short horizon H=5)
        x_next = rollout(a, contact_state, H=5)
        # 2. evaluate all constraints at every step of the chunk
        r_friction = max(0, ||f_t|| - friction_mu * f_n)
        r_force    = max(0, f_n - f_max)
        r_pen      = max(0, |depth| - pen_margin)
        R = stack(r_friction, r_force, r_pen)
        if max(R) <= eps: break
        if not J_valid:
            # model-free conservative fallback: per-finger force/penetration clamp
            a = clamp_forces_and_penetration(a, F, margin=0.8)
            R = evaluate_residuals(rollout(a, contact_state, H=5), F)
            if max(R) <= eps: break
            continue
        # 3. project: damped Gauss-Newton step on the active constraint set
        J = jacobian(R, a)                     # differentiable contact model
        delta = -alpha * J^T (J J^T + lambda I)^{-1} R   # lambda=1e-3
        # trust-region / line-search acceptance on the TRUE rollout residual
        accepted = False
        for s in range(line_search_steps):
            a_try = a + (0.5**s) * delta
            if ||a_try - a|| > trust_region: continue
            R_try = evaluate_residuals(rollout(a_try, contact_state, H=5), F)
            if max(R_try) < max(R):
                a = a_try; R = R_try; accepted = True; break
        if not accepted:
            # fallback to conservative clamp when line search fails
            a = clamp_forces_and_penetration(a, F, margin=0.8)
            R = evaluate_residuals(rollout(a, contact_state, H=5), F)
            break
    cert = {max_residual: max(R), active_set: argwhere(R>eps), latency: k,
            model_relative: not J_valid, calibration_flag: mode_switch}
    return a, cert

def run_episode(planner, executor, F):
    state = reset()
    while not done(state):
        a_plan = planner(state)               # DexHandDiff-style diffusion plan
        a_proj, cert = CFIP_step(a_plan, contact_state(state), F)
        log(cert)
        state = executor(a_proj)              # System 0 contact execution
    return trajectory, cert_log
```

The projection is applied at two places: once to the full action chunk returned by the diffusion planner (so the plan itself lies in F), and once to each single executed step (so integration drift and model error are corrected before the executor applies torque). The friction cone is linearized with a 16-sided polyhedral approximation; penetration margin is 1 mm; force limit is the hand's rated per-finger normal force. The certificate is reported as a model-relative bound: a calibration step (see experiment) maps model residuals to simulator/real violation, and the `model_relative` flag is set whenever a mode switch invalidates the Jacobian.

**(C) Why this design.** We chose a shared, explicitly parameterized feasibility set over separate planner-side and executor-side checks because the failure mode named in the motivation is precisely a mismatch between the two layers, and a single set is the only object that can be certified at the boundary; the cost is that the set must be conservative enough to cover both layers' model error, which can shrink the feasible region and reject some aggressive plans. We chose damped Gauss-Newton projection over a learned feasibility classifier because the constraint residuals are differentiable through a contact model and a classifier would reintroduce the sampling-time-only guarantee we are trying to remove; the cost is sensitivity to contact-model accuracy. We chose to project action chunks rather than only single steps because chunk-level projection prevents the planner from repeatedly proposing infeasible sequences that the executor must repair, while per-step projection handles drift; the cost is roughly 8x the projection compute per planning cycle. This is not a variant of DexGrasp Anything or DexHandDiff: those methods enforce physics inside pose sampling or add a guidance term at planning time, whereas CFIP defines a maintained invariant and a projection operator that acts after planning and before execution, so a domain expert would describe it as a runtime feasibility layer, not as a better sampler or a better guidance function.

**(D) Why it measures what we claim.** The per-step maximum constraint residual `max(R)` operationalizes the motivation-level concept of maintained contact feasibility because the assumption that the differentiable contact model's residuals equal true physical violation holds when the contact model is calibrated to the simulator's contact parameters within a bounded error (measured in the calibration experiment); this assumption fails when contact mode switches (e.g., a finger losing and regaining contact within one step) make the Jacobian stale, in which case the residual reflects model error rather than true violation and the certificate is flagged `model_relative`. The active-set size operationalizes the concept of constraint tightness because the assumption that active constraints are the binding physical limits holds when the linearized cone approximation is tight; this assumption fails near the cone boundary, in which case the active set reflects linearization artifacts. Recovery latency (projection iterations to reach `max(R) <= eps`) operationalizes the concept of how far a plan is from feasibility because the assumption that Gauss-Newton convergence rate is monotone in initial violation holds for smooth residuals; this assumption fails at non-smooth contact transitions, in which case latency reflects solver conditioning rather than plan infeasibility. The `calibration_flag` operationalizes whether the certificate is physically meaningful because it is set exactly when the mode-switch detector fires; this assumption fails if the detector misses a switch, in which case the flag under-reports model-relative certificates.

## Contribution

(1) A contact-feasibility invariant and constraint-projection layer (CFIP) that is shared across the planning-to-execution boundary and projects both planned action chunks and executed steps onto a set defined by friction cones, normal-force limits, and penetration margins. (2) A design principle: feasibility must be maintained as a runtime invariant with a per-step certificate rather than checked only at grasp sampling or planning time, because sequential contact-rich execution and layer handoff are where local physics awareness breaks down. (3) A feasibility-certificate logging protocol (max residual, active set, recovery latency) that makes cross-layer contact consistency measurable over sequential tasks.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | VTDexManip contact-rich tasks | Vision-tactile dexterous tasks with contact state labels |
| Primary metric | Contact-feasibility violation rate | Directly measures maintained invariant, not task success |
| Calibration metric | Model-vs-simulator residual gap (mean, 95th percentile) | Quantifies the load-bearing calibration assumption |
| Baseline | DexHandDiff | Interaction-aware diffusion planner without runtime projection |
| Baseline | DexGrasp Anything | Physics-aware grasp generator without execution-time projection |
| Baseline | Unprojected VLM-scaffold RL | Trajectory-guided RL lacking boundary feasibility certificate |
| Baseline | Planner-only CFIP projection | Same projection applied only at planner level, isolating boundary contribution |
| Ablation-of-ours | CFIP chunk-only | Removes per-step drift correction, isolating executor-side repair |
| Ablation-of-ours | CFIP without mode-switch fallback | Removes conservative clamp, isolating Jacobian-staleness handling |

### Why this setup validates the claim

The central claim is that a shared feasibility set certified at the System 1/System 0 boundary removes the mismatch failure mode that planning-side physics or sampling-side physics cannot remove. VTDexManip is the right substrate because its tasks are contact-rich, its tactile signals provide contact evidence, and its benchmark separates pretraining from policy learning, so any gain cannot be attributed to extra demonstrations. The primary metric, contact-feasibility violation rate, is chosen over task success because success is confounded by planner quality and reward shaping, whereas violation rate directly operationalizes the invariant CFIP claims to maintain. The calibration metric is included because the load-bearing assumption is that the differentiable contact model's residuals equal true physical violation; we measure the gap between model residuals and simulator contact forces across contact-transition steps and report its distribution, so the certificate can be interpreted as a model-relative bound with a quantified calibration error rather than an unverified physical guarantee. DexHandDiff tests the sub-claim that planning-time guidance alone leaves execution drift; DexGrasp Anything tests that sampling-time physics alone leaves boundary mismatch; the unprojected VLM-scaffold baseline tests that reference trajectories without a runtime certificate do not maintain feasibility; the planner-only CFIP baseline tests that the boundary-specific projection, not projection per se, is doing the work. The chunk-only and no-fallback ablations isolate whether per-step projection and mode-switch handling are doing real work. Together these form a falsifiable test: if CFIP's mechanism is correct, violations should drop specifically on contact-transition and drift-heavy subsets, not uniformly, and the calibration gap should be bounded and reported.

### Expected outcome and causal chain

**vs. DexHandDiff** — On a case where the planner's diffusion guidance produces a ghost-state sequence, such as pen re-orientation where the object appears to rotate before finger contact is established, the baseline produces an action chunk whose contact forces violate the friction cone at the moment of first touch because its guidance term is sampled at planning time and never re-evaluated against the executed contact state. Our method instead projects the chunk and each executed step onto the shared set F because the damped Gauss-Newton step uses the current estimated contact normals and penetration depths, so we expect a pronounced violation-rate gap concentrated on contact-transition steps and near-parity on quasi-static steps. At mode switches the mode-switch detector flags the certificate as model-relative and the conservative clamp prevents the stale Jacobian from producing an unverified projection; we expect the calibration gap to be largest at these steps and report it explicitly.

**vs. DexGrasp Anything** — On a case where a grasp pose is physically valid at sampling time but the hand approaches with a slightly different contact normal, such as cabinet handle engagement, the baseline produces a pose that satisfies its physics-aware sampler yet yields tangential forces outside the friction cone once executed because no runtime projection exists between the generated pose and the torque command. Our method instead certifies and repairs the action at the boundary because F is shared by planner and executor and the residual is evaluated on the rollout, so we expect the baseline's violations to cluster at approach-and-engage phases while CFIP holds residuals low across the whole chunk.

**vs. Unprojected VLM-scaffold RL** — On a case where the VLM scaffold specifies a coarse trajectory for an articulated object but the low-level RL policy drifts during tracking, such as button pressing with a multi-fingered hand, the baseline produces tracking errors that manifest as penetration-margin violations and force-limit exceedances because the scaffold is a reference, not a maintained invariant. Our method instead applies per-step projection to correct integration drift before the executor applies torque because the certificate is recomputed each step, so we expect a noticeable gap on drift-heavy tasks and near-parity where the scaffold is already tight.

**vs. Planner-only CFIP projection** — On a case where the planner-level projection produces a feasible chunk but execution integration drift pushes the hand out of F, such as sustained contact during hammer striking, the baseline has no per-step repair and its violations reappear after the first executed step. Our method applies the same projection at each executed step, so we expect the gap to grow with episode length and to be concentrated on drift-heavy subsets, isolating the boundary-specific contribution from projection in general.

### What would falsify this idea

If the violation-rate gain is uniform across contact-transition, drift-heavy, and quasi-static subsets rather than concentrated where the predicted boundary-mismatch failure mode occurs, then the mechanism is not the shared feasibility set but a generic smoothing effect. Likewise, if the chunk-only ablation matches full CFIP on drift-heavy tasks, the per-step boundary projection claim is wrong; and if the model-vs-simulator calibration gap is large and unbounded at contact transitions, the certificate cannot be interpreted as a physical invariant.

## References

1. Hierarchical Policy Learning for Dexterous Manipulation: Status and Future
