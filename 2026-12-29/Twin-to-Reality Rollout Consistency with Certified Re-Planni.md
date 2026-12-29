# Twin-to-Reality Rollout Consistency with Certified Re-Planning for Code-Guided World Action Models

## Motivation

Coding-WAM-style pipelines validate a plan only inside the physics twin and then hand the rendered twin video to a closed-loop world action model, so the twin's predicted rollout and the live observations are never compared under a stated consistency condition. Because the twin is reconstructed from a single RGB-D image and the WAM follows the twin video with live observations, reconstruction error, contact-model error, and embodiment mismatch can accumulate silently while the policy keeps following a plan that no longer describes reality; the abstract of Code2World2Action describes no trigger that would halt following and re-invoke the coding agent when twin and reality diverge.

## Key Insight

Twin-to-reality divergence can be certified at run time by propagating a per-frame RGB-D reconstruction error into a simulation-based uncertainty envelope over the rendered twin rollout, so the WAM's following is licensed only while the live observation lies inside an envelope that the twin itself predicts, and a violation is a structural signal that the twin's code plan is invalid rather than a heuristic confidence score.

## Method

### What it is
**TwinCert** augments a Coding-WAM pipeline with a certified twin-to-reality consistency invariant and an explicit re-planning trigger. Inputs are the RGB-D observation stream, the coding agent's program and physics twin, the rendered twin video, and the WAM policy; outputs are a per-step follow/halt decision and, on halt, a revised program and re-rendered twin video.

### How it works
```pseudocode
# Phase 1: build twin and code plan (inherited from Coding-WAM)
program, twin = coding_agent(instruction, rgbd_0)
rollout = twin.simulate(program)                 # robot-viewpoint rollout
# Phase 2: certify the twin rollout envelope
#   Stated assumption A: the per-frame halo is a conservative bound on true
#   twin-to-reality rendering error, so d_t > 1 certifies plan invalidity
#   rather than unmodeled geometry or WAM tracking error.
for t in rollout.steps:
    sigma_t = twin.propagate_reconstruction_error(
        rgbd_0, depth_noise=0.01, pose_noise=0.005)   # per-frame state uncertainty
    halo_t  = render_uncertainty_halo(twin, rollout[t], sigma_t, k=3)
# Phase 2b: calibrate the halo against held-out known-valid rollouts
#   (K=512 known-valid twin rollouts, residuals collected offline)
#   q_hat = quantile_{1-alpha}( {d_t / halo_t} over calibration set ), alpha=0.05
#   halo_t <- q_hat * halo_t   # conformal-style rescaling of the noise-propagated halo
# Phase 3: closed-loop execution with invariant check
for t in live_steps:
    obs_t = observe_rgbd()
    d_t   = twin_observation_residual(obs_t, rollout[t], halo_t)
    #   Separability check: compare twin's predicted next observation under the
    #   executed action against the observation actually reached, so a violation
    #   is attributable to the plan rather than to WAM tracking error.
    d_t_plan = twin_observation_residual(obs_t, twin.predict_next(rollout[t], action_{t-1}), halo_t)
    if d_t > 1.0 and d_t_plan > 1.0:              # outside certified halo
        halt_wam()
        program = coding_agent.revise(program, obs_t, d_t)
        rollout = twin.simulate(program)
        recompute halo_t and reset t
    else:
        action_t = wam.follow(rollout[t], obs_t)
        execute(action_t)
```

### Why this design
We chose a per-frame uncertainty halo propagated from the RGB-D reconstruction error over a fixed scalar residual threshold because the twin's own geometry supplies the scale against which divergence should be judged, accepting the cost that the halo is conservative and may trigger re-planning earlier than necessary. We chose to halt and re-invoke the coding agent rather than to blend or re-weight the twin video because the twin video is a plan artifact, not a control prior, and blending would hide the very inconsistency the invariant is meant to expose; the cost is a re-planning latency spike. We chose to compare live observations to the rendered twin rollout in the robot's viewpoint rather than to compare actions, because action-space comparison would require the WAM's internal state and would conflate policy error with twin error; the cost is that the residual is defined in observation space and must be registered to the twin's camera model. This is not a variant of Coding-WAM: Coding-WAM renders a twin video and follows it, whereas TwinCert makes the twin's own uncertainty the license for following and treats any violation as evidence that the program, not the policy, must change. We make the load-bearing assumption explicit: the halo is treated as a conservative bound on true twin-to-reality rendering error, and we calibrate it on held-out known-valid rollouts (K=512, alpha=0.05) so the threshold is a calibrated false-alarm-controlled test rather than an uncalibrated constant; the cost is that calibration must be re-run when the twin or camera model changes.

### Why it measures what we claim
The per-frame residual `d_t` measures twin-to-reality consistency because the assumption that the twin's propagated reconstruction error bounds the true rendering error at frame `t` makes `d_t > 1` equivalent to the live observation falling outside the twin's certified envelope; this assumption fails when the RGB-D image misses a contact-relevant surface (e.g., a transparent or occluded object), in which case `d_t` reflects unmodeled geometry rather than plan invalidity. The halo width `sigma_t` measures twin fidelity because the assumption that depth and pose noise propagate linearly through the twin's renderer makes `sigma_t` a conservative bound on rendering error; this assumption fails under large viewpoint changes or non-rigid contact, in which case `sigma_t` understates the true envelope and the trigger fires late. The halt-and-revise decision measures plan validity because the assumption that a violation of the certified envelope implies the code plan's simulated rollout no longer matches reality makes a halt equivalent to a plan-invalidity certificate; this assumption fails when the WAM's own tracking error causes the residual, in which case the trigger reflects policy error rather than plan error. The separability check `d_t_plan` measures plan error separately from policy error because the assumption that the twin's predicted next observation under the executed action isolates plan error from WAM tracking error makes a joint violation attributable to the plan; this assumption fails when the WAM's tracking error dominates, in which case `d_t_plan` reflects policy error rather than plan invalidity.

## Contribution

(1) TwinCert, a consistency invariant and re-planning trigger that propagates RGB-D reconstruction uncertainty into a certified envelope over a rendered twin rollout and halts WAM following when live observations leave that envelope. (2) A design principle that the twin's own uncertainty, rather than a learned confidence score, licenses closed-loop following of a code-guided world action model. (3) An evaluation protocol that separates twin-error-induced divergence from policy-error-induced divergence by logging the residual against the halo width at every step.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Manipulation tasks with viewpoint and contact shifts | Exercises twin-to-reality mismatch triggers |
| Primary metric | Task success rate under matched rollout budget | Detects whether halting improves, not just delays |
| Secondary metric | Empirical coverage of the calibrated halo on held-out known-valid rollouts (K=512, alpha=0.05) | Verifies the halo is a calibrated bound, not a heuristic |
| Baseline | Coding-WAM | Tests value of certified halo over plain twin following |
| Baseline | ReViWo | Tests view-invariant world model without explicit halting |
| Baseline | HAMSTER | Tests hierarchical action model without twin certification |
| Ablation-of-ours | TwinCert without halt-and-revise | Isolates the re-planning trigger from halo computation |
| Ablation-of-ours | TwinCert with uncalibrated fixed halo (no conformal rescaling) | Isolates calibration from the halo mechanism |
| Ablation-of-ours | TwinCert with controlled policy-noise injection | Tests separability of twin error from WAM tracking error |

### Why this setup validates the claim

The design is falsifiable because each baseline removes one piece of the claimed mechanism. Coding-WAM follows a rendered twin video without any certified envelope, so it tests whether the halo and halt trigger add anything beyond the inherited pipeline. ReViWo tests whether a view-invariant world model can absorb the viewpoint disturbances that TwinCert instead treats as violations, and HAMSTER tests whether hierarchical action prediction can generalize without an explicit twin-consistency certificate. The ablation, TwinCert without halt-and-revise, isolates the re-planning trigger: if the halo alone drives gains, the ablation should match the full method; if the trigger is doing the work, the ablation should degrade specifically on the mismatch subsets. The uncalibrated-halo ablation tests whether the conformal rescaling (q_hat from K=512 known-valid rollouts, alpha=0.05) is doing work beyond the raw noise-propagated halo. The policy-noise injection ablation tests the separability assumption: if injecting controlled WAM tracking noise causes the trigger to fire on valid plans, the residual conflates policy error with plan error. Task success rate is the right primary metric because the central claim is that halting and revising the program converts twin-to-reality divergence into recovered task completion, not merely into earlier stopping; a stop-only metric would reward a method that halts constantly. Matching the rollout budget across methods prevents the comparison from being confounded by extra simulation or re-planning compute.

### Expected outcome and causal chain

**vs. Coding-WAM** — On a case where the initial RGB-D reconstruction misses a contact-relevant surface, Coding-WAM follows the rendered twin video past the point where the live scene diverges, because it has no certified envelope and treats the twin video as authoritative. Our method instead computes the per-frame halo from propagated reconstruction error, calibrates it on held-out known-valid rollouts, and halts when the live residual exceeds it, then revises the program and re-renders. We expect a noticeable success gap concentrated on contact- and occlusion-shift subsets, with near parity on clean scenes where the twin is accurate.

**vs. ReViWo** — On a case where the camera viewpoint shifts mid-manipulation, ReViWo relies on its view-invariant representation to keep the policy stable, but it has no mechanism to declare the underlying plan invalid when the twin's geometry no longer matches. Our method treats the residual against the certified halo as evidence that the program must change rather than the representation. We expect TwinCert to outperform ReViWo specifically on novel-viewpoint and camera-shaking subsets, while ReViWo may remain competitive on tasks where viewpoint is stable and its representation suffices.

**vs. HAMSTER** — On a case where an off-domain high-level 2D path is plausible but the low-level 3D policy cannot realize it in the current layout, HAMSTER produces a confident but infeasible trajectory because its hierarchical split has no twin-based verification of the plan. Our method instead checks the simulated rollout against the live observation halo and re-invokes the coding agent when the plan is invalidated. We expect a success gap on layout- and embodiment-shift subsets, with parity on in-distribution tasks where the hierarchical prior is already accurate.

### What would falsify this idea

If TwinCert's gain over Coding-WAM is uniform across clean and mismatch subsets rather than concentrated where twin-to-reality divergence is predicted, the halo-and-halt mechanism is not doing the claimed work. Likewise, if the no-halt ablation matches the full method on those mismatch subsets, or if the uncalibrated-halo ablation matches the calibrated method, the re-planning trigger or calibration is not the causal driver and the central claim is wrong.

## References

1. Code2World2Action: Code-Guided World Action Models
