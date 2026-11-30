# Closed-Loop Reachability Certification for Execution-Grounded Humanoid Motion Generation

## Motivation

Across the humanoid-learning lineage, every method that grounds generated whole-body motion in an execution-verified action space — ALV's tracker-verified action space and flow policy being the clearest instance — treats physical executability as a property of the training distribution rather than as a runtime invariant, so compositional closure under instruction switching, perturbation, and long-horizon drift is assumed but never enforced. The same residual gap recurs in KungfuBot (adaptive tracking tolerance, no runtime feasibility gate), BumbleBee (expert-generalist distillation, no per-motion certificate), and FB-CPR (zero-shot behavioral foundation model, no execution guarantee). The structural root cause is that tracker-verified motion supplies an empirical support set but no decision procedure that can be evaluated on an out-of-support generated trajectory before the robot executes it, so drift is only observable after the fact.

## Key Insight

Executability is made a runtime invariant, not a distributional hope, because a reachability critic trained only on tracker-verified motion and adversarially inflated on its own boundary yields a scalar certificate whose violation is a sufficient condition for tracker infeasibility, converting ALV's open-loop generative grounding into a closed-loop regime that reconditions the flow policy exactly when the certificate fails.

## Method

**A. What it is.** We introduce CRAG (Certified Reachability-Action Gate), which wraps ALV's language-conditioned flow policy with a learned reachability critic R_phi and a certificate threshold tau. Inputs: instruction l, proprioception s_t, and a candidate whole-body motion chunk M = {m_{t+1..t+H}} sampled from the flow policy. Outputs: a scalar certificate c_t in [0,1] per chunk, and either an executed chunk or a reconditioning request that resamples the flow policy with a boundary-anchored latent.

**Load-bearing assumption (stated explicitly).** CRAG assumes that a reachability critic trained on per-transition tracker-accept labels, with adversarial inflation within eps=0.05 rad of the tracker manifold, yields a scalar certificate whose level set {c >= tau} coincides with horizon-level executability of a 32-step chunk, so that a single scalar evaluated on the whole chunk is a sufficient condition for tracker feasibility. This is a local-to-horizon extrapolation: the critic is supervised on single transitions (s_t, m_{t+1}), but the certificate is applied to an H=32 chunk. The assumption fails when the tracker accepts a locally feasible step that destabilizes the robot 10 steps later; in that case c reflects local step feasibility rather than horizon-level executability. We make this assumption explicit and measure its violation (false-accept rate on horizon-destabilizing chunks) in the experiment.

**B. How it works.**

```pseudocode
# Offline: train reachability critic on tracker-verified motion
# R_phi: 3-layer MLP, hidden=256, GeLU, input = concat(s_t, m_{t+1}) (dim = 2*D), output = scalar logit
for each tracker-verified trajectory tau in D_tracker:
    for each transition (s_t, m_{t+1}, s_{t+1}) in tau:
        # binary feasibility label from the physical tracker
        y = 1 if tracker_accepts(s_t, m_{t+1}) else 0
        update phi by BCE(R_phi(s_t, m_{t+1}), y)   # Adam, lr=3e-4, batch=256

# Offline: adversarial boundary inflation (make the critic strict near the support)
for k in 1..K_adv:   # K_adv=5
    s_t ~ D_tracker
    m_adv = argmax_m  R_phi(s_t, m)  s.t.  ||m - nearest_tracker(s_t)|| <= eps   # PGD, eps=0.05 rad, 10 steps, step size 0.01 rad
    update phi by BCE(R_phi(s_t, m_adv), 0)   # push boundary motions to infeasible

# Online: closed-loop execution with certificate gating
for t in 1..T:
    M = flow_policy(l, s_t)            # H=32 future steps
    c = R_phi(s_t, M)                  # certificate in [0,1]; note: evaluated on the full chunk M, not a single step
    if c >= tau (tau=0.7):
        execute M[0]
        s_t = observe()
    else:
        # reconditioning: resample with boundary-anchored latent
        z_anchor = nearest_tracker_latent(s_t)   # from tracker-verified set, L2 nearest neighbor in latent space
        M = flow_policy(l, s_t, z=z_anchor)      # recondition toward verified manifold
        if R_phi(s_t, M) < tau:
            fallback to tracker-verified motion nearest to s_t   # safety floor
        else:
            execute M[0]; s_t = observe()
```

**C. Why this design.** We chose a learned reachability critic over a hand-coded kinematic feasibility check because tracker-verified motion encodes the *actual* physical limits of the specific robot (contact, torque, balance) that a kinematic check cannot capture, accepting the cost that the critic must be retrained per morphology. We chose adversarial boundary inflation over standard empirical-risk minimization because a critic trained only on positives will assign high feasibility to out-of-support motions that are near-misses of the tracker set, accepting the cost of K_adv=5 extra PGD passes per training step. We chose boundary-anchored reconditioning over naive resampling because resampling from the same flow policy repeats the same failure mode, accepting the cost of an extra nearest-neighbor lookup in the tracker latent set. A domain expert would not describe CRAG as a variant of KungfuBot's adaptive curriculum or BumbleBee's expert distillation: those adjust training-time tolerances or distill experts, whereas CRAG adds a runtime decision procedure whose output is a certificate on a *specific generated chunk* and whose violation triggers a *different generative call*, not a different training regime.

**D. Why it measures what we claim.** The certificate c = R_phi(s_t, M) measures *physical executability of the candidate chunk* because the critic is trained on tracker-accepted transitions, and the adversarial inflation step makes the level set {c >= tau} coincide with the region where the tracker would accept the motion; this assumption fails when the tracker itself accepts motions that violate long-horizon balance (e.g., a locally feasible step that destabilizes the robot 10 steps later), in which case c reflects local step feasibility rather than horizon-level executability. The reconditioning trigger measures *distributional drift from the verified manifold* because z_anchor is the nearest tracker-verified latent and the resample is conditioned on it; this assumption fails when the nearest verified latent is itself a poor match for the current instruction, in which case the reconditioned motion is safe but semantically off-target. The threshold tau=0.7 measures the *operating point of the safety-expressivity trade-off* because it was set on a held-out tracker split to maximize executed-chunk fraction subject to zero tracker rejections; this assumption fails when the deployment tracker differs from the training tracker, in which case tau reflects the training tracker's strictness rather than the deployment one's. Additionally, the false-accept rate at tau=0.7 on horizon-destabilizing chunks measures the *soundness gap* of the certificate: it is the empirical probability that R_phi(s_t, M) >= tau while the tracker rejects M, and we report it alongside the ungated policy's rejection rate as a function of distance to the tracker manifold.

## Contribution

['A runtime closed-loop certification framework (CRAG) that pairs a language-conditioned flow policy with a learned reachability critic trained on tracker-verified motion and adversarially inflated on its own boundary, producing a per-chunk scalar certificate that gates execution and triggers boundary-anchored reconditioning.', "A design principle for execution-grounded humanoid learning: executability should be enforced as a per-chunk runtime invariant rather than as a property of the training distribution, demonstrated by the certificate's ability to detect out-of-support generated motions before execution.", 'An adversarial boundary-inflation training procedure for the reachability critic that makes the certificate strict near the tracker-verified support boundary without requiring negative examples from real robot failures.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | Tracker-verified whole-body motion + held-out tracker split (20% of trajectories) | Provides feasibility labels and deployment-style rejection signal |
| Primary metric | Executed-chunk fraction at zero tracker rejections | Directly measures the safety-expressivity trade-off CRAG claims to optimize |
| Secondary metric | False-accept rate at tau=0.7 on horizon-destabilizing chunks (chunks where the tracker accepts the first step but rejects the full H=32 rollout) | Measures the soundness gap of the certificate (load-bearing assumption) |
| Baseline | ALV flow policy, ungated | Isolates the value of the reachability gate itself |
| Baseline | ALV + kinematic feasibility check | Tests learned critic against hand-coded feasibility |
| Baseline | ALV + naive resampling on rejection | Tests boundary-anchored reconditioning against repeated sampling |
| Ablation-of-ours | CRAG without adversarial boundary inflation | Isolates the contribution of the strict-boundary critic |

### Why this setup validates the claim

The central claim is that a tracker-trained reachability critic, sharpened by adversarial boundary inflation, converts ALV's generative flow policy into a runtime safety procedure that raises the fraction of executed chunks without incurring tracker rejections. The ungated ALV baseline tests whether gating matters at all; the kinematic baseline tests whether the *learned* critic captures physical limits a kinematic check cannot; the naive-resampling baseline tests whether boundary-anchored reconditioning beats re-sampling from the same failing distribution; and the no-inflation ablation tests whether the adversarial step is what makes the certificate's level set match the tracker's acceptance region. The primary metric — executed-chunk fraction subject to zero tracker rejections — is exactly the quantity CRAG's design targets, so a real improvement must show up here rather than in raw motion realism, where all variants should be similar. The secondary metric — false-accept rate on horizon-destabilizing chunks — directly tests the load-bearing assumption that a single scalar on the whole chunk is a sufficient condition for tracker feasibility; a high false-accept rate would show that the certificate's level set does not coincide with horizon-level executability, as the assumption requires.

### Expected outcome and causal chain

**vs. ALV flow policy, ungated** — On a case where the instruction elicits a motion chunk near the edge of the tracker-verified manifold (e.g., an abrupt direction change mid-stride), the ungated policy executes it because it has no feasibility signal, producing tracker rejections and instability. Our method instead scores the chunk with R_phi and, below tau, reconditions toward the nearest verified latent, so we expect a clear gap in executed-chunk fraction at matched rejection rates, with parity on in-distribution smooth motions. We also expect the ungated policy to have a higher false-accept rate on horizon-destabilizing chunks than CRAG, because CRAG's gating rejects some of these chunks even though the critic was trained on local labels.

**vs. ALV + kinematic feasibility check** — On a case where a chunk is kinematically admissible but violates contact or torque limits (e.g., a plausible-looking but unbalanced weight shift), the kinematic check passes it because it ignores dynamics, yielding tracker rejections. Our method instead rejects it because R_phi was trained on tracker-accepted transitions encoding actual physical limits, so we expect the gap to concentrate on dynamically demanding subsets while both match on simple locomotion. The false-accept rate on horizon-destabilizing chunks should be lower for CRAG than for the kinematic check, since the kinematic check has no dynamics signal at all.

**vs. ALV + naive resampling on rejection** — On a case where the flow policy repeatedly proposes the same infeasible mode, naive resampling draws from the same distribution and reproduces the failure, wasting attempts and stalling execution. Our method instead conditions the resample on the nearest tracker-verified latent, biasing toward the safe manifold, so we expect higher recovery-per-attempt and fewer fallbacks to the tracker floor, with the gap widening as rejection frequency rises. The false-accept rate on horizon-destabilizing chunks should be similar between the two methods (both use the same critic), but naive resampling may have a higher overall rejection rate because it does not escape the infeasible mode.

### What would falsify this idea

If CRAG's gain in executed-chunk fraction were uniform across all subsets rather than concentrated on the dynamically demanding, near-boundary cases where the predicted failure modes occur, the claim that the critic captures physical executability beyond a kinematic check would be wrong. Likewise, if removing adversarial boundary inflation left performance unchanged, the strict-boundary mechanism would not be doing the work we attribute to it. Finally, if the false-accept rate on horizon-destabilizing chunks were high (e.g., >20%) and not reduced by CRAG relative to the ungated policy, the load-bearing assumption that a single scalar on the whole chunk is a sufficient condition for tracker feasibility would be violated, and the certificate would not be a sound runtime invariant.

## References

1. ALV: Advancing Whole-Body Intelligence in Reverse, from Action to Language to Vision
