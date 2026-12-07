# Certified Retargeting Gates for Human-Video World-Action Dexterous Policies

## Motivation

The human-video-to-dexterous-policy lineage has repeatedly assumed that retargeted human hand trajectories are executable on the target robot hand, but no branch verifies this before the trajectories supervise learning. GigaWorld-Policy-0.6 maps human arm and retargeted hand motion into a robot-compatible action space and uses it for hybrid training, yet the abstract provides no executability certificate for that retargeting map; the policy is therefore only as trustworthy as an unverified kernel. This structural gap recurs across the lineage—DexTrack curates tracking demonstrations, ManipTrans transfers bimanual skills, and DexHandDiff plans contact-rich actions—so broad human-video coverage is converted into supervision without a per-trajectory guarantee that the actions lie on the target hand's reachable manifold.

## Key Insight

A differentiable retargeting kernel constrained to the robot hand's reachable joint manifold and actuator limits yields a per-trajectory feasibility residual whose zero level set is exactly the set of human-derived actions that the target hand can execute, so gating the world-action model's action loss on that residual prevents unexecutable human motion from entering the supervision signal.

## Method

**What it is.** We introduce CRG-WAM (Certified Retargeting Gate for World-Action Models), a training-time certificate layer that sits between an egocentric human trajectory and a world-action model's action-generation loss. Its inputs are a raw human hand/arm trajectory, a target dexterous-hand kinematic model, and the world-action model's predicted action chunk; its output is a per-timestep executability certificate and a gated action-generation loss.

**Load-bearing assumption (stated explicitly).** The certificate treats the constrained-retargeting residual r_t as a monotone measure of distance to the target hand's reachable manifold, so that r_t <= epsilon is equivalent to the human-derived action being executable. This holds only when the constrained kernel's optimum is unique. Redundant multi-fingered hands admit multiple IK solutions, so a single-start kernel can return a small residual for a globally infeasible pose (local minimum) or a large residual for a feasible pose reached on another branch. We therefore compute the residual over K=8 diverse warm-starts and define the certificate on the best feasible branch, and we report the single-start vs. multi-start disagreement frequency as a diagnostic rather than assuming it away.

**How it works.**

```pseudocode
Input: human trajectory tau_h = {(p_t, R_t, q_t^h)}_{t=1..T}
       robot hand model (joint limits L, actuator torque limits U, kinematics FK)
       world-action model f_theta, predicted action chunk a_hat_{1:T}
       retargeting kernel R_phi (differentiable, warm-started per trajectory)
       K = 8 warm-start branches; epsilon = 0.01 rad-equivalent; lambda_u = 10.0

Phase 1: Certified retargeting (multi-start over K branches)
  for each t:
    for k in 1..K:
      q_t^{r,k} = R_phi(tau_h, t; init_k)          # branch-k robot joint target
      q_t^{r,k} = clip_to_manifold(q_t^{r,k}, L)   # projected onto joint limits
      x_t^k     = FK(q_t^{r,k})                    # fingertip/palm poses
      r_t^k     = ||x_t^k - x_t^h||^2 + lambda_u * max(0, |tau_t^k| - U)^2
      if r_t^k > epsilon:
        q_t^{r,k} = re_project(q_t^{r,k}, L, U)    # constrained Gauss-Newton, 5 iters
        r_t^k     = recompute(r_t^k)
    k* = argmin_k r_t^k
    r_t = r_t^{k*}                                 # best-branch residual
    q_t^r = q_t^{r,k*}
  certificate c_t = 1[r_t <= epsilon]              # binary executability (best branch)
  diagnostic d_t = 1[ min_k r_t^k <= epsilon < r_t^{1} ]  # single-start would have rejected

Phase 2: Learned validity oracle (only for ambiguous 0.5*epsilon < r_t <= 2*epsilon)
  train a 2-layer MLP V_psi (hidden=256, GeLU) on (r_t, q_t^r, contact features)
  using held-out certified vs. rejected pairs (calibration set of 512 timesteps);
  output v_t in [0,1]
  final gate g_t = c_t if r_t outside ambiguity band else 1[v_t > 0.5]

Phase 3: Gated world-action training
  L_action = sum_t g_t * ||a_hat_t - a_t^r||^2 / sum_t g_t
  L_total  = L_action + L_visual + beta * L_certificate
             (beta = 0.1; L_certificate trains R_phi to reduce r_t)
```

**Why this design.** We chose a differentiable constrained-retargeting kernel over an off-the-shelf IK solver because gradients must flow back into the certificate during training, accepting the cost that the kernel may settle in local minima for extreme human poses; the K=8 multi-start is the concrete mitigation of that cost, since the certificate is defined on the best branch rather than a single local solution. We chose a hard binary gate on the feasibility residual over a soft weighting because the motivation is executability, not preference—soft weights would let large-residual human actions still contribute gradient—accepting the cost that some borderline trajectories are discarded rather than corrected. We chose a small learned validity oracle only inside a narrow ambiguity band rather than as the primary gate because the residual itself is a physically grounded quantity, accepting the cost of an extra classifier for the hard cases. This is not a variant of DexTrack (E1/E8) or ManipTrans (E3/E9): those methods curate or transfer demonstrations without a per-timestep certificate, whereas CRG-WAM makes executability a computed, differentiable quantity that directly modulates the action loss.

**Why this measures what we claim.** The residual r_t measures kinematic-and-actuator executability of a retargeted human action because the assumption that the constrained retargeting kernel's optimum is unique and the residual is monotone in distance to the reachable manifold makes r_t <= epsilon equivalent to the action being executable; this assumption fails when the hand model has redundant joint chains and multiple IK solutions, in which case r_t reflects distance to one local solution rather than global feasibility—which is why we take the min over K=8 warm-starts and report the single-start vs. multi-start disagreement frequency d_t. The binary gate g_t measures whether a human-derived action should supervise the world-action model because the assumption that unexecutable actions corrupt the action-generation loss more than they inform it makes gating equivalent to filtering supervision; this assumption fails when a rejected action still carries useful visual-dynamics signal, in which case g_t discards information rather than noise. The learned oracle v_t measures executability in the ambiguity band because the assumption that the residual and contact features are sufficient statistics for the binary label makes the classifier calibrated; this assumption fails when contact features are missing or noisy, in which case v_t reflects feature availability rather than feasibility.

## Contribution

["A differentiable constrained-retargeting certificate that computes a per-timestep feasibility residual against the target dexterous hand's joint manifold and actuator limits, producing a binary executability gate for human-derived actions.", 'A gated world-action-model training objective in which only certified-executable retargeted human actions contribute to the action-generation loss, converting broad human-video coverage into verified supervision.', 'A learned validity oracle confined to a narrow residual ambiguity band, with a training procedure that jointly refines the retargeting kernel and the certificate.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Egocentric human-hand trajectories retargeted to a multi-fingered hand (GigaWorld-style hybrid corpus), plus DexManipNet (3.3K episodes) for simulation-only first milestone | Human video is the supervision source the gate filters |
| Primary metric | Success rate on held-out dexterous tasks, split by retargeting-residual band (low: r_t <= epsilon; high: r_t > 2*epsilon) | Directly tests whether gating removes corrupt supervision |
| Diagnostic metric | Single-start vs. multi-start disagreement frequency d_t (fraction of timesteps where single-start rejects but K=8 multi-start certifies) | Quantifies how often the uniqueness assumption fails |
| Baseline | GigaWorld-Policy-0.6 (ungated hybrid WAM) | Tests the gate against no executability filtering at all |
| Baseline | Residual-RL trajectory tracking (ManipTrans-style) | Tests gate against transfer-without-certificate pipelines |
| Baseline | Soft-weighted action loss (residual as weight) | Tests hard gate against graded supervision |
| Ablation-of-ours | CRG-WAM with gate disabled (g_t ≡ 1) | Isolates the certificate's contribution from the WAM backbone |
| Ablation-of-ours | CRG-WAM with K=1 single-start residual | Isolates the multi-start branch coverage from the gate itself |

### Why this setup validates the claim

The central claim is that per-timestep executability certificates, computed from a differentiable constrained-retargeting residual, improve world-action learning by removing human actions that cannot be executed. The design makes this falsifiable by holding the WAM backbone and human-trajectory corpus fixed while varying only the gating mechanism. The ungated GigaWorld-style baseline tests whether any filtering helps; the ManipTrans-style residual-RL baseline tests whether a certificate layer beats a transfer pipeline that never computes per-timestep feasibility; the soft-weight baseline tests the specific hard-gate choice, since soft weights still admit large-residual gradient. The ablation (g_t ≡ 1) removes the certificate while keeping the retargeting kernel, so any gain attributable to the gate is separated from the kernel's own benefit. The K=1 ablation isolates the multi-start repair: if the K=8 certificate is doing real work under redundancy, K=1 should mislabel a measurable fraction of timesteps (reported as d_t) and trail K=8 on high-residual tasks. Success rate stratified by residual band is the right metric because the predicted effect is localized: gains should concentrate where ungated training ingests high-residual actions, and parity should hold on low-residual subsets. A uniform gain would instead suggest a generic capacity or data effect rather than the certificate mechanism. The first milestone is simulation-only on DexManipNet with the ungated and soft-weight baselines, with the residual-band stratification pre-registered before running.

### Expected outcome and causal chain

**vs. GigaWorld-Policy-0.6 (ungated hybrid WAM)** — On a case where a human trajectory contains a grasp whose finger configuration exceeds the robot hand's joint limits, the baseline produces a policy that imitates an unreachable hand pose because its action loss treats every human-derived action as valid supervision. Our method instead zeroes that timestep's gate via the retargeting residual and excludes it from the action loss because the constrained kernel exposes the infeasibility as r_t > epsilon on every one of the K=8 branches. We expect a noticeable success-rate gap concentrated on the high-residual task subset, with near-parity on low-residual tasks.

**vs. Residual-RL trajectory tracking (ManipTrans-style)** — On a case where retargeting settles into a local IK solution for a redundant finger chain, the baseline produces a residual policy that tracks a locally feasible but globally wrong hand pose because it has no per-timestep certificate and trusts the transferred trajectory. Our method instead takes the min residual over K=8 warm-starts, so a branch that reaches the feasible pose is found and the timestep is certified rather than rejected; where the residual remains in the ambiguity band, the learned oracle decides. We expect a modest but consistent gain on contact-rich sequential tasks, with the largest effect where the single-start vs. multi-start disagreement d_t is highest.

**vs. Soft-weighted action loss (residual as weight)** — On a case where a large-residual human action still carries visual-dynamics signal, the baseline produces a policy that partially imitates an infeasible motion because soft weights let the residual scale rather than remove the gradient. Our method instead applies a hard gate and discards that action from the action loss because the design treats executability as a binary prerequisite, not a preference. We expect our method to match or slightly trail the soft baseline on visual-dynamics metrics while leading on physical-execution success, isolating the gate's effect to action feasibility.

### What would falsify this idea

If the success-rate gain over the ungated baseline is uniform across residual bands rather than concentrated on the high-residual subset the gate is designed to filter, the certificate is not the causal driver and the central claim fails. Equivalently, if the ablation with g_t ≡ 1 matches full CRG-WAM on high-residual tasks, or if the K=1 single-start ablation matches K=8 (i.e., d_t ≈ 0), the gate and multi-start branch coverage contribute nothing beyond the retargeting kernel.

## References

1. GigaWorld-Policy-0.6: Learning Dexterous Manipulation from Human Videos
