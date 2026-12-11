# Physics-Projected Track Targets for Agentic Video Motion Editing

## Motivation

Agentic video motion editors such as Agentic Video Motion Editing with Point Tracks (E6) let a coding agent rewrite point tracks into target tracks, but the track space has no physical closure: a target track set can be geometrically well-defined yet dynamically infeasible (objects interpenetrating, unsupported, or with discontinuous velocity), and the track-conditioned generator is then asked to render a physically impossible motion. This is a meta-level structural gap, not one pipeline's bug: across the motion-editing tree, the interface that carries the edit (tracks, trajectories, splines, composition handles — E6, E9, E1, E3) is treated as a free geometric variable, so physical plausibility is left to the generator's priors rather than being an invariant of the edit representation itself.

## Key Insight

If the track space is replaced by its dynamically feasible subset — tracks that are projections of some contact-consistent articulated-body trajectory — then any edit the agent can express is already physically realizable, so the generator's job reduces to appearance synthesis rather than physical repair.

## Method

**What it is.** Physics-Closed Track Editing (PCTE) takes the source video's point tracks and the agent's proposed target tracks and returns a *projected* target-track set that lies on a contact-feasible manifold, together with per-track feasibility residuals that drive the agent's revision loop. Inputs: source tracks $T^{src}\in\mathbb{R}^{N\times P\times 2}$, agent target tracks $T^{tgt}$, and a per-scene contact/rigid-body hypothesis. Outputs: projected tracks $\hat{T}^{tgt}$ and a residual report fed back to the coding agent.

**Load-bearing assumption (stated explicitly).** PCTE assumes that a per-scene rigid-part/contact hypothesis $H$, fitted from monocular source tracks and depth, is a sufficient and accurate description of the scene's dynamics on the edited interval, so that projecting agent target tracks onto $H$'s contact-feasible manifold yields tracks that are physically realizable and whose per-point residuals localize genuine edit infeasibility rather than fitting error. This assumption is load-bearing: if $H$ is wrong for the edited interval, the projection enforces the wrong contacts and $r_p$ conflates $H$-misfit with edit error. PCTE therefore does not use a single fixed $H$; it uses a per-edit hypothesis proposal-and-test step (Phase 2b) and a per-scene confidence gate (Phase 1b) that falls back to smoothness-only projection with an explicit 'physics unverified' flag when the source-track/depth consistency is low.

**How it works.**

```pseudocode
INPUT: source video V, source tracks T_src (N frames, P points, 2D),
       agent target tracks T_tgt, scene depth D (monocular),
       contact hypothesis H (per-object rigid parts, ground plane, gravity g)
HYPER: k_contact=8 (contact-neighborhood size), lam_smooth=0.5,
       lam_contact=1.0, lam_data=2.0, iters=40, tol=1e-3,
       tau_phys=0.02*scene_scale, tau_conf=0.5 (confidence gate),
       n_hyp=4 (candidate hypotheses per edit), tau_hyp=0.01*scene_scale

PHASE 1  Lift tracks and build the physical scene
  X_src <- triangulate(T_src, D)              # 3D source trajectories
  fit rigid parts {M_j} and contact set C from X_src and H
  (object j has pose xi_j(t) in SE(3), shape S_j fixed)

PHASE 1b  Per-scene confidence gate
  conf <- consistency(X_src, D, T_src)        # e.g. reprojection error of X_src onto T_src,
                                              # normalized by scene_scale; conf in [0,1]
  if conf < tau_conf:
     flag <- 'physics unverified'
     use smoothness-only projection (lam_contact = 0)
  else:
     flag <- 'physics verified'

PHASE 2  Differentiable contact/collision resolver
  define residual R(T) = lam_data * ||T - T_tgt||^2
                      + lam_smooth * ||d^2 T/dt^2||^2
                      + lam_contact * sum_{(a,b) in C} max(0, -pen_a_b(T))^2
                      + sum_j ||xi_j(t) - xi_j(t-1) - v_j(t)||^2   # dynamics
  for it in 1..iters:
     T <- T - eta * dR/dT                     # gradient through contact
     project T onto rigid-part manifold {M_j}
     if ||dR/dT|| < tol: break
  return T_hat, residuals r_p = R_p(T_hat) for each point p,
         grad_norm = ||dR/dT|| at termination,
         dist_manifold = distance(T_hat, feasible manifold)

PHASE 2b  Per-edit contact-hypothesis proposal-and-test
  candidates <- {H_0 = source H, H_1..H_{n_hyp-1} = agent-proposed or
                 small search over contact/rigid-part variants for edited interval}
  for each H_k in candidates:
     run PHASE 2 with H_k -> T_hat_k, r_p^k, hyp_fit_residual_k
  select H* = argmin_k (hyp_fit_residual_k + lam_data * ||T_hat_k - T_tgt||^2)
  report to agent: (T_hat_{H*}, r_p^{H*}, hyp_fit_residual_{H*}, H*)
  # hyp_fit_residual separates infeasibility due to wrong H from edit-code infeasibility

PHASE 3  Agent loop with physics feedback
  pass (T_hat, r_p, hyp_fit_residual, flag) to coding agent
  if flag == 'physics unverified':
     agent is told physics is unverified; loop uses smoothness-only residuals
  if max_p r_p > tau_phys or hyp_fit_residual > tau_hyp:
     agent rewrites target-track code using r_p and hyp_fit_residual as localized error signals
     goto PHASE 2b
  else:
     send T_hat to track-conditioned video-to-video generator
```

**Why this design.** We chose a *differentiable contact resolver in track space* over a post-hoc simulation filter because the agent's edit is expressed as tracks, so projecting tracks (rather than re-simulating objects and re-extracting tracks) keeps the edit semantics intact and lets the agent's code be the only place user intent lives; the cost is that the contact model must be supplied, so scenes without a plausible rigid/contact hypothesis fall back to a smoothness-only projection. We chose *residuals per point* over a single global feasibility score because the agent must localize which part of its generated code produced the infeasibility; the cost is a longer feedback message and slower agent turns. We chose *iterating projection inside the agent loop* over one-shot projection because the agent's code can move an object into a new contact regime (e.g., a pass that now reaches a second player), and one-shot projection would silently distort the edit rather than ask the agent to re-specify it; the cost is that convergence is not guaranteed in a fixed number of turns. We chose a *per-edit hypothesis proposal-and-test step* and a *per-scene confidence gate* over a single fixed $H$ because the motivating edits (a ball knocking down pins, a pass reaching a new player) introduce contact regimes not covered by a source-interval fit; the cost is up to $n_{hyp}=4$ resolver runs per agent turn and an explicit 'physics unverified' fallback. A domain expert would not describe this as 'agentic editing + physics simulation' (the obvious composition) because a post-hoc simulator never touches the track interface the generator consumes — here the *generator's conditioning signal itself* is constrained to the feasible manifold, which is the structural property the composition does not produce.

**Why it measures what we claim.** The quantity $\hat{T}^{tgt}$ measures *physical realizability of the edit* because we assume the fitted rigid-part/contact hypothesis $H$ is a sufficient description of the scene's dynamics on the edited interval; this assumption fails when the edit introduces a deformable or fluid interaction outside $H$, in which case $\hat{T}^{tgt}$ reflects only rigid-body feasibility and can still be non-physical. The per-point residual $r_p$ measures *localized infeasibility attributable to the agent's track transformation* because we assume the source tracks and $H$ are accurate, so any residual not explained by the source is caused by the edit code; this fails when source-track noise dominates $r_p$, in which case $r_p$ reflects measurement noise rather than edit error. The loop-termination test $\max_p r_p \le \tau_{phys}$ measures *contact-consistent closure of the edit* because we assume the projection has reached a stationary point of $R$ (checked by the gradient-norm tolerance), so a small residual implies the tracks lie near the feasible manifold; this fails when $R$ has a local minimum off the manifold, in which case termination reflects optimizer stagnation rather than physical consistency. The hypothesis-fit residual $hyp\_fit\_residual$ measures *misfit of the contact hypothesis itself* because we assume the candidate set contains a hypothesis that covers the edited interval, so a large value indicates the wrong $H$ rather than edit-code error; this fails when no candidate covers the new contact regime, in which case the residual reflects hypothesis-space incompleteness and the agent is told 'physics unverified' rather than receiving a misleading localized error.

**Equivalence assumption for the primary metric (D-block).** The primary metric 'edit accuracy on the contact-constrained subset' measures *physical realizability of the edit* because we assume benchmark accuracy labels are assigned by annotators who penalize interpenetration and unsupported motion rather than surface plausibility; this assumption fails when annotators reward visually smooth but contact-infeasible clips, in which case the metric reflects surface plausibility rather than physical realizability. To bound this failure mode, PCTE reports an objective contact-violation count (penetration depth, unsupported-object frames) as a second metric alongside annotator accuracy.

## Contribution

['A physics-closure layer for track-based video motion editing that projects agent-generated target tracks onto a contact-feasible articulated-body manifold via a differentiable contact/collision resolver, with per-point feasibility residuals returned to the agent.', 'An extended agent loop that iterates between track transformation and physics projection, using localized residuals as the revision signal, so the track interface consumed by the video-to-video generator is contact-consistent by construction.', 'A design principle: physical plausibility should be an invariant of the edit representation rather than a property hoped for from the generative prior, operationalized as a projection operator on the track space.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Agentic motion-edit benchmark (actions, interactions, physical events), plus a curated subset of 12 scenes with hand-verified rigid parts and ground planes (manual-annotation cost reported per scene) | Matches edit types where contact feasibility matters; curated subset bounds H-fit error |
| Primary metric | Edit accuracy on contact-constrained subset, with explicit annotator instruction to penalize interpenetration and unsupported motion | Directly probes physical realizability of edited tracks |
| Secondary metric | Objective contact-violation count: penetration depth (m) and unsupported-object frame count | Bounds annotator-plausibility failure mode with a non-annotator signal |
| Calibration metric | r_p signal-to-noise ratio under injected source-track noise (σ ∈ {0.5, 1, 2, 4} px); gradient norm and distance-to-manifold at termination | Empirically bounds noise and local-minimum failure modes |
| Baseline | Agentic Video Motion Editing (point tracks, no physics) | Isolates value of contact projection |
| Baseline | Post-hoc physics/simulation filter on generated video | Tests track-space vs. video-space constraint |
| Baseline | Commercial video generation model | Establishes external reference point |
| Ablation-of-ours | PCTE with smoothness-only projection (no contact term) | Removes the contact manifold, keeps track interface |
| Ablation-of-ours | PCTE with single fixed H (no Phase 2b proposal-and-test, no Phase 1b gate) | Isolates value of hypothesis proposal-and-test and confidence gate |

### Why this setup validates the claim

The central claim is that constraining the generator's *conditioning tracks* to a contact-feasible manifold improves physical realizability of motion edits without destroying edit semantics. The dataset choice matters because it contains edits that cross contact regimes — a pass reaching a new player, a ball knocking pins — where track-only editing can produce trajectories that are visually plausible per-point but contact-infeasible. The primary metric, edit accuracy on the contact-constrained subset, is the right detector because it isolates exactly the edits where feasibility and semantics interact; on unconstrained appearance edits we expect parity, so a gain concentrated on this subset is the predicted signature. The no-physics agentic baseline tests whether the projection adds anything beyond good track targeting; the post-hoc simulator baseline tests the structural claim that constraining the conditioning signal differs from filtering the output; the commercial model anchors absolute quality. The smoothness-only ablation is the decisive control: it keeps our track-space interface and agent loop but drops the contact term, so if our gain survives only when the contact term is present, the mechanism — not the interface — is responsible. The single-fixed-H ablation tests whether the hypothesis proposal-and-test step and confidence gate are doing the work the load-bearing assumption requires; the calibration experiment (injected track noise, gradient norm, distance-to-manifold) bounds the two failure modes the residual metric depends on; and the objective contact-violation count bounds the annotator-plausibility failure mode of the primary metric.

### Expected outcome and causal chain

**vs. Agentic Video Motion Editing (point tracks, no physics)** — On an edit where a pass must reach a second player, the baseline's coding agent writes target tracks that move the ball toward the new receiver, but the tracks can clip through the intervening defender because nothing checks contact. The generator follows these tracks faithfully, producing a visually smooth but physically impossible pass. Our method projects the target tracks onto the contact-feasible manifold before generation and returns a per-point residual at the defender, so the agent re-specifies the arc; we expect a clear accuracy gap on contact-constrained edits and near-parity on free-space edits, with the objective contact-violation count showing the same concentration.

**vs. Post-hoc physics/simulation filter** — On a ball-knocks-down-pins edit, the baseline generates the video from unconstrained tracks, then a simulator filters the rendered result, which either rejects the clip or warps the ball's path after the fact, breaking correspondence with the intended edit and smearing contact timing. Our method constrains the conditioning signal itself, so the generator never sees an infeasible trajectory and the edit semantics survive. We expect the baseline to show high preservation but low edit accuracy, while ours holds both, with the gap largest on multi-contact events.

**vs. Commercial video generation model** — On a physical-event edit such as a ball striking all ten pins, the commercial model infers motion from text and tends to produce plausible-looking but under- or over-dispersed pin motion, since text carries no per-point contact constraint. Our method supplies projected target tracks that encode where each tracked point must go, so the generator follows the edit rather than guessing. We expect a moderate accuracy advantage on physical-event edits and parity on appearance-only edits, confirming the gain is specific to contact-constrained motion.

**vs. PCTE with single fixed H (ablation)** — On edits that introduce a new contact regime (a pass reaching a second player, a ball knocking down pins), the single-fixed-H variant enforces the source-interval contacts and either distorts the edit or reports a large r_p that conflates H-misfit with edit error. Our full PCTE proposes and tests up to n_hyp=4 candidate hypotheses and reports hyp_fit_residual separately, so the agent can distinguish a wrong H from wrong edit code. We expect the full method to outperform the single-fixed-H ablation on exactly the edits that cross contact regimes, and to match it on edits that stay within the source contact regime.

### What would falsify this idea

If our gain over the no-physics agentic baseline is uniform across contact-constrained and free-space edit subsets rather than concentrated on the contact-constrained subset, the contact projection is not doing the claimed work. Likewise, if the smoothness-only ablation matches full PCTE on contact-constrained edits, the contact manifold — not the track-space interface — is not the causal mechanism; and if the calibration experiment shows r_p is dominated by injected source-track noise or termination occurs at high distance-to-manifold, the residual metric does not measure edit infeasibility as claimed.

## References

1. Agentic Video Motion Editing with Point Tracks
