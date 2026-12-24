# Calibrated Photometric-Geometric Decomposition Gate for Agentic Blender Scene Reconstruction

## Motivation

Agentic scene-reconstruction pipelines such as LLScenes accept a reconstruction when renders from the original camera viewpoints visually match the source images, so geometry, material, and lighting errors can compensate one another and still pass the check; the same image-space-agreement proxy is relied on by GraphGS (E1), which optimizes Gaussian splats against sparse-view photometric consistency without any decomposition-level invariant. Structurally, a single-view render residual is underdetermined with respect to the geometry-material-light product, so no amount of image-space iteration can certify that the recovered physical factors are correct, and the loop has no quantitative stopping condition before manual review.

## Key Insight

Under a known camera trajectory and a fixed, physically based rendering operator, the scene's geometry, material, and lighting parameters are locally identifiable up to a gauge group (global scale and light-direction convention), so a gauge-fixed inverse-rendering residual computed with per-factor perturbations is zero only when the decomposition itself is correct, not merely when the re-rendered image matches.

## Method

## Calibrated Photometric-Geometric Decomposition Gate (CPGD-Gate)

**(A) What it is.** CPGD-Gate is a verification-and-refinement module inserted into the LLScenes agentic Blender loop. Its inputs are the agent-written Blender scene (geometry, material assignments, lighting), the source images and their camera intrinsics/extrinsics, and a fixed physically based renderer with known BRDF parameterization; its outputs are a calibrated physical decomposition residual vector, a per-scene local-identifiability margin (conditioning number) emitted alongside the gate decision, a pass/fail/abstain gate decision with a stated error bound, and structured failure feedback that the coding agent must resolve before manual review.

**Load-bearing assumption (stated explicitly).** The gate certifies decomposition correctness only under the assumption that the per-factor local Jacobian subspaces of the fixed PBR renderer are non-collinear enough that the residual in the complement of the joint (geometry, material, lighting) subspace is near zero if and only if the factor assignment is correct up to the fixed gauge. This is the classical shape-from-shading / bas-relief ambiguity: on low-texture surfaces the geometry and albedo Jacobians are near-collinear, so the complement residual can be small for a wrong decomposition. The gate therefore does not silently pass such scenes; it measures the local identifiability margin per scene and abstains when that margin falls below a calibrated threshold.

**(B) How it works.**

```pseudocode
# Inputs: scene S = (G, M, L), images I_1..I_N, cameras C_1..C_N,
#         fixed PBR renderer R, gauge convention Gamma, tolerances (tau_obs, tau_dec, tau_geo)
# Hyperparameters: probe basis size K=24 per factor, adaptive step eps_f,
#         conditioning threshold kappa_max, abstain margin m_abs

PHASE 1 - Calibration (once per scene, before agent iterations):
  render reference R_ref = R(G_ref, M_ref, L_ref; C)   # agent's current scene
  estimate per-view noise floor sigma_n from high-frequency residual
    between R_ref and I via robust MAD on gradient-filtered pixels
  fix gauge Gamma: global albedo scale s.t. mean(L) = 1.0,
    world light direction convention from camera trajectory
  # Precompute and cache sigma_n_i and Gamma per scene so the agent loop
  # only runs the cheap probe below.

PHASE 2 - Observed-image residual (image-space term):
  for each view i:
    r_obs_i = (R(G, M, L; C_i) - I_i) / sigma_n_i
  R_obs = robust_mean_i( ||r_obs_i||_2 )        # Huber, delta=2 sigma_n

PHASE 3 - Decomposition probe (factor-isolating term):
  # Perturb one physical factor at a time and measure whether the
  # re-render is explained by that factor alone.
  # Adaptive step: eps_f scaled to local curvature, clipped to
  #   geo in [0.5mm, 2mm], mat in [0.01, 0.04] albedo, light in [1deg, 4deg].
  # Probe basis: K=24 random or principal perturbation directions per factor
  #   (low-dimensional probe basis instead of full per-pixel Jacobians).
  for factor f in {geometry, material, lighting}:
    for each view i:
      for k in 1..K:
        R_f_i_k = R(perturb_f(S, eps_f * b_k); C_i)   # b_k: probe direction
      # Jacobian of render w.r.t. factor f at current S, projected onto probe basis
      J_f_i = [ (R_f_i_k - R(G,M,L;C_i)) / eps_f ]_{k=1..K}
    # residual after projecting out the factor-f subspace
    r_dec_f_i = (I_i - R(G,M,L;C_i)) - J_f_i @ pinv(J_f_i) @ (I_i - R(G,M,L;C_i))
  # Joint stacked Jacobian over (geometry, material, lighting) for the
  # identifiability margin; report complement residual of the joint subspace.
  J_joint_i = [J_geo_i, J_mat_i, J_light_i]
  r_dec_joint_i = (I_i - R(G,M,L;C_i)) - J_joint_i @ pinv(J_joint_i) @ (I_i - R(G,M,L;C_i))
  R_dec = robust_mean_{f,i}( ||r_dec_f_i||_2 / sigma_n_i )
  # Per-scene local identifiability margin: smallest singular value of J_joint_i
  # relative to largest, aggregated as median over views.
  kappa_i = sigma_min(J_joint_i) / sigma_max(J_joint_i)
  kappa_scene = median_i(kappa_i)

PHASE 4 - Geometric consistency term (depth / silhouette):
  # Uses depth maps produced by the fixed PBR renderer and, where available,
  # monocular depth priors only as a weak ordering check (no absolute scale).
  R_geo = robust_mean_i( ||D_render_i - D_prior_i|| / median(D_prior_i) )

PHASE 5 - Gate decision:
  E = w_obs * R_obs + w_dec * R_dec + w_geo * R_geo
  # Per-scene tau_dec calibrated from measured conditioning:
  #   tau_dec_scene = tau_dec_base * (1 + alpha * max(0, kappa_max - kappa_scene))
  # with tau_dec_base=0.15, alpha=2.0, kappa_max=0.05.
  if kappa_scene < m_abs:   # m_abs = 0.01
    decision = ABSTAIN   # emit kappa_scene and views with worst conditioning
  else:
    pass if (R_obs < tau_obs) AND (R_dec < tau_dec_scene) AND (R_geo < tau_geo)
      AND (E - E_prev_iter) / max(E_prev_iter, 1e-6) < rho   # convergence criterion
    else: emit structured feedback: for each failing term, list the
      views and factors with largest residual and the sign of the
      required correction (e.g., 'albedo too high in view 3 under light dir L2')
  # Always record (E, R_obs, R_dec, R_geo, kappa_scene, decision) in scene metadata.

PHASE 6 - Agent revision loop:
  agent edits Python/Blender code guided ONLY by the structured feedback;
  repeat PHASES 2-5 until pass or max_iter=8;
  on pass, record (E, R_obs, R_dec, R_geo, kappa_scene, iteration, gauge) in scene metadata.
```

**(C) Why this design.** We chose a fixed PBR renderer with an explicit BRDF parameterization over a learned neural renderer because the identifiability argument in the key insight requires a known forward operator; accepting the cost that the gate cannot certify scenes whose true materials fall outside the chosen BRDF family. We chose one-factor-at-a-time local Jacobian probing over a joint full-parameter optimization because the goal is to detect compensating errors, not to re-solve the scene; accepting the cost of a local linearization that can miss large global misassignments, which is why the gate is run iteratively inside the agent loop rather than once. We chose a gauge-fixing convention (mean light = 1, camera-relative light direction) over leaving the decomposition unconstrained because without it the residual is invariant to a one-parameter ambiguity and can never be driven below tolerance; accepting the cost that the gate certifies decomposition only relative to that convention. We chose robust Huber aggregation with a per-scene noise floor over plain MSE because source images contain dynamic objects and sensor noise that would otherwise dominate the residual; accepting the cost of a slightly less sensitive gate on small static errors. We chose a low-dimensional probe basis (K=24 directions per factor) and adaptive step sizes over full per-pixel Jacobians with fixed eps because the full Jacobian is computationally prohibitive inside an agent loop and fixed eps makes the complement residual dominated by step size rather than decomposition error; accepting the cost of a rank-limited probe that may miss high-frequency compensating directions. We chose to emit a per-scene conditioning number and abstain below a calibrated margin over a binary pass/fail because the load-bearing identifiability assumption is known to fail on low-texture surfaces; accepting the cost that the gate will abstain on some scenes where a human could still verify correctness. This is not a variant of the LLScenes render-vs-source comparison or of GraphGS's photometric multi-view consistency constraint (E1): those methods optimize or check image-space agreement alone, whereas the decomposition probe measures residual after projecting out each physical factor's subspace, which is a quantity that image-space agreement cannot produce.

**(D) Why it measures what we claim.** `R_obs` measures image-space agreement between the reconstructed scene and the source views because the fixed PBR renderer is assumed to be an unbiased forward model of the capture process; this assumption fails when the source images contain dynamic objects or non-Lambertian effects outside the BRDF family, in which case `R_obs` reflects renderer mismatch rather than reconstruction error. `R_dec` (the residual after projecting out each factor's local Jacobian subspace) measures photometric-geometric decomposition consistency because the local identifiability assumption states that a zero residual in the complement of each factor's subspace implies the factor assignment is correct up to the gauge group; this assumption fails when the scene is locally degenerate (e.g., a textureless plane where geometry and albedo are collinear in the Jacobian), in which case `R_dec` reflects numerical conditioning rather than a genuine decomposition error. `kappa_scene` measures the local identifiability margin because it is the ratio of smallest to largest singular value of the stacked joint Jacobian; this assumption fails when the probe basis K=24 under-resolves the true Jacobian rank, in which case `kappa_scene` reflects probe-basis truncation rather than true scene conditioning. `R_geo` measures geometric faithfulness because the depth prior is assumed to be order-consistent with true depth up to a per-view scale; this assumption fails under reflective or transparent surfaces, in which case `R_geo` reflects depth-sensor artifacts. The convergence criterion `(E - E_prev)/E_prev < rho` measures that the agent loop has reached a stable decomposition because `E` is assumed monotone under correct revisions; this assumption fails when the agent makes compensating edits across iterations, in which case the criterion reflects a local plateau rather than convergence.

## Contribution

['CPGD-Gate, a calibrated physical decomposition verification module for agentic Blender reconstruction that combines a gauge-fixed observed-image residual, a one-factor-at-a-time Jacobian-projection decomposition residual, and a geometric consistency term into a single pass/fail gate with explicit per-term tolerances and a convergence criterion.', 'A design principle for agentic reconstruction loops: replacing uncalibrated render-vs-source comparison with a factor-isolating inverse-rendering residual that detects compensating geometry-material-lighting errors which image-space agreement cannot, together with structured per-factor feedback that the coding agent can act on.', 'An open verification protocol and metadata record (per-scene residual vector, gauge convention, iteration count, pass/fail) that can be attached to LLScenes-style Blender releases to make decomposition quality auditable.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | LLScenes stratified subset: 300 scenes (150 DL3DV + 150 ScanNet++) | Matches the agentic Blender loop being gated; feasible probe cost |
| Dataset (synthetic) | 200 synthetic scenes with known ground-truth geometry, material, lighting | Enables controlled compensating-perturbation ROC study |
| Primary metric | Decomposition error rate at gate pass | Directly tests whether passing means correct decomposition |
| Secondary metric | ROC of R_dec vs R_obs under injected compensating perturbations | Measures detection of compensating errors |
| Secondary metric | Per-view Jacobian condition number vs R_dec degradation curve | Turns degeneracy caveat into measured boundary |
| Baseline | LLScenes render-vs-source loop | Tests our claim against the current image-space check |
| Baseline | GraphGS multi-view photometric consistency | Tests image-space-only consistency at scene level |
| Baseline | 3D Gaussian Flats hybrid planar/freeform | Tests geometric fidelity on flat textureless surfaces |
| Ablation-of-ours | CPGD-Gate without decomposition probe | Isolates the factor-subspace projection term |
| Ablation-of-ours | CPGD-Gate with fixed-eps finite differences (no adaptive step) | Isolates adaptive step-size calibration |
| Ablation-of-ours | CPGD-Gate without conditioning-based abstain | Isolates the identifiability-margin gate |

### Why this setup validates the claim

The central claim is that a calibrated decomposition residual, not image-space agreement alone, can certify that a reconstructed scene's geometry, material, and lighting assignments are individually correct up to a fixed gauge. LLScenes is the right dataset because it is exactly the agentic Blender loop CPGD-Gate is designed to gate, so any gain is directly attributable to the gate rather than to a different reconstruction pipeline. The synthetic subset with known ground-truth factors is necessary because the load-bearing identifiability assumption cannot be tested on real scenes where the true decomposition is unknown: by injecting known compensating perturbations (e.g., albedo +20% and light -20%) we can measure the receiver-operating characteristic of R_dec versus R_obs and directly test whether the complement-subspace residual detects errors that image-space metrics cannot. The two image-space baselines (LLScenes' own render-vs-source comparison and GraphGS's photometric multi-view consistency) test the sub-claim that image-space agreement is insufficient: if they pass scenes that our decomposition probe rejects, the gap is the compensating-error effect we predict. The 3D Gaussian Flats baseline tests the geometric sub-claim on flat, textureless indoor surfaces where geometry-albedo collinearity is worst. The ablations remove the factor-subspace projection, the adaptive step-size calibration, and the conditioning-based abstain one at a time while keeping calibration, Huber aggregation, and the gate thresholds, so each isolates exactly the mechanism we claim produces the effect. Decomposition error rate at gate pass is the right primary metric because it measures the false-certification rate directly, rather than a proxy such as PSNR that image-space methods are already optimized for. Reporting the per-view Jacobian condition number alongside R_dec turns the hand-waved degeneracy caveat into a measured boundary: we expect R_dec to degrade predictably when the condition number exceeds kappa_max, and the abstain mechanism to prevent false passes in that regime.

### Expected outcome and causal chain

**vs. LLScenes render-vs-source loop** — On a case where the agent assigns a too-bright albedo under a too-dim light, the baseline's render-vs-source comparison shows low image-space error because the two errors cancel, so the loop terminates and the scene passes manual review with wrong materials. Our method instead projects the residual onto each factor's local Jacobian subspace and finds a large complement residual for material and lighting separately because the compensating pair does not lie in either single-factor subspace, so we expect a clear gap in decomposition error rate on scenes with lighting-material compensation, with parity on scenes where the agent's first pass is already factor-correct. On the synthetic subset, we expect the ROC of R_dec under injected albedo/light compensation to have higher AUC than R_obs, and we expect the gap to close when the per-view condition number exceeds kappa_max, where the gate should abstain rather than pass.

**vs. GraphGS multi-view photometric consistency** — On a case where a textureless wall is reconstructed with slightly wrong depth and compensating albedo, multi-view photometric consistency stays low because the error is consistent across views, so GraphGS-style checking accepts the geometry. Our method instead combines the decomposition probe with the depth-ordering term, and the local Jacobian of geometry versus albedo is nearly collinear on that wall, so the probe flags the view and factor with the largest complement residual and requests a geometry correction; we expect the gain to concentrate on flat, low-texture indoor subsets and to shrink on richly textured scenes where geometry and albedo are already separable. We also expect the conditioning number to be measurably lower on the flat subsets, and the abstain mechanism to fire there when the margin falls below m_abs, preventing false passes that the baseline would accept.

**vs. 3D Gaussian Flats hybrid planar/freeform** — On a case where a planar surface is modeled as freeform Gaussians with uneven semi-transparent coverage, the baseline's photometric objective is ill-conditioned and its planar detection can absorb the error into the freeform branch, producing a mesh that looks acceptable in novel views but has wrong depth. Our method instead uses the fixed PBR renderer's depth maps against the weak ordering prior, so the planar region's depth inconsistency appears as a geometric residual that the agent must fix; we expect lower depth error on planar indoor regions and parity on non-planar clutter. We also expect the conditioning number on planar regions to be low enough that the gate abstains rather than falsely passes, and we will report the fraction of planar scenes where abstain fires as a measured boundary of the method.

### What would falsify this idea

If CPGD-Gate's decomposition error rate at gate pass is no lower than the LLScenes render-vs-source baseline's, or if the gain is uniform across textured and textureless subsets rather than concentrated where geometry-albedo collinearity is predicted to be worst, then the central claim that factor-subspace projection detects compensating errors is wrong. Likewise, if the no-probe ablation matches the full gate on compensating-error scenes, the decomposition term is not doing the work we attribute to it; and if the synthetic ROC shows R_dec no better than R_obs under known compensating perturbations, the local identifiability assumption is empirically false.

## References

1. LLScenes: A Dataset of High-Fidelity 3D Scenes Modeled Agentically from Real-World Scans
