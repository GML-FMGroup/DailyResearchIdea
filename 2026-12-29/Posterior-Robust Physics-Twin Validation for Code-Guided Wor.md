# Posterior-Robust Physics-Twin Validation for Code-Guided World Action Models

## Motivation

Code2World2Action (Coding-WAM) verifies a coding agent's manipulation program by executing it in a physics twin reconstructed from a single RGB-D image, so the revision loop treats one inferred twin as a sufficient statistic for the true scene's geometry, mass, and friction. Because reconstruction from one depth view leaves those physical parameters underdetermined, a program that succeeds in the inferred twin can fail on the real robot when the true parameters lie outside the single-point twin, and the loop has no mechanism to detect or bound this gap before rendering the twin video that the world action model follows.

## Key Insight

A plan's executability under the true scene is governed by the worst case over the posterior of physical parameters consistent with the observed multi-view RGB-D data, so a plan is robust exactly when it succeeds across the support of that posterior rather than at a single reconstruction point.

## Method

**What it is.** Posterior-Robust Twin Validation (PRTV) augments the Coding-WAM loop with a multi-view reconstruction ensemble and a posterior-support validation gate: it takes multi-view RGB-D frames plus a language instruction and returns an accepted program and twin video only when the program succeeds across a set of twin parameters consistent with the reconstruction posterior, otherwise it returns a counterexample rollouts set that drives further program revision.

**Load-bearing assumption (stated explicitly).** PRTV assumes that the M=8 stochastic TSDF reconstructions with per-pixel depth noise sigma_d = 0.01 m and material-conditioned mass/friction samples are calibrated draws from the true posterior q(geometry, mass, friction | multi-view RGB-D), so that 'the program succeeds in all sampled twins' is equivalent to 'the program succeeds across the plausible physical-parameter support of the real scene'. This assumption is not verified by construction: the sampler is a hand-specified generative perturbation model, TSDF fusion of noisy depth produces spatially correlated, view-dependent surface bias, and mass/friction are not identifiable from RGB-D (they are prior-dominated). PRTV therefore treats the ensemble as an empirical support set and reports the calibration check and the fallback rejection criterion described in PHASE 1.5 below rather than claiming posterior equivalence.

**How it works.**

```pseudocode
PHASE 1: Multi-view posterior twin ensemble
  inputs: RGB-D frames {I_k, D_k}_{k=1..K} (K=3-5 views, robot head + wrist + 1-2 fixed)
  for m in 1..M (M=8):
      theta_m ~ q(geometry, mass, friction | {I_k, D_k})
      # posterior approximated by M independent stochastic
      # reconstructions: per-view depth back-projection -> TSDF fusion
      # with per-pixel depth noise sigma_d ~ N(0, 0.01^2 m^2),
      # then object-level mass/friction sampled from a
      # Gaussian-mixture prior conditioned on material
      # classification from RGB + contact-friction lookup
      build physics twin T(theta_m)
  compute posterior-support set S = {theta_m} (M twins)

PHASE 1.5: Calibration check and bias fallback (runs before the gate)
  # (a) Geometry calibration: for each object, compute per-surface-point
  #     variance from reprojection disagreement across the K views;
  #     flag points with missing depth (transparent/specular) as unobservable.
  # (b) Parameter calibration: on a held-out calibration set of 64 real
  #     objects with measured mass and friction, report empirical coverage
  #     of the sampled mass/friction intervals and calibration error.
  # (c) Fallback: if the fraction of unobservable surface points on any
  #     task-relevant object exceeds 0.20, or if calibration coverage on
  #     the held-out set falls below 0.80, mark the task REJECT_UNCALIBRATED
  #     and do not render a twin video.

PHASE 2: Coding agent with posterior-support gate
  program p ~ coding_agent(instruction, T(theta_0))   # theta_0 = MAP twin
  loop (max R=6 revisions):
      outcomes = []
      for theta_m in S:
          rollout = simulate(p, T(theta_m), max_steps=200)
          outcomes.append((m, rollout.success, rollout.failure_step,
                           rollout.contact_forces))
      # robustness gate: accept iff EVERY sampled twin succeeds
      if all(success for _, success, _, _ in outcomes):
          accepted = p; break
      else:
          # counterexample-guided revision: hand the coding agent
          # the failing twins' failure_step and contact_force traces
          failing = [(m, fs, cf) for m, ok, fs, cf in outcomes if not ok]
          p ~ coding_agent.revise(p, failing, T(theta_0))
  if not accepted after R revisions:
      return REJECT (no twin video rendered)

PHASE 3: Twin video from accepted robust plan
  render accepted rollout from robot viewpoint -> twin video V
  WAM follows V in closed loop with live observations (unchanged from Coding-WAM)
```

**Why this design.** We chose an ensemble of M=8 stochastic TSDF reconstructions over a single MAP twin because the failure mode we target is precisely the single-point sufficient-statistic assumption, and an ensemble gives an empirical support set without requiring a tractable analytic posterior over fused geometry; the cost is 8x simulation per revision, which we accept because the coding agent's revision loop is the bottleneck, not simulation throughput. We chose an all-success robustness gate over a probabilistic success-rate threshold because a plan that fails in even one plausible twin is a plan whose twin video would mislead the WAM, and a threshold would reintroduce a tunable that hides that failure; the cost is that near-boundary tasks may be rejected and require more revisions. We chose counterexample-guided revision feeding failing twins' contact-force traces over generic retry because the failure traces localize which physical parameter (mass vs friction vs geometry) caused the failure, letting the coding agent target the right program edit; the cost is a richer prompt and slightly slower revision. Unlike standard domain randomization (which samples parameters from a fixed prior and trains a policy), PRTV conditions the support set on the observed multi-view RGB-D data and uses it as an acceptance gate over a symbolic program, so an expert would not describe it as a variant of domain randomization, and unlike Coding-WAM it never accepts a plan validated at a single inferred twin.

**Why it measures what we claim.** The posterior-support set S operationalizes 'feasibility under scene-reconstruction error' because the assumption that the M stochastic TSDF reconstructions with per-pixel depth noise and material-conditioned mass/friction samples are draws from the true posterior q(geometry, mass, friction | RGB-D) makes 'succeeds in all theta_m in S' equivalent to 'succeeds across the plausible parameter support'; this assumption fails when the reconstruction ensemble is systematically biased (e.g., a transparent or specular object whose depth is missing in all views), in which case S reflects the bias of the reconstruction process rather than the true physical uncertainty. The all-success gate operationalizes 'robust executability' because the assumption that simulation fidelity is adequate within each twin makes success in simulation equivalent to success on the robot; this assumption fails when contact dynamics or deformable-object physics are mis-modeled, in which case the gate measures simulator-consistent success rather than real-robot success. The counterexample contact-force traces operationalize 'localized infeasibility' because the assumption that the failing twin's parameter deviation is the dominant cause of failure makes the trace diagnostic; this assumption fails when multiple parameters interact nonlinearly, in which case the trace reflects a confounded cause. The PHASE 1.5 calibration check operationalizes 'posterior support' because the assumption that held-out coverage and reprojection variance measure the sampler's fidelity to q(theta | RGB-D) makes coverage and unobservable-point fraction direct diagnostics of the load-bearing assumption; this assumption fails when the calibration set is not representative of the test scenes, in which case the check reflects calibration-set bias rather than posterior miscalibration.

## Contribution

(1) Posterior-Robust Twin Validation (PRTV), a validation gate that replaces Coding-WAM's single-twin acceptance with an all-success check across a multi-view reconstruction posterior ensemble and feeds failing-twin contact traces back to the coding agent. (2) A design principle that a code-guided world action model's twin video should only be rendered from a program that is robust across the reconstruction posterior, not merely successful in one inferred twin. (3) A multi-view RGB-D posterior twin ensemble construction with per-pixel depth noise and material-conditioned mass/friction sampling for manipulation scenes.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | RoboCasa/RoboCasa-100 multi-view manipulation suite | Multi-view RGB-D plus contact-rich tasks expose reconstruction error |
| Calibration set | 64 real objects with measured mass and friction | Grounds the posterior-support claim in measured uncertainty |
| Primary metric | Real-robot task success rate under viewpoint and property shift | Directly tests robust executability, not just simulation success |
| Secondary metric | Posterior coverage and calibration error of sampled mass/friction intervals | Measures whether the ensemble matches held-out ground truth |
| Baseline | Coding-WAM | Tests single-twin validation versus posterior-support gate |
| Baseline | Domain-randomized Coding-WAM | Tests whether conditioning on observed RGB-D matters |
| Baseline | Posterior-conditioned domain randomization | Tests ensemble itself versus acceptance-gate semantics |
| Baseline | ReViWo-style world model policy | Tests whether a learned view-invariant world model suffices |
| Ablation-of-ours | PRTV without all-success gate | Isolates the acceptance criterion from the ensemble itself |
| Ablation-of-ours | PRTV with M=4 and cached twin ensemble | Tests feasibility and sensitivity to ensemble size |

### Why this setup validates the claim

The central claim is that validating a symbolic program against a posterior-support set of twins, rather than a single MAP twin, produces twin videos that remain executable under reconstruction and physical-property uncertainty. Coding-WAM is the right primary baseline because it shares the entire Code2World2Action pipeline and differs only in accepting a plan from one inferred twin; any gain therefore isolates the contribution of posterior-support validation. The domain-randomized variant tests whether the benefit comes merely from sampling more physics parameters, while the posterior-conditioned domain-randomization baseline samples the same M parameter draws from the same reconstruction posterior but selects a policy rather than gating a symbolic program, isolating the acceptance-gate semantics as the novel contribution. ReViWo tests whether a learned view-invariant world model can substitute for explicit multi-twin validation. The no-gate ablation is essential: if PRTV without the all-success gate performs like full PRTV, the gate is not doing the claimed work. The calibration set and coverage metric directly test the load-bearing assumption that the M stochastic TSDF reconstructions and material-conditioned samples are calibrated draws from the true posterior; without this check, the support set S could reflect sampler bias rather than physical uncertainty. Real-robot success rate under controlled viewpoint and object-property shifts is the right metric because the claim is about executability of the rendered twin video, not about simulation-only robustness; simulator success alone would be confounded by the very fidelity assumption the idea acknowledges. The M=4 cached-ensemble ablation establishes feasibility and reports wall-clock and simulation cost per revision.

### Expected outcome and causal chain

**vs. Coding-WAM** — On a case where the MAP twin underestimates an object's mass or friction, Coding-WAM produces a program that succeeds in its single twin but generates a twin video whose contact timing is wrong, so the WAM follows a plan that slips or stalls on the real robot. Our method instead rejects that program because at least one posterior twin fails, revises using the failing twin's contact-force trace, and renders a video from a plan that succeeds across the support set. We expect a noticeable real-robot success gap concentrated on contact-rich, property-ambiguous tasks, with near-parity on visually clean, low-contact tasks.

**vs. Domain-randomized Coding-WAM** — On a case where the scene's true geometry is well observed but the fixed prior samples implausible masses, the domain-randomized baseline accepts programs tuned to parameters inconsistent with the observed RGB-D, producing overly conservative or mistimed motions. Our method conditions the support set on the multi-view reconstruction, so its accepted plan reflects the actual scene's plausible property range rather than a generic prior. We expect our method to outperform domain randomization specifically on tasks where the observed scene narrows the plausible parameter range, and to be comparable where the prior is already well matched.

**vs. Posterior-conditioned domain randomization** — This baseline uses the same M=8 posterior draws but selects a policy instead of gating a symbolic program. We expect it to close part of the gap to Coding-WAM but to underperform PRTV on contact-rich tasks because it lacks the explicit all-success acceptance criterion over the program; the remaining gap isolates the gate semantics as the contribution.

**vs. ReViWo-style world model policy** — On a case with a novel camera position or frequent viewpoint disturbance, the ReViWo-style policy degrades because its view-invariant representation still must infer physical properties from visual features without an explicit reconstruction posterior, so its imagined rollout can be confidently wrong. Our method instead builds explicit twins from multi-view RGB-D and gates the program on simulated success across that ensemble, so viewpoint disturbance changes the support set rather than silently corrupting the plan. We expect our method to retain success under viewpoint shift where the learned world model drops, with the gap largest under combined viewpoint and property ambiguity.

**Calibration and fallback** — On the 64-object calibration set, we expect empirical coverage of the sampled mass/friction intervals to be reported alongside calibration error; if coverage falls below 0.80 or the unobservable-point fraction exceeds 0.20 on a task-relevant object, PHASE 1.5 returns REJECT_UNCALIBRATED and no twin video is rendered. We expect this fallback to trigger on transparent/specular objects and to prevent the all-success gate from silently measuring simulator-consistent rather than real-robot success.

### What would falsify this idea

If PRTV's gain over Coding-WAM is uniform across all task subsets rather than concentrated on contact-rich, property-ambiguous, and viewpoint-disturbed cases, then the posterior-support gate is not targeting the predicted failure mode and the central claim is unsupported. Likewise, if the no-gate ablation matches full PRTV on real-robot success, the all-success acceptance criterion is not the causal mechanism; and if calibration coverage on the 64-object set is below 0.80 while PRTV still reports gains, the support set is not a calibrated posterior and the claim must be restated as empirical ensemble robustness.

## References

1. Code2World2Action: Code-Guided World Action Models
