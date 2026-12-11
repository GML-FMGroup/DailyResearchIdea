# Trust-Region Latent Projection for Bounded Drift in Pixel-Space Diffusion Editing

## Motivation

Pixel-space programmatic editing pipelines such as Code as Pixels (E5, E10) decode the one-step clean latent estimate, let a coding agent edit pixels, and re-encode before denoising — but the re-encoded latent is accepted unconditionally, so repeated edits can push the estimate off the joint image-condition manifold with no per-step bound on how far it has drifted. The same gap appears in unified conditional diffusion frameworks (E4, E11) and ControlNet-style adapters (E1, E7, E3, E8): none of them defines a per-step consistency invariant that constrains the decoded estimate to remain in a certified neighborhood of the target condition after an external edit. The structural reason is that all of these methods treat the clean estimate as a free variable at every step, so the only thing tying successive estimates together is the denoiser's implicit prior, which is not a certificate and does not compose across refinement rounds.

## Key Insight

The one-step clean latent estimate admits a closed-form local trust region — the set of latents whose decoded pixels remain within an ε-ball of the condition-consistent manifold — computable from the diffusion model's own score at the current noise level, so a projection onto that region after every programmatic edit converts an unbounded drift process into a bounded one without retraining.

## Method

**What it is.** TRACE (Trust-Region Anchored Clean-estimate Editing) wraps the Code-as-Pixels loop with a per-step projection: given a frozen text-to-image diffusion model, a text prompt, an optional spatial condition, and a coding-agent edit program, TRACE produces an edited image together with a per-round drift certificate (the projected residual norm) and a hard cap on cumulative drift.

**How it works.**

```pseudocode
Input: frozen diffusion model f_theta, prompt p, condition c (optional),
       edit program E (from coding agent), total steps T, edit step t_e,
       trust radius eps, anchor weight lambda, max rounds R

1. ANCHOR PASS (once, before any edit):
   x_T ~ N(0, I)
   run reverse diffusion to t_e, recording x_{t_e}^0 := f_theta(x_{t_e}, t_e, p, c)
   decode z_anchor := D(x_{t_e}^0)              # pixel anchor

2. FOR round r = 1..R:
   a. DECODE: z_r := D(x_{t_e}^0)
   b. EDIT:   z_r' := E(z_r)                     # coding-agent pixel edit
   c. RE-ENCODE: x_hat := Enc(z_r')
   d. LOCAL SCORE: g := grad_x log q_{t_e}(x_hat | p, c)
                 # via f_theta's noise prediction: g = (f_theta(x_hat,t_e,p,c) - x_hat)/sigma_{t_e}^2
   e. TRUST-REGION RADIUS: eps_r := eps * sqrt( (1 - alpha_bar_{t_e}) / (1 - alpha_bar_{t_e-1}) )
                 # signal-to-noise-scaled radius, alpha_bar from the model's schedule
   f. PROJECTION:  delta := x_hat - x_{t_e}^0
                   if ||delta|| > eps_r:
                       x_proj := x_{t_e}^0 + eps_r * delta / ||delta||
                   else:
                       x_proj := x_hat
   g. ANCHOR BLEND: x* := (1 - lambda) * x_proj + lambda * x_{t_e}^0
                 # lambda in [0.05, 0.2]; pulls toward the pre-edit anchor
   h. DRIFT CERTIFICATE: r_r := ||x* - x_{t_e}^0|| / eps_r ; log(r_r)
   i. DENOISE: x_{t_e-1} := DDIM_step(x*, t_e, p, c)
      continue reverse diffusion to x_0; set x_{t_e}^0 := f_theta(x_{t_e}, t_e, p, c)
      # re-anchor for next round
3. RETURN x_0 and the sequence {r_r}
```

**Why this design.** We chose a closed-form projection onto an SNR-scaled ε-ball (step f) over a learned trust-region predictor because the diffusion model's own score already defines the local geometry of the clean-estimate manifold at step t_e, and introducing a learned head would require training data that the training-free Code-as-Pixels pipeline (E5, E10) is explicitly designed to avoid — accepting the cost that the radius is a heuristic function of the noise schedule rather than an exact geodesic distance. We chose to re-anchor to the pre-edit clean estimate at every round (step g, and the re-anchoring in step i) rather than anchoring to the original prompt-conditioned estimate from round 0, because the pre-edit estimate is the closest certified point on the manifold to the agent's intended edit, so anchoring there preserves edit intent while bounding drift — accepting the cost that a sequence of edits that each individually stay inside ε can still accumulate up to R·ε drift, which the logged certificate makes explicit rather than hides. We chose to log a per-round normalized residual r_r (step h) rather than a scalar pass/fail because downstream users (and the coding agent itself) need a graded signal to decide whether to shrink the edit or request a re-anchor — accepting the cost of one extra scalar per round. A domain expert would not describe TRACE as a variant of Code as Pixels: Code as Pixels accepts whatever latent the re-encoder produces and relies on the denoiser to clean it up, whereas TRACE intervenes on the latent before denoising with an explicit projection whose radius is derived from the model's own score and noise schedule — the mechanism is a constrained optimization step, not a decode-edit-encode loop.

**Why it measures what we claim.** The normalized residual `r_r = ||x* - x_{t_e}^0|| / eps_r` measures per-step drift from the condition-consistent manifold because we assume the score `grad log q_{t_e}` evaluated at `x_hat` is a faithful local normal to that manifold at the current noise level; this assumption fails when `t_e` is large enough that the score is dominated by the prior rather than the condition (early-step editing), in which case `r_r` reflects proximity to the unconditional prior rather than to the target condition. The trust radius `eps_r` measures the permissible edit magnitude because we assume the SNR scaling `(1-alpha_bar_{t_e})/(1-alpha_bar_{t_e-1})` tracks the local curvature of the clean-estimate manifold; this assumption fails when the model's schedule is badly mismatched to the actual data distribution, in which case `eps_r` is a schedule artifact rather than a curvature estimate. The anchor blend weight `lambda` measures how much edit intent we are willing to trade for stability because we assume the pre-edit estimate `x_{t_e}^0` is itself within the trust region of the condition — an assumption that fails if a prior round already drifted, in which case `lambda` propagates rather than corrects the drift, which is why the certificate is logged per round rather than only at the end.

**Assumption A (manifold-normal assumption).** The projection in step (f) uses only the direction `delta = x_hat - x_{t_e}^0` and the scalar radius `eps_r`; the score `g` computed in step (d) is not used in the projection. Therefore, the operation is a generic Euclidean ball projection around the previous iterate, which bounds distance to `x_{t_e}^0`, not to the condition manifold. The claim that `r_r` measures distance-to-condition-manifold rests on Assumption A: that `grad log q_{t_e}(x_hat|p,c)` is a faithful local normal to the condition-consistent manifold at `t_e`. This assumption fails when `t_e` is large enough that the score is prior-dominated, or when a prior round has already drifted so that the anchor `x_{t_e}^0` is off-manifold. In these cases, `r_r` reflects proximity to a biased iterate rather than to the target condition. We make this assumption explicit and test it in the experiment section.

## Contribution

["TRACE: a training-free per-step trust-region projection operator for pixel-space programmatic diffusion editing, with an SNR-scaled radius derived from the frozen model's own score and noise schedule, plus a per-round drift certificate.", 'A design principle: anchoring the post-edit latent to the pre-edit clean estimate (rather than to the round-0 estimate or to the re-encoded latent) is what converts an unbounded decode-edit-encode loop into a bounded one, with the bound made explicit as R·ε.', 'A diagnostic protocol that reports per-round normalized residual trajectories, exposing when the score-based trust region is a poor proxy for condition-consistency (e.g., early-step edits).']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | T2I spatial-condition benchmarks (edges, depth, segmentation) | Exercises control types where drift is measurable |
| Primary metric | Per-round normalized drift r_r plus condition error | Directly tests the certificate claim |
| Baseline | Code as Pixels (unconstrained decode-edit-encode) | Isolates value of the projection step |
| Baseline | ControlNet++ | Tests against trained controllability SOTA |
| Baseline | CPO (condition preference optimization) | Tests against preference-tuned controllability |
| Ablation-of-ours | TRACE without trust-region projection (lambda only) | Isolates projection from anchor blending |
| Ablation-of-ours | TRACE with Euclidean projection (original) vs. score-metric projection | Tests whether the score direction is the steepest condition-violation axis |

### Why this setup validates the claim

The central claim is that an explicit, score-derived trust-region projection between the coding agent's pixel edit and the denoiser converts an unconstrained drift-prone loop into a bounded one, and that the logged normalized residual is a faithful per-round certificate of that bound. Code as Pixels is the right primary baseline because it shares our exact decode-edit-encode substrate and differs only in the intervention we add — any gap therefore isolates the projection mechanism rather than confounding it with architecture or training. ControlNet++ and CPO test the complementary sub-claim that a training-free constrained step can rival trained controllability methods on condition fidelity, so a win over them (or parity at lower cost) is what makes the certificate practically meaningful. The no-projection ablation is the load-bearing control: if removing step (f) does not degrade drift behavior, the projection is doing nothing and the certificate is measuring noise. The normalized residual r_r is the correct metric because it is exactly the quantity the method claims to bound; a metric like FID or CLIP score would not distinguish bounded from unbounded drift and could reward the baseline for drifting in visually plausible directions. The Euclidean vs. score-metric ablation directly tests Assumption A: if the score direction is a faithful local normal, then projecting along the score direction should reduce condition error more than projecting along the Euclidean direction, and the correlation between r_r and measured condition error should be high.

### Expected outcome and causal chain

**vs. Code as Pixels** — On a case where the coding agent makes a large pixel edit (e.g., repositioning several objects in a layout), the baseline re-encodes the edited image and lets the denoiser absorb whatever latent displacement results, so a single aggressive edit can push the clean estimate far off the condition-consistent manifold and later rounds compound it, yielding visible condition violation and multi-turn drift. Our method instead projects the re-encoded latent back inside an SNR-scaled ε-ball around the pre-edit anchor before denoising, because the score at the edit step defines the local manifold normal, so the displacement is capped per round. We expect a clear gap concentrated on large-edit and multi-round subsets, with near-parity on small single edits where the projection rarely binds.

**vs. ControlNet++** — On a case where the spatial condition demands precise pixel-level alignment (e.g., a depth map with thin structures), the baseline's single-step low-noise optimization leaves high-noise timesteps unconstrained and introduces approximation error, so control fidelity degrades exactly where fine structure matters. Our method instead constrains the edit at the chosen step using the model's own score and noise schedule, without back-propagating through sampling, so the constraint applies where the edit is injected. We expect a modest but consistent reduction in condition error on fine-structure subsets, with the advantage growing as edit magnitude increases.

**vs. CPO** — On a case where controllability and image quality trade off (e.g., a pose condition with unusual limb configurations), the baseline's preference learning over control conditions still requires curated winning/losing pairs and can under-serve rare conditions, so error remains elevated on the tail. Our method instead needs no preference data and bounds drift directly at inference, so it should hold condition error on tail cases without a curated pair set. We expect comparable average error but a visible advantage on the rare/hard-condition tail, which is the diagnostic signature of a training-free bounded mechanism.

**vs. TRACE without trust-region projection (lambda only)** — On a case where the coding agent makes a large pixel edit, the no-projection ablation applies only the anchor blend (step g) without the projection (step f), so the re-encoded latent can move arbitrarily far from the anchor before blending. We expect the no-projection ablation to show higher r_r and higher condition error than full TRACE, with the gap increasing with edit magnitude and round number, confirming that the projection step is the load-bearing component.

**vs. TRACE with score-metric projection** — On a case where the condition is spatially precise (e.g., edges), the score-metric projection uses the score direction g to define the trust region, while the Euclidean projection uses only the displacement direction. We expect the score-metric projection to yield lower condition error and a higher correlation between r_r and measured condition error, supporting Assumption A that the score is a faithful local normal. If the two projections perform similarly, Assumption A is not supported and the certificate's interpretation is weakened.

### What would falsify this idea

The claim fails if the gain over Code as Pixels is uniform across small and large edits and single versus multi-round settings, rather than concentrated where the projection actually binds; that pattern would mean the certificate is not tracking drift. It also fails if the no-projection ablation matches TRACE on r_r and condition error, showing the projection is inert. Additionally, if the score-metric projection does not outperform the Euclidean projection on condition error, Assumption A is not supported and the certificate's claim to measure distance-to-condition-manifold is invalid.

## References

1. Code as Pixels: Language Model Programs for Better Image Diffusion
