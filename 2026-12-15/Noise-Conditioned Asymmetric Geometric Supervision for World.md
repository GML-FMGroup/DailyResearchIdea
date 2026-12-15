# Noise-Conditioned Asymmetric Geometric Supervision for World Action Models

## Motivation

AuxGeoWAM supervises a world action model backbone through an auxiliary geometry diffusion transformer trained on ground-truth XYZ point maps, so the geometric gradients that shape the policy's visual features are only ever exercised on error-free targets. Because the auxiliary branch is removed at inference, any geometric error induced by estimated depth cannot be corrected by the policy at deployment, meaning the robustness of the geometry-supervised backbone features to estimated-target noise is structurally untested. The root cause is that clean-target training optimizes the auxiliary denoiser for exact reconstruction, which lets the backbone's geometric gradient pathway specialize to an error distribution it will never see when supervision comes from a depth estimator.

## Key Insight

Training the auxiliary geometry denoiser on a controlled mixture of clean and depth-estimator-corrupted targets makes the backbone's geometric gradient pathway a conditional expectation over target noise rather than a point estimate, so the features it supervises remain aligned with the true scene geometry even when the auxiliary branch is absent at inference.

## Method

**What it is.** Noise-Aware Asymmetric Geometric Supervision (NAAGS) is a training procedure for the AuxGeoWAM auxiliary geometry diffusion transformer that replaces clean ground-truth XYZ point-map targets with a controlled mixture of clean targets and targets corrupted by noise sampled from a realistic depth-estimator error distribution, while preserving the fixed asymmetric attention that lets geometry tokens read backbone visual features but blocks the policy from reading geometry tokens. Inputs are the backbone visual features, the current and future XYZ point maps, and a per-sample noise-conditioning scalar; outputs are the trained backbone weights and the auxiliary denoiser weights, with the auxiliary branch removed at inference exactly as in AuxGeoWAM.

**Load-bearing assumption (stated explicitly).** NAAGS assumes that injecting depth-estimator-corrupted XYZ targets into the auxiliary geometry denoiser's training loss actually changes the geometric gradient that reaches the backbone visual features, rather than being absorbed by the auxiliary denoiser's own parameters. Because the asymmetric attention blocks any forward path from geometry tokens into the policy, the only channel from the auxiliary branch to the backbone is the gradient of loss_geo with respect to F. A diffusion denoiser conditioned on (t, c) has enough capacity to explain the injected residual eps using t and c alone, so the corruption magnitude could be absorbed by the conditioning variable and the denoiser weights, leaving the gradient into F nearly identical to the clean-target case. NAAGS therefore treats the noise-conditioning scalar c as a signal that must act on the backbone rather than only on the denoiser: c is a scalar in [0,1] with no learned embedding, and the denoiser's conditioning path is a single linear projection of c added to the timestep embedding, so the denoiser cannot use c to fully explain spatially structured corruption. The claimed mechanism is verified, not assumed, by the feature-alignment diagnostic and the c-ablation described in the experiment.

**How it works.**

```pseudocode
# Per training minibatch
# Inputs: visual features F = backbone(obs); clean targets G* = XYZ maps from GT depth
#         error model E = empirical depth-estimator error distribution
#         mixture rate p_noisy = 0.5; noise scale sigma in [0, sigma_max], sigma_max = 0.05 m

1. Sample corruption mask m ~ Bernoulli(p_noisy) per (sample, timestep)
2. If m == 1:
       eps ~ E                      # residual depth error: per-pixel bias + spatially correlated
                                    # Gaussian field, fit to residuals of a held-out depth estimator
       G_tilde = G* + lift_to_XYZ(eps)   # corrupted XYZ target
       c = ||eps||_2 / sigma_max         # noise-conditioning scalar in [0,1]
   Else:
       G_tilde = G*; c = 0
3. Geometry diffusion transformer D_theta(G_tilde_t, t, c | F):
       # fixed asymmetric attention: geometry tokens attend to F, F never attends to geometry tokens
       # c enters only as a scalar added to the timestep embedding via one linear layer (no learned
       # c-embedding), so the denoiser cannot absorb spatially structured corruption through c alone
       predict noise eps_hat; loss_geo = MSE(eps_hat, eps_true)   # eps_true = 0 for clean samples
4. Backbone loss: loss_policy = world_action_model_loss(F)   # unchanged from AuxGeoWAM
5. Total loss = loss_policy + lambda_geo * loss_geo,  lambda_geo = 1.0
6. Backprop: gradients flow through F into the backbone; asymmetric attention blocks any
   forward path from geometry tokens into the policy head.
7. At inference: discard D_theta; run backbone(F) only.
```

**Why this design.** We chose a per-sample Bernoulli mixture of clean and corrupted targets over training exclusively on noisy targets because an exclusively noisy signal would bias the geometric gradient pathway toward the estimator's systematic error, accepting the cost that the mixture rate p_noisy becomes a hyperparameter that must be swept. We chose to condition the denoiser on a scalar noise magnitude c rather than an unobserved noise distribution because conditioning lets the same denoiser interpolate between exact reconstruction and noise-tolerant reconstruction, accepting the cost that c must be computable from the corruption process at training time and is set to zero at inference. We chose to preserve AuxGeoWAM's fixed asymmetric attention rather than allowing the policy to read geometry tokens because the inference-time branch removal is the property that makes the supervision free at deployment, accepting the cost that the policy cannot use geometry tokens to correct residual error. A domain expert would not describe NAAGS as a variant of standard denoising diffusion training, because standard training treats target noise as an artifact to be removed whereas NAAGS treats the noise distribution as the supervision signal that determines which backbone features receive geometric gradient, and the asymmetric-attention pathway is what makes that signal act on the backbone without creating a forward dependency.

**Why it measures what we claim.** The mixture rate p_noisy measures the fraction of geometric supervision that is exposed to realistic estimator error because the corruption process E is assumed to match the deployment-time depth estimator's error distribution; this assumption fails when the deployment estimator has a different error structure (e.g., structured occlusion errors not present in E), in which case p_noisy reflects training-time exposure rather than deployment robustness. The noise-conditioning scalar c measures the magnitude of target corruption because the corruption is assumed to be additive in depth and liftable to XYZ without nonlinear distortion; this assumption fails under large perspective or calibration errors, in which case c reflects nominal rather than effective geometric error. The geometric loss MSE(eps_hat, eps_true) measures how well the denoiser explains the injected noise because the injected noise is assumed to be the only source of target deviation; this assumption fails when clean targets themselves contain simulator bias, in which case the loss reflects unmodeled target error. The downstream policy success rate after branch removal measures whether the backbone's geometric gradient pathway was shaped by the noisy supervision because the backbone is assumed to be the only carrier of geometric information at inference; this assumption fails if the policy head memorizes task-specific cues that bypass geometry, in which case success reflects cue memorization rather than geometric robustness. The linear-probe error on true XYZ point maps from backbone features measures whether the backbone's geometric gradient pathway remains aligned with true geometry under injected noise because the probe is assumed to read geometry only from the backbone features; this assumption fails if the probe exploits task-specific appearance cues correlated with geometry, in which case probe error reflects cue correlation rather than geometric alignment.

## Contribution

(1) A noise-aware training procedure for an auxiliary geometry diffusion transformer that conditions geometric supervision on a controlled mixture of clean and depth-estimator-corrupted XYZ point maps while preserving the detached asymmetric-attention pathway. (2) A design principle that geometric gradient pathways in world action models should be trained under the target-noise distribution they will encounter at deployment, rather than under clean-target reconstruction alone. (3) An evaluation protocol that separates the effect of target-noise training from the effect of the auxiliary branch itself by comparing branch-removed policies across clean-only, noisy-only, and mixed supervision.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Robotic manipulation simulation with GT depth | Provides clean geometric targets and controlled corruption |
| Primary metric | Success rate after branch removal | Measures deployment robustness without geometry tokens |
| Diagnostic metric | Linear-probe XYZ error on backbone features | Directly tests whether features remain geometrically aligned |
| Baseline | AuxGeoWAM clean-target supervision | Tests whether noisy targets improve robustness |
| Baseline | AuxGeoWAM noisy-only supervision | Tests whether clean/noisy mixture prevents bias |
| Baseline | Standard diffusion policy without geometry | Tests whether geometric pathway is necessary |
| Ablation-of-ours | NAAGS with p_noisy=0 | Isolates contribution of noise mixture |
| Ablation-of-ours | NAAGS with c removed (c=0 always) | Tests whether conditioning signal reaches backbone |
| Ablation-of-ours | NAAGS with E mismatched to deployment estimator | Tests robustness to error-model mismatch |

### Why this setup validates the claim

The central claim is that replacing clean geometric targets with a controlled mixture of clean and realistically corrupted XYZ targets, while preserving asymmetric attention and branch removal, shapes the backbone's geometric gradient pathway for better deployment robustness. Clean-target AuxGeoWAM tests whether any benefit comes from geometric supervision alone; noisy-only supervision tests whether the mixture is needed to avoid biasing the gradient pathway toward estimator error; a standard diffusion policy without geometry tests whether the geometric pathway matters at all. The ablation with p_noisy=0 isolates the noise-mixture contribution from the rest of NAAGS. The ablation with c removed tests the load-bearing assumption that the noise-conditioning signal reaches the backbone rather than being absorbed by the denoiser: if removing c does not change the result, the corruption is being absorbed by the auxiliary branch and the claimed mechanism is not active. The linear-probe diagnostic directly measures whether backbone features remain aligned with true XYZ geometry under injected noise, grounding the claim that NAAGS shapes the backbone rather than only the denoiser. Success rate after branch removal is the right primary metric because it directly measures whether the backbone carries useful geometric information when the auxiliary branch is discarded, which is the property the method claims to improve. A falsifiable test requires the gain to concentrate where predicted: tasks or instances with realistic depth-estimator error, not uniformly across all tasks.

### Expected outcome and causal chain

**vs. AuxGeoWAM clean-target supervision** — On a case where the deployment depth estimator introduces a few centimeters of bias near an occlusion boundary, clean-target AuxGeoWAM produces a missed grasp or misplaced object because its geometric gradient never exposes the backbone to realistic target error. Our method instead injects estimator-like corruption into a fraction of targets and conditions the denoiser on noise magnitude, so the backbone learns features that remain geometrically informative under that error. We expect a noticeable success-rate gap on error-sensitive tasks but near parity on clean, unoccluded tasks, and a lower linear-probe XYZ error for NAAGS features under injected noise.

**vs. AuxGeoWAM noisy-only supervision** — On a case where the estimator has a systematic bias, noisy-only supervision produces a backbone whose geometric gradient is pulled toward that bias because every target is corrupted and the denoiser cannot anchor to exact geometry. Our method instead mixes clean and corrupted targets, so the denoiser interpolates between exact reconstruction and noise-tolerant reconstruction while the backbone retains an unbiased geometric anchor. We expect noisy-only to underperform on clean or low-error instances, while NAAGS maintains parity there and still gains under realistic error.

**vs. Standard diffusion policy without geometry** — On a case requiring precise relative 3D placement, the standard policy produces imprecise actions because it has no geometric gradient pathway and must infer geometry only from appearance. Our method instead uses asymmetric geometric supervision to shape backbone visual features without creating a forward dependency on geometry tokens, so the policy benefits at inference after branch removal. We expect NAAGS to show a larger success advantage on geometry-demanding tasks than on appearance-dominated tasks.

**vs. NAAGS with c removed** — If the noise-conditioning scalar is removed (c=0 always), the denoiser must absorb the injected corruption entirely through its own weights, so the gradient into F should be closer to the clean-target case and the success-rate gain should shrink. We expect the c-removed ablation to fall between clean-target AuxGeoWAM and full NAAGS; if it matches full NAAGS, the conditioning signal is not what carries the benefit and the load-bearing assumption is false.

**vs. NAAGS with E mismatched to deployment estimator** — When the training corruption distribution E differs from the deployment estimator's error structure (e.g., E has no occlusion-boundary bias), the mixture no longer exposes the backbone to the errors it will face at deployment. We expect the gain over clean-target AuxGeoWAM to shrink or vanish under mismatch, confirming that the benefit comes from matching E to deployment error rather than from generic target perturbation.

### What would falsify this idea

If NAAGS's gain over clean-target AuxGeoWAM is uniform across tasks rather than concentrated on instances with realistic depth-estimator error, or if the p_noisy=0 ablation matches NAAGS everywhere, then the claimed noise-aware geometric supervision mechanism is not what produces the improvement and the central idea is wrong. If the c-removed ablation matches full NAAGS or the linear-probe XYZ error does not improve under NAAGS, the load-bearing assumption that corruption changes the geometric gradient reaching the backbone is false.

## References

1. AuxGeoWAM: Auxiliary Geometry Denoising for World Action Models
