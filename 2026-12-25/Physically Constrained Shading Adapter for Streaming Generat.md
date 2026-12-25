# Physically Constrained Shading Adapter for Streaming Generative Reference Rendering

## Motivation

Current generative reference renderers treat lighting response as an appearance prior learned from reference-conditioned video, so a changed reference can alter shading in ways that are not consistent with the scene geometry or light transport. PixRenderer inherits this assumption: its VAE-free in-context structure conditioning and feature-coupled streaming decoder are designed to preserve geometry and temporal smoothness, not to enforce a physical lighting response, and Diffusion Renderer likewise learns forward and inverse rendering through a video diffusion prior rather than explicit light transport. The structural root cause is that reference structure and illumination are entangled in the generative backbone's features, leaving no mechanism that maps a changed lighting reference to a corresponding change in shading while holding geometry fixed.

## Key Insight

A frozen generative backbone's encoded reference structure can act as a geometry sufficient statistic for a lightweight differentiable shading proxy, so supervision on synthetic relighting pairs forces the proxy to explain reference-induced appearance changes through light transport rather than through appearance interpolation.

## Method

**What it is.** We introduce **PhyShade**, a lightweight differentiable shading adapter attached to a frozen PixRenderer backbone. It takes the backbone's encoded reference structure and a lighting reference, and outputs a per-pixel shading residual that modulates the frozen decoder's RGB output; the adapter is trained only on synthetic relighting pairs while the 5B backbone and streaming decoder remain frozen.

**Load-bearing assumption (stated explicitly).** PhyShade assumes that the frozen structure encoder's latent `z_s` is a colour-invariant geometry sufficient statistic from which a per-pixel normal/depth/albedo proxy can be recovered, and that the frozen decoder's RGB is lighting-neutral, so that a multiplicative SH residual can be attributed to light transport rather than to appearance already baked into the frozen decoder's RGB. This assumption is not guaranteed by PixRenderer: its own abstract states that the 3D VAE 'tints the output with the colours of the reference' and that VAE-Free In-Context Structure Conditioning must 'learn geometry from references with randomly changed colours', i.e. colour/illumination entanglement in the reference encoding is an acknowledged, actively mitigated failure mode rather than an invariant property. We therefore verify the assumption before trusting the SH head, and we make the residual identifiable rather than confounded with the frozen decoder's baked-in shading.

**How it works.**
```pseudocode
# Inputs: reference structure z_s (from PixRenderer VAE-free in-context
# structure conditioning), lighting reference L_ref (image or env map),
# frozen decoder features F (feature-coupled streaming decoder, 4-step distilled)
# Output: shaded frame I_hat

1. z_s = FrozenStructureEncoder(reference_rgb, reference_depth)   # reused across steps
2. F   = FrozenDecoderFeatures(noise, z_s, t)                      # t in {1..4}
3. g   = GeometryProxy(z_s)          # per-pixel normal n, depth d, albedo a
   # GeometryProxy: 4-layer MLP, hidden=256, GeLU, output 3+1+3 channels
   # (n unit-normalised, d, a in [0,1]); trained with normal/depth supervision
   # on synthetic colour-randomised reference augmentation (see step 8)
4. l   = LightProxy(L_ref)           # low-order spherical-harmonic light coefficients
   # LightProxy: 3-layer MLP, hidden=128, GeLU, output 9 SH coefficients
5. shade = DifferentiableSH(n, a, l) # 9-coefficient SH irradiance, no shadows
6. b   = DecoderLightBias(F)         # per-pixel lighting bias regressed from F
   # DecoderLightBias: 2-layer MLP, hidden=128, GeLU, output 3 channels;
   # jointly estimated and subtracted so alpha is identifiable
7. I_hat = (FrozenDecoderRGB(F) - b) * (1 + alpha * shade)  # alpha learnable scalar, init 0.1
8. Loss = L_photo(I_hat, I_gt) + lambda_phys * L_shade(shade, shade_gt)
         + lambda_reg * ||alpha||_1 + lambda_geo * L_geo(g, g_gt)
# L_shade compares SH irradiance against a path-traced reference on synthetic pairs
# L_geo supervises n and d against synthetic ground truth under colour-randomised
# reference augmentation, so geometry is verified recoverable from z_s
# lambda_phys = 0.5, lambda_reg = 1e-3, lambda_geo = 0.1, trained 20k steps,
# batch 8, lr 1e-4
```

**Why this design.** We chose a spherical-harmonic differentiable shading proxy over a full path tracer because SH irradiance is differentiable, cheap, and sufficient for diffuse relighting, accepting that it cannot model specular interreflections or cast shadows; this keeps the adapter lightweight enough to run inside PixRenderer's four-step streaming loop. We chose to freeze the 5B backbone rather than fine-tune it because fine-tuning would entangle the lighting signal with the appearance prior and destroy the temporal smoothness of the feature-coupled streaming decoder, accepting that the adapter can only correct, not regenerate, shading. We chose to condition the proxy on the backbone's encoded reference structure rather than on raw reference pixels because the structure encoder already strips colour and isolates geometry, which is the invariant needed to hold geometry fixed under a lighting change; because that invariance is learned rather than guaranteed, we add the colour-randomised geometry supervision `L_geo` and a linear-probe check of normals from `z_s` before the SH head is trusted. We chose a multiplicative residual over the frozen decoder output rather than replacing the decoder because it preserves PixRenderer's streaming efficiency and motion smoothness while allowing the adapter to be trained with a small synthetic relighting loss; because the frozen decoder may already encode lighting, we jointly estimate and subtract a decoder lighting bias `b` so that `alpha` indexes the fraction of shading explained physically rather than a confounded residual. Unlike Diffusion Renderer, which learns inverse and forward rendering jointly through a video diffusion prior, PhyShade does not learn a rendering prior at all: it imposes an explicit differentiable light-transport proxy on the frozen backbone's geometry code, so a domain expert would not describe it as a variant of Diffusion Renderer's diffusion-based rendering model.

**Why it measures what we claim.** The SH irradiance `shade` measures physical lighting consistency because the assumption that low-order SH irradiance is a sufficient statistic for diffuse shading under the synthetic relighting pairs makes `shade` equivalent to the ground-truth irradiance; this assumption fails when the scene contains strong specularities or cast shadows, in which case `shade` reflects only the diffuse component and the shading loss under-penalizes specular inconsistency. The geometry proxy `g` measures geometry preservation because the assumption that the frozen structure encoder's `z_s` is colour-invariant makes `g` equivalent to scene geometry; this assumption fails when the reference contains geometry-altering edits, in which case `g` reflects the edited structure rather than the original geometry. The residual scale `alpha` measures the degree to which lighting response is delegated to the physical proxy because the assumption that the frozen decoder's RGB is lighting-neutral makes `alpha` equivalent to the fraction of shading explained physically; this assumption fails when the frozen decoder already encodes lighting, in which case `alpha` reflects only the residual correction rather than total lighting response. The decoder lighting bias `b` measures the lighting already baked into the frozen decoder because the assumption that `b` captures the decoder's lighting-dependent component makes `b` equivalent to that baked-in shading; this assumption fails when `b` also absorbs geometry-dependent appearance, in which case `b` reflects a mixture of lighting and appearance rather than lighting alone.

## Contribution

['A lightweight differentiable spherical-harmonic shading adapter (PhyShade) that attaches to a frozen VAE-free streaming generative renderer and enforces a physically constrained lighting response without modifying the 5B backbone.', 'A training design that supervises the adapter on synthetic relighting pairs with a physics-inspired shading loss while keeping the streaming backbone and four-step distillation frozen, enabling relighting and material edits implied by changed references.', 'A diagnostic protocol using SH irradiance error and geometry-consistency checks to distinguish physical shading response from appearance interpolation under reference changes.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | Synthetic relighting pairs with SH ground truth | Directly validates physical shading proxy |
| Primary metric | Relighting consistency (irradiance RMSE) | Detects shading error, not appearance drift |
| Baseline | Frozen PixRenderer | Isolates adapter contribution from backbone |
| Baseline | Diffusion Renderer | Tests claimed non-inheritance from diffusion prior |
| Baseline | Fine-tuned PixRenderer | Tests whether freezing preserves temporal smoothness |
| Baseline | Generic residual adapter (same capacity, no SH) | Tests whether SH proxy adds anything over a residual |
| Ablation-of-ours | PhyShade with alpha fixed at zero | Isolates learnable residual contribution |
| Ablation-of-ours | PhyShade without DecoderLightBias b | Tests identifiability of alpha |
| Diagnostic | Linear probe R^2 of normals from z_s | Verifies geometry recoverability before trusting SH head |
| Diagnostic | Colour-invariance probe of z_s under recolouring | Tests the load-bearing colour-invariance assumption |
| Diagnostic | Lighting-leakage probe of frozen decoder RGB | Measures lighting already baked into decoder output |

### Why this setup validates the claim

The central claim is that an explicit differentiable SH shading proxy, attached to a frozen streaming backbone, improves physical lighting consistency without sacrificing efficiency or temporal smoothness. The synthetic relighting dataset is the right test because it supplies ground-truth irradiance, letting the SH proxy be judged directly rather than through confounded appearance metrics. Frozen PixRenderer tests whether any gain comes from the adapter rather than the backbone; Diffusion Renderer tests the claim that PhyShade is not a variant of a learned diffusion rendering prior; fine-tuned PixRenderer tests whether freezing is necessary to preserve streaming smoothness. The generic residual adapter tests whether the SH proxy is doing work that a same-capacity residual without light transport could not do. The alpha-zero ablation tests whether the learnable residual scale actually delegates shading to the physical proxy, and the no-bias ablation tests whether alpha is identifiable once the decoder's baked-in lighting is explicitly regressed out. The three diagnostics directly test the load-bearing assumption: the linear probe reports R^2 of normals recovered from z_s, the colour-invariance probe measures z_s drift under recolouring, and the lighting-leakage probe measures how much of the frozen decoder's RGB changes under controlled lighting changes. Irradiance RMSE is the right primary metric because it isolates the physical quantity the SH module claims to model, and it will move only if the proxy genuinely captures lighting.

### Expected outcome and causal chain

**vs. Frozen PixRenderer** — On a relighting pair where the reference structure is held fixed but the light direction changes, frozen PixRenderer produces an image whose shading is inherited from the appearance prior rather than the new light, because it has no explicit light-transport pathway. Our method instead computes SH irradiance from the geometry proxy and lighting reference and applies it as a multiplicative residual, so the new light direction is represented explicitly. We expect a clear irradiance-RMSE reduction on relit pairs, with near-parity on pairs whose lighting matches the training prior.

**vs. Diffusion Renderer** — On a case where the lighting reference is a coarse environment map and the scene is diffuse, Diffusion Renderer must infer lighting through its video diffusion prior, which can hallucinate plausible but non-physical shading and is not tied to an explicit irradiance target. Our method instead evaluates a differentiable SH proxy directly against path-traced irradiance, so its shading error is bounded by the SH approximation rather than by prior hallucination. We expect a measurable irradiance-RMSE advantage on diffuse relighting cases, while specular cases should show parity or a small deficit.

**vs. Fine-tuned PixRenderer** — On a streaming sequence with a moving camera and a fixed light, fine-tuning the 5B backbone on relighting pairs risks entangling lighting with appearance and perturbing the feature-coupled decoder, producing temporal flicker or motion discontinuities. Our method instead leaves the backbone and streaming decoder frozen and adds only a per-pixel residual, so temporal smoothness is preserved by construction. We expect comparable irradiance accuracy to fine-tuning but visibly lower frame-to-frame shading jitter on streaming sequences.

**vs. Generic residual adapter (same capacity, no SH)** — A same-capacity residual adapter without the SH light-transport pathway can fit the relighting pairs as an appearance interpolation, so it should match PhyShade on lighting-matched pairs but degrade on relit pairs where the light direction is far from the training prior. Our method instead constrains the residual through SH irradiance computed from the geometry proxy and lighting reference, so its error should stay bounded by the SH approximation. We expect PhyShade to retain its irradiance-RMSE advantage on relit pairs while the generic adapter's advantage shrinks toward zero.

**vs. Ablations and diagnostics** — With alpha fixed at zero, the adapter cannot modulate the decoder output, so irradiance RMSE should return to the frozen-PixRenderer level; if it does not, the learnable residual is not contributing. Without DecoderLightBias b, alpha must absorb the decoder's baked-in lighting, so alpha should drift and irradiance RMSE should degrade on pairs where the decoder's lighting prior is strong; if removing b changes nothing, alpha was already identifiable. The linear probe should report high R^2 of normals from z_s on colour-randomised references; if R^2 is low, the geometry proxy is not recoverable and the SH head is fitting appearance. The colour-invariance probe should show small z_s drift under recolouring; if drift is large, the colour-invariance assumption fails. The lighting-leakage probe should show a measurable change in frozen decoder RGB under controlled lighting changes; if leakage is large, the decoder is not lighting-neutral and the multiplicative residual is confounded.

### What would falsify this idea

If PhyShade's irradiance-RMSE gain over frozen PixRenderer is uniform across lighting-matched and relit pairs rather than concentrated on relit pairs, the adapter is not actually imposing physical shading. If the alpha-zero ablation matches full PhyShade, the learnable residual is not contributing and the physical proxy claim is unsupported. If the linear probe shows low normal R^2 from z_s, or the colour-invariance probe shows large z_s drift under recolouring, the load-bearing geometry-sufficiency assumption fails and the SH head is fitting appearance rather than light transport.

## References

1. PixRenderer: VAE-Free Streaming Generative Reference Rendering
