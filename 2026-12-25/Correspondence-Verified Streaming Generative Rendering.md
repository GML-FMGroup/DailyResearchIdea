# Correspondence-Verified Streaming Generative Rendering

## Motivation

Across generative rendering pipelines, reference conditioning remains a global, unverified influence rather than a checked geometric correspondence: UMAMI blends deterministic regression with a generative head, GS-GS iteratively refines pseudo-views, Diffusion Renderer conditions on G-buffers, and DirectTriGS encodes geometry in a triplane field, but none constrains the decoder’s pixel output to align with the reference structure at the decoder interface. PixRenderer’s VAE-Free In-Context Structure Conditioning and Feature-Coupled Streaming Decoder expose only a scalar adherence strength, so a rendered pixel can drift from its reference geometry while the global control remains unchanged. The root cause is that adherence is imposed in the backbone’s conditioning space, not as an explicit, per-pixel structural invariant between encoded reference structure and generated pixel features.

## Key Insight

A decoder-side differentiable correspondence field between encoded reference structure and generated pixel features turns reference adherence from a global conditioning scalar into a per-pixel structural invariant that can be both optimized during training and audited at inference.

## Method

**What it is.** CorrRenderStream is a decoder-side correspondence head added to PixRenderer’s Feature-Coupled Streaming Decoder. Given the VAE-free encoded reference structure features and the decoder’s intermediate pixel features, it outputs a dense reference-to-pixel correspondence map, a per-region correspondence error, and an adaptive adherence weight used to modulate the decoder’s reference-conditioning path.

**Load-bearing assumption (stated explicitly).** The method assumes that the cross-attention field computed between projected reference-structure features and decoder pixel features yields a correspondence whose cosine error e_t(p) is a calibrated, geometry-specific measure of structural drift, so that the closed-form sigmoid weight w_t(p) and the warping loss L_warp both act on true geometric misalignment rather than on matching ambiguity or color/scale mismatch. This assumption is load-bearing because the adaptive weight and the warping loss are both driven by e_t(p) and C_t; if the correspondence collapses onto repeated or textureless regions, or if the projected space aligns on color rather than geometry, then e_t(p) measures matching ambiguity or color mismatch rather than geometric drift, and w_t(p) over-weights structurally correct regions. The method therefore (i) anchors the correspondence head with ground-truth pixel-to-reference flow available from the synthetic engine/simulator references PixRenderer already uses, (ii) computes e_t(p) as a forward-backward flow residual in pixel space rather than a feature cosine, (iii) adds an entropy / match-uniqueness penalty on C_t so degenerate constant matches are penalized, and (iv) calibrates tau and sigma per-region from held-out flow error instead of fixing them by validation on the same signal being optimized.

**How it works.**
```pseudocode
# Inputs per streaming chunk t
#   R_t: encoded reference structure features from VAE-Free In-Context Structure Conditioning
#   F_t: intermediate features from the Feature-Coupled Streaming Decoder
#   U_t: decoder pixel features before final 2D-convolution output
#   a_global: user adherence strength in [0,1]
#   flow_gt_t: ground-truth pixel-to-reference flow from the synthetic engine/simulator
#              reference (available for synthetic training chunks; used only for
#              supervision and calibration, never at inference)

1. Project R_t and U_t to a shared 64-d correspondence space:
     R_t_proj = Conv1x1(R_t);  U_t_proj = Conv1x1(U_t)
     # 1x1 conv, 64 output channels, no bias, shared weights across chunks

2. Build a dense correspondence field C_t over an 8x8 coarse grid:
     C_t = CrossAttention(query=U_t_proj, key=R_t_proj, value=R_t_proj)
     # 4 heads, head dim 16, softmax over the 8x8 reference grid;
     # C_t is upsampled bilinearly to pixel resolution; each pixel stores
     # the reference feature it is structurally matched to.
     # Also return the attention map A_t (8x8x8x8) for the entropy penalty.

3. Compute per-pixel correspondence error as a forward-backward flow residual:
     # Decode C_t to a pixel-space flow field f_t(p) = (dx, dy) via a 2-layer
     # 1x1-conv head (64 -> 32 -> 2, GeLU) on the upsampled C_t.
     # Backward flow f_b_t(p) is obtained by warping f_t with itself:
     #   f_b_t(p) = -f_t(p + f_t(p))
     # Forward-backward residual:
     e_t(p) = || f_t(p) + f_b_t(p) ||_2
     # Normalized by the chunk diagonal so e_t is scale-free.
     E_t = AvgPool_16x16(e_t)   # per-region error map

4. Compute adaptive adherence weight (no learned gate):
     w_t(p) = sigmoid( (tau_r - e_t(p)) / sigma_r )
     w_t = (1 - lambda) * w_t + lambda * a_global
     # tau_r, sigma_r are per-region calibration constants (see step 6b);
     # lambda=0.2 fixed by validation.

5. Modulate decoder conditioning:
     F_t_mod = F_t * (1 + beta * w_t) + beta * w_t * C_t
     # beta=0.5; C_t supplies the matched reference feature at each pixel

6. Training losses:
     # 6a. Correspondence supervision (externally anchored):
     L_flow = mean_p || f_t(p) - flow_gt_t(p) ||_1
     # 6b. Warping loss (now anchored to the supervised flow):
     L_warp = mean_p || U_t(p) - warp(R_t, f_t(p)) ||_1
     # 6c. Error-weighted residual loss:
     L_corr = mean_p [ w_t(p) * e_t(p) ]
     # 6d. Match-uniqueness / entropy penalty on the attention map A_t:
     L_ent = - mean_rows [ H(A_t(row)) ] + mean_cols [ H(A_t(col)) ]
     #       (row entropy minimized, column entropy maximized, so each
     #        reference cell is used by at most one pixel region)
     L_total = L_denoise + 0.1 * L_corr + 0.1 * L_warp + 0.1 * L_flow + 0.01 * L_ent

7. Calibration of tau_r, sigma_r (per region, held-out flow error):
     # On a held-out set of 512 synthetic chunks with known flow_gt_t,
     # compute e_t(p) and fit tau_r = median(e_t) and sigma_r = IQR(e_t)/1.349
     # per 16x16 region, using only held-out chunks (never the training signal).

8. Inference audit:
     return rendered chunk, E_t, w_t, and the mean row entropy of A_t
```

**Why this design.** We chose a dense 8×8 cross-attention correspondence field over a global scalar or a single pooled embedding because adherence must be localizable to the pixel where structural drift occurs, accepting the cost of a small attention head and an upsampling step. We chose a fixed, closed-form sigmoid schedule for the adaptive weight rather than a learned gating network because a learned gate would have to be trained on correspondence error that is itself being optimized, creating a circular training signal; the closed-form schedule keeps the modulation monotone in measured error at the cost of not adapting to scene-specific noise levels. We chose to fuse the matched reference feature C_t directly into the decoder features rather than only adding a loss term because a loss-only constraint can be satisfied during training while the decoder still ignores the reference at inference, accepting a modest increase in decoder capacity. We chose a forward-backward flow residual in pixel space over raw feature cosine because the reference and generated features live in different color and scale spaces, and a pixel-space flow residual is invariant to color and scale while still being differentiable; the flow head is supervised by ground-truth flow from the synthetic engine/simulator references PixRenderer already uses, which anchors the correspondence to geometry rather than to color. We added the entropy / match-uniqueness penalty on A_t because a cross-attention field can collapse to a constant match, in which case the warping loss is minimized trivially; the penalty makes degenerate matches costly without changing the decoder architecture. This differs from Diffusion Renderer’s G-buffer conditioning and from PixRenderer’s scalar adherence strength: the correspondence head is not a conditioning input or a global knob but a per-pixel structural invariant computed at the decoder interface and fed back into the decoder itself.

**Why it measures what we claim.** The per-pixel correspondence error e_t(p) measures reference-to-pixel structural adherence because it is a forward-backward flow residual in pixel space, supervised by ground-truth flow from the synthetic engine/simulator reference, under the assumption that the flow head learns a geometry-specific mapping and the attention field is non-degenerate; this assumption fails when the reference contains ambiguous or repeated structure (e.g., textureless walls, repeated facades), in which case e_t reflects matching ambiguity rather than true geometric drift, and the entropy penalty on A_t is the diagnostic that exposes this failure. The adaptive weight w_t(p) measures local adherence need because it is a monotone function of e_t under the assumption that larger measured error indicates greater risk of structural drift; this assumption fails when the error is dominated by color mismatch rather than geometry, in which case w_t over-weights regions that are structurally correct, which is why the flow residual is computed in pixel space rather than as a feature cosine. The warping loss L_warp measures whether the decoder actually uses the matched reference feature because it penalizes disagreement between the generated pixel and the warped reference under the assumption that the correspondence field is accurate; this assumption fails when C_t collapses to a constant match, in which case L_warp reflects the quality of a degenerate correspondence rather than true alignment, and the entropy penalty on A_t plus the flow supervision L_flow are the terms that prevent this collapse.

## Contribution

(1) A decoder-side differentiable reference-to-pixel correspondence head for streaming generative rendering that produces a dense correspondence field, per-region error map, and closed-form adaptive adherence weight. (2) A design principle that reference adherence should be enforced as a per-pixel structural invariant at the decoder interface rather than as a global conditioning scalar, with the correspondence error doubling as an inference-time audit signal. (3) A training objective combining a correspondence error loss and a feature-warping loss that couples the decoder’s pixel features to encoded reference structure without a 3D VAE.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | PixRenderer reference-conditioned streaming benchmark (synthetic chunks with engine/simulator ground-truth flow; 512 held-out chunks for tau/sigma calibration) | Matches decoder interface and adherence setting; provides flow ground truth |
| Primary metric | Per-region structural adherence error (16x16 regions) | Detects local drift, not global quality |
| Secondary metric | Correspondence-field entropy and match diversity on ambiguous-structure regions (textureless walls, repeated facades) | Tests non-collapse assumption empirically |
| Secondary metric | Correlation between e_t(p) and ground-truth geometric error on synthetic scenes with known correspondence | Tests calibration of e_t to true geometric drift |
| Baseline | PixRenderer with scalar adherence strength | Tests value of per-pixel localization |
| Baseline | PixRenderer with 3D VAE | Tests VAE-free correspondence advantage |
| Baseline | Diffusion Renderer G-buffer conditioning | Tests decoder-interface structural feedback |
| Baseline | Learned cross-attention feature fusion without error-modulation schedule (same 8x8 cross-attention head, no w_t, no L_corr/L_warp/L_ent) | Isolates the error-to-weight mapping from cross-attention itself |
| Ablation-of-ours | CorrRenderStream without adaptive weight | Isolates closed-form error modulation |
| Ablation-of-ours | CorrRenderStream with feature-cosine e_t instead of flow residual | Isolates the externally anchored geometric signal |
| Ablation-of-ours | CorrRenderStream without entropy penalty L_ent | Isolates the non-collapse term |
| Control | Color-only perturbation injection on the reference (recolor reference, keep geometry) | Verifies e_t(p) is insensitive to color |

### Why this setup validates the claim

The central claim is that a decoder-side correspondence head produces per-pixel structural adherence that a global adherence knob cannot provide. PixRenderer's scalar adherence baseline directly tests whether localization matters: if our per-region error and modulation are useful, the gap should concentrate in regions where the scalar knob under- or over-constrains the decoder. The 3D VAE baseline tests whether correspondence in projected feature space can substitute for VAE-based structure, while Diffusion Renderer's G-buffer conditioning tests whether feedback at the decoder interface adds anything beyond conditioning on an explicit structural input. The learned cross-attention fusion baseline is the strongest control: it has the same 8x8 cross-attention head and the same decoder interface but no error-to-weight mapping, so any gain over it can only come from the closed-form error modulation and the anchored flow supervision, not from adding cross-attention to PixRenderer's decoder. The feature-cosine ablation tests whether the externally anchored flow residual is doing the geometric work that the original cosine error was assumed to do. The entropy and correlation diagnostics directly test the load-bearing assumption: if the correspondence field collapses, entropy on ambiguous regions will be low and e_t will not correlate with ground-truth geometric error. The color-perturbation control tests the color-invariance assumption. Per-region structural adherence error is the right primary metric because the method's claimed mechanism is localizable drift correction; a global image-quality score could improve for unrelated reasons and would not falsify the localization claim.

### Expected outcome and causal chain

**vs. PixRenderer with scalar adherence strength** — On a case where a textureless wall or repeated facade causes structural drift in one region while the rest of the chunk is well constrained, the scalar baseline applies one global adherence value and either over-constrains the correct region or under-constrains the drifting one because it cannot localize error. Our method instead computes per-pixel correspondence error and modulates only the high-error region through the matched reference feature, so we expect a noticeable gap in per-region adherence error concentrated on ambiguous-structure regions, with parity on well-textured regions.

**vs. PixRenderer with 3D VAE** — On a case where the reference contains fine geometry that the 3D VAE smooths or color-tints, the VAE baseline produces softened structure and reference-color bleed because its latent bottleneck loses high-frequency geometry and entangles color with structure. Our method instead projects reference and decoder features into a shared correspondence space and fuses the matched feature directly, so we expect lower structural adherence error on fine-geometry regions and no color-tint penalty, while matching the VAE baseline on coarse layout.

**vs. Diffusion Renderer G-buffer conditioning** — On a case where the input reference is a coarse depth map or a few boxes rather than a full G-buffer, the G-buffer baseline produces plausible but structurally unanchored content because its conditioning expects explicit geometry and material buffers. Our method instead derives correspondence from whatever reference structure is available and feeds it back into the decoder, so we expect a larger adherence gap on coarse-reference inputs and a smaller gap on full G-buffer inputs.

**vs. Learned cross-attention feature fusion without error-modulation schedule** — On a case where a textureless wall or repeated facade causes structural drift in one region, the fusion baseline has the same 8x8 cross-attention head but applies it uniformly, so it cannot up-weight the drifting region and its per-region error should match the scalar baseline on ambiguous regions. Our method adds the closed-form error-to-weight mapping and the anchored flow supervision, so we expect the gain over this baseline to concentrate on ambiguous-structure regions and to vanish on well-textured regions; if the gain is uniform, the cross-attention head itself rather than the error modulation is doing the work.

**vs. CorrRenderStream with feature-cosine e_t** — On a case where the reference is recolored but geometrically unchanged, the feature-cosine variant should report high e_t and over-weight structurally correct regions, while the flow-residual variant should report near-zero e_t. We expect the flow-residual variant to win on the color-perturbation control and to show higher correlation between e_t and ground-truth geometric error on synthetic scenes.

**vs. CorrRenderStream without entropy penalty L_ent** — On ambiguous-structure regions, the no-entropy variant should show lower attention entropy and lower match diversity, and its L_warp should be minimized by a degenerate constant match; we expect the entropy penalty to raise match diversity and to reduce per-region adherence error specifically on textureless and repeated-structure regions.

### What would falsify this idea

If the per-region adherence gain is uniform across ambiguous and well-textured regions rather than concentrated where the scalar baseline's failure mode occurs, the localization claim is unsupported. If removing the adaptive weight leaves the gain unchanged, the closed-form error modulation is not doing the claimed work. If the correspondence-field entropy on ambiguous regions is low and e_t does not correlate with ground-truth geometric error, the load-bearing assumption that e_t measures geometric drift is false. If the color-perturbation control changes e_t substantially, the flow residual is not color-invariant.

## References

1. PixRenderer: VAE-Free Streaming Generative Reference Rendering
