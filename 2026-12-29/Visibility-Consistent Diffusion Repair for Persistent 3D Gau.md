# Visibility-Consistent Diffusion Repair for Persistent 3D Gaussian Scenes

## Motivation

Existing image-driven reconstruction pipelines such as TerraWeld treat diffusion-based gap filling as a local synthesis step: TerraFix restores directional views and freezes them before Gaussian updates, without requiring the restored content to agree with what the scene already observes along the same rays. The same structural gap recurs across Scene4U's layered diffusion repair and the miniature snapshot branch's visual-hull depth filling, where repair is trusted rather than checked against observed evidence, so inconsistent textures and geometry can be welded into the persistent representation and later surface as cross-view artifacts. The root cause is that repair and observation live in separate optimization stages with no shared visibility-ray residual that constrains the update.

## Key Insight

A repaired view is admissible only if its radiance and depth agree with the already-confident scene along shared visibility rays, and expressing that disagreement as a per-location residual before any Gaussian update makes consistency an explicit constraint on welding rather than an unverified assumption.

## Method

**What it is.** Visibility-Consistent Welding (VCW) augments TerraWeld's 3D Spot-Welding with a repaired-to-observed consistency invariant: for each sampled scene location, TerraFix's restored directional views are checked against the current Gaussian scene along shared visibility rays, and the resulting residual gates and reweights the Gaussian updates. Inputs are the geometric scaffold and TerraInit Gaussians, the sparse panoramas, and TerraFix's restored directional views; outputs are updated Gaussians plus a per-location consistency ledger.

**Load-bearing assumption (stated explicitly).** VCW assumes that the current Gaussian scene's first-hit, high-confidence surface is an accurate observation-side reference, so the residual between a TerraFix repair and that surface measures repair error rather than the scene's own under-reconstruction, semi-transparency, or depth misalignment. This assumption is load-bearing because the admissibility gate and the residual weights are computed entirely from that reference. It is known to be fragile in exactly the regions being repaired: 3D Gaussian Flats (NeurIPS 2025) shows that radiance-field/3DGS reconstructions of flat, textureless surfaces are ill-conditioned and yield uneven, semi-transparent geometry, and TerraWeld itself requires patch-wise depth alignment (TerraAlign) precisely because cross-view surface separation exists in the scaffold. The confidence proxy min(view_count, alpha) is also structurally anti-correlated with the failure mode: semi-transparent floaters and hallucinated Gaussians accumulate high alpha and view counts, so the mask can preferentially admit the least trustworthy observations. VCW therefore does not treat the single-scene residual as ground truth; it estimates per-ray observation uncertainty and normalizes the residual by it, requires agreement with the sparse input panoramas wherever overlap exists, and downgrades the gate to a soft, uncertainty-weighted update when observation confidence is low rather than hard-rejecting repairs whose residual is dominated by scaffold depth error.

```pseudocode
# per sampled location x in 3D Spot-Welding
views   = render_directional_views(G, x, K=8)          # current scene
repairs = TerraFix(views, reference_conditioning)       # restored targets

# --- observation-side uncertainty (calibration of the load-bearing assumption) ---
# G_ens: M=3 independently seeded Gaussian scenes (same scaffold/TerraInit, different
#        random seeds and Gaussian-update order), each rendered along the same rays.
# sigma_d(p), sigma_C(p): per-ray std of first-hit depth and color across G_ens.
# sigma_scaffold(p): local depth variance of the TerraAlign scaffold in a 5x5 pixel window.
# u_obs(p) = sqrt(sigma_d(p)^2 + sigma_scaffold(p)^2)   # depth uncertainty (scene units)
# u_col(p) = sigma_C(p)                                  # color uncertainty (0-1 scale)

for each repair r and its camera c:
    rays   = cast_rays(c, pixels(r))
    obs    = trace_visibility(G, rays)                  # first-hit Gaussian, depth d_obs, color C_obs
    conf   = confidence(G, obs)                         # min(view_count, alpha) normalized to [0,1]
    # shared-visible, depth-agreeing pixels, now tolerance-scaled by observation uncertainty
    mask   = (conf >= tau_conf) & (|d_obs - d_rep| <= tau_d + 2*u_obs)
    if |mask| < tau_pixels:
        mark r as unverifiable; keep r out of the weld set
    else:
        # uncertainty-normalized residuals: disagreement beyond observation noise
        R_photo = mean_{p in mask} || C_rep(p) - C_obs(p) ||_1 / (u_col(p) + eps_col)
        R_geo   = mean_{p in mask} | d_rep(p) - d_obs(p) | / (u_obs(p) + eps_d)
        R(r)    = R_photo + lambda_geo * R_geo
        # optional panorama-overlap term: where a sparse input panorama ray overlaps r,
        # add R_pano(r) = mean || C_rep(p) - C_pano(p) ||_1 with weight lambda_pano=0.5
        # (computed only on overlapping pixels; zero weight when no overlap)

# --- admissibility decision, downgraded to soft when observation confidence is low ---
# mean_conf(r) = mean_{p in mask} conf(p)
# if mean_conf(r) >= tau_conf_hi:  hard gate  -> weld_set = { r : R(r) <= tau_R }
# else:                            soft mode  -> weld_set = all r with |mask| >= tau_pixels,
#                                              weight scaled by mean_conf(r) (no hard reject)
weld_set = { r : R(r) <= tau_R } if mean_conf(r) >= tau_conf_hi else { r : |mask| >= tau_pixels }
for r in weld_set:
    w(p) = exp(-R(r)/sigma) * conf(p) * (mean_conf(r) if mean_conf(r) < tau_conf_hi else 1.0)
    update Gaussians in x's neighborhood with weighted photometric loss on r
        + lambda_geo * depth residual on mask
        + lambda_anchor * (G - G_before)                # keep geometry fixed
# unverifiable or high-residual repairs are not welded; their residual is logged
# thresholds: tau_conf=0.5, tau_d=0.02 scene units, tau_pixels=64, tau_R=0.15,
#             tau_conf_hi=0.7, sigma=0.1, lambda_geo=1.0, lambda_anchor=1.0,
#             eps_col=0.05, eps_d=0.01
```

**Why this design.** We chose ray-level comparison against the current Gaussian scene over comparing TerraFix outputs to the sparse input panoramas because the panoramas rarely overlap the repaired directions, so input-only checks would leave most repairs unconstrained, accepting the cost that the check is only as trustworthy as the current scene's confidence map. We chose a hard admissibility gate plus residual-weighted updates over pure soft weighting because a soft-only scheme lets a confidently wrong repair still move Gaussians, accepting the cost that aggressive gating can leave some locations unrepaired. We chose to keep the restored targets fixed and weight the Gaussian updates instead of jointly re-optimizing the diffusion output, because joint optimization would let the repair drift toward the scene and erase the very residual being measured; the trade-off is that residual magnitude reflects repair quality rather than being minimized away. Unlike TerraWeld's unconditional 3D Spot-Welding, which welds every restored view, VCW makes consistency a precondition for welding; a domain expert would not describe this as a variant of TerraWeld because TerraWeld has no observation-side residual and no admissibility decision, and the mechanism changes the welding operator itself rather than adding a post-hoc filter. The uncertainty normalization and low-confidence soft mode are not new mechanisms: they are the concrete calibration of the same residual and gate, making explicit that the observation side is an estimate rather than ground truth.

**Why it measures what we claim.** The per-ray residual R(r) measures repaired-to-observed consistency because the assumption that a ray's first-hit Gaussian with high confidence approximates the true observed surface makes the residual equal to the repair's disagreement with observed content; this assumption fails when the current scene is itself under-reconstructed or semi-transparent, in which case R(r) reflects scene uncertainty rather than repair error. The confidence mask measures shared visibility because the assumption that high view-count and alpha identify reliably observed regions makes masked pixels genuinely observed; this assumption fails in textureless or specular regions where alpha is high but color is ambiguous, in which case the mask admits unreliable observations. The admissibility gate measures whether a repair can be safely welded because the assumption that repairs exceeding tau_R are inconsistent with observed content makes rejection equivalent to preventing inconsistency; this assumption fails when the residual is dominated by depth misalignment rather than texture error, in which case the gate rejects valid repairs. The residual-weighted update weight measures how much a repair should influence the scene because the assumption that lower residual implies higher trust makes the weight monotone in repair reliability; this assumption fails when residual is uniformly low across a systematically biased repair, in which case the weighting provides no discrimination. The uncertainty-normalized residual R(r)/(u_obs, u_col) measures repair disagreement beyond observation noise because the assumption that ensemble and scaffold variance capture the scene's own uncertainty makes normalization remove scene-side error; this assumption fails when the ensemble is systematically biased in the same direction, in which case the normalized residual still reflects a shared bias rather than repair error.

## Contribution

['A visibility-ray repaired-to-observed consistency invariant and its integration into location-wise Gaussian welding, turning diffusion gap filling into an admissible, residual-constrained repair step with an explicit per-location consistency ledger.', 'A design principle that repair admissibility should be decided by shared-visibility residuals against confident scene regions before any Gaussian update, with unverifiable repairs logged rather than welded.', 'An ablation protocol isolating the effect of the consistency gate and residual weighting on cross-view artifact rates and novel-view fidelity.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | TerraWeld 50-scene set | Matches target setting and baseline protocol |
| Dataset (calibration) | 10-scene subset with synthetic occluded-region ground truth | Enables residual-vs-error calibration and gate ROC |
| Primary metric | Held-out novel-view LPIPS | Directly measures persistent reconstruction fidelity |
| Secondary metrics | PSNR, SSIM, depth RMSE on held-out views; floater count (alpha>0.5 Gaussians outside scaffold) | Captures geometry and artifact effects |
| Baseline | TerraWeld 3D Spot-Welding | Tests unconditional welding without consistency gate |
| Baseline | Soft-weighted welding | Tests hard gate versus pure residual weighting |
| Baseline | Scene4U | Tests image-driven panoramic reconstruction alternative |
| Baseline | Visual-hull depth-filling miniature pipeline (Seeing A 3D World in A Grain of Sand) | Tests plug-in admissibility on a non-TerraWeld repair stage |
| Ablation-of-ours | VCW without admissibility gate | Isolates contribution of hard gating |
| Ablation-of-ours | VCW without uncertainty normalization (raw R(r)) | Isolates calibration of the load-bearing assumption |
| Ablation-of-ours | VCW without panorama-overlap term | Isolates sparse-input agreement check |
| Ablation-of-ours | VCW with confidence-stratified reporting | Tests whether gains concentrate where the assumption holds |

**Pre-registered threshold selection.** Before the full 50-scene run, run a sensitivity sweep on the 10-scene calibration subset over tau_R in {0.05, 0.10, 0.15, 0.20, 0.30}, tau_d in {0.01, 0.02, 0.05}, tau_conf in {0.3, 0.5, 0.7}, and sigma in {0.05, 0.1, 0.2}. Select the single configuration maximizing held-out LPIPS on the calibration subset, freeze it, and report it unchanged on the 50-scene set. Report the full sweep table in the appendix.

**Calibration experiment.** On the 10-scene subset, render ground-truth occluded-region content from the full scene and compute the true repair error E_true(r) = mean || C_rep - C_gt ||_1 on masked pixels. Report Pearson and Spearman correlation between R(r) and E_true(r), and the false-accept rate (R(r) <= tau_R but E_true(r) > tau_E) and false-reject rate (R(r) > tau_R but E_true(r) <= tau_E) as a function of tau_R, tau_d, and tau_conf. This directly tests whether R(r) measures repair error rather than scene uncertainty.

**Confidence-stratified diagnostic.** Bin held-out views by mean observation confidence of the repaired region (low/medium/high tertiles) and report LPIPS gain of VCW over TerraWeld per bin. The claim predicts the gain concentrates in the medium/high-confidence bins where the load-bearing assumption holds, and shrinks or reverses in the low-confidence bin where the soft mode is active.

**Plug-in test on a non-TerraWeld pipeline.** Apply the same residual gate to the visual-hull depth-filling stage of the miniature snapshot pipeline (Seeing A 3D World in A Grain of Sand) on its synthetic miniature scenes, comparing gated versus ungated depth filling by held-out novel-view LPIPS and depth RMSE. This tests whether the admissibility operator is not tied to TerraWeld.

### Why this setup validates the claim

This design directly tests the central claim that repaired-to-observed consistency gating improves welding quality on sparse generated panoramas. TerraWeld's unconditional 3D Spot-Welding is the natural baseline because it shares our geometric scaffold, TerraInit initialization, and TerraFix repairs, so any gap isolates the effect of the consistency invariant rather than confounding representation or data. Soft-weighted welding tests whether the hard admissibility gate is doing work beyond gentle residual reweighting, while Scene4U provides an external, image-driven reconstruction reference. The ablation removes only the admissibility gate, so it reveals whether gating or weighting drives the gain. Held-out novel-view LPIPS is the right primary metric because the claim is about persistent scene fidelity at unseen viewpoints; gains concentrated on scenes with sparse generated panoramas and inconsistent repairs would confirm the predicted mechanism, while uniform gains would not. The calibration subset and confidence-stratified diagnostic directly test the load-bearing assumption that R(r) measures repair error rather than scene uncertainty, and the visual-hull plug-in test checks that the mechanism is not tied to a single baseline.

### Expected outcome and causal chain

**vs. TerraWeld 3D Spot-Welding** — On a case where TerraFix hallucinates plausible but inconsistent texture for an occluded region, TerraWeld welds every restored view unconditionally, because it has no observation-side residual check. Our method instead traces visibility against the current Gaussian scene, rejects repairs whose residual exceeds tau_R, and reweights admissible ones, because consistency is a precondition for welding. We expect a noticeable LPIPS gap on scenes with many sparse or inconsistent generated panoramas, with parity on clean, well-observed scenes.

**vs. Soft-weighted welding** — On a case where a confidently wrong repair has low residual on only a few pixels but high residual overall, soft weighting still lets it move Gaussians, because it lacks a hard admissibility decision. Our method instead gates the repair out entirely when R(r) exceeds tau_R or too few pixels are shared-visible, because the gate enforces consistency before any update. We expect fewer isolated floaters and lower LPIPS on scenes containing such confidently wrong repairs, with similar performance elsewhere.

**vs. Scene4U** — On a case where a single panoramic image leaves large occluded regions, Scene4U repairs layers with diffusion but cannot verify against observed geometry, because it has no ray-level observation check. Our method instead compares repaired directional views against the current Gaussian scene along shared visibility rays and only welds consistent repairs, because the geometric scaffold provides an observation-side reference. We expect a modest LPIPS advantage on occluded-region views and parity or slight disadvantage on fully observed regions.

**vs. Visual-hull depth-filling miniature pipeline** — On a case where visual-hull depth filling fills a sparse-view gap with a plausible but inconsistent surface, the ungated pipeline trusts the fill, because it has no observation-side residual check. Our method instead applies the same uncertainty-normalized residual gate to the filled depth before Gaussian updates, because the admissibility operator is defined on shared visibility rays rather than on TerraWeld internals. We expect a smaller but consistent LPIPS and depth-RMSE gain on synthetic miniature scenes, with parity where the visual hull is already well constrained.

**Calibration and confidence-stratified expectations** — We expect R(r) to correlate positively with E_true(r) (Spearman > 0.5) on the calibration subset, false-accept rate to decrease monotonically with tau_R, and VCW's LPIPS gain over TerraWeld to concentrate in the medium/high-confidence bins. If R(r) correlates weakly with E_true(r) or the gain is uniform across confidence bins, the load-bearing assumption is not supported.

### What would falsify this idea

If VCW's gain over TerraWeld is uniform across scenes rather than concentrated where generated panoramas are sparse and repairs inconsistent, or if the no-gate ablation matches full VCW, then the consistency invariant is not the causal driver and the central claim is wrong. Additionally, if R(r) fails to correlate with ground-truth repair error on the calibration subset or the gain does not concentrate in high-confidence bins, the load-bearing assumption that the current scene is an accurate observation-side reference is falsified.

## References

1. TerraWeld: Persistent 3D Worlds from Imperfect Generated Views
