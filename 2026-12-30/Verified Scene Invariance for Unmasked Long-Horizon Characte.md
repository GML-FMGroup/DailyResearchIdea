# Verified Scene Invariance for Unmasked Long-Horizon Character Replacement

## Motivation

Current video character replacement methods treat non-target scene preservation as an implicit byproduct of conditioning: DaCapo propagates identity edits through an unmasked source stream and relies on task-specific 3D RoPE layouts to decouple identity editing from background preservation, while Animate-X's Pose Indicator assumes motion transfer leaves bystanders, lighting, and scene context intact. Structurally, conditioning is a soft bias rather than a constraint—nothing in either pipeline checks whether the generated chunk actually matches the source on non-target regions, so drift in bystanders, illumination, or background accumulates across chunks and is never detected or corrected. This converts a claimed preservation property into an unverified assumption that is most fragile exactly where long-horizon synthesis is hardest.

## Key Insight

Non-target scene elements are identifiable and measurable directly from the unmasked source stream itself, so preservation can be enforced as a per-region invariance constraint with a closed-form correction operator rather than hoped for as a side effect of conditioning.

## Method

**What it is.** VISER (Verified Invariance for Scene-preserving Editing and Replacement) wraps DaCapo's chunk-wise source-guided synthesis with a verification-and-correction loop. Inputs are the source video stream, the target identity anchors, and DaCapo's generated chunk; outputs are a corrected chunk whose non-target regions (bystanders, background, lighting) satisfy an explicit source-referenced invariance check before being committed to the temporal history.

**Load-bearing assumption (stated explicitly).** VISER assumes that the non-target region mask M_nontarget_t derived from source-stream motion thresholds and anchor-identity similarity identifies exactly the pixels that must be preserved, so that a source-referenced residual computed on those pixels measures spurious editing rather than legitimate target-induced occlusion, source motion blur, or a misclassified bystander. This assumption is made operational, not assumed away: every pixel carries a validity weight w_valid(p) that is zero where the source stream is occluded by the target or where the source itself is motion-blurred, and the residual is computed only on pixels with w_valid(p) > 0. The residual therefore measures spurious non-target editing on the subset of non-target pixels whose source appearance is a valid ground truth; it does not measure drift on occluded or blurred pixels, which are excluded from both flagging and projection.

**How it works.**
```pseudocode
# Per chunk t, given DaCapo generator G, source stream S, anchors A, history H
# 1. Non-target region proposal (no learned mask head)
M_target_t = union_over_frames( diff(S_t, warp(S_{t-1}, flow_t)) > tau_motion  OR  anchor_identity_similarity > tau_id )
M_nontarget_t = 1 - dilate(M_target_t, k=5)          # bystanders, background, lighting regions

# 1b. Per-pixel validity weight (occlusion-aware, no learned segmentation)
#     Target silhouette from the generator's own conditioning (rendered alpha/depth of the
#     target identity anchors, forward-warped to frame t); source blur from flow magnitude.
S_target_t = forward_warp(render_alpha_depth(A), flow_t)      # target silhouette in frame t
w_occ(p)   = 1 - S_target_t(p)                                 # 0 where target occludes source
w_blur(p)  = 1 if ||flow_t(p)|| < tau_flow else 0              # tau_flow = 2.0 px/frame
w_valid(p) = w_occ(p) * w_blur(p)                              # 1 only where source is valid ground truth

# 2. Generate chunk with DaCapo's existing unmasked conditioning
X_t = G(S_t, A, H)                                    # unchanged DaCapo call

# 3. Verification: source-referenced invariance residual per non-target region,
#    computed only on valid pixels (w_valid = 1)
for each region r in connected_components(M_nontarget_t):
    V_r_pixels = { p in r : w_valid(p) = 1 }
    if |V_r_pixels| < 0.1 * |r|: flag(r) = False; continue   # too occluded/blurred to verify
    R_photo(r)  = || LPIPS(X_t[V_r_pixels], S_t[V_r_pixels]) ||_1
    R_light(r)  = || mean_luma(X_t[V_r_pixels]) - mean_luma(S_t[V_r_pixels]) ||
    R_struct(r) = || SSIM(X_t[V_r_pixels], S_t[V_r_pixels]) - 1 ||
    V(r) = w_p * R_photo(r) + w_l * R_light(r) + w_s * R_struct(r)   # w = (0.5, 0.3, 0.2)
    flag(r) = V(r) > tau_v(r)                            # tau_v(r) calibrated per region type

# 4. Closed-form correction where flagged: project generated latent onto source latent
#    in non-target region, in DaCapo's latent space (no VAE round-trip),
#    gated by the same validity weight so occluded/blurred pixels are not projected
for each flagged r:
    alpha_r = clip( (V(r) - tau_v(r)) / tau_v(r), 0, 1 )   # proportional pull-back, capped at 1.0
    for each pixel p in r:
        Z_t[p] = (1 - alpha_r * w_valid(p)) * Z_gen_t[p] + (alpha_r * w_valid(p)) * Z_src_t[p]

# 5. Commit corrected chunk to history; refresh anchors every N=8 chunks as in DaCapo
H <- H + decode(Z_t) ; if t mod 8 == 0: A <- refresh_anchors(S, A)
```

**Threshold calibration (tau_v).** tau_v(r) is calibrated per region type (bystander, background, lighting) on held-out source-only chunks passed through the same generator, with a synthetic occluder of the target's silhouette inserted so the null distribution includes the occlusion confound rather than assuming it away. Concretely: 512 source-only chunks, each run through G with the target silhouette composited as an occluder; tau_v(r) is set to the 95th percentile of V(r) over these chunks for each region type. This makes tau_v(r) a null distribution for generator reconstruction error plus occlusion, not for generator reconstruction error alone.

**Why this design.** We chose to derive the non-target region from source-stream motion and anchor-identity similarity rather than train a segmentation or mask head, because DaCapo's stated design goal is mask-free operation and a learned mask head would reintroduce the mask-dependency the framework was built to avoid, accepting the cost that motion-threshold region proposals will over-flag fast-moving bystanders and require dilation k=5. We chose a closed-form latent-space projection with a proportional alpha_r rather than a second learned correction network, because the invariance target is exactly the source latent and a learned corrector would have to relearn identity-free reconstruction that the source already provides for free, accepting the cost that hard occlusions where the target overlaps a bystander cannot be corrected by projection alone and must be deferred to the next anchor refresh. We chose per-region verification residuals (photometric, luminance, structural) rather than a single global frame metric, because a global score is dominated by the large background area and would mask small bystander edits, accepting the cost of connected-component bookkeeping per frame. We chose to gate both the residual and the projection by a per-pixel validity weight w_valid derived from the generator's own target silhouette and source flow, rather than treating all non-target pixels as valid ground truth, because the source frame is only a valid appearance reference where the target does not occlude it and the source is not motion-blurred; this accepts the cost that occluded and blurred pixels are excluded from verification and correction and must be handled by the next anchor refresh. This is not a variant of DaCapo: DaCapo's mechanism is conditioning-only preservation through unmasked source-stream input and 3D RoPE layout separation, with no measurement of whether preservation held; VISER adds a source-referenced residual that is computed after generation and a projection operator that intervenes on the latent when the residual exceeds a calibrated threshold, turning preservation from a conditioning bias into an enforced per-region constraint.

**Why it measures what we claim.** The verification residual V(r) measures non-target scene invariance because the assumption is that the source frame S_t[r] is the ground-truth appearance of region r when no identity edit is applied there; this assumption fails when the target character legitimately occludes part of region r or when the source itself contains motion blur in r, in which case V(r) reflects occlusion or blur mismatch rather than spurious editing — which is why V(r) is computed only on pixels with w_valid(p) = 1 and regions with fewer than 10% valid pixels are not flagged. The flag threshold tau_v(r) measures whether a region has drifted beyond acceptable preservation because we calibrate it on held-out source-only chunks passed through the same generator with a synthetic target-silhouette occluder, assuming the generator's reconstruction error on unedited regions plus occlusion is a valid null distribution for edit-induced drift; this assumption fails when the target identity's appearance statistically resembles the source identity, in which case tau_v(r) is too permissive and drift goes unflagged. The proportional weight alpha_r measures the severity of required correction because it assumes residual magnitude scales monotonically with the amount of source latent that must be restored; this assumption fails under global illumination shifts where a small luminance residual corresponds to a large latent displacement, in which case alpha_r under-corrects lighting. The region mask M_nontarget_t measures the set of elements that must be preserved because it assumes motion and identity-similarity thresholds separate target from non-target; this assumption fails for a stationary bystander adjacent to the target, in which case the bystander is misclassified as target and excluded from verification — the validity weight w_valid does not repair this misclassification, only the occlusion and blur confounds, and we report region-proposal precision/recall against human-annotated non-target masks to quantify the residual exposure.

## Contribution

(1) VISER, a verification-and-correction wrapper for unmasked source-stream character replacement that computes per-region source-referenced invariance residuals (photometric, luminance, structural) on non-target regions and applies a closed-form latent-space projection correction with a calibrated threshold. (2) A design principle that preservation in source-conditioned video editing should be operationalized as a measured per-region residual against the source stream rather than assumed from conditioning, together with a calibration procedure that derives the drift threshold from source-only generator reconstructions. (3) A mask-free region proposal derived from source motion and anchor-identity similarity that requires no additional segmentation model.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | DaCapo long-video replacement benchmark | Matches minute-scale, multi-bystander target setting |
| Dataset (fallback) | Held-out long-video subset from public sources (e.g., 20 clips ≥60 s, 3+ bystanders) | Protocol if DaCapo benchmark unavailable |
| Primary metric | Non-target region invariance error (LPIPS, luminance, SSIM on w_valid=1 pixels) | Directly measures enforced preservation claim |
| Secondary metric | Region-proposal precision/recall vs. human-annotated non-target masks (200 frames) | Quantifies mask misclassification exposure |
| Diagnostic metric | Invariance error vs. chunk index t (0–N) | Tests drift-accumulation claim before VISER |
| Baseline | DaCapo (unmodified) | Tests conditioning-only preservation gap |
| Baseline | ZeroPatcher | Tests mask/latent-fusion editing alternative |
| Baseline | MIMO | Tests spatial-decomposition synthesis alternative |
| Ablation-of-ours | VISER without latent projection | Isolates verification from correction |
| Ablation-of-ours | VISER without validity weight (w_valid = 1 everywhere) | Isolates occlusion/blur confound handling |
| Ablation-of-ours | VISER with tau_v calibrated without synthetic occluder | Isolates occlusion-aware calibration |

### Why this setup validates the claim

The central claim is that DaCapo's conditioning-only preservation leaves measurable non-target drift that a source-referenced verification residual can detect and a closed-form latent projection can correct. Comparing against unmodified DaCapo directly tests whether adding measurement plus intervention improves on conditioning alone; ZeroPatcher tests whether a mask-based latent-fusion editor already achieves comparable preservation; MIMO tests whether a spatial-decomposition synthesis approach handles scene preservation without explicit residuals. The ablation without latent projection isolates whether gains come from verification alone or from the correction operator. The ablation without the validity weight and the ablation with occluder-free tau_v calibration directly test the load-bearing assumption that the residual measures spurious editing rather than occlusion or blur confounds. Non-target region invariance error is the right primary metric because the claim is specifically about preservation of bystanders, background, and lighting, not overall visual quality; a global metric would be dominated by the large background and could mask small bystander edits. The chunk-index diagnostic establishes the accumulation claim empirically before VISER is introduced, and the region-proposal precision/recall quantifies how much of the residual exposure comes from mask misclassification. A falsifiable test requires that VISER's advantage be concentrated on regions and cases where the predicted drift mechanism occurs, not uniform across all subsets.

### Expected outcome and causal chain

**vs. DaCapo (unmodified)** — On a case where a bystander stands near the target during a fast motion chunk, DaCapo produces subtle identity bleed or texture drift in the bystander region because its preservation is only a conditioning bias through the unmasked source stream, with no measurement of whether preservation held. Our method instead computes the per-region invariance residual after generation on pixels where the source is unoccluded and unblurred, and projects the flagged region's latent toward the source latent, so we expect a noticeable reduction in non-target invariance error specifically on bystander-adjacent and fast-motion subsets, with near-parity on static background regions where DaCapo already preserves well. The chunk-index diagnostic is expected to show DaCapo's invariance error increasing with t and VISER's staying flat after the first anchor refresh.

**vs. ZeroPatcher** — On a case where the target overlaps a bystander and the edit region must be inferred, ZeroPatcher produces boundary artifacts or over-editing in the non-target region because its latent mask fuser depends on an explicit mask and does not enforce source-referenced invariance outside the edit area. Our method instead derives non-target regions from source motion and anchor-identity similarity and applies a proportional latent pull-back only where the residual exceeds a calibrated threshold, so we expect lower bystander-region invariance error and fewer boundary artifacts, with the gap concentrated on occlusion and fast-motion cases rather than on clean static scenes.

**vs. MIMO** — On a case with a complex interactive scene and novel motion, MIMO produces plausible character synthesis but drifts in lighting and background structure because its spatial decomposition encodes scene and motion codes without a post-generation source-referenced check. Our method instead verifies photometric, luminance, and structural residuals per non-target region against the source frame and corrects flagged regions in latent space, so we expect a clear advantage in lighting and background invariance error on interactive-scene subsets, while character animation quality remains comparable and the gain is small on scenes with little target-scene interaction.

**vs. VISER without validity weight** — On occlusion and fast-motion subsets, the no-validity-weight ablation is expected to flag legitimate target-induced occlusion as drift and project source latent back over the target, producing target-region artifacts and inflated non-target error; the full method's advantage over this ablation is expected to concentrate on occlusion and fast-motion subsets, directly testing the load-bearing assumption.

**vs. VISER with occluder-free tau_v calibration** — On occlusion subsets, the occluder-free calibration is expected to set tau_v too low and over-flag, producing the same target-region artifacts; the full method's advantage over this ablation is expected to concentrate on occlusion subsets, testing whether the synthetic-occluder null distribution is necessary.

### What would falsify this idea

If VISER's gain in non-target invariance error is uniform across all subsets rather than concentrated on the predicted failure modes (bystander-adjacent, fast-motion, occlusion, and lighting-shift cases), or if the no-projection ablation matches the full method, or if the no-validity-weight ablation matches the full method on occlusion subsets, then the central claim that source-referenced verification plus latent projection enforces preservation beyond DaCapo's conditioning is wrong.

## References

1. DaCapo: Unified Real-Time Character Replacement for Minute-Scale Videos
