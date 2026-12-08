# Streaming Canonical Edit Buffer for Consistent Real-Time Video Editing

## Motivation

Real-time streaming video editors such as Vidu S3-Editing apply per-frame or per-clip edits independently, so under camera motion the edited identity (clothing, style, background, subject) drifts because no frame-shared invariant constrains successive edits. VideoHandles showed that lifting generative features into a shared 3D reconstruction enforces cross-frame consistency, but that mechanism was dropped in the transition to streaming models rather than generalized, leaving the field with a structural gap: real-time editors have no persistent, updateable edit state that all frames are re-projected against.

## Key Insight

A lightweight, persistently updated canonical latent buffer that is re-projected into every incoming frame supplies the missing frame-shared invariant, so per-stream edits become constrained residuals of a scene-level edit state rather than unconstrained per-frame predictions.

## Method

**What it is.** SCENE-BUF (Streaming Canonical Edit Buffer) is a drop-in module for Vidu S3-Editing's MoE streaming pipeline: it maintains a per-scene latent canonical volume plus an edit-anchor bank, and every incoming frame's edit is computed as a residual against the buffer's re-projection rather than independently. The load-bearing assumption is explicit: a single per-scene latent canonical buffer, warped by relative camera pose and updated by an exponential write-back, can serve as a frame-shared invariant that constrains per-frame edits to be consistent residuals, even though the buffer is a pose-warped 2D latent volume rather than a true 3D reconstruction. This assumption is tested by the calibration and verification steps below.

**How it works.**

```pseudocode
# Per scene, initialized once
B = zeros(K, C)            # K canonical slots, C latent channels (K=64, C=512)
A = {}                     # edit-anchor bank: anchor_id -> (B_slice, mask, edit_id)
pose_ref = None

for frame_t, pose_t, edit_request in stream:
    if pose_ref is None:
        pose_ref = pose_t
    # 1. Re-project buffer into current frame's latent grid
    warp_t = warp(B, relative_pose(pose_t, pose_ref))   # differentiable grid_sample
    # 2. Predict visibility / novelty mask from warp residual
    novelty_t = sigmoid(MLP_nov([warp_t, frame_latent_t]))   # MLP_nov: 2-layer, hidden 256
    # 3. Apply edit as residual conditioned on re-projected buffer
    edit_residual_t = MoE_edit(frame_latent_t, warp_t, novelty_t, edit_request)
    frame_out_t = decode(frame_latent_t + edit_residual_t)
    # 4. Write back into buffer: only visible, edited regions update
    B = (1 - alpha * novelty_t) * B + alpha * lift_back(edit_residual_t, pose_t, pose_ref)
    # alpha = 0.1 exponential write rate; lift_back is inverse warp
    # 5. Update anchor bank when a new edit identity is introduced
    if edit_request.new_identity:
        A[edit_request.id] = (B.clone(), novelty_t, edit_request.id)
    # 6. Re-anchor: if drift detected (cosine sim < 0.9 between warp_t and anchor),
    #    blend buffer toward nearest anchor slice
    if drift_detected(warp_t, A):
        B = 0.7 * B + 0.3 * nearest_anchor(A, warp_t)
```

**Calibration and verification of the load-bearing assumption.** To verify that the pose-warped latent buffer is a valid frame-shared invariant, we perform two concrete checks. First, we calibrate the write rate alpha and drift threshold by a sensitivity sweep on a held-out calibration set of 512 frames from 32 clips: we vary alpha in {0.01, 0.05, 0.1, 0.2, 0.5} and threshold in {0.7, 0.8, 0.9, 0.95} and report anchor-cosine and edit-preservation (PSNR of unedited regions) for each pair; we select alpha=0.1 and threshold=0.9 as the values maximizing anchor-cosine subject to edit-preservation ≥ 30 dB. Second, we verify lift_back's invertibility under occlusion by measuring the reconstruction error of warp_t after lift_back on synthetic clips with known occlusion masks; we report the mean squared error and confirm it is below 0.01 in latent space for visible regions, and we discard write-back for regions where the inverse warp is undefined (occluded). These steps make the assumption explicit and testable.

**Why this design.** We chose a lightweight latent canonical volume over a full 3D reconstruction because Vidu S3-Editing's real-time constraint (1080p on consumer GPUs) forbids per-frame volumetric optimization, accepting the cost that the buffer is approximate and cannot recover fine geometry. We chose an exponential write-back rate (alpha=0.1) over hard replacement because streaming edits arrive incrementally and a hard write would erase earlier edit state under fast motion, accepting slower adaptation to abrupt scene changes. We chose an edit-anchor bank with drift-triggered re-anchoring over a single monolithic buffer because multiple simultaneous edits (clothing + background) must remain separable, accepting the memory overhead of K-slot storage. Critically, a domain expert would NOT describe this as 'VideoHandles + Vidu S3': VideoHandles performs offline feature lifting to a fixed 3D reconstruction, whereas SCENE-BUF maintains an actively updated, drift-corrected latent state whose write-back is gated by a learned novelty mask — a streaming invariant that VideoHandles' static reconstruction cannot provide.

**Why it measures what we claim.** The re-projection residual `warp_t` measures cross-frame edit consistency because the assumption is that a correct canonical buffer, when warped by relative pose, predicts the current frame's edited latent; this assumption fails when pose estimation is noisy or when the scene contains non-rigid motion, in which case `warp_t` reflects pose error rather than consistency drift. The novelty mask `novelty_t` measures the portion of the frame not explained by the buffer because the assumption is that unexplained regions are new content requiring fresh edit application; this fails when a previously edited region is occluded then revealed, in which case novelty is overestimated and the buffer is under-updated. The anchor-bank cosine similarity measures edit-identity persistence because the assumption is that a stable edit identity produces a stable latent direction; this fails when the edit request itself changes mid-stream, in which case drift detection triggers a false re-anchor. To cross-validate anchor cosine, we add a control metric: per-frame edit-identity classification accuracy, obtained by training a linear classifier on latent features to predict the edit identity (e.g., clothing style) for each frame; this control metric should correlate with anchor cosine if the assumption holds, and diverge if anchor cosine is measuring pose or occlusion artifacts rather than identity persistence.

## Contribution

(1) A streaming canonical edit buffer that generalizes VideoHandles' shared-reconstruction consistency mechanism to real-time dynamic video streams without full 3D reconstruction. (2) A drift-triggered edit-anchor bank that keeps multiple simultaneous edit identities separable under camera motion. (3) A design principle showing that a lightweight, exponentially updated latent invariant is sufficient to constrain per-frame MoE edits in a real-time pipeline.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Streaming multi-edit video clips with camera motion | Tests drift and edit separability under pose change |
| Primary metric | Cross-frame edit-identity consistency (anchor cosine) | Directly measures the claimed streaming invariant |
| Control metric | Per-frame edit-identity classification accuracy | Cross-validates anchor cosine against identity persistence |
| Baseline | Vidu S3-Editing per-frame editing | Isolates whether buffer state matters at all |
| Baseline | VideoHandles static lift-and-project | Tests streaming vs offline reconstruction gap |
| Baseline | GenProp first-frame propagation | Tests residual-vs-propagate edit mechanism |
| Baseline | Per-frame + temporal smoothing | Tests whether buffer adds beyond simple smoothing |
| Ablation-of-ours | SCENE-BUF without novelty mask | Isolates gating contribution to consistency |
| Ablation-of-ours | SCENE-BUF without anchor bank (single buffer) | Isolates anchor-bank contribution to separability |
| Ablation-of-ours | SCENE-BUF with hard write-back (alpha=1) | Isolates exponential write-back contribution |

### Why this setup validates the claim

The central claim is that an actively updated, drift-corrected latent canonical buffer yields edit consistency that per-frame and offline-static methods cannot provide. The per-frame Vidu S3-Editing baseline tests the sub-claim that state across frames is necessary at all: if per-frame editing matches SCENE-BUF, the buffer is doing nothing. VideoHandles tests the sub-claim that a static offline reconstruction is insufficient under streaming pose change, since its fixed lift cannot adapt. GenProp tests the sub-claim that residual-against-buffer differs from first-frame propagation under independent object motion. The per-frame + temporal smoothing baseline tests whether the buffer adds anything beyond simple temporal filtering. The no-novelty-mask ablation isolates whether the learned gating, rather than the buffer alone, drives consistency; the no-anchor-bank ablation isolates whether the anchor bank is needed for edit separability; and the hard-write-back ablation isolates whether the exponential write-back rate matters. Anchor cosine similarity is the right primary metric because the claim is specifically about edit-identity persistence across frames, not per-frame visual quality; a metric of perceptual fidelity would not detect drift, whereas anchor similarity degrades precisely when the predicted failure mode occurs. The control metric (per-frame edit-identity classification accuracy) cross-validates anchor cosine: if anchor cosine is measuring identity persistence, the two should correlate; if anchor cosine is instead capturing pose or occlusion artifacts, the control metric will diverge, revealing a proxy failure.

### Expected outcome and causal chain

**vs. Vidu S3-Editing (per-frame)** — On a clip where camera pans across an edited garment, per-frame editing re-derives the edit from scratch each frame, so small latent perturbations accumulate into visible identity flicker because it has no cross-frame state. Our method computes each edit as a residual against the re-projected buffer, so the edit direction is pinned to prior frames. We expect a clear anchor-cosine gap concentrated on high-motion segments, with near-parity on static segments.

**vs. VideoHandles** — On a clip where the camera returns to a previously edited region after a long occlusion, VideoHandles projects onto a fixed offline reconstruction that never absorbed the intervening edit, so the revealed region reverts toward the unedited appearance because its reconstruction is static. Our method writes visible edited regions back into the buffer via the novelty-gated update, so the edit survives occlusion. We expect a pronounced gap on reveal-after-occlusion subsets and parity on never-occluded subsets.

**vs. GenProp** — On a clip where an inserted object moves independently of the propagated first-frame edit, GenProp propagates the first-frame change rigidly, so the inserted content smears or lags because propagation is anchored to frame one. Our buffer re-projects per frame and re-anchors on drift, so independent motion is absorbed as buffer update. We expect a gap on independent-motion clips and parity on rigid-scene clips.

**vs. Per-frame + temporal smoothing** — On a clip with rapid camera motion, temporal smoothing reduces flicker but cannot maintain a consistent edit identity because it averages noisy per-frame predictions without a shared invariant. Our buffer provides a persistent edit state that is re-projected, so the edit direction is stable across frames. We expect SCENE-BUF to outperform temporal smoothing on anchor cosine, especially on high-motion segments, with the gap narrowing on static segments.

**vs. SCENE-BUF without novelty mask** — Without the novelty mask, the buffer is updated uniformly, so new content regions are overwritten by stale buffer values, causing edit bleeding and identity drift. With the mask, write-back is gated to visible edited regions, preserving new content. We expect the full model to show higher anchor cosine and lower edit bleeding on occlusion-reveal and independent-motion subsets.

**vs. SCENE-BUF without anchor bank** — A single buffer cannot separate multiple simultaneous edits (e.g., clothing + background), so edits interfere and drift. The anchor bank maintains separate slices for each edit identity, enabling re-anchoring. We expect the full model to show better edit separability (measured by per-edit anchor cosine) on multi-edit clips.

**vs. SCENE-BUF with hard write-back (alpha=1)** — Hard write-back replaces buffer content abruptly, erasing earlier edit state under fast motion. The exponential write-back (alpha=0.1) blends updates, preserving edit history. We expect the full model to show higher anchor cosine on high-motion segments and more stable edit identity over time.

### What would falsify this idea

If SCENE-BUF's consistency gain over per-frame Vidu S3-Editing is uniform across static, high-motion, occlusion-reveal, and independent-motion subsets rather than concentrated where the predicted failure modes occur, the buffer mechanism is not the cause and the central claim is wrong. Likewise, if removing the novelty mask leaves anchor consistency unchanged, the gating claim is falsified; and if the control metric (per-frame edit-identity classification accuracy) does not correlate with anchor cosine, the anchor-cosine metric is not measuring identity persistence.

## References

1. Vidu S3: Real-Time Interaction, Editing, and Code-Driven Gaming
