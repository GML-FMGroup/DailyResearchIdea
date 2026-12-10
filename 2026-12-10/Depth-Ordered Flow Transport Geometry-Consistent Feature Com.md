# Depth-Ordered Flow Transport: Geometry-Consistent Feature Completion for Distractor-Free 3D Reconstruction

## Motivation

Feed-forward distractor-free reconstruction methods such as DiFF3R complete occluded static content by transporting features in a 3D foundation model's representation space, but that transport has no tie to the reconstructed pointmap's depth ordering: a completed background token can be placed in front of an occluding foreground surface and still look photometrically plausible. The same residual appears in Scene4U, where layered diffusion repair restores occluded panorama regions using visual cues and depth information but validates only via perceptual and novel-view metrics (LPIPS, BRISQUE), leaving completion geometrically unconstrained. The structural root cause is that occlusion recovery is treated as 2D/feature-space inpainting with no visibility-consistency invariant coupling completed content to scene geometry.

## Key Insight

A cross-view feature-completion flow becomes geometry-aware when its output tokens are decoded to expected depth and visibility and constrained by the pointmap's pairwise depth ordering, because depth ordering is a view-consistent partial order that a photometric objective cannot observe but a visibility residual can enforce.

## Method

**What it is.** Depth-Ordered Flow Transport (DOFT) augments a DiFF3R-style flow-matching feature completer with a differentiable depth-ordering consistency loss. Inputs: a set of casually captured RGB views, the 3D foundation model's per-view pointmaps and confidences, and distractor-corrupted token features. Outputs: distractor-free token features whose decoded depth/visibility respects the pointmap's pairwise depth ordering, plus a reconstructed pointmap.

**Load-bearing assumption (stated explicitly).** DOFT assumes that the frozen 3D foundation model's per-pixel pointmap depth ordering is a view-consistent, reliable partial order on the very tokens the flow completer must repair — i.e., in distractor-occluded and low-confidence regions the pointmap's relative depth is correct enough that a pairwise ordering residual computed against it reflects completion error rather than pointmap noise. This assumption is load-bearing because the ordering residual is computed against pointmap-derived labels; if the pointmap is itself contaminated by the distractor, the anchor and the corrected quantity are the same corrupted signal. The method therefore includes a precondition diagnostic (Phase 0) that measures this assumption before training, and the confidence gate tau_conf is set by that diagnostic rather than fixed a priori.

**How it works.**

```pseudocode
# Phase 0: precondition diagnostic (no training; runs once on a 512-pair calibration set)
#   (i) pointmap ordering validity: fraction of high-confidence pointmap pairs whose
#       relative depth order is consistent across >=3 views via epipolar visibility agreement
#   (ii) visibility-head separability: AUC of visibility logit vs ground-truth occlusion masks
#   If (i) < 0.80 on occluded-region pairs, tau_conf is lowered to the value that maximizes
#   cross-view-corroborated pair count; if (ii) < 0.75 AUC, the visibility head is widened
#   from 2-layer MLP (hidden=256) to 3-layer MLP (hidden=512) before joint training.

# Phase 1: pointmap and token extraction (frozen 3D foundation model)
for each view v:
    P_v, C_v = foundation_model.pointmap(I_v)        # per-pixel depth, confidence
    F_v = foundation_model.tokens(I_v)              # token features

# Phase 2: flow-matching completion (DiFF3R-style, frozen backbone)
F_v_clean = flow_transport(F_v, cross_view_context) # completed tokens

# Phase 3: decode completed tokens to expected depth/visibility
#   depth_head: 2-layer MLP, hidden=256, GeLU, linear output (expected depth per token)
#   visibility_head: 2-layer MLP, hidden=256, GeLU, sigmoid output (foreground/background logit)
d_v_hat = depth_head(F_v_clean)                     # expected depth per token
vis_v_hat = visibility_head(F_v_clean)              # foreground/background logit

# Phase 4: sample depth-ordered token pairs across views
#   pairs are retained only if their relative order is corroborated by >=2 independent views
#   via epipolar visibility agreement (not by a single pointmap confidence threshold alone)
pairs = sample_pairs(P_v, C_v, tau_conf=0.5, K=512, min_view_corroboration=2)
# each pair (a,b) has pointmap depths d_a < d_b with margin delta=0.05

# Phase 5: differentiable depth-ordering consistency loss
L_order = 0
for (a,b) in pairs:
    if vis_a_hat is foreground and vis_b_hat is background:
        # background token must not be predicted in front of foreground
        L_order += relu(d_b_hat - d_a_hat + margin)   # margin=0.1
    L_order += relu(d_a_hat - d_b_hat + delta)         # preserve pointmap order

# Phase 6: joint training
L = L_flow + lambda_nvs * L_nvs + lambda_con * L_contrast + lambda_ord * L_order
# lambda_ord=0.5, lambda_nvs=1.0, lambda_con=0.1
# training: 20k iterations, batch size 4 scenes, AdamW lr=1e-4 (heads only), cosine decay
# compute: ~12 GPU-hours on a single A100-40GB for the full joint run
```

**Why this design.** We chose to decode completed tokens to an explicit expected depth and visibility rather than regressing a scalar consistency score, because a scalar score cannot be differentiated with respect to individual token placements and would collapse to a global penalty; the cost is that the depth/visibility heads introduce extra parameters that must be trained jointly with the flow. We chose pairwise depth-ordering constraints over absolute depth regression because the pointmap's absolute scale is unreliable under sparse views, whereas its relative ordering is stable; the cost is that ordering constraints are weaker than metric supervision and leave scale free. We chose to sample pairs using pointmap confidence above tau_conf=0.5 rather than all pairs, because low-confidence pointmap regions would inject noisy ordering labels; the cost is that some occluded regions receive no ordering signal. We chose to keep the DiFF3R flow backbone frozen and train only the heads and loss, because the pointmap geometry is the anchor and fine-tuning the flow risks degrading its photometric completion; the cost is that the flow cannot adapt its transport to satisfy ordering. A domain expert would not describe DOFT as DiFF3R plus an extra loss, because the loss changes the transport target from feature-space proximity to a geometry-constrained partial order, which is a different optimization surface than DiFF3R's contrastive-plus-NVS objective.

**Why this measures what we claim.** The pairwise ordering residual `relu(d_b_hat - d_a_hat + margin)` measures visibility consistency because the assumption that pointmap depth ordering is a view-consistent partial order makes a background token predicted in front of a foreground token a violation of that order; this assumption fails when the pointmap itself is wrong in a low-confidence region, in which case the residual reflects pointmap noise rather than completion error. The visibility head logit measures foreground/background assignment because the assumption that the foundation model's token features linearly separate occluders from occluded content makes the logit a sufficient statistic for visibility; this assumption fails for thin structures or transparent surfaces, in which case the logit reflects texture rather than occlusion. The confidence-gated pair sampling measures the reliability of the ordering signal because the assumption that high-confidence pointmap pixels have correct relative depth makes the sampled pairs valid constraints; this assumption fails at depth discontinuities, in which case the sampled pairs encode boundary noise. The Phase 0 diagnostic operationalizes these assumptions as measured preconditions: (i) cross-view ordering-consistency fraction on the 512-pair calibration set directly tests the pointmap-ordering assumption, and (ii) visibility-head AUC against ground-truth occlusion masks directly tests the separability assumption; both are reported before any loss is trained, so a failure of either assumption is visible as a precondition failure rather than as a silent proxy error.

## Contribution

["A differentiable depth-ordering consistency loss that couples flow-matching feature completion to the reconstructed pointmap's pairwise depth ordering, turning cross-view completion into geometry-aware transport.", 'A design principle: decoding completed tokens to expected depth and visibility and penalizing ordering violations is a stronger geometric regularizer than perceptual or novel-view metrics alone, because it operates on the same partial order the reconstruction must satisfy.', 'An evaluation protocol on Distract3D-style data that reports depth-ordering violation rate alongside perceptual metrics, exposing geometric inconsistency that LPIPS and BRISQUE miss.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Distract3D (dynamic distractor scenes) | Directly targets distractor-occlusion completion task. |
| Primary metric | Depth-ordering violation rate on occluded regions | Directly measures the geometric claim, not photometric proxy. |
| Secondary metric | Violation rate stratified by pointmap confidence and distance-to-discontinuity | Tests whether residual encodes completion error vs pointmap noise. |
| Precondition diagnostic | Cross-view ordering-consistency fraction on 512-pair calibration set | Measures load-bearing pointmap-ordering assumption before training. |
| Precondition diagnostic | Visibility-head AUC vs ground-truth occlusion masks | Measures load-bearing separability assumption before training. |
| Baseline | DiFF3R (frozen flow, no ordering loss) | Isolates contribution of depth-ordering loss. |
| Baseline | DUSt3R pointmap regression | Tests whether ordering helps beyond raw pointmap geometry. |
| Baseline | 3DGS per-scene optimization (GraphGS-style) | Tests feed-forward vs optimization tradeoff on distractor scenes. |
| Ablation-of-ours | DOFT without visibility head | Isolates visibility head's role in ordering signal. |
| Ablation-of-ours | DOFT with tau_conf swept over {0.3, 0.5, 0.7} | Tests sensitivity of ordering signal to confidence gate. |

### Why this setup validates the claim

The central claim is that a differentiable depth-ordering consistency loss, applied to completed token features, produces distractor-free reconstructions whose decoded geometry respects the pointmap's relative depth ordering where DiFF3R's feature-space completion alone does not. Distract3D is the right dataset because it is constructed precisely around distractor-induced occlusion holes, which is the regime where ordering violations should appear; on distractor-free scenes the loss would have nothing to correct, so a gain there would be uninformative. The primary metric, depth-ordering violation rate restricted to occluded regions, is chosen because it is the quantity the loss directly penalizes; a photometric metric such as LPIPS could improve for reasons unrelated to geometry (e.g. blur), and would not distinguish ordering-consistent completion from texture-level patching. The secondary stratified metric is included because the load-bearing assumption is that pointmap ordering is reliable in the confidence-gated occluded regions; if the violation-rate gain is uniform across confidence strata rather than concentrated in high-confidence regions, the residual is encoding pointmap noise rather than completion error. The two precondition diagnostics are reported before any loss is trained: the cross-view ordering-consistency fraction on the 512-pair calibration set directly measures whether the pointmap anchor is reliable, and the visibility-head AUC directly measures whether the logit is a sufficient statistic for occlusion. DiFF3R with the flow backbone frozen and no ordering term is the critical baseline: it shares our architecture and inputs, so any gap isolates the loss rather than representation capacity. DUSt3R tests whether the ordering signal adds anything beyond what raw pointmap regression already provides, and the GraphGS-style per-scene optimizer tests whether feed-forward completion can match optimization-based reconstruction on the same holes. The no-visibility-head ablation tests whether the foreground/background gating is load-bearing: if removing it leaves the violation rate unchanged, the visibility head is decorative and the ordering loss is doing all the work through the raw pairwise term. The tau_conf sweep tests whether the confidence gate is discarding exactly the occluded regions where the claim lives.

### Expected outcome and causal chain

**vs. DiFF3R (frozen flow, no ordering loss)** — On a case where a pedestrian occludes a wall and the flow completer fills the hole with features pulled from the pedestrian's own texture, the baseline produces a completed token set whose decoded depth places wall tokens at the pedestrian's depth because its objective only enforces feature-space proximity to cross-view context. Our method instead penalizes exactly this configuration through the pairwise residual, since the wall token is background-visible and the pedestrian token is foreground, so the background must not be predicted in front; we expect a clear violation-rate gap concentrated on occluded-region subsets, with near-parity on unoccluded regions where no ordering constraint is active. The stratified secondary metric should show the gap concentrated in high-confidence pointmap strata; if it is uniform across strata, the residual is pointmap noise.

**vs. DUSt3R pointmap regression** — On a case where sparse casually captured views leave an occluded region with only low-confidence pointmap pixels, the baseline produces a pointmap whose relative depth in that region is noisy because it regresses absolute depth without any cross-view completion of the occluded content. Our method instead uses the flow completer to retrieve occluded content from other views and constrains the decoded depth only through ordering, which is stable under sparse views even when absolute scale is not; we expect the gain to be largest on low-view-count scenes and to shrink toward parity on dense captures, which is the signature that the ordering constraint, not scale regression, is doing the work.

**vs. 3DGS per-scene optimization (GraphGS-style)** — On a case where the distractor moves between captures, the baseline produces holes or smeared geometry because per-scene optimization fits the observed pixels including the distractor and has no mechanism to recover what the distractor occluded. Our method instead completes the occluded tokens feed-forward from cross-view context and enforces ordering, so we expect comparable violation rates on static regions but a marked advantage on the dynamic-distractor subsets, at the cost of some photometric fidelity relative to optimization on fully static scenes.

### What would falsify this idea

If the ordering-violation gain over DiFF3R is uniform across occluded and unoccluded regions rather than concentrated where the predicted distractor-occlusion failure mode occurs, or if removing the visibility head leaves the violation rate unchanged, or if the Phase 0 precondition diagnostics show cross-view ordering-consistency fraction below 0.80 on occluded-region pairs or visibility-head AUC below 0.75, then the loss is not measuring visibility consistency and the central claim is wrong.

## References

1. DiFF3R: Distractor-Free Feed-Forward 3D Reconstruction via Cross-View Feature Completion
