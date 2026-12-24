# Cycle-Consistent Tactile Field Recovery from Egocentric RGB

## Motivation

Existing egocentric hand-object pipelines retain a supervised tactile or motion-capture channel as an anchor: Touch-AoE's FeelFormer jointly predicts hand pose, surface interaction field (SIF), contact, and relative tactile response, but its training requires synchronized tactile-glove measurements and object motion capture, and HOT3D similarly supplies motion-capture ground truth for 3D hand and object poses. Because the tactile-response channel is only ever learned when that channel is present at training time, the field never has to establish that relative tactile response is identifiable from RGB-derived geometry and contact alone; when the glove or motion-capture stream is absent, the mapping from observed geometry to tactile response is untested and may be ill-posed. The structural root cause is that the lineage (HOT3D motion-capture oracle → MEgoHand RGB-D/text priors → Touch-AoE tactile-glove supervision) treats the tactile channel as an input to be fused rather than a latent variable to be recovered, so sensor substitution is never required.

## Key Insight

Relative tactile response is an approximately single-valued function of a contact's geometry and contact state on the shared MANO hand mesh, so once a latent contact–tactile response manifold is learned with modality dropout, a cycle-consistency constraint between the RGB-predicted field and the glove-measured field forces the RGB-only branch to land on the same manifold point, making tactile response recoverable without the glove at inference.

## Method

**What it is.** We introduce **CYCLE-TAC**, a training and inference framework that learns a latent contact–tactile response manifold on a shared MANO hand mesh and recovers relative tactile response from egocentric RGB alone. Inputs are four consecutive RGB frames plus camera intrinsics (and, during training only, synchronized tactile-glove measurements and hand/object motion capture). Outputs are per-vertex hand pose, surface interaction field (SIF), contact probability, and a relative tactile-response field on the MANO mesh.

**Load-bearing assumption (stated explicitly).** The method assumes that relative tactile response is an approximately single-valued function of contact geometry and contact state on the shared MANO mesh, i.e., that one latent point `z` plus contact state `c` uniquely determines the pressure field, so that cycle-consistency between the RGB-predicted and glove-measured fields is a valid identifiability constraint. This assumption is known to fail when two physically distinct contact configurations produce identical geometry but different pressure (e.g., soft vs. rigid object contact, or different grip force); in that regime `L_cycle` reflects geometric consistency rather than true tactile identifiability. We therefore (i) quantify the assumption on the training data before training (see Verification below) and (ii) report all results split by rigid vs. soft/ambiguous contact so that any failure of single-valuedness is visible rather than hidden in an aggregate.

**How it works.**

```pseudocode
# Shared MANO mesh M with V=778 vertices; contact state c in [0,1]^V
# Encoders: E_rgb (4 RGB frames + intrinsics) -> (pose, SIF, c, z_geo)
#           E_tac (glove pressure + mocap) -> z_tac
# Manifold: D(z, c) -> relative tactile response r in R^V
# Calibration-invariant decoder: r_hat = D(z, c) with per-session affine removal
# Concrete architecture: E_rgb = frozen ViT-B/16 per frame (4 frames, 224x224)
#   + 2-layer temporal transformer (d=768, 8 heads) -> 4-layer MLP head (hidden=512, GeLU)
#   producing pose (MANO 45-dim axis-angle), SIF (V x 3), c (V), z_geo (d=256).
# E_tac = 3-layer MLP (hidden=512, GeLU) over glove pressure (V) + mocap pose (45-dim)
#   -> z_tac (d=256).
# D = 4-layer MLP (hidden=512, GeLU) over concat(z, c) -> r (V).
# Optimizer: AdamW, lr=1e-4, weight decay=0.01, batch size=8 clips, 100 epochs.
# Modality dropout p=0.5 applied independently per clip.

# Verification of single-valuedness (run once on training split before training):
#   For each pair of training frames with ||c_i - c_j||_1 / V < 0.05 and
#   ||SIF_i - SIF_j||_2 < 0.01, record ||r_i - r_j||_1 / V (glove pressure).
#   Report mean and 90th-percentile variance; if 90th-percentile > 0.2 of mean
#   pressure, flag the soft-contact subset and report results split by it.

for each training batch (RGB, glove, mocap) with modality dropout p=0.5:
    # 1. RGB branch (always on)
    pose_r, sif_r, c_r, z_geo = E_rgb(RGB, K)
    r_rgb = D(z_geo, c_r)

    # 2. Tactile branch (on only when glove present and not dropped)
    if glove_available and rand() > p:
        z_tac = E_tac(glove, mocap)
        r_tac = D(z_tac, c_r)          # same contact state, same decoder
        L_tac = ||r_tac - glove_pressure||_1 / V
        L_align = ||z_geo - z_tac||_2^2
    else:
        L_tac = 0; L_align = 0

    # 3. Cycle consistency: RGB-predicted field -> re-encode -> must match
    #    Re-encoding uses ONLY the predicted field and contact state (no mocap),
    #    to avoid circularity: z_cycle = E_tac(r_rgb, c_r) with mocap input zeroed.
    z_cycle = E_tac(r_rgb, c_r)
    L_cycle = ||z_cycle - z_geo||_2^2 + ||D(z_cycle, c_r) - r_rgb||_1 / V

    # 4. Calibration invariance: remove per-session affine scale/offset
    #    Per-session statistics precomputed from glove data (mean/std over session).
    r_rgb_cal = affine_remove(r_rgb, session_stats)
    r_tac_cal = affine_remove(r_tac, session_stats)
    L_cal = ||r_rgb_cal - r_tac_cal||_1 / V

    # 5. Geometry/contact supervision (mocap, hand pose)
    L_geo = ||pose_r - mocap_pose||_1 + BCE(c_r, mocap_contact)

    L = L_geo + L_tac + 0.5*L_align + 1.0*L_cycle + 0.5*L_cal

# Inference (no glove, no mocap):
pose, sif, c, z_geo = E_rgb(RGB, K); r_hat = D(z_geo, c)
```

**Why this design.** We chose a shared decoder D(z, c) over two separate RGB and tactile heads because a shared decoder is what makes the cycle-consistency constraint meaningful: if the two branches had independent decoders, re-encoding the RGB-predicted response would not have to return to the same latent point, and the constraint would collapse to a generic reconstruction loss. We chose modality dropout (p=0.5) over always-on tactile supervision because without dropout the RGB branch can ignore the manifold and rely on a tactile shortcut at training time, which is exactly the failure mode that leaves recoverability untested; the cost is noisier gradients early in training. We chose an explicit per-session affine-removal layer over a learned normalization head because tactile-glove readings have session-dependent scale and offset that are not physical signal, and a learned head would absorb that nuisance into the latent manifold; the cost is that genuinely global pressure differences across sessions are discarded. We chose a cycle-consistency loss over a direct RGB-to-tactile regression because direct regression can fit a spurious RGB-to-pressure mapping without ever constraining the latent to be a valid contact–tactile manifold point, whereas cycle consistency forces the RGB branch to land on the manifold that the tactile branch defines. This differs from FeelFormer's joint prediction with synchronized glove supervision, which never requires the RGB branch to be cycle-consistent with the tactile branch and therefore never tests whether tactile response is recoverable without the glove.

**Why it measures what we claim.** The cycle-consistency loss `L_cycle` measures recoverability of tactile response from RGB because it is equivalent to requiring that the RGB-predicted field lie on the same latent manifold point as the glove-measured field, under the assumption that the contact–tactile response manifold is approximately single-valued (one response per contact geometry/state); this assumption fails when two physically distinct contact configurations produce identical geometry but different pressure (e.g., soft vs. rigid object contact), in which case `L_cycle` reflects geometric consistency rather than true tactile identifiability. The calibration-invariance loss `L_cal` measures sensor-substitution invariance because it removes per-session affine nuisance before comparing RGB and tactile responses, under the assumption that session-level scale/offset is the only sensor-substitution nuisance; this assumption fails when a new glove has nonlinear response distortion, in which case `L_cal` reflects linear calibration mismatch rather than true field agreement. The modality-dropout alignment loss `L_align` measures latent identifiability across modalities because it forces `z_geo` and `z_tac` to coincide when both are available, under the assumption that the shared contact state `c_r` is correct; this assumption fails when contact prediction is wrong, in which case `L_align` reflects contact-label noise rather than cross-modal identifiability.

## Contribution

(1) CYCLE-TAC, a cycle-consistent latent contact–tactile response manifold framework on a shared MANO hand mesh that recovers relative tactile response from egocentric RGB alone via a sensor-substitution consistency loss and a calibration-invariant field decoder trained with modality dropout. (2) The design principle that cycle consistency between RGB-predicted and glove-measured fields, rather than joint fusion, is what forces tactile response to become a recoverable latent variable rather than a required training input. (3) A modality-dropout protocol and calibration-invariance layer for evaluating sensor substitution in egocentric hand-object interaction.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Touch-AoE gloved + edited bare-hand videos | Matched RGB/tactile pairs with known ground truth |
| Dataset (secondary) | HOT3D (3D hand/object tracking) and EgoPressure (pressure/pose) | Tests cross-dataset robustness of recovered field |
| Primary metric | Response vIoU on MANO mesh | Directly measures tactile field agreement, not proxies |
| Secondary metric | Contact-detection F1 and action-recognition top-1 | Downstream utility of recovered tactile field |
| Baseline | FeelFormer | Joint geometry+tactile predictor, no cycle constraint |
| Baseline | Tactile specialist | Glove-dependent baseline, cannot run bare-hand |
| Baseline | Direct RGB→pressure regression | Regression without manifold or cycle structure |
| Ablation-of-ours | Remove cycle-consistency loss | Tests whether cycle is doing the claimed work |
| Ablation-of-ours | Two independent decoders (keep cycle loss) | Isolates shared-decoder contribution |
| Ablation-of-ours | Replace cycle loss with direct RGB→tactile head | Isolates cycle vs. regression |
| Diagnostic | Single-valuedness test on training data | Quantifies load-bearing assumption before training |

### Why this setup validates the claim

The central claim is that cycle-consistency on a shared contact–tactile manifold makes relative tactile response recoverable from RGB alone, beyond what joint prediction or direct regression can achieve. FeelFormer tests the sub-claim that joint geometry/tactile supervision without a cycle constraint is insufficient; the tactile specialist tests whether glove dependence is the bottleneck on bare-hand video; direct regression isolates whether the manifold structure—not mere capacity—drives recoverability. Response vIoU is the right primary metric because it measures agreement of the predicted field with measured pressure on the shared mesh, so it detects the predicted effect directly rather than through retrieval or classification proxies. The ablation removes exactly the mechanism we credit, so any gain that survives its removal cannot be attributed to cycle consistency, making the comparison falsifiable. The two-decoder ablation tests whether the shared decoder—not merely the cycle loss—is what makes the constraint meaningful, and the direct-head ablation tests whether the cycle loss is doing work beyond a standard regression head. The single-valuedness diagnostic is run first: if the training data show high pressure variance for geometrically similar contacts, the soft-contact subset is flagged and all results are reported split by it, so the load-bearing assumption is measured rather than asserted. Secondary datasets (HOT3D, EgoPressure) test whether the recovered field transfers beyond the Touch-AoE distribution, and downstream contact-detection F1 and action-recognition top-1 test whether the field is useful, not just well-aligned.

### Expected outcome and causal chain

**vs. FeelFormer** — On a gloved clip where the hand presses a soft object with a pressure pattern that is geometrically ambiguous (similar contact region, different force), FeelFormer predicts a plausible but averaged field because it supervises geometry and tactile jointly without ever requiring the RGB branch to land on a tactile-consistent manifold point. Our method instead re-encodes the RGB-predicted field through the tactile encoder and penalizes latent drift, forcing the prediction onto the same manifold point the glove defines. We expect a clear vIoU gap concentrated on soft/ambiguous-contact clips, with near-parity on rigid, unambiguous contacts.

**vs. Tactile specialist** — On edited bare-hand video where no glove signal exists, the tactile specialist degrades because its response branch was trained with glove input and has no path to infer pressure from appearance alone. Our method handles the same clip because modality dropout forces the RGB branch to carry the full manifold during training, so inference without glove stays on-manifold. We expect the specialist to collapse on bare-hand clips while our method retains most of its gloved-video vIoU, producing a large gap specifically on the bare-hand subset.

**vs. Direct RGB→pressure regression** — On a clip where appearance correlates spuriously with pressure (e.g., a bright object consistently pressed hard in training), direct regression fits the spurious mapping and mispredicts on a novel object with the same appearance but light contact. Our method instead constrains the prediction through the shared decoder and cycle loss, so the latent must remain a valid contact–tactile manifold point rather than an appearance shortcut. We expect regression to show high error on appearance-shifted novel-object clips and our method to stay closer to the specialist, with the gap largest under appearance shift.

**vs. Two independent decoders (ablation)** — With independent decoders, re-encoding the RGB-predicted response does not have to return to the same latent point, so the cycle loss degenerates to a generic reconstruction loss. We expect this ablation to lose most of the soft/ambiguous-contact vIoU gain, confirming that the shared decoder is what makes cycle consistency meaningful.

**vs. Direct RGB→tactile head (ablation)** — Replacing the cycle loss with a direct regression head removes the manifold constraint, so the model can fit spurious appearance-to-pressure mappings. We expect this ablation to behave like the direct-regression baseline, with the largest degradation under appearance shift.

### What would falsify this idea

If removing the cycle-consistency loss leaves response vIoU essentially unchanged across all subsets, the claimed recoverability mechanism is not doing the work. Likewise, if our gain over FeelFormer is uniform across rigid and soft contacts rather than concentrated where geometric ambiguity should hurt, the manifold argument is unsupported.

## References

1. Touch-AoE: Joint Tactile and Geometric Modeling of Egocentric Hand Manipulation
