# Calibration-Invariant Hand-Object Field Transfer via Canonical MANO Frames

## Motivation

Egocentric interaction models such as Touch-AoE's FeelFormer and MEgoHand learn contact, tactile-response, and motion fields from fixed, calibrated capture rigs (synchronized gloves, mocap markers, multi-view headsets), so the predicted fields are tied to the rig's camera intrinsics and geometry rather than to device-agnostic observations. This structural dependence means predicted contact and tactile-response fields are not transferable across unseen egocentric devices or viewpoints, leaving calibration-invariant field transfer unestablished even though the underlying interaction is device-invariant.

## Key Insight

Because hand-object interaction geometry and contact are intrinsic properties of the MANO hand mesh and object surface, expressing predicted fields in a canonical MANO reference frame and training with calibration-parameter randomization and cross-device consistency makes the field representation invariant to camera intrinsics and rig geometry, which a calibrated-rig model cannot achieve.

## Method

**What it is.** We introduce CIFT (Calibration-Invariant Field Transfer), a training and inference framework that maps egocentric RGB frames and camera intrinsics to hand-object interaction fields (surface interaction field SIF, contact mask, and relative tactile response) expressed in a canonical MANO hand-mesh reference frame, such that the same physical interaction yields consistent fields across varying devices and viewpoints.

**How it works.**
```pseudocode
Input: RGB frames I[1..4], camera intrinsics K, device descriptor d

1. Canonical Frame Construction:
   - Estimate hand pose theta_MANO and root translation t from I, K via FeelFormer backbone
   - Define canonical MANO frame C = normalize(MANO_forward(theta_MANO, t))
     * normalize() = translate by -t, rotate by R_align so that the MANO wrist-to-middle-MCP
       axis maps to +z and the palm normal maps to +y, then scale by 1 / s_hand where
       s_hand = ||wrist - middle_MCP|| in MANO units; C is a 4x4 rigid+scale transform
     * Store C^{-1} for the inverse mapping back to the device frame
   - Project all predicted fields (SIF, contact, tactile response) onto C

2. Calibration Randomization (training only):
   - Sample nuisance calibration params: intrinsics K' ~ K * exp(eps_K), eps_K ~ N(0, 0.15^2 I_4)
     (fx, fy, cx, cy perturbed independently), rig offset delta_rig ~ N(0, 0.02^2 I_3) m,
     viewpoint perturbation R_v ~ SO(3) with rotation angle ~ N(0, 10 deg^2)
   - Render/transform input frames under (K', delta_rig, R_v) to synthesize paired views of same interaction
     * Implemented as differentiable re-projection of existing RGB frames using known depth and
       (K', delta_rig, R_v), not full rendering; fallback to full renderer only if depth is missing

3. Cross-Device Consistency Regularization:
   - For paired views (I_a, K_a) and (I_b, K_b) of same interaction:
     L_cons = || F_C(I_a, K_a) - F_C(I_b, K_b) ||_2^2  (fields in canonical MANO frame)
   - Domain-adversarial calibration nuisance removal:
     L_adv = -lambda_adv * log D_cal( G(F_C) )  with gradient reversal, D_cal predicts (K', delta_rig, R_v)
     * D_cal = 3-layer MLP, hidden=256, GeLU, output dim 10 (4 intrinsics + 3 rig + 3 rotation)
     * G = 2-layer MLP, hidden=256, GeLU, applied per-vertex to canonical-frame features
     * lambda_adv = 0.1, warm-up: L_adv disabled for first 20% of steps, gradient clipping at 1.0

4. Total objective:
   L = L_field + alpha * L_cons + beta * L_adv
   where L_field = supervised SIF/contact/tactile loss from Touch-AoE GT
     * L_field = L_SIF (L2 on surface interaction field) + L_contact (BCE) + L_tactile (L1 on response)
     * alpha = 1.0, beta = 0.1
   - Field-level supervision in canonical frame: L_field is computed after projecting both
     predictions and Touch-AoE GT fields into C, so L_cons cannot be satisfied by pose
     self-consistency alone; pose-error-aware weighting w_i = 1 / (1 + sigma_pose_i^2) applied
     to per-vertex field residuals, where sigma_pose_i is the FeelFormer per-joint uncertainty

Output: Canonical-frame fields F_C (SIF, contact, tactile response) + inverse mapping to device frame
```

**Why this design.** We chose a canonical MANO reference frame over direct device-frame prediction because the MANO mesh is a device-independent parameterization of hand geometry; accepting the cost that hand-pose estimation errors propagate into field alignment. We chose calibration-parameter randomization over collecting multi-device data because it exposes the model to nuisance variation without new sensors; accepting the cost that synthetic perturbations may not cover all real device distributions. We chose cross-device consistency regularization over post-hoc test-time adaptation because it enforces invariance during training rather than correcting at inference; accepting the cost of requiring paired-view synthesis. We chose domain-adversarial nuisance removal over explicit calibration-parameter regression because adversarial removal targets invariance to all calibration nuisances jointly; accepting the cost of adversarial training instability. This is not a variant of FeelFormer (Touch-AoE) or MEgoHand because those models predict fields in the calibrated rig frame and never enforce invariance to camera intrinsics or rig geometry; CIFT's core mechanism is the canonical-frame consistency objective, which neither prior method contains.

**Why this measures what we claim.** The cross-device consistency loss L_cons measures calibration invariance because paired views are generated by applying known calibration nuisances to the same interaction, so minimizing field discrepancy across pairs is equivalent to invariance to those nuisances; this assumption fails when the paired-view synthesis does not match real device calibration distributions, in which case L_cons reflects synthetic invariance rather than real-device transfer. The adversarial loss L_adv measures nuisance removal because the discriminator is trained to predict calibration parameters from canonical-frame features, so gradient reversal forces features to be uninformative about calibration; this assumption fails when the discriminator underfits, in which case L_adv reflects incomplete nuisance removal. The canonical MANO frame projection measures device-agnostic representation because MANO geometry is shared across devices, so fields in this frame are comparable across rigs; this assumption fails when hand-pose estimation is inaccurate, in which case the canonical frame reflects pose error rather than true interaction geometry. The field-level supervision in canonical frame measures physical correctness because Touch-AoE GT fields are projected into the same C, so L_cons cannot be driven to zero by pose self-consistency alone; this assumption fails when pose error is large enough that the projected GT itself is misaligned, in which case the loss reflects pose-estimation error rather than field error.

## Contribution

(1) A calibration-invariant field transfer framework (CIFT) that expresses predicted SIF, contact, and tactile-response fields in a canonical MANO hand-mesh reference frame and enforces cross-device consistency via calibration-parameter randomization and domain-adversarial nuisance removal. (2) A design principle showing that device-agnostic field transfer requires separating intrinsic interaction geometry from rig-specific calibration parameters through a canonical hand-mesh parameterization. (3) A paired-view synthesis protocol for generating calibration-nuisance pairs from existing egocentric interaction datasets for invariance training.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Touch-AoE gloved and bare-hand video | Provides SIF, contact, tactile ground truth |
| Dataset | HOT3D Project Aria and Quest 3 subsets | Real multi-device paired views for cross-rig transfer |
| Primary metric | Cross-device field consistency error | Directly measures claimed calibration invariance |
| Secondary metric | Field accuracy (SIF L2, contact F1, tactile L1) | Ensures invariance does not sacrifice correctness |
| Baseline | FeelFormer | Tests whether canonical frame and invariance add value |
| Baseline | CALIBRATION-AUGMENTED FeelFormer | Tests whether consistency regularization is necessary |
| Baseline | MEgoHand | Tests transfer of invariance to hand-object motion generation |
| Baseline | Test-time canonicalization FeelFormer | Isolates training-time invariance from inference-time fix |
| Baseline | Explicit calibration-parameter regression | Isolates adversarial removal from direct nuisance prediction |
| Ablation-of-ours | CIFT without adversarial loss | Isolates nuisance-removal contribution |
| Ablation-of-ours | CIFT without field-level canonical supervision | Tests pose self-consistency shortcut |
| Ablation-of-ours | CIFT with synthetic-only vs real cross-rig pairs | Tests synthetic-to-real calibration distribution gap |

### Why this setup validates the claim

The central claim is that CIFT produces interaction fields that remain consistent across devices and viewpoints. Touch-AoE supplies the matched interaction fields needed to test this directly, and HOT3D's Project Aria and Quest 3 subsets supply real cross-rig paired views so that invariance is measured against measured calibration distributions rather than synthetic perturbations alone. FeelFormer is the strongest existing field predictor in the calibrated rig frame; if CIFT cannot beat it on cross-device consistency, the canonical-frame invariance mechanism adds nothing. The calibration-augmented FeelFormer baseline tests whether simple augmentation alone suffices, while MEgoHand tests whether the invariance transfers to motion-level behavior. Test-time canonicalization and explicit calibration-parameter regression isolate what the adversarial consistency objective uniquely contributes beyond inference-time correction or direct nuisance regression. The ablations isolate the adversarial nuisance-removal term, the field-level canonical supervision that prevents pose self-consistency shortcuts, and the synthetic-to-real calibration distribution gap. Cross-device field consistency error is the right primary metric because it directly detects the predicted invariance effect rather than confounding it with overall recognition accuracy; field accuracy is reported alongside so that invariance is not achieved by collapsing fields. Together these comparisons form a falsifiable test: CIFT must reduce consistency error specifically when calibration nuisance is present, not merely improve average field accuracy.

### Expected outcome and causal chain

**vs. FeelFormer** — On a case where the same hand-object interaction is captured under two different camera intrinsics or rig offsets, FeelFormer produces fields in each rig's calibrated frame, so the predicted SIF and contact masks shift with the device geometry because its representation is not canonicalized or regularized for calibration invariance. Our method instead projects fields into a canonical MANO frame and minimizes paired-view field discrepancy under randomized calibration, so the two views align in the shared hand reference frame. We expect a noticeable reduction in cross-device consistency error on calibration-shifted pairs, with parity on same-device pairs.

**vs. CALIBRATION-AUGMENTED FeelFormer** — On a case where viewpoint perturbation rotates the hand-object configuration relative to the camera, the augmented baseline sees more variation but still predicts in the device frame, so its fields remain sensitive to the nuisance because augmentation changes inputs without enforcing an invariant output space. Our method instead enforces consistency between paired canonical-frame fields and adversarially removes calibration information from the shared representation. We expect CIFT to show a clear advantage specifically on high-perturbation pairs, while the augmented baseline closes only part of the gap.

**vs. MEgoHand** — On a case where novel-object interaction must be generated from egocentric RGB and text under an unseen camera rig, MEgoHand relies on object-specific priors and does not canonicalize calibration, so its generated hand-object trajectories drift when rig geometry changes because its motion prior is tied to the training rig. Our method instead transfers canonical-frame interaction fields across devices, giving a device-agnostic conditioning signal. We expect CIFT to reduce cross-rig motion error more than MEgoHand, especially on unseen-rig, novel-object subsets.

**vs. Test-time canonicalization FeelFormer** — On a case where a single test frame is canonicalized at inference using the same MANO normalization, the baseline corrects the output frame but cannot remove calibration-induced bias already baked into the features because no training-time invariance was enforced. Our method instead trains the encoder under paired-view consistency and adversarial nuisance removal, so the features themselves are calibration-invariant. We expect CIFT to outperform test-time canonicalization on cross-device consistency error, with the gap largest on high-perturbation pairs.

**vs. Explicit calibration-parameter regression** — On a case where the model must be invariant to jointly varying intrinsics, rig offset, and viewpoint, the regression baseline predicts nuisance parameters explicitly and subtracts them, so residual error remains when the nuisance is not linearly separable from interaction geometry. Our method instead uses gradient reversal to make canonical-frame features uninformative about all calibration nuisances jointly. We expect CIFT to match or exceed the regression baseline on consistency error while avoiding the need for nuisance labels at inference.

### What would falsify this idea

If CIFT's gain in cross-device field consistency is uniform across calibration-shifted and same-device pairs, or if the ablation without adversarial loss matches CIFT, or if the ablation without field-level canonical supervision matches CIFT (indicating a pose self-consistency shortcut), then the improvement is not caused by calibration invariance and the central claim is wrong. If MEgoHand's cross-rig motion error does not improve under CIFT conditioning, the claimed transfer to motion generation is unsupported.

## References

1. Touch-AoE: Joint Tactile and Geometric Modeling of Egocentric Hand Manipulation
