# Perturbation-Consistent Endpoint Correspondence for Hand-Drawn Line-Art Inbetweening

## Motivation

Existing generative line-art inbetweening methods, exemplified by SketchInbetween, separate endpoint matching from trajectory shape and rely on a shared latent variable to represent multiple plausible motions, but they calibrate and evaluate this separation only on clean, sparse, synthetically rendered line pairs. The structural failure is that the endpoint-constrained predictor treats correspondence as an exact, noise-free matching problem, so real hand-drawn stroke jitter, redraw variance, and non-rigid deformation break the assumption that a single endpoint correspondence exists and leave trajectory closure under ambiguous endpoints unverified. As a result, the shared latent variable's claimed multi-modality and contour continuity are not established under the stroke statistics that actually occur in hand-drawn animation production.

## Key Insight

If correspondence is defined as a closed, perturbation-consistent mapping between endpoint neighborhoods rather than a pointwise match, then the correspondence-to-trajectory separation becomes invariant to stroke-level noise, and the shared latent variable can be identified as encoding genuine motion ambiguity rather than noise fitting.

## Method

## PC-Traj: Perturbation-Consistent Endpoint Trajectory Predictor

**(A) What it is.** PC-Traj augments the endpoint-constrained trajectory predictor of SketchInbetween with a distribution-shift-robust training and evaluation regime. It takes two hand-drawn keyframe line sets (with real stroke perturbations) and outputs a set of endpoint-constrained trajectories, a shared latent code, and a correspondence-consistency score; the trajectories then condition motion sparse attention for intermediate-frame synthesis. The load-bearing assumption, stated explicitly: PC-Traj assumes that a single, perturbation-invariant endpoint correspondence exists and can be recovered by a matcher trained on synthetic jitter/redraw/deformation perturbations, so that the closure loss L_cc can pull perturbed and unperturbed predictions toward the same shared latent trajectory without destroying genuine motion ambiguity. This assumption is verified, not presumed: the perturbation family P_real is calibrated on a held-out style split of real hand-drawn animation pairs (20–50 sequences, documented annotation protocol), and the latent's mode structure is measured at training time (number of distinct trajectories sampled per endpoint pair) rather than inferred from KL alone.

**(B) How it works.**

```pseudocode
# Inputs: keyframes K0, K1 as stroke point sets; perturbation family P
# Hyperparameters: sigma_jitter, sigma_redraw, sigma_deform, lambda_cc, lambda_ep, K_latent
# Calibration: P_real fit on a held-out style split of 20-50 real hand-drawn
#   animation pairs with a documented annotation protocol; report the fit
#   (e.g. distribution distance / quantile plots) between sampled P_real and
#   empirical stroke statistics, and report L_cc under style shift.

1.  Sample real stroke perturbation p ~ P_real
    (jitter: per-point Gaussian sigma_jitter; redraw: resampling of stroke
     control points with variance sigma_redraw; non-rigid deformation: smooth
     low-frequency displacement field with amplitude sigma_deform)
2.  K0', K1' = apply(p, K0), apply(p, K1)   # perturbed keyframe pair
3.  For each endpoint pair (a in K0', b in K1'):
      m_hat = Matcher(a, b)                  # endpoint-constrained matching head
      s_hat = ShapeHead(m_hat)               # trajectory shape head
      z     = SharedLatent(m_hat, s_hat)     # shared latent, dim K_latent
      tau   = TrajDecoder(m_hat, s_hat, z)   # trajectory over t in (0,1)
4.  Correspondence-consistency loss (closure under perturbation):
      L_cc = E_p[ || tau(K0', K1'; z) - tau(K0, K1; z) ||_2 ]
           + E_p[ || m_hat(K0', K1') - m_hat(K0, K1) ||_2 ]
    # enforces that the same latent z yields trajectories that close back
    # to the unperturbed correspondence under ambiguous or deformed endpoints
5.  Endpoint constraint loss:
      L_ep = || tau(0) - a ||_2 + || tau(1) - b ||_2
6.  Multi-modal latent regularization:
      L_lat = KL( q(z | m_hat, s_hat) || N(0, I) )   # keeps K_latent modes
7.  Total: L = L_ep + lambda_cc * L_cc + lambda_ep * L_ep + L_lat
8.  Train trajectory predictor + shared latent end-to-end with the
    video-synthesis objective from SketchInbetween (motion sparse attention
    consumes tau to prioritize motion-linked block pairs, budget fixed).
9.  Evaluation: run on real hand-drawn animation pairs; report Chamfer
    Distance, camera consistency, and correspondence-consistency score
    under held-out real perturbations.
```

**(C) Why this design.** We chose to inject real hand-drawn stroke perturbations (jitter, redraw variance, non-rigid deformation) into the training loop rather than augmenting only at test time, because the endpoint-constrained predictor's matching head is the component whose invariance is in question, and test-time augmentation cannot change what the matcher was trained to treat as an exact match; the cost is that perturbation sampling must be calibrated to real stroke statistics, which we obtain from a small set of hand-drawn animation pairs. We chose a correspondence-consistency loss that enforces trajectory closure under perturbation over a simple adversarial training objective, because closure is a directly checkable geometric invariant of the correspondence-to-trajectory separation, whereas adversarial objectives optimize a proxy that can be gamed by the matcher; the cost is that closure can be trivially satisfied by a constant trajectory, which is why L_ep and the video-synthesis objective are retained as anchors. We chose to keep the shared latent variable and regularize it with a KL term rather than replacing it with a deterministic trajectory head, because the direction requires establishing that the latent preserves multiple plausible motions under real stroke statistics; the cost is that KL regularization trades off mode coverage against trajectory sharpness. A domain expert would not describe this as a variant of SketchInbetween, because SketchInbetween's contribution is the endpoint-constrained separation plus motion sparse attention on clean synthetic data, whereas PC-Traj changes the training distribution and adds a closure invariant that makes the separation testable under real stroke noise; it is also not a variant of standard data augmentation, because the consistency loss couples perturbed and unperturbed correspondences through the same latent code rather than treating them as independent samples.

**(D) Why it measures what we claim.** The correspondence-consistency loss L_cc measures robustness of the correspondence-to-trajectory separation because it assumes that a correspondence which is genuinely noise-invariant will produce trajectories that close back to the unperturbed correspondence under bounded perturbation; this assumption fails when the perturbation family P_real is misspecified (e.g., redraw variance outside the sampled range), in which case L_cc reflects the mismatch between the perturbation model and real stroke statistics rather than correspondence robustness. The endpoint-constraint loss L_ep measures fidelity of trajectory endpoints to the observed keyframes because it assumes the keyframe endpoints are the ground-truth correspondence anchors; this assumption fails when endpoints are genuinely ambiguous or occluded, in which case L_ep penalizes a correct multi-modal trajectory and reflects endpoint noise instead of endpoint fidelity. The KL term on the shared latent measures preservation of multiple plausible motions because it assumes the latent prior is a valid model of motion ambiguity; this assumption fails when the latent collapses to a single mode, in which case the KL reflects regularization strength rather than multi-modality. The held-out real-perturbation evaluation of Chamfer Distance and camera consistency measures generalization to real hand-drawn stroke statistics because it assumes the held-out pairs are drawn from the same stroke distribution as production animation; this assumption fails when the held-out set contains drawing styles absent from the perturbation calibration set, in which case the metrics reflect style shift rather than robustness. The missing equivalence is named explicitly: L_cc measures correspondence robustness under assumption A that the sampled perturbation family P_real matches the true stroke-noise distribution and that L_ep plus the synthesis objective prevent constant-trajectory collapse; the failure mode F is that P_real is misspecified or the anchors are too weak, so L_cc reflects perturbation-model mismatch rather than robustness. A diagnostic that varies perturbation amplitude (sigma_jitter, sigma_redraw, sigma_deform swept over a fixed grid) is included to show that L_cc tracks robustness rather than model mismatch, and the latent's mode structure (number of distinct trajectories sampled per endpoint pair) is reported to substantiate the multi-modality claim.

## Contribution

(1) A perturbation-consistent endpoint trajectory predictor (PC-Traj) that replaces clean synthetic calibration with real hand-drawn stroke perturbations (jitter, redraw variance, non-rigid deformation) and adds a correspondence-consistency loss enforcing trajectory closure under ambiguous or deformed endpoints. (2) A design principle showing that correspondence-to-trajectory separation in line-art inbetweening is only meaningful when defined as a closed, perturbation-consistent mapping, together with an evaluation protocol on real hand-drawn animation pairs that tests whether the shared latent variable preserves multiple plausible motions and contour continuity under real stroke statistics. (3) A small real hand-drawn animation pair benchmark with calibrated stroke-perturbation statistics for evaluating correspondence robustness in line-art inbetweening.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Hand-drawn animation pairs with calibrated stroke perturbations | Tests robustness under real stroke statistics |
| Calibration set | 20–50 real hand-drawn animation pairs, held-out style split, documented annotation protocol | Fits P_real without large data collection |
| Primary metric | Chamfer Distance | Directly measures line-art correspondence fidelity |
| Secondary metrics | Camera consistency; correspondence-consistency score L_cc; latent mode count (distinct trajectories per endpoint pair) | Verifies multi-modality and closure |
| Baseline | SketchInbetween | Tests endpoint-constrained predictor without perturbation training |
| Baseline | Standard data augmentation | Tests whether coupling via shared latent matters |
| Baseline | Frame-only video interpolation | Tests whether endpoint correspondence guidance helps |
| Ablation-of-ours | PC-Traj without L_cc | Isolates closure invariant contribution |
| Ablation-of-ours | PC-Traj with constant-trajectory anchor removed | Tests whether L_ep + synthesis objective prevent collapse |
| Diagnostic | Perturbation-amplitude sweep (sigma_jitter, sigma_redraw, sigma_deform grid) | Shows L_cc tracks robustness, not model mismatch |

### Why this setup validates the claim

The central claim is that training the endpoint-constrained trajectory predictor under real stroke perturbations, coupled through a shared latent and a closure invariant, yields correspondence robustness that neither clean-data training nor independent augmentation can achieve. SketchInbetween tests the sub-claim that perturbation-aware training is necessary at all: if it matches PC-Traj on perturbed inputs, the training-distribution change adds nothing. Standard data augmentation tests the sub-claim that the coupling matters: it sees the same perturbed pairs but treats them as independent samples, so any gap between it and PC-Traj isolates the shared-latent closure mechanism. Frame-only interpolation tests whether endpoint-constrained trajectory guidance is the right lever for line art at all. Chamfer Distance is the right primary metric because it directly measures whether predicted trajectories place strokes at the correct geometric locations; a robustness gain that does not move Chamfer Distance under held-out perturbations would not be a correspondence gain. The ablation without L_cc is the diagnostic that separates the closure invariant from the mere presence of perturbed training data. The calibration set (20–50 real pairs, held-out style split) and the reported fit between sampled P_real and empirical stroke statistics (distribution distance and quantile plots) establish that L_cc is not merely measuring perturbation-model mismatch; the latent mode count and the perturbation-amplitude sweep establish that the closure term is not satisfied by a constant trajectory and that L_cc tracks robustness rather than model mismatch.

### Expected outcome and causal chain

**vs. SketchInbetween** — On a case where a stroke is redrawn with slightly shifted control points between keyframes, SketchInbetween's matcher treats the shifted endpoint as an exact anchor and produces a trajectory that snaps to the wrong correspondence, because it was trained only on clean synthetic pairs where endpoints are unambiguous. Our method instead sees the same stroke under sampled redraw variance during training and the closure term pulls the perturbed and unperturbed correspondences toward the same latent trajectory, so the matcher learns to discount endpoint jitter. We expect a noticeable Chamfer Distance gap concentrated on high-perturbation pairs, with near-parity on clean pairs.

**vs. Standard data augmentation** — On a case where a non-rigid deformation shifts a stroke endpoint while the stroke's shape remains recognizable, independent augmentation trains the matcher on perturbed and clean pairs as separate samples, so the two correspondences can drift apart without penalty and the latent encodes inconsistent motions. Our method instead couples the perturbed and unperturbed predictions through the same latent code and a closure loss, forcing the shared latent to represent a motion that is stable under the deformation. We expect PC-Traj to show lower Chamfer Distance specifically on deformed-stroke subsets, while matching augmentation on jitter-only subsets.

**vs. Frame-only video interpolation** — On a case where two keyframes contain sparse, thin line art with a large motion gap, a frame-only interpolator has no explicit endpoint correspondence and produces smeared or broken strokes because it must infer motion from appearance alone. Our method instead supplies endpoint-constrained trajectories that motion sparse attention uses to prioritize motion-linked block pairs, so synthesis is guided by explicit correspondence. We expect a clear Chamfer Distance advantage on sparse-line, large-gap cases, with the gap shrinking on dense or small-motion frames where appearance cues suffice.

### What would falsify this idea

If PC-Traj's gain over SketchInbetween is uniform across perturbation levels rather than concentrated on high-perturbation pairs, or if removing L_cc leaves performance unchanged, then the claimed perturbation-consistency mechanism is not what produces the improvement and the central claim is wrong. Additionally, if the latent mode count collapses to one under the closure term, or if L_cc under style shift is explained by perturbation-model mismatch rather than robustness, the multi-modality and correspondence-robustness claims are falsified.

## References

1. Learning Motion Correspondence for Generative Line-Art Inbetweening
