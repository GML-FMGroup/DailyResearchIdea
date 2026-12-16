# Online Tactile Re-Anchoring with Interventional Micro-Probes for Visuotactile Manipulation

## Motivation

Across the visuotactile manipulation branches, tactile encoders are aligned to vision and language under a fixed sensor configuration—DreamTacVLA's HSA loss aligns tactile tokens to wrist and third-person views, OmniVTLA's SA-ViT aligns tactile signals to visual and linguistic contexts—so the latent contact state they produce is anchored to sensor-specific appearance rather than to contact physics. When the sensor shifts (gel wear, mounting drift, lighting, object material), the same physical contact maps to a different latent, and no existing method has a mechanism that detects or corrects this drift online without labels; the fast touch-correction pathway in TouchCompass corrects actions using live touch but never re-anchors the encoder that produces the Interaction State. The structural gap is the absence of an identifiability invariant tying the latent contact variable to controllable physical probes.

## Key Insight

If the latent contact state is defined as the output of a tactile encoder that must be locally invertible with respect to a known, controllable probe displacement, then the contact Jacobian estimated from interventional micro-probes provides a rank and Fisher-information certificate that makes the latent identifiable up to a sensor-shift transformation, and temporal contrastive consistency across probe-induced perturbations forces that transformation to be the identity.

## Method

## Tactile Re-Anchoring via Interventional Probes (TRIP)

**(A) What it is.** TRIP is an online, label-free calibration loop that runs alongside a visuotactile policy: it takes the tactile encoder's latent contact state, a stream of controlled micro-probe commands (force/position dithers applied by the robot), the resulting tactile images and proprioception, and outputs a re-anchored tactile encoder plus a calibration certificate (Jacobian rank, Fisher information, consistency loss) that gates whether the fast touch-correction pathway may trust the latent.

**Load-bearing assumption (stated explicitly).** TRIP assumes that a 0.5 mm / 0.2 N micro-probe dither applied while holding the task pose produces a latent change dz that is a linear, object-independent function of the known probe displacement u, so that the finite-difference Jacobian J = dz/du is a valid, full-rank certificate of encoder identifiability and the direction-matching loss L_dir penalizes only sensor drift rather than genuine contact physics. This assumption is not free: GelSight-family gels are viscoelastic and hysteretic, and dz/du depends on the grasped object's compliance, friction and contact geometry, so the same probe yields different Jacobians for a rigid metal tube vs. a soft pipette, and gel creep/wear changes the operator over the episode. TRIP therefore does not use absolute rank/FI thresholds on a single window; it anchors J on a reference calibration object/pose at anchor time and gates on a probe-relative, object-conditioned residual test (step 4 below), and it restricts L_dir to probe directions orthogonal to the estimated contact-force direction so object deformation is projected out (step 5).

**(B) How it works.**

```pseudocode
# TRIP: runs periodically during manipulation, no labels
# Inputs: tactile encoder f_theta, probe controller, tactile stream T_t, proprio p_t
# Hyperparams: probe amplitude a=0.5mm / 0.2N (set from measured gel linear regime, see step 0),
#              dither freq 5Hz, window W=8 probes, contrastive temperature tau=0.1,
#              rank threshold r_min=0.9*d, FI threshold eps=1e-3,
#              residual z-score threshold z_gate=3.0, lambda_dir=1.0, EMA decay 0.99

# STEP 0 (once, offline, before deployment): measure the gel linear regime.
#   Sweep probe amplitude over 0.1-2 mm / 0.05-1 N on the reference calibration object
#   (a rigid metal cylinder held at the nominal task pose). For each amplitude, run
#   W=8 probes and record the finite-difference Jacobian J(a) and its singular values.
#   Fit the amplitude at which the smallest singular value drops below 0.9 * s_1(J(a=0.1mm))
#   and the residual of the linear fit z ~ J u + b exceeds 2x the noise floor measured
#   from 20 repeated zero-probe trials. Set a to 0.5x that amplitude (default 0.5mm/0.2N).
#   Set r_min and eps from the measured noise floor sigma_noise^2 of the zero-probe trials
#   (eps = 1e-3 is the default when sigma_noise^2 < 1e-4).

for each calibration window (every K=200 steps or when contact-change detector fires):
  1. EXCITE: apply W known micro-probes u_1..u_W (orthogonal dither directions
     in the 6-D wrench/position space, amplitude a) while holding the task pose.
     Record (T_t, u_t, p_t) for each probe. Also record the estimated contact-force
     direction f_hat from proprioception (wrist F/T or joint-torque estimate).
  2. ENCODE: z_t = f_theta(T_t)  # latent contact state, dim d
  3. ESTIMATE CONTACT JACOBIAN: J = d z / d u  via finite differences over the W
     probes (least-squares fit of z_t ~ J u_t + b).
  4. CERTIFICATE (probe-relative, object-conditioned):
     - At anchor time (first window after deployment, or after a successful re-anchor),
       store J_anchor and the reference singular values s_anchor_1..s_anchor_d.
     - At test time compute the residual R = J - J_anchor restricted to the subspace
       of probe directions that excite the gel's own mounting/gain modes (the top-3
       right singular vectors of J_anchor, i.e. the directions most sensitive to
       sensor mounting and gain rather than object identity).
     - rank_ratio = (#{s_i > r_min * s_1}) / d  (computed on J, reported for diagnostics)
     - FI = sum_i log(1 + s_i^2 / sigma_noise^2)  # Fisher information of z wrt u
     - residual_z = ||R||_F / sigma_J, where sigma_J is the Jacobian noise std measured
       from 20 repeated zero-probe trials at anchor time.
     - if residual_z > z_gate OR rank_ratio < 1.0 OR FI < eps: mark latent UNIDENTIFIABLE,
       trigger re-anchor. The residual test is the primary gate; rank_ratio and FI are
       reported and used only as secondary diagnostics.
  5. TEMPORAL CONTRASTIVE CONSISTENCY: for probe pairs (t, t') with known
     displacement delta_u = u_t - u_t', form positive pair (z_t, z_t') and
     negatives from other windows; loss L_con = -log exp(sim(z_t,z_t')/tau) /
     sum_neg exp(sim(z_t,z_neg)/tau).  Enforce that probe-induced latent change
     matches the known displacement direction: L_dir = || (z_t - z_t') - J delta_u ||^2,
     computed ONLY over probe pairs whose delta_u is orthogonal to f_hat
     (|delta_u . f_hat| < 0.1 * ||delta_u||), so object deformation along the
     contact-force direction is projected out.
  6. RE-ANCHOR: update theta with L_con + lambda_dir * L_dir (lambda_dir=1.0)
     for 20 gradient steps on the current window; keep a slow EMA copy
     theta_anchor (decay 0.99) as the reference anchor. After re-anchor converges
     (L_dir < 0.1 * L_dir at window start), refresh J_anchor from the current window.
  7. REPORT: emit certificate {rank_ratio, FI, residual_z, L_con, drift = ||theta - theta_anchor||}.
     Fast touch-correction pathway consumes z only if certificate passes;
     otherwise it falls back to the anchor encoder until re-anchor converges.
```

**(C) Why this design.** We chose interventional micro-probes over passive contrastive learning across natural contact episodes because passive data cannot separate sensor drift from genuine contact variation—a gel worn in one region produces the same latent shift as a different object—so only a known, controllable displacement gives an identifiable signal; the cost is that probes momentarily perturb the task and consume ~2% of manipulation time. We chose a finite-difference contact Jacobian and Fisher-information certificate over a learned uncertainty head because the certificate must be checkable against a physical quantity (rank of dz/du) rather than a self-reported confidence, accepting the cost that the Jacobian estimate is noisy at low probe amplitude and requires the W-probe window to be long enough for finite differences. We chose to gate the fast touch-correction pathway on the certificate rather than always trusting the latent because an unidentifiable latent silently corrupts the Interaction State that modulates action denoising, accepting the cost of a conservative fallback to the anchor encoder during drift. Because the Jacobian is object-dependent, we anchor it on a reference calibration object and gate on the probe-relative residual in the gel's mounting/gain subspace rather than on absolute rank, and we restrict L_dir to probe directions orthogonal to the contact force so object deformation is projected out. Unlike DreamTacVLA's HSA loss or OmniVTLA's SA-ViT alignment—which supervise tactile latents against fixed visual/language targets and therefore cannot distinguish sensor shift from semantic change—TRIP's invariant is defined against the probe response, so a domain expert would not describe it as another alignment loss but as a test-time identifiability loop.

**(D) Why it measures what we claim.** The contact-Jacobian rank ratio measures identifiability of the latent contact state because the assumption that the tactile encoder is locally smooth and that probe displacements span the contact-relevant subspace makes full rank equivalent to local invertibility; this assumption fails when the probe amplitude exceeds the linear regime of the gel or when the contact is at a kinematic singularity, in which case rank drops for physical rather than drift reasons and the certificate reflects probe-geometry limits instead of encoder identifiability. The Fisher information measures how strongly the latent responds to known physical displacement because the assumption that probe noise is independent of contact state makes the Cramér–Rao quantity a valid sensitivity measure; this assumption fails under structured sensor noise (e.g., lighting flicker correlated with motion), in which case FI reflects noise structure rather than contact sensitivity. The probe-relative residual residual_z measures sensor shift because the assumption that the mounting/gain subspace of J_anchor is object-invariant makes a residual there attributable to sensor change; this assumption fails when the grasped object changes the gel's effective stiffness in those modes, in which case residual_z reflects object identity rather than drift. The temporal contrastive loss measures consistency of the latent under sensor perturbations because the assumption that probe-induced latent changes should match known displacement directions makes directional agreement equivalent to drift-free encoding; this assumption fails when the object deforms under the probe, in which case the loss penalizes genuine contact dynamics rather than sensor shift—which is why L_dir is restricted to probe directions orthogonal to the estimated contact force.

**Inputs:** tactile image stream, proprioception, probe commands. **Operations:** micro-probe excitation, Jacobian estimation, certificate computation, contrastive re-anchoring. **Outputs:** re-anchored tactile encoder, calibration certificate, gated latent contact state.

## Contribution

(1) TRIP, an online label-free calibration loop that treats the latent contact state as an identifiable variable and enforces an identifiability invariant via interventional micro-probes and temporal contrastive consistency across sensor perturbations. (2) A calibration certificate based on the rank and Fisher information of the contact Jacobian estimated from controlled probes, which gates downstream tactile correction and provides a checkable signal of when the tactile encoder can be trusted. (3) A design principle that tactile latent alignment should be anchored to controllable physical interventions rather than to fixed visual or language targets, enabling drift detection without labels.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Real-world contact-rich manipulation with GelSight grippers (test tube insertion, pipette fluid transfer) | Matches claimed drift and contact-rich regime |
| Dataset (simulation pre-validation) | TacEx / Isaac Sim with simulated gel wear, 2 tasks | Tunes probe amplitude, window length, thresholds before real runs |
| Primary metric | Task success rate under induced sensor drift (drift severity 0, 0.5, 1.0, 1.5) | Detects the predicted failure mode directly |
| Secondary metric | Certificate residual_z, rank_ratio, FI vs. labeled drift-injection ground truth (AUROC) | Validates certificate before it gates the pathway |
| Baseline | Adaptive Visuo-Tactile Fusion with Predictive Force Attention | Representative adaptive fusion policy without test-time calibration |
| Baseline | Touch in the Loop | Recent visuo-tactile contact-rich baseline without interventional probes |
| Baseline | Octo finetuned with tactile input | Generalist policy testing whether re-anchoring is needed beyond scale |
| Ablation-of-ours | TRIP with certificate gating removed | Isolates the contribution of identifiability gating |
| Ablation-of-ours | TRIP with probe amplitude swept 0.1–2 mm / 0.05–1 N | Shows certificate degrades for physical, not drift, reasons |
| Ablation-of-ours | TRIP with L_dir unrestricted (all probe directions) | Isolates the orthogonal-to-force projection |

### Why this setup validates the claim

The central claim is that an online, label-free interventional probe loop can detect and correct tactile-encoder drift before it corrupts the fast touch-correction pathway. The adaptive fusion baseline tests whether TRIP improves over a strong policy that already reweights visual and tactile features but has no mechanism to distinguish sensor shift from genuine contact variation. Touch in the Loop tests whether the gain survives against a recent hierarchical visuo-tactile baseline operating in the same contact-rich regime. The Octo baseline tests whether a generalist policy with tactile input already absorbs the drift, which would weaken the need for TRIP. The ablation, which removes certificate gating, isolates whether the rank and Fisher-information certificate is doing real work rather than the contrastive re-anchoring alone. Success rate under induced sensor drift is the right primary metric because it directly measures whether the policy still completes the task when the tactile latent is corrupted, which is exactly the failure TRIP claims to prevent. The simulation pre-validation on TacEx/Isaac Sim with simulated gel wear fixes probe amplitude, window length and thresholds before real-world runs, and the amplitude sweep ablation tests the load-bearing assumption directly: if the certificate degrades at high amplitude for physical reasons, the rank/FI gate is measuring probe-geometry limits rather than encoder identifiability. The certificate AUROC against labeled drift-injection ground truth checks that residual_z, rank_ratio and FI actually separate sensor shift from object variation before the certificate is allowed to gate the fast touch-correction pathway.

### Expected outcome and causal chain

**vs. Adaptive Visuo-Tactile Fusion with Predictive Force Attention** — On a case where the gel sensor develops a local wear patch during a long contact-rich episode, the baseline produces degraded force-attention weights because its fusion module has no way to tell a sensor shift from a genuine change in contact. Our method instead runs micro-probes, estimates the contact Jacobian, and detects a rise in the probe-relative residual residual_z (and a drop in rank or Fisher information), so it re-anchors the encoder before the fast touch-correction pathway trusts the latent. We expect a noticeable success-rate gap concentrated on drift-induced episodes, with near parity on drift-free episodes.

**vs. Touch in the Loop** — On a case where contact perturbations and unseen initial conditions shift the tactile signal distribution, the baseline produces inconsistent contact-state estimates because its hierarchical world-action model has no test-time identifiability check. Our method instead gates the latent on a certificate computed from known probe displacements, so it falls back to the anchor encoder when the latent becomes unidentifiable and re-anchors online. We expect a clear advantage on perturbation and generalization subsets, with smaller differences on nominal contact-rich tasks.

**vs. Octo finetuned with tactile input** — On a case where the tactile encoder drifts after extended manipulation, the baseline produces brittle touch corrections because a generalist policy finetuned on tactile input has no mechanism to separate sensor shift from object variation. Our method instead uses interventional probes to define an invariant against known physical displacement, so drift is detected and corrected without labels. We expect the gap to grow with episode length and drift severity, while remaining small on short, drift-free episodes.

### What would falsify this idea

If the success-rate gain is uniform across drift-free and drift-induced episodes rather than concentrated where the predicted sensor-shift failure occurs, or if removing certificate gating produces no degradation, or if the certificate's AUROC against labeled drift-injection ground truth is near chance, then the central claim that interventional identifiability gating prevents tactile-latent corruption would be wrong.

## References

1. Touch in the Loop: Hierarchical Visuo-Tactile World Action Models for Contact-Rich Manipulation
2. Adaptive Visuo-Tactile Fusion with Predictive Force Attention for Dexterous Manipulation
3. OmniVTLA: Vision-Tactile-Language-Action Models With Semantic-Aligned Tactile Sensing
4. Learning to Feel the Future: DreamTacVLA for Contact-Rich Manipulation
5. 3D-ViTac: Learning Fine-Grained Manipulation with Visuo-Tactile Sensing
6. Self-Supervised Visuo-Tactile Pretraining to Locate and Follow Garment Features
7. FoAR: Force-Aware Reactive Policy for Contact-Rich Robotic Manipulation
8. Sparsh: Self-supervised touch representations for vision-based tactile sensing
