# Grounded Transition Residuals for Denoising Predictive World Models

## Motivation

Denoising Predictive Coding (DPC) trains its latent transition kernel by minimizing denoising error on future latents, but that error conflates representational predictability with dynamical correctness: a transition can denoise well on the training distribution while violating the grounded dynamics of the environment. Because the loss contains no invariant tying latent transitions to physically admissible state evolution, DPC provides no evidence that its latent transitions remain valid when observation statistics shift (new sensors, lighting, domains), and prior work such as Zero-shot World Models via Search in Memory evaluates only reconstruction similarity and horizon length, not dynamical admissibility. The structural gap is that predictive-coding objectives are distribution-relative: they constrain the kernel only where the training marginal places mass, so OOD validity is unestablished by construction.

## Key Insight

A grounded dynamics invariant — a physically-admissible transition residual estimated in a fixed, dynamics-agnostic grounded state space — is a distribution-shift-stable constraint on the DPC latent transition kernel, because it is computed from observation-derived physical quantities rather than from the learned latent marginal, and therefore remains informative exactly where the denoising loss becomes uninformative.

## Method

**What it is.** GTR-DPC (Grounded Transition Residual DPC) augments the DPC training objective with an auxiliary invariant-tied regularizer on the latent transition kernel. Inputs: past latents $z_{t-k:t}$, actions $a_{t-k:t}$, future latents $z_{t+1:t+H}$, and a grounded state extractor $g(\cdot)$ that maps each observation to a low-dimensional physical state (e.g., object positions/velocities from depth+segmentation, or IMU-derived pose deltas). Outputs: the trained DPC encoder $E_\phi$, transition kernel $T_\psi$, and a grounded residual head $R_\omega$ used only at training time.

**Load-bearing assumption (stated explicitly).** The invariant is informative only if the grounded extractor $g$ is itself distribution-shift-stable: that is, on the shift subset, $g$ must remain unbiased so that the residual $r_t = s_{t+1} - h_\omega(z_t,a_t)$ and the tying term $\|J_g^+ ds - dz\|^2$ reflect dynamical correctness of the latent kernel rather than extractor bias or linearization error. This assumption is not free — monocular depth and segmentation are known to degrade under lighting, weather, and sensor changes — so the method below makes it testable via a cross-extractor consensus residual and a conditioning gate, and the experiment reports the assumption's failure mode directly.

**How it works.**

```pseudocode
# Per training batch of trajectories
for each trajectory segment (o_{t-k:t+H}, a_{t-k:t+H}):
    z = E_phi(o)                                  # DPC latents
    # --- DPC base loss (unchanged) ---
    L_denoise = E_{noise, t} || D_theta(z_{t+1}, T_psi(z_t, a_t)) - z_{t+1} ||^2
    # --- grounded invariant branch: cross-extractor consensus ---
    # ensemble of M=3 independently-parameterized extractors g_1, g_2, g_3
    # (e.g., two monocular-depth backbones with different pretraining + one IMU/pose estimator)
    s_m = g_m(o) for m in {1,2,3}                 # fixed extractors, no grad
    s_t = mean_m s_m(o_t)                         # consensus grounded state
    s_{t+1} = mean_m s_m(o_{t+1})
    s_hat_next = h_omega(z_t, a_t)                # grounded-state predictor from latent
    r_t = s_{t+1} - s_hat_next                    # consensus grounded transition residual
    # per-extractor residuals for consensus weighting
    r_t^m = s_m(o_{t+1}) - h_omega(z_t, a_t)
    w_m = softmax(-||r_t^m - r_t||^2 / sigma_w^2) # down-weight outlier extractors, sigma_w=0.1
    # physical-admissibility check: residual must lie in admissible cone C
    #   C = {r : energy(r) <= eps_E and contact_consistency(r) >= tau_C}
    # closed-form definitions (driving/navigation domain, SI units):
    #   energy(r) = 0.5 * ||v_{t+1} - v_hat_{t+1}||^2 + g * |h_{t+1} - h_hat_{t+1}|   [J/kg]
    #     where v = linear velocity (m/s), h = height (m), g = 9.81 m/s^2
    #   contact_consistency(r) = 1 - |1{contact_t} - 1{contact_hat_t}|   [0,1]
    #     where contact indicator = (height <= 0.05 m) OR (|normal acceleration| <= 0.5 m/s^2)
    L_inv = max(0, energy(r_t) - eps_E) + max(0, tau_C - contact_consistency(r_t))
    # --- invariant-tied regularizer on the TRANSITION KERNEL ---
    # penalize latent transition displacement that is not explained by admissible grounded motion
    dz = T_psi(z_t, a_t) - z_t
    ds = s_hat_next - s_t
    J_g = d s / d z evaluated at z_t (finite-difference, step 1e-3)   # grounded Jacobian
    J_g^+ = (J_g^T J_g + 1e-4 I)^{-1} J_g^T                          # ridge-regularized pseudo-inverse
    # conditioning gate: down-weight L_tie where linearization is invalid
    kappa = cond(J_g)                              # condition number
    gate = sigmoid((kappa_max - kappa) / kappa_scale)  # kappa_max=100, kappa_scale=10
    L_tie = gate * || J_g^+ ds - dz ||^2
    L = L_denoise + lambda_inv * L_inv + lambda_tie * L_tie
```

Hyperparameters: horizon $H=4$, history $k=2$, $\lambda_{inv}=0.1$, $\lambda_{tie}=0.05$, $\epsilon_E$ set per-domain from the 95th percentile of training residuals, $\tau_C$ from contact-consistency calibration on a held-out set of 512 segments, $\sigma_w=0.1$, $\kappa_{max}=100$, $\kappa_{scale}=10$. The admissibility thresholds $\epsilon_E, \tau_C$ are re-estimated per shift condition from a 512-segment calibration split drawn from that condition, rather than fixed from the training marginal.

**Why this design.** We chose a *fixed, dynamics-agnostic grounded extractor ensemble* $g$ over a learned one because a learned extractor would absorb the same distributional bias as the DPC encoder, making the invariant vacuous under shift — accepting the cost that $g$ must be domain-specified (depth/segmentation/IMU) and may be noisy; the ensemble and consensus weighting are the concrete mechanism by which extractor-specific bias cancels while genuine dynamical violations persist. We chose to tie the regularizer to the *latent transition displacement* via the grounded Jacobian pseudo-inverse rather than to the denoising error directly, because the denoising error is already the DPC objective and adding a second penalty on it would be redundant composition — accepting the cost of requiring $J_g$ to be well-conditioned, which we handle by ridge-regularizing the pseudo-inverse and by the conditioning gate that down-weights $L_{tie}$ where the linearization is invalid. We chose an *admissibility cone* (energy + contact consistency) over a scalar residual norm because a scalar norm cannot distinguish physically impossible transitions from merely large ones — accepting the cost of two thresholds to calibrate, which we re-estimate per shift condition. A domain expert would not describe this as a variant of DPC-with-extra-loss: DPC's denoising loss constrains latents only through the training marginal, whereas GTR-DPC introduces a constraint computed in a space the encoder never sees, so the two losses are not co-linear in the latent geometry and the invariant can remain active where denoising is already near-zero.

**Why it measures what we claim.** The consensus grounded transition residual $r_t = s_{t+1} - h_\omega(z_t,a_t)$ measures *dynamical correctness of the latent transition* because the assumption that $h_\omega \circ E_\phi \approx g$ on the training distribution makes the residual equivalent to the deviation of the latent-predicted grounded state from the observed one; this assumption fails when $g$ is systematically biased (e.g., depth sensor miscalibration), in which case $r_t$ reflects extractor bias rather than dynamical error — the cross-extractor consensus and per-extractor weighting $w_m$ are designed to cancel extractor-specific bias, but a bias shared across all $M$ extractors would still contaminate $r_t$. The admissibility cone $C$ measures *physical plausibility* because the assumption that admissible transitions conserve energy within $\epsilon_E$ and satisfy contact consistency above $\tau_C$ makes cone membership equivalent to physical admissibility; this assumption fails for non-conservative contact-rich regimes, in which case the cone reflects a conservative approximation rather than true admissibility. The gated tying term $\text{gate} \cdot \|J_g^+ ds - dz\|^2$ measures *whether the latent transition kernel is grounded* because the assumption that $J_g^+$ is a local linearization of the grounded-to-latent map makes the term equivalent to the latent displacement being explained by admissible grounded motion; this assumption fails under strong nonlinearity, in which case the term reflects linearization error rather than ungroundedness — the conditioning gate is designed to suppress exactly this failure mode, but a locally well-conditioned yet globally nonlinear map would still pass the gate.

## Contribution

['A grounded dynamics invariant — an admissibility-cone residual plus a Jacobian-tied regularizer on the DPC latent transition kernel — that is computed in a fixed observation-derived state space and therefore remains informative under observation-statistics shift.', 'A design principle: predictive-coding world models should be regularized by a constraint whose evaluation space is disjoint from the learned latent marginal, because denoising error is distribution-relative and cannot certify OOD dynamical validity.', 'An evaluation protocol that measures latent-transition validity under controlled sensor/lighting/domain shift via grounded residual and admissibility violation rate, rather than only reconstruction similarity.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Real-world driving and navigation (DPC benchmark) | Matches DPC base; grounded extractor available from depth/IMU. |
| Primary metric | Grounded transition residual error on held-out dynamics-shift subset | Directly measures dynamical correctness of latent transitions. |
| Baseline | DPC (denoising predictive coding, no auxiliary loss) | Tests whether invariant-tied regularizer adds grounding beyond denoising. |
| Baseline | DPC + scalar residual norm penalty | Tests whether admissibility cone beats a scalar norm. |
| Baseline | Frozen-representation deterministic predictor | Tests whether end-to-end latent grounding matters. |
| Ablation-of-ours | GTR-DPC without the tying term (L_tie only removed) | Isolates whether Jacobian-tied latent displacement is necessary. |

### Why this setup validates the claim

The central claim is that GTR-DPC produces latent transition kernels whose dynamics are grounded in a physically admissible state space, and that this grounding is not redundant with the DPC denoising objective. The dataset is the same real-world driving and navigation benchmark on which DPC was evaluated, so any gain cannot be attributed to a domain change; it must come from the auxiliary invariant. The primary metric—grounded transition residual error on a held-out subset selected for dynamics shift (e.g., unseen road geometry or contact-rich maneuvers)—is the right detector because it is computed in the grounded state space the encoder never sees during denoising, so it can reveal ungrounded latent transitions that denoising loss alone would not penalize. The DPC baseline tests the sub-claim that denoising alone does not induce grounding; the scalar-norm baseline tests the sub-claim that an admissibility cone is necessary to distinguish impossible from merely large residuals; the frozen-representation baseline tests the sub-claim that end-to-end latent learning is required. The ablation removing L_tie isolates the specific mechanism of tying latent displacement to grounded motion via the Jacobian pseudo-inverse. Together, these form a falsifiable test: if the invariant is redundant, all baselines will match GTR-DPC on the shift subset; if the cone is unnecessary, the scalar-norm baseline will match; if tying is unnecessary, the ablation will match.

### Expected outcome and causal chain

**vs. DPC (no auxiliary loss)** — On a case where the environment shifts to a new road geometry with a sharp crest that induces a brief loss of contact, DPC's denoising loss is already near zero on the training marginal, so its latent transition kernel freely predicts a smooth continuation of the latent trajectory without any signal that contact was lost. Our method instead penalizes the latent displacement that is not explained by admissible grounded motion via the admissibility cone and the Jacobian-tied term, forcing the transition kernel to represent the contact discontinuity. We expect a noticeable gap in grounded transition residual error on the dynamics-shift subset, with parity on the in-distribution subset.

**vs. DPC + scalar residual norm penalty** — On a case where a large but physically admissible transition (e.g., a fast lane change with high lateral acceleration) occurs, the scalar-norm baseline penalizes it as an outlier because its scalar norm cannot distinguish large from impossible, so it either over-regularizes admissible motion or under-regularizes truly impossible transitions. Our method instead uses the admissibility cone (energy + contact consistency) to accept the large admissible transition while rejecting the impossible one. We expect the scalar-norm baseline to show elevated residual error on admissible-but-large transitions and no improvement on impossible transitions, while our method shows improvement concentrated on the impossible-transition subset.

**vs. Frozen-representation deterministic predictor** — On a case where the observation is partial (e.g., an occluded pedestrian emerging from behind a parked car), the frozen representation cannot adapt its features to the dynamics, so its deterministic prediction misses the emergence and produces a latent transition that is inconsistent with the grounded state. Our method instead learns the representation end-to-end with the denoising loss and the grounded invariant, so the latent transition is tied to the grounded motion even under partial observability. We expect a larger gap on the occlusion-heavy subset than on the fully-observed subset.

**vs. GTR-DPC without L_tie (ablation)** — On a case where the grounded extractor is noisy (e.g., depth miscalibration), the ablation without the tying term allows the latent transition kernel to drift because the residual penalty alone can be satisfied by adjusting h_ω rather than the kernel. Our method instead ties the latent displacement to the grounded Jacobian pseudo-inverse, anchoring the kernel even when the residual is noisy. We expect the ablation to show higher residual error specifically on the noisy-extractor subset, with parity on the clean-extractor subset.

### What would falsify this idea

If GTR-DPC's gain in grounded transition residual error is uniform across the dynamics-shift and in-distribution subsets rather than concentrated on the shift subset, or if the scalar-norm baseline matches GTR-DPC on the impossible-transition subset, then the central claim that the admissibility cone and Jacobian-tied regularizer add non-redundant grounding is wrong.

## References

1. Denoising Predictive Coding: End-to-End Generative World Models
