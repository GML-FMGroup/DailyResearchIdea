# Anchor Residual Certification for Instance-Centric Generative Video Rendering

## Motivation

Instance-centric generative rendering methods such as Object Anchor (InstRoPE) assign each object a fixed world-coordinate anchor and condition attention on it, but the anchor is never checked against the observed video pixels: geometry conditions where objects appear without establishing cross-view/cross-time correspondence, so object appearance drifts under motion and scene revisits. The root cause is that anchor placement is an externally supplied scaffold with no estimation step, and under partial observability the anchor is treated as exactly known when it is in fact unidentifiable from the current observations.

## Key Insight

An anchor is only meaningful to the extent that it is re-identifiable from observations, so making the anchor a state with a differentiable reprojection residual and an explicit unobserved-direction uncertainty bound turns anchor consistency from an assumption into a per-frame estimated and certified quantity.

## Method

**What it is.** Anchor Residual Certification (ARC) wraps an InstRoPE-style instance-centric generative video renderer. It takes as input per-object anchors $a_i \in \mathbb{R}^3$, the 6-DoF camera-to-anchor transforms, the generated/observed video frames, and per-object visibility masks, and outputs (i) corrected anchor transforms and (ii) a per-anchor identifiability certificate (observed residual + unobserved-direction uncertainty radius) that is fed back into the attention conditioning at every denoising step.

**Load-bearing assumption (stated explicitly).** The per-object reprojection residual $r_i(t)$ computed against instance masks is a monotone, unbiased proxy for anchor misidentification error, so that residual-weighted anchor updates and the $-\log(\text{uncertainty})$ attention bias track identifiability rather than mask noise, non-rigid deformation, and occlusion-boundary ambiguity. This assumption is not taken for granted: it is calibrated on held-out HyperScene sequences with ground-truth anchors (see step 0 below), and the residual is decomposed into a mask/deformation term and an anchor term before it is used to update or certify the anchor.

**How it works.**
```pseudocode
# 0. Offline calibration on held-out HyperScene sequences with ground-truth anchors
#    (512 sequences, 50k frames; frozen renderer, no gradient to renderer)
#    Fit residual-to-error model: true_anchor_error ~ alpha * r_i(t) + beta + noise
#    via robust linear regression (Huber loss, delta=1.0) on frames where v_i(t)=1.
#    Fit process noise Q from anchor error increments during unobserved intervals:
#    Q = empirical covariance of (a_i(t+dt) - a_i(t)) / dt on frames where v_i(t)=0.
#    Store calibrated parameters: alpha_hat, beta_hat, Q_hat (full 3x3), and
#    residual quantiles q_90, q_95 of r_i(t) on calibration set.

for each denoising step t and object i:
    # 1. Visibility from current camera + instance mask
    v_i(t) = IoU(proj(a_i, T_cam(t)), M_i(t)) > tau_vis   # tau_vis = 0.1
    # 2. Differentiable reprojection residual on visible pixels
    if v_i(t):
        r_i(t) = (1/|P_i|) * sum_{p in P_i} || pi(T_cam(t), a_i) - p ||_2
        # 2b. Decompose residual into mask/deformation term and anchor term:
        #     fit per-object 2D similarity (scale, rotation, translation) to instance mask
        #     boundary points (RANSAC, 100 iterations, inlier threshold 2 px);
        #     r_mask_i(t) = residual after similarity fit (deformation/mask noise)
        #     r_anchor_i(t) = r_i(t) - r_mask_i(t)  (anchor-attributable component)
        J_i(t) = d r_anchor_i(t) / d a_i           # analytic Jacobian via projection
        delta_a_i = -eta * (J_i^T J_i + lambda I)^{-1} J_i^T r_anchor_i(t)   # eta=0.05, lambda=1e-3
    else:
        delta_a_i = 0
        Sigma_i = Sigma_i + Q_hat * dt          # Q_hat from calibration, dt = frame gap
    # 3. Confidence-weighted anchor update (closed form, no learned gate)
    #    Use calibrated residual-to-error mapping: predicted error e_hat = alpha_hat * r_anchor_i(t) + beta_hat
    #    Weight is inverse of predicted error variance (from calibration residuals):
    w_i(t) = v_i(t) * exp(-r_anchor_i(t)^2 / (2 * sigma_cal^2)) / (exp(-r_anchor_i(t)^2/(2 * sigma_cal^2)) + eps)
    #    where sigma_cal = std of calibration residuals (alpha_hat * r + beta_hat - true_error) on held-out set.
    a_i <- a_i + w_i(t) * delta_a_i
    # 4. Certificate: observed residual + unobserved uncertainty radius
    #    Observed residual is the anchor-attributable component r_anchor_i(t).
    #    Uncertainty radius uses calibrated Q_hat and a calibrated predictive interval:
    #    radius_i(t) = sqrt(trace(Sigma_i)) + kappa * max(0, 1 - sum_t v_i(t)/T)
    #    where kappa = q_95 of (true unobserved-direction error - sqrt(trace(Sigma_i))) on calibration set.
    cert_i(t) = ( r_anchor_i(t) if v_i(t) else None,
                  radius_i(t) )
    # 5. Feed corrected transform and certificate into InstRoPE attention
    T_cam_to_anchor_i = T_cam(t) * a_i
    # Attention bias uses calibrated predictive interval: bias = -log(radius_i(t) + eps)
    # (same functional form as before, but radius is now calibrated)
    attn_bias_i = -log(cert_i(t).radius + eps)
    h = InstRoPE_attention(h, T_cam_to_anchor_i, attn_bias_i)
```

**Why this design.** We chose an analytic differentiable reprojection residual over a learned verification head because the residual is exactly the geometric quantity that InstRoPE's anchor is supposed to explain, accepting that it is only defined on visible pixels. We chose a closed-form confidence weight $w_i(t)$ derived from the residual magnitude over a learned gate because a learned gate would reintroduce the calibration problem that makes log-prob gating unreliable (Kadavath et al. line of work), accepting that the weight is conservative when residuals are heavy-tailed. We chose to carry an explicit covariance $\Sigma_i$ with process noise during unobserved intervals over holding the anchor fixed, because a fixed anchor silently asserts zero uncertainty and causes drift on scene revisits, accepting the cost that the uncertainty radius grows and must be down-weighted in attention. We chose to inject the certificate as an attention bias in InstRoPE over post-hoc re-anchoring, because the correction must influence generation rather than only evaluation. A domain expert would not describe this as a variant of ReCapture or Object Anchor: ReCapture re-synthesizes a user video from a new trajectory without any per-object anchor state, and Object Anchor fixes anchors externally; ARC is the missing estimation-and-certification loop that neither contains.

**Why it measures what we claim.** The anchor-attributable residual $r_{\text{anchor},i}(t)$ measures anchor misidentification because the assumption that the projected anchor coincides with the observed instance pixels is exactly what defines a correctly identified anchor; this assumption fails when the instance mask is noisy or the object deforms non-rigidly, in which case $r_{\text{anchor},i}(t)$ reflects mask/deformation error rather than anchor error — the decomposition step (2b) removes the mask/deformation component before attribution. The confidence weight $w_i(t)$ measures the reliability of the residual as an anchor correction because the assumption that residual magnitude is monotone in anchor error holds under bounded mask noise; this assumption fails under heavy occlusion boundaries, in which case $w_i(t)$ reflects boundary ambiguity rather than identifiability — the calibrated $\sigma_{\text{cal}}$ and the decomposition mitigate this by discounting boundary-dominated residuals. The uncertainty radius $\sqrt{\mathrm{trace}(\Sigma_i)}$ measures the unobserved-direction identifiability bound because the assumption that anchor error evolves as a random walk during unobserved intervals makes the covariance a valid bound; this assumption fails under abrupt camera cuts, in which case the radius reflects accumulated process noise rather than true uncertainty — the calibrated $Q_{\text{hat}}$ and the $\kappa$ term from held-out data provide an empirical correction. The attention bias $-\log(\text{radius})$ measures how much the renderer should trust the anchor because the assumption that lower uncertainty implies more informative conditioning holds when the residual is calibrated; this assumption fails when residuals are systematically biased, in which case the bias reflects residual bias rather than trust — the calibration step (0) and the decomposition (2b) are designed to remove systematic bias before the bias is applied.

**Hyperparameters.** $\tau_{vis}=0.1$, $\eta=0.05$, $\lambda=10^{-3}$, $\sigma_{\text{cal}}$ set from calibration residuals (std of $\alpha_{\text{hat}} r + \beta_{\text{hat}} - \text{true\_error}$ on held-out set), $\kappa$ set to the 95th percentile of $(\text{true unobserved-direction error} - \sqrt{\mathrm{trace}(\Sigma_i)})$ on calibration set, $Q_{\text{hat}}$ full 3x3 covariance from calibration, applied at every denoising step. Calibration uses 512 held-out HyperScene sequences (50k frames) with ground-truth anchors; robust linear regression (Huber loss, $\delta=1.0$) for $\alpha,\beta$; empirical covariance for $Q$.

## Contribution

["A per-anchor residual-and-certificate loop (ARC) that converts InstRoPE's fixed world-coordinate anchor into an estimated state with a differentiable reprojection residual on visible frames and an explicit covariance bound on unobserved intervals, injected back into attention as a confidence bias.", 'A closed-form confidence-weighted anchor update derived from the reprojection residual, avoiding a learned gate and thereby sidestepping the calibration failure of log-prob gating while still producing a per-frame identifiability certificate.', 'A design principle: anchor identifiability in instance-centric generative rendering should be an estimated and certified invariant, not an assumption, with the certificate serving simultaneously as a training signal and a generation-time conditioning signal.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | HyperScene long-video split | Instance meshes give ground-truth anchors and revisits. |
| Dataset | HyperScene single-object single-revisit subset (first milestone) | Isolates certificate validation before multi-object scaling. |
| Dataset | Real-world multi-object video benchmark (e.g., MOSE-PTS) | Tests certificate generalization beyond synthetic scenes. |
| Primary metric | Object-anchor drift on revisit frames | Directly measures identifiability the certificate claims. |
| Secondary metric | Calibration error: |predicted error − true error| on held-out anchors | Validates residual-to-error monotonicity and bound. |
| Baseline | Object Anchor (InstRoPE, fixed anchors) | Tests whether estimation loop beats static anchors. |
| Baseline | ReCapture | Tests whether anchor state beats anchor-free re-synthesis. |
| Baseline | Robust4DGen | Tests per-object anchor state vs. object-decomposed 4D optimization. |
| Baseline | ARC with EMA anchor smoother (no certificate) | Tests whether closed-form residual/covariance update is interchangeable with generic filtering. |
| Baseline | ARC with learned anchor-verification head (MLP on residual features) | Tests whether closed-form update is interchangeable with learned verification. |
| Ablation-of-ours | ARC without certificate attention bias (constant bias) | Isolates whether certificate must influence generation. |
| Ablation-of-ours | ARC without residual decomposition (raw residual) | Isolates whether mask/deformation decomposition is necessary. |
| Ablation-of-ours | ARC with uncalibrated fixed $\sigma_r=0.02$, $Q=10^{-4}$ | Tests whether calibration of residual-to-error model matters. |

### Why this setup validates the claim

The central claim is that an explicit estimation-and-certification loop over per-object anchors reduces drift exactly where anchors become unobserved and then revisited. HyperScene is the right testbed because it supplies artist-modeled instance meshes, so ground-truth anchor trajectories and true revisit frames exist — without these, drift cannot be separated from generation error. The primary metric, anchor drift on revisit frames, is the quantity the certificate is supposed to bound; measuring it there rather than on average rendering quality prevents the gain from being confounded with generic photorealism. The secondary calibration metric directly tests the load-bearing assumption: if the residual-to-error mapping is monotone and unbiased, predicted error should track true error on held-out anchors. Object Anchor tests the sub-claim that static external anchors are insufficient under motion and revisits; ReCapture tests whether any per-object persistent state is needed at all versus re-synthesis from a new trajectory; Robust4DGen tests whether our lightweight anchor update competes with heavier object-decomposed 4D optimization under occlusion. The EMA smoother and learned verification head baselines test whether the specific closed-form residual/covariance update is interchangeable with generic filtering or learned gating. The ablations isolate the certificate attention bias, the residual decomposition, and the calibration step. The single-object single-revisit subset provides a controlled first milestone with a frozen pretrained renderer, and the real-world benchmark tests generalization beyond HyperScene. If drift falls only when the calibrated certificate is present and the decomposition is active, the feedback loop — not generic residual smoothing — is doing the work.

### Expected outcome and causal chain

**vs. Object Anchor (fixed anchors)** — On a case where an object leaves the frame for many seconds and the camera returns at a new angle, the baseline keeps the externally fixed anchor and produces an inconsistent object appearance because geometric conditioning establishes where an object appears but not cross-view correspondence under motion. Our method accumulates covariance during the unobserved interval, then down-weights that anchor's attention bias on revisit while correcting it from the fresh calibrated residual, so we expect a visible drift gap concentrated on long-occlusion revisit frames with near-parity on continuously visible objects.

**vs. ReCapture** — On a case where a user-provided video revisits a scene region after a large camera move, ReCapture regenerates from a new trajectory with no per-object state, so it can hallucinate a plausible but displaced object because nothing ties observations of the same instance across time. Our method carries a persistent anchor and its certificate across the trajectory, so the same instance is reconditioned consistently; we expect our drift to stay bounded on revisit subsets while ReCapture's grows with the length of the camera excursion.

**vs. Robust4DGen** — On a case with heavy multi-object occlusion, the baseline decomposes into per-object Gaussians and relies on object-centric diffusion completion, which can misplace an occluded object's completion because object-centric priors must be reconciled to a global frame without an explicit identifiability signal. Our method's calibrated residual-weighted update and uncertainty radius flag which anchors are weakly observed and temper their attention contribution; we expect a moderate advantage on occlusion-heavy subsets and parity elsewhere, with the gap scaling with occlusion duration.

**vs. ARC with EMA anchor smoother** — The EMA baseline applies exponential moving average to anchor updates without the certificate or covariance. On long unobserved intervals, EMA holds the anchor fixed (or smooths noise) but cannot down-weight uncertain anchors in attention, so we expect our method to outperform on revisit frames where the certificate's uncertainty radius correctly signals low identifiability, with parity on continuously visible objects.

**vs. ARC with learned anchor-verification head** — The learned head replaces the closed-form residual with an MLP on residual features. Without calibration, the learned head may overfit to mask noise and fail to track true anchor error on held-out sequences; we expect our calibrated closed-form update to match or exceed the learned head on calibration error and drift, especially under distribution shift (real-world benchmark).

**vs. ARC without certificate attention bias (constant bias)** — Removing the certificate bias isolates whether the certificate must influence generation. We expect drift to increase on revisit frames when the bias is constant, because the renderer cannot down-weight uncertain anchors; this confirms the feedback loop is necessary.

**vs. ARC without residual decomposition** — Using the raw residual without subtracting the mask/deformation term should inflate anchor updates under non-rigid deformation and occlusion boundaries, leading to higher drift on dynamic objects; we expect the decomposition to reduce calibration error and drift on those subsets.

**vs. ARC with uncalibrated fixed $\sigma_r=0.02$, $Q=10^{-4}$** — The uncalibrated version uses hand-set parameters; we expect higher calibration error and drift on sequences with different noise characteristics, demonstrating the value of the calibration step.

### What would falsify this idea

If anchor drift gains are uniform across continuously-visible and long-unobserved-revisit subsets, or if removing the certificate attention bias leaves drift unchanged, or if the calibration error metric shows no improvement over uncalibrated fixed parameters, the claim that certification of unobserved-direction uncertainty drives the improvement is wrong — the effect would instead be attributable to generic residual smoothing.

## References

1. Object Anchor:Scaling Instance-Centric Generative Video Rendering
