# Residual-Verified Proxy-to-Pixel Control for Video Diffusion

## Motivation

Controllable video generation has split into two families that each verify constraints in a different space: CodeV uses agentic code to build spatiotemporal proxies and verifies executed proxy code via Constraint-Aware Adaptive Refinement, while FloVD and AnimateAnything condition diffusion on optical-flow proxies but never re-measure the rendered pixels against the intended constraint. The structural gap is that no existing branch ties proxy-space constraint satisfaction to photorealistic diffusion output, so a proxy that is perfectly executable can still render into a video whose camera trajectory, object trajectory, or layout mask violates the original constraint. FloVD's flow conditioning and CodeV's execution check are both representation-level trust mechanisms; neither establishes a measurable end-to-end constraint-fidelity invariant.

## Key Insight

Constraint residuals re-estimated from rendered pixels form a differentiable invariant that is monotone in control fidelity only when the extractor's Jacobian is matched to the proxy's parameterization, so back-propagating the residual through the diffusion latent trajectory converts proxy-space execution into a pixel-space fixed point.

## Method

**What it is.** We introduce RPV (Residual-Verified Proxy-to-Pixel), a render-time closed-loop verifier that takes as input a constraint set C = {camera trajectory τ_cam, object trajectories τ_obj, layout masks M} and a CodeV-style spatiotemporal proxy P, renders a photorealistic video V through a diffusion model, re-estimates C from V with a differentiable constraint extractor E_φ, and returns a residual r = E_φ(V) − C that is back-propagated into the diffusion latent trajectory at inference time and used as a training signal on the proxy renderer.

**Load-bearing assumption (stated explicitly).** The method assumes that a frozen, pretrained constraint extractor E_φ (SfM camera regressor, optical-flow point tracker, grounded segmenter) applied to diffusion-decoded pixels yields residuals that are (i) calibrated to human-judged constraint violation and (ii) differentiable with a Jacobian informative enough that gradient descent on ||E_φ(V)−C||² in latent space monotonically reduces real control error. This assumption is load-bearing: if it fails, the residual reflects extractor confidence or decoder sensitivity rather than true fidelity. We therefore add a calibration gate and a decoder-Jacobian conditioning check (below) that make the assumption testable and, where it fails, fall back to proxy-space correction.

**How it works.**

```pseudocode
Input: constraint set C, proxy P, diffusion model D_θ, extractor E_φ
Hyperparams: K=4 residual steps, λ=0.5, η=0.1, σ=0.02
Calibration: map g: ||r||_2 → human-judged violation, fit on 512 diffusion-rendered clips
Decoder-Jacobian check: condition number κ_c per constraint direction c ∈ {cam, obj, mask}

# Phase 1: proxy conditioning (inherited from CodeV)
z_0 ← D_θ.encode(P)                       # latent of proxy render
x_T ← add_noise(z_0, σ)

# Phase 2: closed-loop denoising with residual correction
for k = 1..K:
    x_{t-1} ← D_θ.denoise_step(x_t, P)    # one DDIM step
    V_k ← D_θ.decode(x_{t-1})             # current rendered video
    r_k ← E_φ(V_k) − C                    # constraint residual
    r_cal ← g(||r_k||_2)                  # calibrated residual (human-fidelity scale)
    if r_cal < η: break
    g_k ← ∇_{x_{t-1}} ||r_k||_2^2          # Jacobian-vector via E_φ
    for each constraint direction c:
        if κ_c > κ_max (e.g., 1e3):        # near-singular decoder direction
            g_k[c] ← 0                     # suppress correction; fall back to proxy-space
    x_{t-1} ← x_{t-1} − λ · g_k            # latent-trajectory correction

# Phase 3: training-time proxy-renderer alignment (offline)
for each training batch (C, P):
    V ← D_θ(P)
    L_res ← ||E_φ(V) − C||_2^2
    L_proxy ← ||P − E_φ(V)||_2^2           # proxy must match what renders
    update θ_renderer with L_res + L_proxy
```

E_φ is a differentiable bundle of three heads: a camera-pose regressor initialized from a pretrained structure-from-motion network, a point-track regressor initialized from a pretrained optical-flow model (FloVD-style), and a mask segmenter initialized from a grounded segmentation model. All three heads are frozen during inference-time residual correction and only the renderer is updated during training. The calibration map g is fit offline on 512 diffusion-rendered clips (not clean video) with human-judged constraint-violation labels; it is a monotone piecewise-linear map from raw residual norm to calibrated violation score. The decoder-Jacobian condition number κ_c is estimated per constraint direction by finite differences on the final DDIM decode (10 random latent perturbations per direction).

**Why this design.** We chose to re-estimate constraints from decoded pixels rather than from latents because the motivation-level claim is about photorealistic output, and latent-space residuals would inherit the diffusion decoder's blind spots; the cost is that E_φ must be differentiable through the decoder, which we accept by using a small-step DDIM decoder with straight-through gradients on the final decode. We chose a fixed K=4 residual steps with early stopping at η=0.1 rather than a learned controller because the residual norm is a direct algebraic quantity with a closed-form stopping rule, so a controller would reintroduce the two-module glue problem that CodeV's Constraint-Aware Adaptive Refinement already suffers from; the cost is that K is not adaptive to constraint complexity. We chose to also train the proxy renderer with L_proxy (proxy must match what actually renders) rather than only L_res because otherwise the proxy and the renderer can co-drift into a mutually consistent but constraint-violating fixed point; the cost is that L_proxy couples proxy training to renderer quality. A domain expert would not describe this as a variant of CodeV because CodeV verifies executed proxy code and never touches rendered pixels, whereas RPV's correction signal is defined only on decoded video and its training objective ties proxy parameters to pixel-space residuals.

**Why this measures what we claim.** The calibrated residual g(||E_φ(V) − C||_2) measures end-to-end control fidelity because g is fit on human-judged violation scores for diffusion-rendered clips, so the calibrated value is in the same units as human judgment; this assumption fails when the calibration set does not cover the failure mode (e.g., severe motion blur), in which case the metric reflects extrapolation of the calibration map rather than true fidelity. The latent-trajectory correction step measures constraint satisfaction as a fixed-point property because the gradient ∇_{x}||r||^2 points toward latents whose decoded pixels reduce the residual; this assumption fails when the decoder's Jacobian is near-singular for the constraint direction (κ_c > κ_max), in which case we suppress the correction and fall back to proxy-space, so the reported residual reflects the proxy-space fallback rather than pixel-space correction. The L_proxy term measures proxy-renderer consistency because it enforces that the proxy P is a fixed point of E_φ∘D_θ; this assumption fails when both P and D_θ drift together during training, in which case the term reflects co-adaptation rather than alignment.

## Contribution

['A render-time closed-loop verifier (RPV) that re-estimates camera, object-trajectory, and layout-mask residuals directly from decoded diffusion video and back-propagates them into the latent trajectory, converting proxy-space execution checks into a pixel-space invariant.', 'A proxy-renderer alignment objective that ties proxy parameters to pixel-space residuals, preventing the co-drift failure mode in which an executable proxy renders into a constraint-violating video.', 'A differentiable constraint-extractor bundle (camera-pose, point-track, mask heads) that is frozen at inference and used only as a residual estimator, with a documented failure-mode analysis for each head.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | Camera+object trajectory benchmarks with ground-truth constraints | Constraints are independently measurable |
| Primary metric | Calibrated residual g(‖E_φ(V) − C‖₂) on held-out extractor, where g is fit on 512 human-judged diffusion-rendered clips | Direct, calibrated measure of control fidelity |
| Secondary metric | Raw residual norm ‖E_φ(V) − C‖₂ | Comparability with prior work |
| Baseline | CodeV (proxy-only, no pixel feedback) | Tests whether pixel-space residual matters |
| Baseline | FloVD (flow-conditioned camera control) | Tests camera-control sub-claim |
| Baseline | IM-Zero (zero-shot layout/trajectory control) | Tests trajectory/layout sub-claim |
| Baseline | Guidance-only (same E_φ, no proxy conditioning) | Isolates proxy-to-pixel coupling from generic test-time guidance |
| Ablation-of-ours | RPV without L_proxy term | Tests co-drift fixed-point claim |
| Ablation-of-ours | RPV without calibration gate (raw residual) | Tests whether calibration matters |
| Ablation-of-ours | RPV without decoder-Jacobian conditioning check | Tests whether near-singular directions corrupt correction |

### Why this setup validates the claim

The central claim is that closing the loop on decoded pixels—rather than trusting the proxy or the latent—yields measurably tighter constraint satisfaction. Each baseline isolates one sub-claim: CodeV tests whether pixel-space residual correction beats proxy-only verification (the mechanism gap we claim is decisive); FloVD tests the camera-pose head of the residual bundle; IM-Zero tests the object-trajectory and layout heads under zero-shot conditions; the guidance-only baseline uses the same E_φ but no proxy conditioning, so any residual gap between RPV and guidance-only isolates the contribution of the proxy-to-pixel coupling beyond generic test-time guidance. The ablations (dropping L_proxy, calibration gate, or Jacobian check) are the falsification levers for the co-drift, calibration, and decoder-singularity arguments respectively: if proxy-renderer consistency is truly load-bearing, removing L_proxy should degrade residuals over training; if calibration is load-bearing, removing the gate should increase the gap between raw and human-judged residuals; if the Jacobian check is load-bearing, removing it should increase variance in near-singular directions. The primary metric is chosen because g(‖E_φ(V) − C‖₂) is calibrated to human-judged violation on diffusion-rendered clips, so it is not gamed by the renderer. A held-out extractor (different initialization from E_φ) guards against extractor-specific overfitting. Together, dataset + baselines + metrics form a falsifiable test: if RPV does not beat proxy-only CodeV and guidance-only on the subsets where pixel-level constraint violation is predicted, the mechanism claim fails.

### Expected outcome and causal chain

**vs. CodeV** — On a case where the agentic proxy plans a camera arc but the diffusion renderer drifts the horizon mid-shot, CodeV produces a video whose executed proxy is constraint-consistent yet whose pixels violate the camera trajectory, because its verification operates on code execution and never inspects rendered output. Our method instead re-estimates the camera pose from decoded frames and back-propagates the residual into the latent trajectory, so we expect a clear calibrated-residual gap on camera-drift subsets but near-parity on static-camera clips where proxy and pixels already agree.

**vs. FloVD** — On a case where object motion and camera motion co-occur (e.g., a moving subject against a panning background), FloVD's flow conditioning conflates the two motion sources and produces object tracks that lag the specified trajectory, because flow alone does not separate camera-induced from object-induced motion. Our method instead uses the point-track head to extract object trajectories independently of the camera-pose head, so the residual isolates object error and corrects it; we expect a moderate gap on co-occurring-motion clips and parity on camera-only clips.

**vs. IM-Zero** — On a case where an instance must follow a sharp trajectory bend while preserving its mask shape, IM-Zero's zero-shot coarse-motion stage yields motion-consistent but layout-drifting output, because it injects motion priors without a pixel-level constraint residual to pull the layout back. Our method instead measures the mask residual directly on decoded frames and corrects the latent, so we expect a concentrated gap on sharp-bend and shape-preservation subsets, with parity on smooth linear trajectories.

**vs. Guidance-only** — On the camera-drift subset, guidance-only uses the same E_φ to correct latents but lacks proxy conditioning, so it cannot anchor the correction to a spatiotemporally consistent proxy and may drift in unconstrained directions. We expect RPV to show a smaller calibrated residual than guidance-only on camera-drift and co-occurring-motion subsets, isolating the benefit of proxy-to-pixel coupling.

### What would falsify this idea

If RPV's calibrated-residual gain over CodeV and guidance-only is uniform across all subsets rather than concentrated on the camera-drift, co-occurring-motion, and sharp-bend cases where the predicted failure modes live, the mechanism claim is wrong. Equally, if the L_proxy ablation shows no degradation over training, or if removing the calibration gate or Jacobian check does not increase the gap between raw and human-judged residuals, the co-drift, calibration, or decoder-singularity arguments are unsupported.

## References

1. CodeV: Taming Video Generation via Agentic Coding
