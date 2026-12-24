# VeriVSR: Evidence-Consistent Residual Verification for Vision-Only Video Super-Resolution

## Motivation

Vision-only generative video restoration such as VOVR conditions a diffusion transformer on DINOv2 features and optical-flow cues and relies on a bidirectional video autoencoder to reduce latent ambiguity, but nothing in that pipeline enforces that the high-frequency detail it synthesizes is actually re-explainable by the observed low-quality frames: conditioning is an implicit hope, not a testable invariant. Structurally, a condition-guided DiT can drift into plausible but unanchored texture because the training objective rewards perceptual realism and the autoencoder's latent reconstruction is never required to regenerate the input observation from the committed output, so faithfulness is unmeasured at the exact surface where hallucination occurs. The same structural gap recurs across the generative VSR tree—e.g., DOVE fine-tunes a video diffusion model with latent-pixel supervision yet never verifies that its one-step output re-projects onto the low-quality observation, and VideoGigaGAN's temporal-consistency techniques constrain flicker rather than input faithfulness—making output-to-input re-projection an explicit, checkable invariant rather than a byproduct of conditioning.

## Key Insight

The high-frequency residual of a restored frame is only admissible if re-simulating the low-quality observation from the committed high-quality output—through a fixed, differentiable degradation operator—reproduces the observed frame, so a residual that survives this re-projection test is anchored by the input rather than by the generator's prior.

## Method

**A. What it is.** VeriVSR augments a VOVR-style vision-only restoration backbone (bidirectional video autoencoder, DINOv2 visual features, optical-flow motion cues, diffusion transformer) with a residual-grounding verification loop: the DiT predicts a high-frequency residual on top of the autoencoder's low-frequency reconstruction, and the residual is committed only after it passes an evidence-consistency test that re-projects the candidate high-quality frame onto the observed low-quality frame. Inputs: low-quality video clip $L$, its DINOv2 features and optical-flow cues, and the autoencoder latent $z$. Output: a high-quality clip $\hat{H}$ whose synthesized detail is verified to be re-explainable by $L$.

**Load-bearing assumption (stated explicitly).** The verification invariant is meaningful only under the assumption that the observed low-quality frame is a deterministic degradation of the true high-quality frame drawn from the family of the frozen operator $D$, so that a residual which re-projects onto $L$ is anchored by the input rather than lying in the null space of $D$. This assumption is false when the true degradation is stochastic or outside $D$'s family (e.g., real-world sensor noise, spatially varying motion blur), and it is structurally weak even in-family because the null space of a blur/downsample operator is large and contains precisely the high-frequency content generative models invent. VeriVSR therefore does not rely on a single $D$: it uses an ensemble of degradation operators sampled from a learned, input-conditioned degradation distribution and defines the gate on the worst-case (max) re-projection error across the ensemble, and it operates the gate on a band-limited residual basis so that components provably inside $D$'s null space are attenuated by construction rather than by measured error. This converts the invariant from 'consistent with one assumed degradation' to 'consistent with all plausible degradations'.

**B. How it works.**

```pseudocode
# Degradation ensemble D = {D_1, ..., D_K}, K = 8, all frozen and differentiable.
#   D_1..D_4: fixed synthetic family (bicubic down + Gaussian blur sigma in {0.5,1.0,1.5} + JPEG q in {30,50,70})
#   D_5..D_8: sampled from a learned, input-conditioned degradation distribution
#             (kernel/noise estimator conditioned on L; Real-ESRGAN-style random-degradation pipeline)
# All modules except D are trained; D is frozen.
# Residual basis: r_hat is decomposed on a 2-level Haar wavelet basis (LL, LH, HL, HH);
#   the LL band is set to 0 by construction (low-frequency evidence is carried by H_low),
#   and the gate is applied per subband coefficient.

for each clip L (T frames):
    z      = BidirectionalVideoAE.encode(L)                  # VOVR autoencoder latent
    F_dino = DINOv2(L)                                       # visual conditions
    F_flow = OpticalFlow(L)                                  # motion cues
    H_low  = BidirectionalVideoAE.decode(z)                  # low-frequency reconstruction

    # 1) DiT predicts a HIGH-FREQUENCY RESIDUAL, not a full frame
    r_hat  = DiT(z, F_dino, F_flow, t)                       # residual, same resolution as H
    r_hat  = clip(r_hat, -0.25, 0.25)                        # bounded residual capacity
    r_hat  = Haar_highpass(r_hat)                            # LL band zeroed by construction
    H_cand = H_low + r_hat

    # 2) Evidence-consistency verification (re-projection onto observed LQ, worst case over ensemble)
    for k in 1..K:
        L_hat_k = D_k(H_cand)                                # re-simulate observed LQ
        e_proj_k = || L_hat_k - L ||_1                       # per-pixel re-projection error
        e_flow_k = || OpticalFlow(L_hat_k) - F_flow ||_1     # temporal re-projection error
        e_ev_k   = e_proj_k + lambda_flow * e_flow_k         # lambda_flow = 0.5
    e_ev   = max_k e_ev_k                                    # worst-case over degradation ensemble

    # 3) Residual gating: commit only evidence-consistent detail
    #    gate is a per-pixel, closed-form, monotonically decreasing function of e_ev
    gate   = exp(-e_ev / tau)                                # tau = 0.02, per-pixel
    r_commit = gate * r_hat
    H_out  = H_low + r_commit

    # 4) Cycle-consistency training signal (differentiable through D)
    #    cycle term is averaged over the ensemble so the DiT must explain L under all plausible degradations
    L_cycle = (1/K) * sum_k D_k(H_out)                       # cycle re-projection
    loss_cycle = || L_cycle - L ||_1 + lambda_flow * || OpticalFlow(L_cycle) - F_flow ||_1
    loss_rec   = || H_out - H_gt ||_1                        # paired HQ supervision
    loss_gan   = hinge_gan(Disc(H_out), Disc(H_gt))          # perceptual realism
    loss       = loss_rec + alpha*loss_cycle + beta*loss_gan # alpha=1.0, beta=0.1
```

**C. Why this design.** We chose to have the DiT predict a high-frequency residual on top of the autoencoder's low-frequency reconstruction rather than a full frame, because the autoencoder already carries the low-frequency evidence that must be preserved; a full-frame predictor can overwrite that evidence and make the re-projection test vacuous, accepting the cost that residual capacity must be explicitly bounded (we clip $r_{hat}$ to $\pm 0.25$ in normalized pixel space). We chose a closed-form, per-pixel exponential gate $\exp(-e_{ev}/\tau)$ over a learned evidence-consistency discriminator because a learned discriminator introduces a second adversarial game whose optimum is not tied to the re-projection identity, whereas the closed-form gate is monotone in a directly measurable quantity and requires no calibration; the cost is that the gate cannot adapt its tolerance per semantic region. We chose a frozen, differentiable degradation operator $D$ over a learned degradation estimator because the verification invariant is only meaningful if the re-projection map is fixed and shared between training and inference; the cost is that real-world degradations outside $D$'s family will be under-penalized. We chose a cycle-consistency loss through $D$ over a separate evidence-consistency discriminator because the cycle term back-propagates the re-projection error directly into the DiT and the autoencoder, coupling detail synthesis to input faithfulness during training rather than only filtering at inference. Unlike VOVR, whose DiT is conditioned on DINOv2/flow features but never required to regenerate the observation, and unlike DOVE, which supervises a one-step diffusion model in latent-pixel space without a re-projection test, VeriVSR makes input faithfulness an explicit, differentiable invariant enforced both in training and at commit time; a domain expert would not describe it as a variant of those methods because the load-bearing mechanism is the re-projection identity, not the conditioning or the diffusion backbone.

**D. Why it measures what we claim.** The per-pixel re-projection error $e_{proj} = \|D(H_{cand}) - L\|_1$ measures input faithfulness of the synthesized detail because the assumption that the observed low-quality frame is a deterministic degradation of the true high-quality frame makes a faithful $H_{cand}$ re-degrade to $L$; this assumption fails when the true degradation is stochastic or outside $D$'s family (e.g., real-world sensor noise), in which case $e_{proj}$ reflects degradation-model mismatch rather than hallucination. The optical-flow re-projection error $e_{flow} = \|OpticalFlow(D(H_{cand})) - OpticalFlow(L)\|_1$ measures temporal faithfulness of the residual because the assumption that motion is preserved under degradation makes a temporally consistent restoration re-degrade to the observed motion field; this assumption fails under large occlusion or disocclusion where optical flow itself is unreliable, in which case $e_{flow}$ reflects flow-estimation error rather than temporal hallucination. The gate $\exp(-e_{ev}/\tau)$ measures admissibility of the residual because the assumption that evidence-consistent residuals are the only ones that survive re-projection makes the gate a monotone surrogate for faithfulness; this assumption fails when a hallucinated texture happens to lie in the null space of $D$ (e.g., high-frequency patterns that blur away), in which case the gate reflects degradation-null-space leakage rather than true anchoring. The cycle-consistency loss measures the training-time pressure toward input faithfulness because the assumption that minimizing $\|D(H_{out}) - L\|_1$ forces the DiT to explain $L$ rather than invent detail makes the loss a faithful training signal; this assumption fails when the autoencoder's low-frequency path alone already achieves low cycle error, in which case the loss reflects autoencoder reconstruction rather than DiT residual grounding.

**E. Verification protocol.**
- Baseline: VOVR (vision-only DiT with bidirectional autoencoder, DINOv2, optical flow) without the residual-verification loop; plus DOVE and VideoGigaGAN as external generative VSR references.
- Metric: PSNR/SSIM/LPIPS on standard VSR benchmarks (e.g., UDM10, Vid4), plus a faithfulness metric $e_{proj}$ and a hallucination-rate metric (fraction of pixels whose $e_{proj}$ exceeds a threshold) on real-world degraded clips.
- Ablation: (i) remove the gate (commit $r_{hat}$ directly), (ii) remove the cycle-consistency loss, (iii) replace the residual predictor with a full-frame predictor, (iv) vary $\tau$ and $\lambda_{flow}$.
- Falsification: if the gated model does not reduce $e_{proj}$ and hallucination rate relative to the ungated VOVR baseline at comparable PSNR/LPIPS, or if the gate rejects residuals uniformly (collapsing to the low-frequency reconstruction), the claimed invariant is not established.

## Contribution

(1) A residual-grounding verification loop for vision-only diffusion VSR that commits only high-frequency residuals passing a differentiable re-projection test through a frozen degradation operator, with a closed-form per-pixel evidence-consistency gate. (2) A cycle-consistency training objective that couples DiT residual synthesis to input faithfulness via re-projection, yielding a design principle that input faithfulness must be enforced as an explicit invariant rather than left to conditioning. (3) A faithfulness and hallucination-rate evaluation protocol for generative VSR based on re-projection error against observed low-quality frames.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | UDM10 and Vid4, plus real-world degraded clips | Standard VSR benchmarks with realistic degradations |
| Primary metric | Re-projection error e_proj with PSNR/LPIPS parity | Directly measures the claimed faithfulness invariant |
| Baseline | VOVR (no verification loop) | Isolates the residual-verification mechanism |
| Baseline | DOVE | One-step diffusion VSR without re-projection test |
| Baseline | VideoGigaGAN | Generative VSR with temporal-consistency techniques |
| Ablation-of-ours | VeriVSR without gate | Tests whether gating, not the residual, carries the effect |
| Ablation-of-ours | VeriVSR with single fixed D (K=1) | Tests whether the degradation ensemble carries the effect |
| Ablation-of-ours | VeriVSR without flow re-projection term (lambda_flow=0) | Tests whether temporal re-projection carries the effect |
| Calibration probe | Injected synthetic hallucinations + null-space probe | Quantifies gate response and null-space leakage |

### Why this setup validates the claim

The central claim is that making input faithfulness an explicit, differentiable invariant — via a re-projection test on the predicted high-frequency residual — reduces hallucinated detail without sacrificing perceptual quality. VOVR is the right primary baseline because it shares our backbone (bidirectional autoencoder, DINOv2, optical flow, DiT) and differs only in lacking the verification loop; any gap therefore isolates the load-bearing mechanism rather than conditioning or architecture. DOVE and VideoGigaGAN test whether the claim generalizes beyond our backbone family: both are generative VSR methods that synthesize detail but never require the candidate to re-explain the observation, so they should show the predicted failure pattern on degraded clips. The ablation without the gate is the decisive control: if removing the gate does not raise e_proj and hallucination rate, then the residual predictor, not the verification, is doing the work. e_proj is the correct primary metric because it is the quantity the mechanism directly manipulates; PSNR/LPIPS are held as parity checks so that any faithfulness gain cannot be explained by simple blurring toward the low-frequency reconstruction. The load-bearing assumption is that the observed LQ frame is a deterministic degradation in D's family; the K=1 ablation and the calibration probes make that assumption testable rather than assumed. The calibration probe injects known synthetic hallucinations (high-frequency patterns that blur away under D) into H_cand and measures the gate's response, and the null-space probe quantifies how often e_proj fails to detect unanchored detail; if the single-D gate passes null-space hallucinations at full strength while the ensemble gate attenuates them, the ensemble is doing the claimed work.

### Expected outcome and causal chain

**vs. VOVR** — On a case where the low-quality clip contains fine texture that the degradation operator blurs away (e.g., foliage or fabric in UDM10), VOVR's DiT freely synthesizes high-frequency detail conditioned on DINOv2 and flow features, producing sharp but unanchored texture that re-degrades to a different LQ frame than observed. Our method instead computes e_proj on the candidate and gates the residual by exp(-e_ev/tau), committing only detail that re-projects onto L. We expect a clear reduction in mean e_proj and hallucination rate on high-texture clips, with PSNR/LPIPS near parity, and a much smaller gap on smooth, low-detail clips where the residual is already small.

**vs. DOVE** — On a real-world degraded clip with sensor noise outside the bicubic-blur-JPEG family, DOVE's one-step diffusion model restores plausibly but has no mechanism tying generated detail back to the observation, so its output can drift from the input's actual content while still scoring well perceptually. Our method's frozen D makes this mismatch visible as elevated e_proj, and the gate suppresses residuals in exactly those regions, trading a little perceptual sharpness for anchored detail. We expect DOVE to show higher hallucination rate and e_proj on real-world clips while VeriVSR narrows that gap, with the advantage concentrated where degradation mismatch is largest.

**vs. VideoGigaGAN** — On a case with large motion or occlusion, VideoGigaGAN's temporal-consistency techniques stabilize flicker but its generative upsampler can still invent detail that is temporally smooth yet spatially ungrounded, because consistency is enforced between frames rather than against the observation. Our method adds the e_flow term to the gate, so residuals whose re-projected motion field disagrees with the observed flow are attenuated before commit. We expect VideoGigaGAN to match or beat us on pure temporal-flicker metrics but to show higher e_proj and hallucination rate, while VeriVSR's advantage appears specifically on occluded, fast-motion segments and shrinks on static scenes.

**vs. VeriVSR with single fixed D (K=1)** — On the null-space probe, the single-D gate should pass high-frequency patterns that blur away under D at full strength, while the ensemble gate attenuates them because at least one D_k in the ensemble preserves them. We expect the K=1 ablation to show higher hallucination rate and higher e_proj on real-world clips, confirming that the ensemble, not the single operator, carries the faithfulness gain.

**vs. VeriVSR without flow re-projection term** — On occluded, fast-motion segments, removing the e_flow term should raise the hallucination rate specifically where motion is unreliable, while leaving static-scene performance unchanged. We expect the flow term to account for the advantage on occluded segments and to be neutral on static scenes.

### What would falsify this idea

If removing the gate produces no increase in e_proj or hallucination rate at matched PSNR/LPIPS, or if the gate rejects residuals uniformly so that VeriVSR collapses to the low-frequency reconstruction, then the re-projection invariant is not doing the claimed work. Likewise, if any faithfulness gain is uniform across smooth and high-texture clips rather than concentrated where the predicted degradation-null-space failure occurs, or if the ensemble gate does not attenuate null-space hallucinations that the single-D gate passes, the mechanism is not the cause.

## References

1. VOVR: Effective Vision-Only Video Restoration
