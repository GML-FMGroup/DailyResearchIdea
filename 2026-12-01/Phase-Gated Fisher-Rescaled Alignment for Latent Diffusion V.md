# Phase-Gated Fisher-Rescaled Alignment for Latent Diffusion VAE Tuning

## Motivation

GuaVAE aligns a trainable DiT's features to CFG-enhanced targets with a single, spatially uniform feature-matching gradient, implicitly assuming the latent manifold is locally Euclidean and position-independent; Hessian Geometry of Latent Space in Generative Models (E1/E8) shows the Fisher metric changes abruptly at phase boundaries and the diffusion model's Lipschitz constant diverges there, so a uniform alignment loss is unvalidated exactly where the latent geometry is most curved. The structural failure is that neither branch conditions the VAE training objective on the measured phase structure: the diagnostic measures discontinuity but never feeds it back into training, so alignment gradients across phase boundaries are mis-scaled in a way that no amount of backbone scaling can fix.

## Key Insight

The Fisher metric reconstructed from the frozen DiT's score defines a local Riemannian volume element that is finite and well-conditioned within a phase but diverges at phase boundaries, so rescaling each alignment gradient by the inverse local Lipschitz constant makes the per-sample alignment objective phase-invariant without needing to know the phase label.

## Method

**What it is.** Fisher-Gated Alignment (FGA) is a drop-in replacement for GuaVAE's alignment loss: it takes the same inputs (a frozen pretrained DiT, a trainable DiT, a VAE encoder, low-noise CFG-enhanced targets) and outputs a per-latent-region rescaling of the feature-matching gradient, computed from a Fisher-metric phase map estimated once from the frozen DiT.

**Load-bearing assumption (stated explicitly).** FGA assumes that the inverse local Lipschitz proxy `1/(L(z)+eps_L)`, where `L(z) = lambda_max(J^T J)` is the largest eigenvalue of the score Jacobian's Gram matrix at latent coordinate `z`, is a faithful per-region preconditioner for the VAE alignment gradient — i.e., that the Fisher metric of the frozen DiT's score field, evaluated at the encoder latent `z0`, is the correct Riemannian metric under which the feature-matching objective should be rescaled to become phase-invariant. This assumption has two parts: (A1) the finite-difference score Jacobian with step `h=1e-3` on a `32x32` grid is continuous enough to resolve the phase boundary at grid scale; (A2) the score-field Fisher metric on the noise-augmented latent `z_t` transfers to the encoder latent `z0` that `W(z0)` is evaluated on. Neither part is proven; both are tested in the calibration step below.

**How it works.**

```pseudocode
# Phase 0: one-time Fisher phase map from frozen DiT (offline)
F = frozen_pretrained_DiT
for each anchor z in latent grid G (resolution 32x32):
    sample eps ~ N(0, I), t ~ U[0.05, 0.2]          # low-noise band
    score = -eps_hat(F, z + sigma(t)*eps, t) / sigma(t)
    J = jacobian(score, z)                            # d x d, finite-diff step h=1e-3
    Fisher(z) = J^T J                                 # d x d PSD
    L(z) = lambda_max(Fisher(z))                      # local Lipschitz proxy
    # phase-boundary indicator: relative jump in L across neighboring anchors
    B(z) = max_{z' in N(z)} |log L(z) - log L(z')| / ||z - z'||
    gate(z) = 1 / (1 + kappa * B(z))                  # kappa = 2.0, sigmoid gate
    weight(z) = gate(z) / (L(z) + eps_L)              # eps_L = 1e-3
store W: G -> R+ as a k-NN interpolant (k=4) over latent space

# Phase 0b: calibration of the transfer assumption (A2) — one-time, 512 held-out samples
for each calibration sample x_cal:
    z0_cal = VAE_encoder(x_cal)                       # encoder latent, same coords as W
    g_cal  = grad_{z0_cal} ||f_train - f_target||^2   # gradient of L_align wrt z0
    r_cal  = ||g_cal||                                # measured local sensitivity
    # compare measured sensitivity to the Fisher-derived weight at the same z0_cal
    ratio_cal = r_cal * (L(z0_cal) + eps_L) / gate(z0_cal)
report Pearson correlation between log r_cal and log L(z0_cal) over the 512 samples;
if correlation < 0.3, set kappa = 0 (gate off) and fall back to weight = 1/(L+eps_L) clipped to [0.1, 10]

# Phase 1: GuaVAE training with FGA loss
for each batch (x, c):
    z0 = VAE_encoder(x)
    t ~ U[0.05, 0.2]                                  # low-noise band, same as GuaVAE
    zt = sqrt(alpha_t)*z0 + sqrt(1-alpha_t)*eps
    f_target = F(zt, t, c, cfg_scale=7.5)             # frozen, CFG-enhanced
    f_train  = DiT_trainable(zt, t, c)
    w = W(z0)                                         # interpolated Fisher weight
    L_align = mean( w * ||f_train - f_target||^2 )
    L_diff  = standard diffusion loss on trainable DiT
    loss = L_diff + beta * L_align                    # beta = 0.5
    backprop loss through DiT_trainable into VAE_encoder
```

**Why this design.** We chose to estimate the Fisher metric from the frozen DiT's score Jacobian rather than from a separately trained probe because the frozen DiT is already the target-generating model in GuaVAE, so the phase map is definitionally aligned with the alignment targets, accepting the cost that finite-difference Jacobians on a 32x32 grid are expensive (one-time ~2 GPU-hours) and approximate. We chose a sigmoid gate on the boundary indicator B(z) over a hard binary phase mask because boundary locations are themselves noisy estimates, and a hard mask would create discontinuous gradients at the mask edge, accepting that the sigmoid introduces a kappa hyperparameter that must be tuned. We chose to rescale by 1/(L(z)+eps) rather than normalize features per region because the Lipschitz constant is the quantity that Hessian Geometry shows diverges at boundaries, so its inverse is the natural preconditioner, accepting that in very flat regions (small L) the weight becomes large and we must clip weight to [0.1, 10] to avoid gradient explosion. The Phase 0b calibration directly tests the transfer assumption (A2) by comparing the Fisher-derived weight to the measured gradient norm of the actual alignment loss on the encoder latents; if the correlation is below 0.3, the gate is disabled and the method degrades to a clipped inverse-Lipschitz weight, making the failure mode explicit rather than silent. Unlike a simple feature-whitening baseline or the original GuaVAE uniform alignment, FGA's gradient is explicitly a Riemannian gradient under the estimated Fisher metric; a domain expert would not describe this as 'GuaVAE plus a gate' because the gate is derived from the same score field that defines the target, making the objective a preconditioned version of GuaVAE rather than an additive heuristic.

**Why this measures what we claim.** The computational quantity `weight(z) = gate(z)/(L(z)+eps)` measures the inverse local Lipschitz constant of the DiT score field at z, which we claim equals the per-region rescaling needed to make the alignment objective phase-invariant; this equivalence holds under the assumption that the Fisher information metric J^T J is a faithful local approximation of the latent-space metric within a phase, an assumption that fails at phase boundaries where the score Jacobian is discontinuous and finite differences smear the jump, in which case weight(z) reflects an averaged curvature rather than a true inverse Lipschitz constant and the gate(z) term partially compensates by down-weighting those regions. The quantity `B(z)` measures phase-boundary proximity because it equals the relative log-Lipschitz jump across neighboring anchors; this holds under the assumption that the anchor grid resolves the boundary at scale ||z-z'||, which fails when the boundary is thinner than the grid spacing, in which case B(z) underestimates proximity and the gate stays near 1 (i.e., FGA degrades gracefully to GuaVAE). The quantity `L_align` measures generation-friendly latent alignment because it is a weighted feature-matching loss to CFG-enhanced targets; this holds under the assumption that CFG-enhanced low-noise features are a valid representation target, which fails if the frozen DiT is mismatched to the data domain, in which case L_align measures target-feature imitation regardless of generation quality. The calibration quantity `ratio_cal = r_cal * (L(z0_cal) + eps_L) / gate(z0_cal)` measures the transfer error between the score-field Fisher weight and the measured sensitivity of the actual alignment loss on encoder latents; this holds under the assumption that the 512 calibration samples span the latent regions visited during training, which fails if the calibration set is biased toward one phase, in which case the reported correlation is an overestimate and the fallback threshold (0.3) may not trigger when it should.

## Contribution

(1) A Fisher-gated alignment loss (FGA) that converts the Hessian Geometry diagnostic into a per-region preconditioner for VAE encoder training, producing a Riemannian rather than Euclidean feature-matching gradient. (2) A design principle: the phase-boundary indicator B(z) computed from neighboring-anchor log-Lipschitz jumps provides a smooth, differentiable gate that degrades gracefully to uniform alignment when boundaries are unresolved. (3) An open phase-map artifact (32x32 Fisher/Lipschitz grid per frozen DiT) that can be reused by other latent-diffusion VAE tuning methods.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | ImageNet-1k 256px | Standard latent-diffusion benchmark with diverse phases |
| Primary metric | FID of decoded samples | Directly reflects generation-friendly latent space |
| Baseline | GuaVAE (uniform alignment) | Isolates effect of Fisher reweighting |
| Baseline | DINO-supervised VAE | Tests against external-representation supervision |
| Baseline | Feature-whitening alignment | Tests against simple per-region normalization |
| Baseline | Random per-region weight (matched variance) | Tests whether geometric content, not any reweighting, drives the gain |
| Ablation-of-ours | FGA without gate (weight=1/L) | Isolates the boundary-gate contribution |
| Ablation-of-ours | FGA with kappa=0 (gate off, clipped 1/L) | Tests the Phase 0b fallback path |
| Calibration set | 512 held-out ImageNet-1k samples | Used in Phase 0b to measure correlation between log r_cal and log L(z0_cal) |

### Why this setup validates the claim

The central claim is that rescaling the GuaVAE alignment gradient by the inverse local Lipschitz constant of the frozen DiT's score field, gated at phase boundaries, yields a more generation-friendly latent space than uniform alignment. GuaVAE is the correct baseline because it is the exact objective FGA modifies, so any FID gain isolates the Fisher reweighting rather than a change of supervision source. The DINO-supervised VAE tests whether FGA's self-derived supervision can match an external representation model without its dependency. The feature-whitening baseline tests whether the specific 1/L scaling matters or whether any per-region normalization suffices. The random per-region weight baseline (matched variance to the Fisher weight) tests whether the geometric content of the weight, rather than the mere presence of per-region reweighting, is the causal ingredient. The ablation (gate removed) isolates whether the boundary gate contributes beyond the inverse-Lipschitz weight alone, and the kappa=0 ablation tests the Phase 0b fallback path. FID is the right metric because the claim is about generation quality of the tuned VAE; a latent-space metric would not test the downstream effect the method targets. The 512-sample calibration set directly measures the transfer assumption (A2) before training, so the experiment can report whether the Fisher weight is faithful on encoder latents rather than assuming it.

### Expected outcome and causal chain

**vs. GuaVAE (uniform alignment)** — On a case where the latent grid spans a phase boundary where the score Jacobian jumps, the baseline applies equal alignment pressure across the jump, producing target features that are internally inconsistent within a region because its uniform weight ignores curvature divergence. Our method instead down-weights boundary regions via the gate and preconditioned 1/L weight because the Fisher map flags the divergent Lipschitz constant, so we expect a modest but consistent FID improvement concentrated on samples whose latents land near boundaries, with parity on samples far from boundaries.

**vs. DINO-supervised VAE** — On a case where the data domain is poorly covered by DINO's pretraining distribution, the baseline inherits DINO's representation biases, producing latents that are well-aligned to DINO features but suboptimal for the DiT's denoising. Our method instead uses the frozen DiT itself as the supervision source, because the Fisher map and targets come from the same score field, so we expect FGA to match DINO-supervised FID overall but outperform it on domain-shifted subsets where external supervision is weakest.

**vs. Feature-whitening alignment** — On a case where a region is very flat (small L) adjacent to a sharp boundary, the baseline normalizes features uniformly per region, producing over-amplified gradients in flat regions because it lacks a curvature signal. Our method instead uses 1/(L+eps) with clipping and boundary gating because the Fisher map distinguishes flat from boundary regions, so we expect FGA to show fewer training instabilities (smaller loss spikes) and a slightly better FID than whitening, with the gap largest where boundary density is highest.

**vs. Random per-region weight (matched variance)** — On a case where the random weight has the same per-region variance as the Fisher weight but no geometric content, the baseline applies arbitrary reweighting that does not track curvature, producing alignment gradients that are mis-scaled in a direction uncorrelated with the phase structure. Our method instead uses weights derived from the score Jacobian, because the Fisher map encodes the local Lipschitz constant, so we expect FGA to outperform the random-weight baseline by a margin comparable to its gain over GuaVAE, confirming that the geometric content of the weight is the causal ingredient rather than reweighting per se.

**vs. FGA without gate (ablation)** — On a case where finite differences smear a thin boundary, the ablation applies full 1/L weighting across the smeared region, producing over-weighted gradients at a mislocalized boundary because it trusts the noisy L estimate. Our method instead applies the sigmoid gate to down-weight uncertain boundary anchors, because B(z) signals boundary proximity, so we expect the gated version to outperform the ablation specifically on boundary-dense subsets, confirming the gate is not redundant.

**vs. FGA with kappa=0 (fallback)** — On a case where the Phase 0b calibration reports correlation below 0.3 between log r_cal and log L(z0_cal), the fallback disables the gate and uses clipped 1/L, producing a weight that is less phase-aware but still curvature-scaled. Our method's full version instead retains the gate when calibration passes, because the gate is only trusted when the transfer assumption is empirically supported, so we expect the full method to match or exceed the fallback on all subsets, with the largest gap on boundary-dense subsets where the gate matters most.

### What would falsify this idea

If FGA's FID gain over GuaVAE is uniform across latent regions rather than concentrated on samples whose latents fall near predicted phase boundaries, the central claim that boundary-aware Fisher reweighting drives the improvement is wrong. Likewise, if the no-gate ablation matches the full method, or if the random-weight baseline matches FGA, the gate mechanism or the geometric content of the weight is not contributing and the design rationale collapses.

## References

1. GuaVAE: Guidance-Aligned End-to-End VAE Training for Latent Diffusion
