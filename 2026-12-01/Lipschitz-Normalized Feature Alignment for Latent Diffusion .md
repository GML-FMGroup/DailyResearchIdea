# Lipschitz-Normalized Feature Alignment for Latent Diffusion VAE Tuning

## Motivation

End-to-end VAE tuning methods such as GuaVAE align a trainable DiT's features to CFG-enhanced targets from a frozen pretrained DiT, but treat that frozen DiT as a regular fixed feature extractor whose alignment gradient is uniformly bounded. Hessian Geometry of Latent Space in Generative Models shows that the latent-space Lipschitz constant of diffusion models diverges at phase boundaries, so the feature-alignment gradient propagated to the VAE encoder is not uniformly bounded near those boundaries. This residual gap is structural across both branches: GuaVAE assumes regularity that the geometry work shows fails, while the geometry work only measures the divergence without feeding it back into training.

## Key Insight

The local latent-space Lipschitz constant estimated from the Fisher/Hessian geometry is exactly the scale factor that converts the raw CFG-enhanced feature residual into a step whose magnitude is invariant to phase-boundary divergence, so normalizing the alignment gradient by it makes the VAE tuning update bounded by construction rather than by assumption.

## Method

**A. What it is.** We introduce LNA-GuaVAE (Lipschitz-Normalized Alignment GuaVAE), an end-to-end VAE tuning procedure that replaces GuaVAE's raw feature-alignment gradient with a Lipschitz-normalized alignment gradient. Inputs: a frozen pretrained DiT, a trainable DiT, a VAE encoder/decoder, and a batch of images. Outputs: tuned VAE encoder parameters and a per-latent Lipschitz scale field used to normalize the alignment step.

**B. How it works.**

```pseudocode
# Precompute (offline, once per frozen DiT): local Lipschitz scale field
for each anchor latent z_k sampled from VAE encoder on calibration set (N=512 images):
    H_k = Fisher/Hessian of frozen DiT log-density at z_k      # per E1 reconstruction, top eigenvalue via Lanczos (k=20)
    L_k = sqrt(lambda_max(H_k))                                # local Lipschitz constant
    fit small MLP  s_theta(z) -> log L_k                       # 2-layer MLP, hidden=256, GeLU, trained for 500 steps with MSE loss

# Per training step (GuaVAE loop with normalized alignment):
z   = VAE_encoder(x)                       # latent of image
z_t = noised z at low noise level t_low    # t_low in [0.05, 0.2]
f_frozen = frozen_DiT(z_t, t_low, c)       # features
f_target = f_frozen + w_cfg*(f_frozen - frozen_DiT(z_t, t_low, c_empty))  # CFG target, w_cfg=3.0
f_train  = trainable_DiT(z_t, t_low, c)    # features
r        = f_target - f_train              # raw alignment residual
L_hat    = exp(s_theta(z))                 # local Lipschitz scale at this latent
r_norm   = r / (L_hat + eps)               # Lipschitz-normalized residual, eps=1e-6
g        = d/d phi  ||r_norm||^2          # alignment gradient w.r.t. VAE encoder phi
phi      <- phi - eta * clip(g, tau)       # eta=1e-4, tau=1.0 gradient-norm clip
```

The scale field `s_theta` is trained jointly with the VAE using a small auxiliary regression loss on `log L_k` from the offline Hessian pass; it is not a learned gate but a smooth surrogate for the per-latent Lipschitz scale. The load-bearing assumption is stated explicitly: **we assume that the local Lipschitz constant of the frozen DiT's feature map with respect to the latent, `||df/dz||`, is proportional to `L_hat` (the sqrt of the top Hessian eigenvalue of the log-density) with a bounded ratio `||J_feat|| / L_hat = O(1)` across the latent space, including near phase boundaries.** This assumption is not proven; it is the object of empirical validation in the experiment section. To make the assumption testable, we compute a direct finite-difference estimate of the feature-map Lipschitz constant at each calibration anchor: `L_feat_k = max_{v in {random unit vectors, 10 samples}} ||f(z_k + delta v) - f(z_k)|| / delta` with `delta=1e-3`, and report the correlation between `L_feat_k`, `L_k`, and `exp(s_theta(z_k))`. We also report the per-latent ratio `||J_feat|| / L_hat` (estimated as `L_feat_k / L_k`) to quantify where the assumption holds and where it breaks. The normalization uses `L_hat` as the denominator; if the ratio is found to be unbounded near boundaries, the normalization saturates at the `eps` floor and the method's claimed benefit is not realized.

**C. Why this design.** We normalize by the local Lipschitz scale rather than applying a global gradient clip because a global clip treats all latents uniformly and either over-suppresses gradients in well-conditioned regions or under-suppresses them near phase boundaries; the cost is that we must fit and maintain the scale field `s_theta`. We use the Fisher/Hessian reconstruction from the geometry analysis (E1) rather than a finite-difference Lipschitz estimator because the Fisher metric gives a per-latent, differentiable scale that matches the geometry the divergence is defined in, accepting the cost of an offline Hessian pass per frozen DiT. We backpropagate through the trainable DiT to the VAE encoder as in GuaVAE rather than detaching, because the point is to bound the gradient that actually reaches the encoder, accepting the cost that the normalization factor must be recomputed per step. A domain expert would not describe this as GuaVAE-plus-a-clip: GuaVAE's alignment gradient is `d/dphi ||f_target - f_train||^2` with no geometry-aware scaling, and the geometry work (E1) never touches training. The mechanism is a geometry-derived per-latent normalization that changes the gradient field itself.

**D. Why it measures what we claim.** The local Lipschitz scale `L_hat = exp(s_theta(z))` measures the local sensitivity of the frozen DiT's feature map to latent perturbations because the Fisher/Hessian eigenvalue at `z` is the squared local Lipschitz constant of the log-density under the exponential-family assumption that the Fisher metric equals the Hessian of the log-partition function; this assumption fails when the latent sits exactly on a phase boundary where the Hessian is singular, in which case `L_hat` reflects the boundary-induced divergence rather than a smooth local scale and the normalization saturates at the `eps` floor. The normalized residual `r_norm` measures the alignment error in units of local geometric sensitivity because dividing by `L_hat` rescales the residual so that a unit of `r_norm` corresponds to a unit of latent displacement regardless of phase; this fails when `s_theta` is poorly fit far from the calibration anchors, in which case `r_norm` reflects the surrogate's extrapolation error rather than the true geometric scale. The gradient `g` measures the boundedness of the VAE tuning update because the chain rule through `r_norm` yields a gradient whose norm is bounded by `||r||/L_hat` times the feature Jacobian; this fails when the feature Jacobian itself is unbounded, in which case `g` reflects that residual unboundedness rather than the alignment error. The measured ratio `||J_feat||/L_hat` directly tests the load-bearing assumption: if this ratio is O(1) across latents, the normalization bounds the update; if it diverges near boundaries, the normalization does not bound the update there.

## Contribution

(1) A Lipschitz-normalized alignment gradient for end-to-end VAE tuning, using a per-latent scale field estimated from the Fisher/Hessian geometry of the frozen DiT. (2) The design principle that geometry-derived per-latent normalization, rather than global gradient clipping, is the appropriate stabilizer for feature-alignment gradients in latent diffusion VAE tuning. (3) An offline Hessian-to-scale-field pipeline that makes the geometry analysis usable inside a training loop.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | ImageNet-1K class-conditional generation, stratified subset of 100 classes chosen by predicted sensitivity (top 50 and bottom 50 by mean `L_hat` on calibration set) | Focuses evaluation on high- and low-sensitivity regimes |
| Primary metric | FID on class-conditional samples, reported separately for high-sensitivity and low-sensitivity class subsets | Detects generation-quality shifts concentrated where geometry is ill-conditioned |
| Baseline | GuaVAE (raw alignment gradient) | Isolates effect of Lipschitz normalization itself |
| Baseline | DINO-supervised VAE | Tests against external-representation supervision ceiling |
| Baseline | Global gradient clipping on GuaVAE | Tests whether per-latent geometry beats uniform suppression |
| Baseline | Adaptive gradient preconditioning using trainable DiT's feature-Jacobian norm (power iteration) | Tests whether LNA-GuaVAE is reducible to standard preconditioning |
| Ablation-of-ours | LNA-GuaVAE with constant scale field | Removes per-latent geometry, keeps normalization form |
| Diagnostic metric | Correlation between finite-difference feature-map Lipschitz `L_feat_k`, `L_k` (sqrt top Hessian eigenvalue), and `exp(s_theta(z_k))`; per-latent ratio `||J_feat||/L_hat` | Directly tests the load-bearing assumption |

### Why this setup validates the claim

The central claim is that replacing GuaVAE's raw alignment gradient with a per-latent Lipschitz-normalized gradient yields a VAE latent space that is more generation-friendly specifically where the frozen DiT's geometry is ill-conditioned — near phase boundaries and high-sensitivity regions. GuaVAE is the load-bearing baseline because it shares the entire training loop and differs only in the gradient field; any gap between them is attributable to the normalization, not to CFG targets, low-noise alignment, or DiT backpropagation. Global gradient clipping is the second critical baseline because it tests the specific sub-claim that *per-latent* geometry beats *uniform* suppression: if a global clip matches our method, the geometry-derived scale field is doing no work. The adaptive preconditioning baseline (normalizing by the trainable DiT's own feature-Jacobian norm) tests whether our method is merely a standard preconditioner; if LNA-GuaVAE diverges from it specifically on boundary-adjacent latents, the geometry-derived scale is doing something distinct. DINO-supervised VAE bounds the ambition — it tells us whether geometry-aware self-supervision can approach an external-representation ceiling. The constant-scale ablation removes the per-latent variation while preserving the normalization arithmetic, so it isolates whether the scale field's spatial structure (not merely the presence of a denominator) drives any gain. The diagnostic metric directly measures the finite-difference feature-map Lipschitz constant and its correlation with `L_hat` and `exp(s_theta(z))`, quantifying where the Fisher-equals-Hessian assumption holds and where it breaks; this is essential because the load-bearing assumption is that `||J_feat||/L_hat` is O(1). FID on class-conditional samples is the right primary metric because the predicted effect is a generation-quality improvement concentrated in geometrically ill-conditioned classes; FID aggregates sample fidelity and diversity in a way that would register either over-suppression (blurring, mode collapse) or under-suppression (artifacts from unbounded encoder updates) — the two failure modes the design is built to trade off.

### Expected outcome and causal chain

**vs. GuaVAE (raw alignment gradient)** — On classes whose latents cluster near a phase boundary in the frozen DiT's latent space, GuaVAE's raw alignment gradient scales with the divergent local sensitivity, so encoder updates on those latents are large and noisy, producing artifacts or class-conditional drift. Our method divides the residual by `L_hat`, so the same ill-conditioned latents receive proportionally smaller updates, and we expect a visible FID gap concentrated on the high-sensitivity class subset with near-parity on well-conditioned classes. The diagnostic will show whether `||J_feat||/L_hat` remains O(1) on these classes; if it diverges, the normalization saturates and the gap may not appear.

**vs. Global gradient clipping on GuaVAE** — On a batch mixing well-conditioned and boundary-adjacent latents, a global clip at `tau` either leaves boundary gradients untouched (if `tau` is loose) or crushes well-conditioned gradients that were already small (if `tau` is tight), so no single threshold serves both regimes. Our method instead rescales each latent by its own `L_hat`, delivering small updates near boundaries and full-strength updates elsewhere, so we expect our advantage over global clipping to appear as a gap on the mixed-regime subset and to shrink toward zero on homogeneous subsets.

**vs. Adaptive gradient preconditioning using trainable DiT's feature-Jacobian norm** — This baseline normalizes by the spectral norm of the trainable DiT's feature Jacobian, which is a standard preconditioner. If our method is reducible to such preconditioning, the two should match on all subsets. We expect LNA-GuaVAE to diverge from this baseline specifically on boundary-adjacent latents, where the frozen DiT's log-density Hessian captures phase-boundary divergence that the trainable DiT's feature Jacobian does not, yielding a larger FID gap on the high-sensitivity subset.

**vs. DINO-supervised VAE** — On classes where DINO features are weakly discriminative, the external-supervision baseline inherits DINO's blind spots and its tuned VAE underperforms on those classes. Our method uses the frozen DiT's own CFG-enhanced features, which are class-conditional and therefore not blind to class identity, so we expect our method to close most of the gap to DINO on average and to match or slightly exceed it on the classes where DINO supervision is weakest.

### What would falsify this idea

If our gain over GuaVAE is uniform across the high-sensitivity and well-conditioned class subsets rather than concentrated where the predicted geometric failure mode occurs, the Lipschitz-normalization mechanism is not doing what we claim. Likewise, if the constant-scale ablation matches full LNA-GuaVAE, the per-latent scale field's spatial structure is irrelevant and the central geometric claim is wrong. Additionally, if the measured ratio `||J_feat||/L_hat` is not O(1) but diverges near boundaries, the load-bearing assumption fails and the normalization does not bound the update.

## References

1. GuaVAE: Guidance-Aligned End-to-End VAE Training for Latent Diffusion
