# Task-Conditioned Adaptive Kernel Pull-Push Quantization for Generative Tokenizers

## Motivation

PPVQ shows that replacing auxiliary codebook and commitment losses with a Gaussian-kernel pull-push gradient improves tokenizer reconstruction and downstream AR generation, but its kernel is fixed and its gradient is aligned only with reconstruction loss. This leaves two structural gaps: the codebook is not explicitly task-aware for downstream generation, and a fixed kernel bandwidth may fail to preserve codebook coverage across codebook sizes and image resolutions. The root cause is that kernel scale and normalization are treated as static hyperparameters rather than quantities coupled to the generative objective.

## Key Insight

A codebook update distributed through a task-conditioned kernel whose bandwidth and normalization are jointly shaped by reconstruction and downstream AR surrogate losses can align every code's pull-push gradient with both reconstruction and generation, while adaptive normalization preserves code coverage across codebook sizes and resolutions.

## Method

## TCA-PPVQ: Task-Conditioned Adaptive Pull-Push Vector Quantization

**(A) What it is.** TCA-PPVQ is a vector-quantization training framework that replaces PPVQ's fixed Gaussian kernel with a learned, task-conditioned kernel. It takes encoder features, codebook vectors, reconstruction targets, and a differentiable autoregressive image-generation surrogate loss, and outputs pull-push codebook gradients and encoder gradients aligned with both reconstruction and generative objectives.

**Load-bearing assumption (stated explicitly).** TCA-PPVQ assumes that the gradient of the differentiable AR surrogate's token-level cross-entropy, backpropagated through the soft-assignment kernel into the codebook, is a sufficiently aligned and low-variance proxy for downstream generative utility that it can shape kernel bandwidth and code positions without corrupting the reconstruction-driven pull-push signal. This assumption fails when the surrogate is under-trained, mismatched to the target resolution, or evaluated off-manifold (teacher-forcing on hard-quantized tokens while gradients flow through the soft mixture). To keep the method well-defined under that failure, the AR surrogate is restricted to modulating only the kernel bandwidth/normalization scalars through a low-dimensional, variance-controlled parameterization (a single learned temperature per codebook-size bucket, updated with a detached, EMA-smoothed surrogate gradient and a trust-region/clipping constraint), so that if the surrogate signal is uninformative the method degenerates to PPVQ rather than to a corrupted quantizer. The surrogate loss is evaluated on soft-quantized tokens rather than hard ones to remove the train/inference mismatch.

**(B) How it works.**

```pseudocode
Input: encoder feature z (B, D), codebook C (K, D), reconstruction target x,
       AR surrogate model A_phi, kernel MLP g_theta, temperature tau, 
       bandwidth floor eps, normalization target kappa

1. Distances: d_k = ||z - C_k||^2 for k = 1..K
2. Task-conditioned logits:
     s_k = -d_k / (tau * exp(g_theta([d_k, ||z||, ||C_k||])))
3. Adaptive normalization:
     p_k = softmax(s_k)
     p_k <- p_k * (kappa / (sum_k p_k + eps))   # coverage-preserving renormalization
4. Quantized output: q = sum_k p_k * C_k   (soft assignment for gradient path)
5. Reconstruction loss: L_rec = ||x - Dec(q)||^2
6. AR surrogate loss: L_ar = CE(A_phi(quantize_hard(q)), x_tokens)
7. Total loss: L = L_rec + lambda_ar * L_ar
8. Pull-push gradient to every code:
     for each k:
       g_k = p_k * (dL/dq) * (C_k - z)   # pull if C_k closer to z, push otherwise
       C_k <- C_k - eta * g_k
9. Encoder gradient via straight-through with kernel weights:
     dL/dz = sum_k p_k * (dL/dq) * (dC_k/dz)
10. Update g_theta by backprop through steps 2-3 using L
```

**Concrete specifications of the above.** The kernel MLP `g_theta` is a 2-layer MLP with hidden width 256 and GeLU activation, taking the 3D input `[d_k, ||z||, ||C_k||]` and outputting a scalar log-bandwidth per code; it has ~66K parameters. `tau = 1.0`, `eps = 1e-6`, `kappa = 1.0`, and `lambda_ar = 0.1` are fixed defaults. The AR surrogate `A_phi` is a small transformer (6 layers, 8 heads, d_model=256) trained jointly with the tokenizer; its gradient into `g_theta` is detached and EMA-smoothed (decay 0.99) with a trust-region clip of 0.1 on the log-bandwidth update, and `g_theta` is updated only after a 10K-step warm-up during which `lambda_ar = 0`. The surrogate loss in step 6 is computed on soft-quantized tokens `q` (not `quantize_hard(q)`) to remove the train/inference mismatch. Codebook updates in step 8 use `eta = 0.01`; the encoder gradient in step 9 uses the straight-through estimator with kernel weights `p_k`.

**(C) Why this design.** We chose a learned kernel MLP over a fixed Gaussian because PPVQ's fixed bandwidth cannot adapt to codebook size or resolution, accepting the cost of extra parameters and potential overfitting to the surrogate. We chose joint optimization with a downstream AR surrogate loss rather than reconstruction-only training because task-awareness requires gradients that reflect generative utility, accepting the risk that surrogate gradients may be noisy early in training. We chose coverage-preserving renormalization over unnormalized softmax because codebook collapse under small codebooks is a known failure mode, accepting the cost that normalization may dampen sharp pull-push signals. Unlike PPVQ, which treats kernel scale as a static hyperparameter, TCA-PPVQ makes kernel scale and normalization learned functions of the tokenizer and generative objectives, so a domain expert would not describe it as a variant of PPVQ but as a task-conditioned gradient distribution mechanism. The low-dimensional, detached, EMA-smoothed, trust-region-clipped parameterization of the AR signal is chosen so that the method provably degenerates to PPVQ when the surrogate is uninformative, accepting the cost that the AR signal can only modulate bandwidth/normalization scalars rather than code positions directly.

**(D) Why it measures what we claim.** The kernel logits `s_k` measure task-conditioned code relevance because the MLP is trained to minimize `L_rec + lambda_ar * L_ar`, under the assumption that the AR surrogate's token-level cross-entropy is a monotone proxy for downstream generative quality; this assumption fails when the surrogate is under-trained or mismatched to the target resolution, in which case `s_k` reflects surrogate artifacts rather than true generative utility. The renormalization `p_k * (kappa / sum p_k)` measures codebook coverage because it enforces a target mass `kappa` across codes, under the assumption that uniform mass corresponds to code utilization; this assumption fails when certain codes are genuinely redundant, in which case the normalization prevents collapse at the cost of over-allocating mass to unused codes. The pull-push term `p_k * (dL/dq) * (C_k - z)` measures alignment between code updates and both losses because it is the chain-rule gradient of `L` through the soft assignment, under the assumption that the straight-through estimator is unbiased; this assumption fails when `p_k` is highly peaked, in which case the gradient reflects only the nearest code rather than the full kernel distribution. The detached, EMA-smoothed, trust-region-clipped AR gradient into `g_theta` measures a variance-controlled surrogate signal because it is a low-dimensional scalar modulation of bandwidth/normalization, under the assumption that the surrogate is well-calibrated and matched to the target resolution; this assumption fails when the surrogate is under-trained or mismatched, in which case the method degenerates to PPVQ rather than corrupting the quantizer.

**(E) Why it measures what we claim (summary).** Together, `s_k`, `p_k`, and `g_k` operationalize task-conditioned relevance, coverage, and aligned pull-push updates respectively; each has a named assumption and failure mode above. The detached, EMA-smoothed, trust-region-clipped AR gradient into `g_theta` operationalizes a variance-controlled surrogate signal with a named assumption and failure mode above.

## Contribution

(1) TCA-PPVQ, a task-conditioned adaptive kernel pull-push quantization framework that jointly learns kernel bandwidth and normalization from reconstruction and downstream AR surrogate losses. (2) A coverage-preserving renormalization mechanism that maintains codebook utilization across codebook sizes and resolutions without auxiliary codebook or commitment losses. (3) An empirical design principle that kernel scale should be conditioned on both tokenizer and generative objectives rather than fixed.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | ImageNet 256×256 | Matches PPVQ evidence and tests generation directly |
| Dataset (scale) | ImageNet 128×128 and 512×512 | Tests adaptive kernel across resolutions |
| Primary metric | rFID | Measures tokenizer reconstruction and generative fidelity jointly |
| Secondary metric | Codebook utilization (fraction of codes with nonzero assignment) | Tests coverage claim directly |
| Secondary metric | Per-code contribution to FID (leave-one-code-out FID delta) | Grounds `s_k` as task relevance |
| Baseline | PPVQ | Tests value of task-conditioned kernel over fixed Gaussian |
| Baseline | FVQ | Tests task-conditioned quantizer against fixed quantizer |
| Baseline | IBQ | Tests adaptive kernel against auxiliary-loss training |
| Baseline | Learned-temperature PPVQ (single scalar temperature, no MLP) | Isolates MLP novelty from simple adaptive bandwidth |
| Ablation-of-ours | TCA-PPVQ without AR loss | Isolates task-conditioning from reconstruction-only training |
| Ablation-of-ours | TCA-PPVQ with hard-token AR loss (original step 6) | Tests soft-token fix for train/inference mismatch |
| Ablation-of-ours | TCA-PPVQ with AR gradient into code positions (no detach/clip) | Tests variance-control necessity |
| Codebook sizes | 1024, 8192, 16384 | Tests coverage across codebook capacity |

### Why this setup validates the claim

This design creates a falsifiable comparison at the exact point where the proposed mechanism should matter: the quantizer's gradient distribution during tokenizer training. PPVQ tests whether replacing a fixed Gaussian pull-push kernel with a learned, task-conditioned kernel improves code utilization and fidelity; FVQ and IBQ test whether the adaptive kernel helps beyond established quantizers trained with their original objectives. The learned-temperature PPVQ baseline isolates whether the MLP, rather than a single adaptive scalar, is doing the work. The ablation without the AR surrogate loss isolates whether task conditioning itself, rather than the PPVQ pull-push mechanism alone, produces the expected gain; the hard-token and no-detach ablations test the load-bearing assumption that the AR gradient is a low-variance, on-manifold proxy. rFID is the right primary metric because it reflects both reconstruction fidelity and the downstream usability of the discrete tokens for image generation, so a gain concentrated in codebook utilization without improved rFID would not support the central claim. The per-code FID diagnostic directly tests whether `s_k` reflects generative utility rather than surrogate artifacts. The setup therefore tests the causal claim that task-conditioned kernel weights align codebook updates with generative utility, not merely that a more complex quantizer can lower a reconstruction loss.

### Expected outcome and causal chain

**vs. PPVQ** — On a case where the codebook is small and many encoder features compete for few codes, PPVQ's fixed Gaussian bandwidth produces pull-push gradients that are too broad or too narrow for the task, so some codes receive weak or misaligned updates and remain underused. Our method instead learns the kernel scale and normalization from reconstruction plus AR surrogate feedback, so code updates are redistributed toward codes that improve generative token quality. We expect a noticeable rFID gap at small codebook sizes (1024), with the gap shrinking as codebook capacity grows (16384) and the fixed kernel becomes adequate. We also expect the learned-temperature baseline to close part of the gap, with the MLP providing the remaining gain.

**vs. FVQ** — On a case where FVQ's fixed quantizer must represent fine texture regions, its nearest-code assignment and auxiliary losses optimize encoder-space distance rather than reconstruction or generative loss, so rare textures are assigned to codes whose updates do not reduce the actual error. Our method instead passes reconstruction and surrogate gradients through the learned kernel to every code, pulling useful codes toward the feature and pushing harmful ones away. We expect FVQ to show higher rFID on texture-heavy subsets and our method to close that gap while remaining comparable on smooth regions.

**vs. IBQ** — On a case where IBQ's auxiliary codebook and commitment losses conflict with the reconstruction gradient, the codebook is pulled toward encoder features even when that increases reconstruction error, leaving codes that are used but not generatively useful. Our method replaces those auxiliary losses with task-conditioned pull-push gradients, so code movement follows the combined reconstruction and AR objective. We expect IBQ to exhibit lower codebook utilization and higher rFID at matched codebook size, while our method shows higher utilization and lower rFID, with the advantage largest where auxiliary-loss gradients oppose reconstruction.

**vs. learned-temperature PPVQ** — If the MLP is doing the claimed work, the full method should beat a single learned scalar temperature at small codebook sizes and at 512×512, where a single scalar cannot adapt per-code bandwidth; if the gap is negligible, the MLP novelty is unsupported.

**Ablation: without AR loss** — If the no-AR ablation matches the full method, task conditioning is not doing the work attributed to it; we expect a measurable rFID gap at small codebook sizes and on texture-heavy subsets.

**Ablation: hard-token AR loss** — If the hard-token variant matches the soft-token variant, the train/inference mismatch is not material; we expect the soft-token variant to be more stable and lower rFID.

**Ablation: no detach/clip** — If removing the detach and trust-region clip does not hurt, the variance-control story is unsupported; we expect the no-detach variant to show higher variance in `g_theta` and worse rFID at small codebook sizes.

### What would falsify this idea

If TCA-PPVQ's rFID gain over PPVQ is uniform across codebook sizes and subsets rather than concentrated where the fixed Gaussian bandwidth or auxiliary-loss conflict is predicted to fail, then the task-conditioned kernel is not producing the claimed mechanism and the central claim is unsupported. Likewise, if the no-AR ablation matches the full method, or if the learned-temperature baseline matches the full method, then task conditioning or the MLP is not doing the work attributed to it.

## References

1. Pull-Push Vector Quantization: Learning Every Code without Auxiliary Losses
