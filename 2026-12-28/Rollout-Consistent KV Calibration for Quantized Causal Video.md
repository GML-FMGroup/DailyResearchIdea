# Rollout-Consistent K/V Calibration for Quantized Causal Video Diffusion

## Motivation

Existing quantized causal video diffusion calibration—most directly TRACER's causal-attention-sensitivity-weighted K/V reconstruction—optimizes a local, chunk-independent surrogate: it measures how strongly future chunks respond to a perturbation, but never propagates the quantized K/V error through the recurrent denoising and latent-rollout dynamics that actually compound drift across chunks. The same structural gap recurs in Q-DiT's sample-wise temporal handling and other DiT PTQ methods, which retain local reconstruction objectives; consequently, a calibration step can lower per-chunk reconstruction loss while increasing accumulated multi-chunk rollout error, and no existing method enforces monotone consistency between per-chunk sensitivity weights and long-horizon drift.

## Key Insight

Because causal K/V entries are committed once and then repeatedly queried across denoising steps and future chunks, the cumulative multi-chunk rollout drift is a differentiable functional of the K/V quantization error, so calibrating K/V directly against this functional—rather than against a per-chunk reconstruction surrogate—makes the calibration objective structurally aligned with the error it is meant to control.

## Method

**What it is.** RoCo-KV (Rollout-Consistent K/V Calibration) is a post-training K/V calibration procedure for quantized causal video diffusion transformers. It takes a pretrained causal video DiT with quantized K/V projections, a small calibration set of conditioning/action sequences, and a rollout horizon H; it outputs calibrated K/V projection parameters (quantization scales, zero-points, and a low-rank K/V compensation) that minimize cumulative multi-chunk rollout drift under a monotone consistency constraint.

**How it works.**
```pseudocode
Inputs: causal video DiT f_theta with quantized K/V projections Q_KV (W4A6 default;
        W4A4 and W3A6 also evaluated),
        calibration set D_cal of 256 sequences (conditioning c, actions a, T=50
        denoising steps), rollout horizon H=8 chunks, probe horizon h=4 chunks,
        weights lambda_mono=0.1, lambda_reg=1e-3, gamma=0.95
Outputs: calibrated K/V quantizer params (scales s, zero-points z, low-rank U,V)

1. For each calibration sequence (c, a) in D_cal:
     Run the full-precision reference rollout for H chunks, caching reference
     K/V at every chunk k and denoising step t: {K*_{k,t}, V*_{k,t}}.

2. Initialize calibrated K/V quantizer params from the base quantizer.

3. Repeat for R=200 calibration iterations:
     For each sequence:
       a. Reset the quantized model to chunk 0.
       b. For chunk k = 0..H-1 and denoising step t = 0..T-1:
            - Compute quantized K/V: Q(K_{k,t}), Q(V_{k,t}) using current (s,z,U,V).
            - Commit them to the causal KV cache (once per chunk).
            - Run the denoising update to obtain latent x_{k,t+1}.
            - Record per-chunk latent drift d_k = ||x_k - x*_k||_2^2
              (x*_k = full-precision reference latent at chunk k).
       c. Compute cumulative rollout drift functional:
            L_roll = sum_{k=0}^{H-1} w_k * d_k,
            where w_k = gamma^{H-1-k} (gamma=0.95) discounts early-chunk
            errors that propagate furthest.
       d. Compute per-chunk sensitivity weights s_k by a single backward pass
            through the recurrent rollout: s_k = ||dL_roll / d(Q(K_{k},V_{k}))||_F.
            To keep the backward pass tractable, backpropagation is unrolled only
            over the probe horizon h=4 chunks (gradient checkpointing per chunk);
            for chunks k >= h, s_k is obtained by a finite-difference probe:
            perturb Q(K_k,V_k) by the measured quantization error magnitude
            delta_k = ||Q(K_k,V_k) - (K_k,V_k)||_F and record
            s_k = |L_roll(perturbed) - L_roll| / delta_k.
            (Explicit assumption A: the rollout dynamics are locally differentiable
            around the calibration trajectory, so gradient norm is a faithful
            first-order proxy for perturbation effect; this fails when quantization
            error leaves the local linear regime, in which case s_k reflects only
            local slope and may understate true influence.)
       e. Monotone consistency penalty:
            L_mono = sum_k relu( s_k - s_{k+1} + m_k )^2,
            where m_k = accumulated drift up to chunk k minus that up to chunk k+1,
            enforcing that higher accumulated error implies higher (or equal)
            sensitivity weight; relu is one-sided so the constraint is a
            monotone ordering, not an equality.
       f. Low-rank compensation regularizer:
            L_reg = ||U||_F^2 + ||V||_F^2 + ||s - s_0||_1 (sparsity on scale shifts).
       g. Total objective: L = L_roll + lambda_mono * L_mono + lambda_reg * L_reg.
       h. Update (s, z, U, V) by Adam (lr=1e-3, 200 steps) on L.

4. Return calibrated (s, z, U, V) for deployment.
```

**Why this design.** We chose to differentiate through the full recurrent rollout (step 3d) rather than reuse TRACER's static causal-attention-sensitivity weights because TRACER's weights are computed from a local attention-response surrogate and never see how a K/V perturbation compounds through denoising and latent rollouts; the cost is that backpropagating through H chunks and T denoising steps is memory-heavy, which we accept by using gradient checkpointing and a probe horizon h << H for the sensitivity pass. We chose a one-sided monotone ordering penalty (step 3e) over an equality constraint between sensitivity and accumulated error because exact equality is unidentifiable when sensitivity is measured by gradient norm and error by latent distance; the cost is a looser coupling, which we accept because it still forbids the failure mode where a high-error chunk receives low calibration weight. We chose a low-rank K/V compensation term (step 3f) over full-precision fallback for high-sensitivity channels because it preserves the quantized deployment contract; the cost is limited expressivity, accepted because the compensation only needs to absorb residual error after scale/zero-point calibration. A domain expert would not describe this as a variant of TRACER: TRACER computes sensitivity weights and weights a local reconstruction loss, whereas RoCo-KV makes the cumulative multi-chunk rollout drift itself the differentiable optimization target and adds an explicit monotone consistency constraint between per-chunk sensitivity and accumulated error—two mechanisms absent from TRACER, Q-DiT, and standard PTQ.

**Why it measures what we claim.** The cumulative rollout drift L_roll measures long-horizon quantization-induced degradation because, under the assumption that the full-precision reference rollout is a valid error-free trajectory and that latent L2 distance is a faithful proxy for visual drift, summing discounted per-chunk latent distances equals the accumulated error a viewer would experience; this assumption fails when the full-precision model itself has stochastic denoising variance, in which case L_roll reflects sampling noise rather than quantization error. The per-chunk sensitivity s_k = ||dL_roll/d(Q(K_k,V_k))||_F measures causal influence of chunk k's K/V on all future rollout error because, under the assumption that the rollout dynamics are locally differentiable around the calibration trajectory, the gradient norm equals the first-order effect of a K/V perturbation on cumulative drift; this assumption fails when quantization error is large enough to leave the local linear regime, in which case s_k reflects only local slope and may understate true influence. The monotone consistency penalty L_mono measures the claimed alignment between calibration weight and accumulated error because, under the assumption that accumulated drift is monotone in chunk index for causal models (earlier chunks propagate further), the one-sided relu enforces that sensitivity weights respect this ordering; this assumption fails when a late chunk has an unusually large local error that dominates cumulative drift, in which case the penalty would incorrectly force a higher weight onto earlier, less-erroneous chunks.

## Contribution

(1) RoCo-KV, a post-training K/V calibration framework that makes cumulative multi-chunk rollout drift a differentiable optimization target for quantized causal video diffusion, replacing local per-chunk reconstruction surrogates. (2) A one-sided monotone consistency constraint that couples per-chunk gradient-based sensitivity weights to accumulated rollout error, preventing the failure mode where high-error chunks receive low calibration weight. (3) A low-rank K/V compensation scheme that absorbs residual quantization error while preserving the quantized deployment contract.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | Causal video world-model rollout benchmark (multi-chunk, action-conditioned; 256 calibration sequences, 128 held-out evaluation sequences, H=8 chunks, T=50 denoising steps) | Matches causal KV-cache compounding failure mode |
| Primary metric | Long-horizon rollout drift vs full-precision reference (mean per-chunk latent L2^2, reported at H=1,2,4,8) | Directly measures cumulative quantization error |
| Secondary metric | FVD and LPIPS on decoded frames at each chunk index; Pearson correlation between per-chunk latent L2 drift and LPIPS across the horizon | Grounds latent drift as visual proxy |
| Baseline | TRACER | Tests static local sensitivity weighting |
| Baseline | Q-DiT | Tests temporal-variance PTQ without rollout objective |
| Baseline | Uniform low-rank K/V compensation | Tests compensation without sensitivity guidance |
| Ablation-of-ours | RoCo-KV without L_mono | Isolates monotone consistency constraint |
| Ablation-of-ours | RoCo-KV with TRACER's static causal-attention-sensitivity weights replacing s_k (L_roll and L_mono unchanged) | Isolates rollout-level objective vs sensitivity computation |
| Ablation-of-ours | RoCo-KV with gradient-only s_k (no finite-difference probe for k >= h) | Tests linearity assumption A |
| Diagnostic | Fraction of calibration sequences where accumulated drift is non-monotone in chunk index; gradient-predicted vs actual drift under a finite K/V perturbation | Empirically grounds L_mono and assumption A |
| Cost-accuracy curve | Drift reduction vs calibration wall-clock time for probe horizon h in {1, 2, 4, 8} | Demonstrates tractability |

Model scale and budget: one causal video DiT backbone (parameter count and GPU memory budget reported per run; calibration uses gradient checkpointing per chunk, 256 sequences, 200 Adam steps, lr=1e-3, batch size 1 sequence per step, single 80GB GPU).

### Why this setup validates the claim

The central claim is that optimizing cumulative multi-chunk rollout drift, rather than local chunk-independent reconstruction, is what suppresses long-horizon degradation in quantized causal video DiTs. The benchmark must therefore expose error compounding across chunks, which a multi-chunk action-conditioned causal rollout does. TRACER tests the sub-claim that static causal-attention sensitivity weights are insufficient because they never see how a K/V perturbation propagates through denoising and latent rollouts; Q-DiT tests whether temporal-variance-aware PTQ without a rollout objective suffices; uniform low-rank compensation tests whether unguided residual correction suffices. The ablation removing L_mono isolates whether the monotone sensitivity–error coupling contributes beyond the rollout objective alone, and the ablation swapping in TRACER's static weights while keeping L_roll and L_mono fixed isolates whether the novelty lies in the rollout-level objective or in the sensitivity computation itself. Rollout drift against the full-precision reference is the right primary metric because it is exactly the quantity the method optimizes and the quantity a viewer experiences as long-horizon visual degradation; a method that improves only per-chunk reconstruction but not cumulative drift would fail this test. The FVD/LPIPS correlation diagnostic and the non-monotone-drift fraction directly test the two linking assumptions behind L_roll and L_mono, and the gradient-vs-finite-difference comparison tests assumption A.

### Expected outcome and causal chain

**vs. TRACER** — On a case where an early chunk's K/V quantization error is small locally but compounds across many subsequent chunks, TRACER produces growing late-horizon drift because its sensitivity weights come from a local attention-response surrogate that never sees denoising or latent propagation. Our method instead differentiates through the recurrent rollout so early-chunk K/V perturbations receive gradient mass proportional to their true cumulative effect, and L_mono forbids high-error chunks from receiving low weight. We expect a noticeable drift gap concentrated in late rollout chunks, with near-parity on single-chunk or short-horizon cases. The static-weight ablation (TRACER weights inside L_roll + L_mono) is expected to recover most of the gap if the rollout objective is the driver, and to lose it if the sensitivity computation is the driver.

**vs. Q-DiT** — On a case where activation distributions shift across denoising steps and chunks, Q-DiT produces moderate per-chunk error that accumulates into visible long-horizon drift because its temporal-variance handling is sample-wise and local, with no rollout-level objective. Our method instead optimizes the discounted sum of per-chunk latent drift directly, so scale, zero-point, and low-rank compensation are shaped by downstream compounding rather than local reconstruction. We expect Q-DiT to look competitive on early chunks and short horizons but to fall behind increasingly with rollout length, producing a widening drift gap as H grows.

**vs. Uniform low-rank K/V compensation** — On a case where a few high-sensitivity K/V channels dominate future attention outputs, uniform low-rank compensation produces residual error spread evenly across channels because it reconstructs all channels equally with no sensitivity guidance. Our method instead uses rollout-derived per-chunk sensitivity to concentrate compensation and scale shifts on influential channels, with sparsity regularization keeping shifts small elsewhere. We expect a clear advantage on sequences with strong temporal coupling and near-parity on weakly coupled sequences where no channel dominates.

### What would falsify this idea

If RoCo-KV's gain over TRACER and Q-DiT is uniform across rollout horizons and sequence types rather than concentrated where predicted error compounding occurs—and if removing L_mono changes nothing, or if the gradient-only sensitivity matches the finite-difference probe—then the central claim that rollout-level optimization and monotone sensitivity coupling drive the improvement would be wrong.

## References

1. TRACER: Temporal Response-Aware Calibration for Error Reduction in Quantized Causal World Models
