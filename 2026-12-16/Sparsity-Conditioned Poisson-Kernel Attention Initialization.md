# Sparsity-Conditioned Poisson-Kernel Attention Initialization for Sparse MoE Pretraining

## Motivation

Poisson-kernel rotary query-key bias initialization was validated only at a single fixed 8-of-512 routing configuration, leaving unverified whether its shallow-expert gradient rescue and expert-utilization behavior persist as the activated/total expert ratio changes. This matters because OLMoE and DynMoE show that routing specialization and hyperparameter sensitivity depend on expert count and activation count, so an attention initialization claimed to prevent shallow-expert collapse must be shown to co-adapt with the router's sparsity regime rather than be tuned independently of it.

## Key Insight

The per-layer routed-expert load ratio is a sufficient conditioning statistic for the attention receptive-field scale that keeps shallow expert gradients above the zero-gradient saddle point, because both quantities are governed by the same token-dispersion geometry at initialization.

## Method

**What it is.** SC-PK (Sparsity-Conditioned Poisson-Kernel Attention Initialization) takes a standard rotary-attention MoE transformer, the per-layer expert counts (total experts $N_\ell$, activated experts $k_\ell$), and a target sparsity grid, and outputs initialized rotary query-key biases plus per-head output-projection rescale factors for every layer and head, before training begins.

**Load-bearing assumption (stated explicitly).** SC-PK assumes that the per-layer routed-expert load ratio $s_{\text{eff},\ell}$ is a sufficient conditioning statistic for the attention receptive-field scale that keeps shallow routed-expert gradients above the zero-gradient saddle point, because router load geometry and attention positional-scoring geometry are governed by the same token-dispersion quantity at initialization. This assumption is not established by the source work (which attributes the stall to a zero-gradient saddle point in bias-free rotary attention, a property of the RoPE frequency hierarchy and positional-logit gradient structure) and is therefore treated as a hypothesis to be calibrated and verified, not as a proven sufficiency relation. Concretely, the method uses $k_\ell/N_\ell$ as a coarse prior and calibrates the mapping from $s_{\text{eff},\ell}$ to $\tau_h$ against a directly measured per-layer, per-head positional-gradient diagnostic (the norm of the gradient of the attention logits with respect to the rotary bias, and the positional-logit entropy) measured at initialization on a calibration set of 512 sequences of length 2048 drawn from the pretraining corpus. The calibration fits a monotone curve between $s_{\text{eff},\ell}$ and the measured saddle-point escape threshold; if the measured diagnostic does not vary monotonically with $s_{\text{eff},\ell}$, the load-EMA correction is disabled and SC-PK falls back to conditioning on the raw per-layer sparsity ratio $s_\ell = k_\ell/N_\ell$.

**How it works.**

```pseudocode
# Inputs: L layers, H heads per layer, RoPE freq hierarchy omega_h, expert counts N_l, k_l
# Target sparsity grid S = {s_1,...,s_M} (e.g. 0.5, 0.25, 0.125, 0.0625, 0.0156)
# Calibration set: 512 sequences x 2048 tokens from the pretraining corpus
# Diagnostic: g_{l,h} = ||d(attention logits)/d(rotary bias)|| at init; H_pos_{l,h} = positional-logit entropy
for l in 1..L:
    s_l = k_l / N_l                       # per-layer sparsity ratio (activated/total)
    # load-normalized effective sparsity: corrects for shallow-layer load imbalance
    load_l = EMA_routed_tokens_per_expert(l)   # updated every 100 steps, init = k_l/N_l
    s_eff_l = s_l / (1 + alpha * |load_l - s_l|)   # alpha = 1.0
    # calibration: fit monotone curve s_eff_l -> escape threshold from measured g_{l,h}, H_pos_{l,h}
    # if the measured diagnostic is not monotone in s_eff_l, set s_eff_l = s_l (disable load-EMA term)
    # map sparsity to a local-to-global window exponent per head
    # dense (s_eff=1) -> all heads global; sparse (s_eff->0) -> heads spread over local..global
    for h in 1..H:
        # beta_h in [0,1] spreads heads across the frequency hierarchy
        beta_h = (h - 1) / max(H - 1, 1)
        # window scale: sparse layers get shorter lookbacks on low-freq heads
        # so shallow experts receive sharper local gradient signal
        tau_h = exp( - gamma * (1 - s_eff_l) * beta_h )   # gamma = 2.0
        # Poisson-kernel bias on rotary query-key frequencies
        b_{l,h} = -log( tau_h ) * omega_h                 # per-frequency bias
        # rescale output projection to match uniform-attention initial variance
        # variance target depends on effective window count
        W_h = sum_f exp(b_{l,h,f})                       # effective window size
        r_{l,h} = sqrt( W_h / (H * max(W_h, 1)) )
        set_rotary_bias(l, h, b_{l,h})
        rescale_out_proj(l, h, r_{l,h})
# Optional: schedule refresh every T=1000 steps using current load_l
```

**Why this design.** We chose to condition the Poisson-kernel window geometry on the per-layer activated/total expert ratio $s_\ell$ rather than on a global sparsity setting because shallow layers in sparse MoE exhibit layer-specific load imbalance and the zero-gradient saddle point is a per-layer phenomenon; a global scalar would smear that signal across layers, accepting the cost that per-layer conditioning requires tracking $s_\ell$ and a load EMA. We chose a closed-form exponential mapping from $s_\ell$ to the per-head window exponent $\tau_h$ over a learned or searched schedule because the Poisson-kernel construction is already hyperparameter-free and a learned schedule would reintroduce the hyperparameter search that DynMoE and the original Poisson-kernel work explicitly avoid, accepting the cost that the mapping's slope $\gamma$ is a fixed design constant rather than data-adaptive. We chose to keep the output-projection rescale factor tied to the effective window count $W_h$ rather than to a fixed uniform-attention variance because the variance target must track the receptive field if the initialization is to preserve the uniform-attention variance identity across sparsity regimes, accepting the cost that $r_{l,h}$ becomes sparsity-dependent and must be recomputed if the schedule refreshes. A domain expert would not describe this as a variant of standard Poisson-kernel initialization because the original method fixes the window geometry independently of the router's sparsity ratio and was only evaluated at 8-of-512; here the router load is a first-class input to the initialization, which is the coupling the original method lacks.

**Why it measures what we claim.** The quantity $s_{\text{eff},\ell}$ measures the layer's effective routing sparsity because it assumes the EMA of routed tokens per expert tracks the instantaneous load ratio; this assumption fails when routing collapses early in training (all tokens to one expert), in which case $s_{\text{eff},\ell}$ reflects a degenerate load rather than the intended sparsity regime. The quantity $\tau_h$ measures the attention receptive-field scale because it assumes the Poisson-kernel bias $b_{l,h}$ monotonically shrinks the effective lookback window in proportion to $-\log \tau_h$; this assumption fails when the rotary frequency hierarchy is truncated or non-uniform, in which case $\tau_h$ reflects a distorted window rather than the intended local-to-global spread. The quantity $W_h$ measures the effective number of attended positions because it assumes the exponential bias weights sum to a window size; this assumption fails when attention logits are dominated by content rather than positional bias, in which case $W_h$ reflects a nominal rather than realized receptive field. The quantity $r_{l,h}$ measures the output-projection variance match because it assumes uniform-attention variance scales with $W_h$; this assumption fails when head dimensions differ across layers, in which case $r_{l,h}$ reflects a mismatched variance target. The calibration diagnostic $g_{l,h}$ measures the positional-gradient escape from the zero-gradient saddle point because it assumes the gradient of attention logits with respect to the rotary bias is non-zero exactly when the layer has escaped the saddle point; this assumption fails when content logits dominate the gradient, in which case $g_{l,h}$ reflects content-driven rather than positional gradient signal.

## Contribution

(1) SC-PK, a sparsity-conditioned Poisson-kernel attention initialization that maps per-layer activated/total expert ratio to per-head rotary query-key bias scale and output-projection rescale factor, coupling attention receptive field to router load at initialization. (2) The design principle that the sparsity ratio is a sufficient conditioning statistic for the window geometry needed to keep shallow expert gradients above the zero-gradient saddle point across the dense-to-8-of-512 range. (3) A sparsity-grid evaluation protocol for expert-utilization invariance under varying activated/total expert ratios.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | 100B-token subset of the 5T-token language pretraining corpus | Matches sparse-MoE pretraining regime at reproducible scale |
| Primary metric | Tokens to reach fixed 20k-step validation loss | Directly measures pretraining efficiency, not final quality |
| Baseline | Standard Poisson-kernel initialization | Tests whether sparsity conditioning adds anything |
| Baseline | Local-convolution attention initialization | Tests whether gains come merely from local windows |
| Baseline | Auxiliary-loss MoE baseline | Tests whether gains come from load balancing alone |
| Ablation-of-ours | SC-PK without load-EMA correction | Isolates the per-layer sparsity conditioning mechanism |
| Ablation-of-ours | SC-PK with raw $s_\ell$ only (no calibration) | Tests whether the calibrated $s_{\text{eff},\ell}$ mapping matters |
| Diagnostic | Per-layer, per-head positional-gradient norm $g_{l,h}$ and positional-logit entropy at init | Validates the linking assumption directly |
| Diagnostic | Realized attention entropy vs. nominal $W_h$ across layers | Validates the effective-window linking assumption |
| Sparsity regimes | 2-of-64, 4-of-256, 8-of-512 (and 16-of-512) | Tests generality across activated/total ratios |
| Model scales | 1B-parameter MoE (primary), 5B-parameter MoE (secondary) | Tests scale generality within compute budget |
| Compute budget | ~2,000 GPU-hours (A100-80GB) for 1B primary runs; ~8,000 GPU-hours for 5B secondary | Concrete feasibility estimate |

### Why this setup validates the claim

The central claim is that conditioning the Poisson-kernel window geometry on per-layer routing sparsity, rather than fixing it globally, accelerates sparse-MoE pretraining by keeping shallow routed experts actively learning. The token-efficiency metric is the right detector because the predicted effect is a faster reduction of validation loss per token, not a better asymptote; a final-loss comparison would be insensitive to the timing of the effect. The standard Poisson-kernel baseline tests whether sparsity conditioning matters at all, the local-convolution baseline tests whether the gain is just local attention, and the auxiliary-loss baseline tests whether load balancing alone explains the improvement. The ablation without load-EMA correction isolates whether the per-layer effective-sparsity signal, rather than the raw ratio, drives the gain. The calibration diagnostic $g_{l,h}$ and the realized-attention-entropy diagnostic directly test the load-bearing assumption that $s_{\text{eff},\ell}$ is a sufficient conditioning statistic for the receptive-field scale that escapes the zero-gradient saddle point; if $g_{l,h}$ does not vary monotonically with $s_{\text{eff},\ell}$ across layers, the sufficiency claim is falsified and the raw-$s_\ell$ fallback is used. Running across 2-of-64, 4-of-256, and 8-of-512 regimes and at 1B and 5B scales tests whether the effect persists as the activated/total ratio and model size change, directly addressing the DynMoE/OLMoE motivation. Together these form a falsifiable test: a real mechanism should show a token-efficiency gap that the ablation partially closes, that the baselines do not reproduce, and that is accompanied by measurable positional-gradient escape in sparse shallow layers.

### Expected outcome and causal chain

**vs. Standard Poisson-kernel initialization** — On a case where a shallow layer has sparse routing and its experts stop updating early, the baseline produces stalled shallow-expert gradients because its window geometry is fixed independently of the router's sparsity ratio. Our method instead sharpens local lookback on low-frequency heads in sparse layers because it conditions the Poisson bias on $s_{\text{eff},\ell}$, so we expect a noticeable token-efficiency gap concentrated in early layers and vanishing as depth increases. We further expect the measured positional-gradient norm $g_{l,h}$ at initialization to be higher in sparse shallow layers under SC-PK than under the fixed baseline, and to correlate monotonically with $s_{\text{eff},\ell}$; if it does not, the load-bearing assumption is falsified.

**vs. Local-convolution attention initialization** — On a case where a sparse shallow layer needs both local gradient signal and global context, the baseline produces a uniform local receptive field that starves long-range attention because it applies the same window across all heads. Our method instead spreads heads across the frequency hierarchy via $\tau_h$, because it maps sparsity to a local-to-global spread, so we expect parity on local-heavy subsets but a clear gap on long-context validation slices. We also expect realized attention entropy to track nominal $W_h$ more closely under SC-PK than under the uniform local baseline.

**vs. Auxiliary-loss MoE baseline** — On a case where routing collapses early and the load EMA is degenerate, the baseline produces balanced loads but still-weak shallow-expert learning because balancing does not change attention geometry. Our method instead uses the load-corrected $s_{\text{eff},\ell}$ to adapt windows, because it treats router load as an initialization input, so we expect a gap that persists even when load balance is matched, indicating the gain is not from balancing alone. Because the load-EMA term is self-defeating under early routing collapse (load $\to 1$ shrinks $s_{\text{eff}} \to 0$), we expect the raw-$s_\ell$ fallback ablation to match or beat the load-EMA variant in collapse-heavy regimes, and we report both.

### What would falsify this idea

If the token-efficiency gain is uniform across all layers and sparsity regimes rather than concentrated in sparse shallow layers where the predicted zero-gradient saddle point occurs, the central claim that per-layer sparsity conditioning drives the effect would be wrong. Likewise, if the ablation without load-EMA correction matches SC-PK, or if the measured positional-gradient diagnostic $g_{l,h}$ does not vary monotonically with $s_{\text{eff},\ell}$, the effective-sparsity mechanism is not doing the work and the load-bearing sufficiency assumption is falsified.

## References

1. Poisson-Kernel Attention Initialization for Sparse MoE Pretraining
