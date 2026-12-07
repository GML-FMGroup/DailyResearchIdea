# Encoder-Invariant Distribution Corridor Calibration for Diffusion Rollout Matching

## Motivation

Data-space post-training methods such as DaRo supervise rollout states by matching token-feature distributions through a single frozen visual encoder, so the resulting scalar energy distance is not identifiable: distinct noised target distributions can collapse to the same distance, and corridor width has no encoder-independent meaning. This is a meta-level problem across the fine-tuning literature — SaRA optimizes parameter-space sparse weights, ALTER co-optimizes pruning and routing, and DaRo optimizes data-space rollout matching — but all of them embed an uncalibrated, representation-dependent comparison inside the training objective, so their supervision signals are not comparable across representation choices. The root cause is that the distributional discrepancy is defined relative to one fixed feature map rather than to a family of test functions that is rich enough to separate distributions.

## Key Insight

Replacing the single-encoder energy distance with a characteristic-kernel maximum mean discrepancy whose kernel is estimated from an ensemble of independently trained encoders yields a discrepancy that separates distributions up to the sample size, so the rollout-state family becomes identifiable up to that IPM regardless of which encoder is used, and the corridor width can be calibrated by a bootstrap quantile that is itself invariant to the encoder ensemble.

## Method

**What it is.** We introduce **EIC-DaRo** (Encoder-Invariant Corridor DaRo), a drop-in replacement for DaRo's per-step supervision. Inputs: student rollout states at each sampling step, target images noised to the same level, and an ensemble of K frozen visual encoders plus one raw-latent RBF kernel. Outputs: per-step scalar losses whose minimizer identifies the target rollout-state distribution up to a characteristic-kernel MMD, plus a calibrated corridor width τ* used as the acceptance band for the per-step loss.

**Load-bearing assumption (stated explicitly).** The mixture kernel is characteristic on the support of the compared rollout-state and noised-target measures, so MMD_mix² = 0 iff the two distributions coincide. Because K encoders trained on overlapping web-scale corpora may share a feature span and be blind to directions orthogonal to it, we do not assume characteristicness of the encoder ensemble alone: we include a raw-latent RBF kernel (characteristic on the data manifold by construction) in the mixture, and we run a held-out two-sample power diagnostic that gates whether the encoder components are admissible. If the diagnostic fails, the mixture falls back to the raw-latent kernel only.

**How it works.**

```pseudocode
# Phase 0: characteristicness diagnostic (once, before fine-tuning)
# Construct synthetic pairs differing along encoder-null directions:
#   for each held-out target image x, add a high-frequency texture perturbation
#   delta with near-zero projection onto every phi_k's feature subspace
#   (project delta onto span{phi_k} and subtract; retain residual).
# Two-sample power test: for each encoder phi_k alone and for the mixture,
#   compute MMD^2 between {phi(x)} and {phi(x+delta)} on n=512 pairs.
# Admissibility rule: encoder component k is admitted iff its single-encoder
#   MMD^2 exceeds the 95th percentile of a permutation null (1000 permutations)
#   on these pairs. If no encoder is admitted, use raw-latent kernel only.

# Phase 1: ensemble kernel construction (once, before fine-tuning)
encoders = [phi_1, ..., phi_K]           # K=3 (ablate K in {1,2,3,5}), independently pretrained, frozen
for each admitted encoder phi_k:
    collect token features on a held-out reference set R (n=2048 images)
    fit a Gaussian kernel bandwidth sigma_k by median heuristic
raw-latent kernel: RBF on flattened latent z with bandwidth sigma_0 by median heuristic
kernel_mixture(z, z') = w_0 * exp(-||z-z'||^2/(2 sigma_0^2))
                      + (1-w_0)/K * sum_k exp(-||phi_k(z)-phi_k(z')||^2/(2 sigma_k^2))
                      # w_0 = 0.5 fixed; if diagnostic admits no encoder, w_0 = 1.0

# Phase 2: two-sample permutation corridor calibration (once per target dataset)
# Pool student rollout states and noised target states at each step level t.
for b in 1..B (B=200 permutation resamples):
    pool = rollout_states(student_0, T, t) ∪ noised_targets(T, t)
    permute pool labels, split into two equal-size groups
    compute MMD_mix^2 between the two permuted groups
    record D_b(t)
tau_star(t) = quantile_{0.95}( {D_b(t)}_b )    # distribution-free 95% band under exchangeability

# Phase 3: per-step fine-tuning with identifiability regularizer
for each training iteration:
    sample target batch T, run student rollout to get states s_t
    for each step t that produced a state:
        L_match(t) = MMD_mix^2( feats(s_t), feats(noise(T,t)) )
        L_id(t)    = max(0, L_match(t) - tau_star(t))^2      # corridor hinge
        L_step(t)  = L_match(t) + lambda * L_id(t)           # lambda = 1.0
        update only parameters of step t with grad L_step(t)
```

**Why this design.** We chose a *mixture of characteristic kernels over an encoder ensemble plus a raw-latent RBF kernel* rather than DaRo's single-encoder energy distance because a single feature map cannot separate distributions that differ only in directions the encoder discards, and the raw-latent component guarantees separation along those directions by construction; we accept the cost of K forward passes per step (≈(K+1)× feature-extraction cost, but no extra backprop because encoders are frozen). We chose a *two-sample permutation quantile* for τ* rather than a fixed hyperparameter or a target-only bootstrap because the corridor width must track the sampling variability of the MMD estimator under the null that rollout and target states are exchangeable, and the permutation null does not assume the student-rollout statistic shares the target-only resample variance; we accept the cost of a one-off B=200 calibration pass. We chose a *hinge regularizer* on the per-step loss rather than a global penalty because the corridor is defined per timestep and a global penalty would let easy steps mask hard ones, accepting the cost of storing τ*(t) for every t. We commit to the Gaussian kernel with median-heuristic bandwidth rather than a learned critic because a learned Wasserstein-1 critic reintroduces an encoder-dependent training objective — exactly the failure mode we are removing. An expert would not describe EIC-DaRo as 'DaRo with a different distance': DaRo's energy distance is a *specific* two-sample statistic tied to one encoder, whereas EIC-DaRo defines a *kernel family* whose characteristic property is what supplies identifiability, and the permutation band is what makes the corridor width encoder-invariant rather than tuned.

**Why it measures what we claim.** The mixture MMD² measures *distributional separation of rollout states from noised targets* because a characteristic kernel makes MMD zero iff the two distributions coincide (Gretton et al.), and the raw-latent RBF component is characteristic on the data manifold by construction, so the mixture separates distributions the encoders discard; this assumption fails when the raw-latent component is down-weighted or the diagnostic admits no encoder and w_0 is set to 1.0 but the latent representation itself is degenerate (e.g., collapsed VAE latents), in which case MMD reflects only separation in the latent subspace and the corridor can admit spurious matches. The permutation quantile τ*(t) measures *calibrated corridor width* because the permutation distribution of MMD² under label exchangeability approximates the null sampling distribution of the statistic for the pooled rollout and target states; this assumption fails when rollout states are temporally correlated across steps or batch-correlated, in which case the permutation null under-covers and the hinge regularizer over-constrains. The hinge term λ·max(0, L−τ*)² measures *identifiability pressure above the noise floor* because it is zero exactly when the per-step discrepancy is within the calibrated band, so gradients only act on steps whose rollout distribution is genuinely outside the target's sampling variability; this assumption fails when the student starts far from the target (early training), in which case the hinge is active for all steps and behaves like plain MMD until the corridor is approached.

## Contribution

["EIC-DaRo: an encoder-invariant per-step supervision layer for data-space diffusion fine-tuning that replaces DaRo's single-encoder energy distance with a characteristic-kernel MMD over an encoder ensemble, together with a bootstrap-calibrated per-timestep corridor width.", 'A calibration procedure that makes the corridor width a distribution-free function of the target data rather than a tuned hyperparameter, so the same τ*(t) transfers across encoder choices and student architectures.', "An empirical study of encoder sensitivity in rollout-matching fine-tuning, quantifying how much DaRo's reported gains depend on the choice of frozen visual encoder."]

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Target-distribution image sets (Qwen-Image, Z-Image, HunyuanImage-3.0 domains) | Matches DaRo baselines and exposes distribution shift. |
| Primary metric | Image quality + sample diversity (recall) on target-aligned prompts | Detects corridor over-constraint and mode collapse. |
| Baseline | DaRo (single-encoder energy distance) | Tests whether encoder invariance adds value. |
| Baseline | Teacher-based post-training | Tests against distribution-locking supervision. |
| Baseline | Reward-based post-training | Tests against reward-overfit supervision. |
| Ablation-of-ours | EIC-DaRo with fixed τ, no permutation band | Isolates corridor-calibration contribution. |
| Ablation-of-ours | EIC-DaRo with raw-latent kernel only (w_0=1.0) | Tests whether encoder ensemble adds value beyond characteristic raw kernel. |
| Ablation-of-ours | EIC-DaRo with K=1,2,3,5 encoders | Tests sensitivity to ensemble size. |
| Diagnostic | Encoder-blind synthetic shift: high-frequency texture perturbation with near-zero projection onto each phi_k | Directly tests kernel-family separation vs single-encoder floor. |

### Why this setup validates the claim

The central claim is that a mixture of characteristic kernels over an encoder ensemble plus a raw-latent RBF kernel, combined with a permutation-calibrated per-step corridor, yields supervision whose minimizer is the target rollout distribution and whose width is encoder-invariant rather than tuned. DaRo (single-encoder energy distance) is the direct sub-claim test: if our ensemble kernel genuinely recovers directions one encoder discards, our gain should be concentrated where single-encoder features are blind, not uniform. The raw-latent-only ablation is the decisive control for the characteristicness repair: it holds the corridor calibration fixed and removes only the encoder components, so any remaining gap isolates the encoder-ensemble contribution from the raw-kernel guarantee. The teacher-based and reward-based baselines test that our supervision does not inherit their distribution-locking or reward-overfitting failure modes, since our signal comes only from target images. The fixed-τ ablation is the decisive control for the corridor-calibration claim: it holds the kernel fixed and removes only the permutation band, so any remaining gap isolates the corridor-calibration claim from the kernel-family claim. The encoder-blind synthetic shift diagnostic directly tests whether the mixture separates distributions that each individual encoder maps to near-identical features, establishing the mechanism is not just 'more encoders = more features'. Diversity/recall on target-aligned prompts is the right primary metric because the predicted failure of a mis-calibrated corridor is over-constraint manifesting as mode collapse, which quality scores alone would not surface.

### Expected outcome and causal chain

**vs. DaRo (single-encoder energy distance)** — On a case where target and rollout states differ mainly along a direction the single frozen encoder discards (e.g., a fine texture or color-statistic shift the encoder compresses away), DaRo's energy distance stays near its floor while the true distributions are still separated, so its gradients fade and the model under-fits that shift. Our mixture kernel retains that direction through the raw-latent component and at least one admitted ensemble member, so the discrepancy stays informative and updates continue. We expect a noticeable quality/shift gap on encoder-blind subsets but rough parity on subsets where the single encoder already separates well.

**vs. Teacher-based post-training** — On a case where the teacher's own output distribution is biased away from the target data (teacher scores carry its idiosyncrasies), teacher-based post-training pulls the student toward the teacher rather than the data, producing plausible but distribution-shifted samples. Our method uses only target images noised to each level, so its minimizer is the target rollout distribution, not the teacher. We expect our output distribution to sit closer to target data with higher recall, while teacher-based training shows a persistent offset that does not shrink with more steps.

**vs. Reward-based post-training** — On a case where the reward model is exploitable (a narrow stylistic cue scores high), reward-based post-training over-optimizes that cue and collapses diversity, generating homogeneous high-reward samples. Our per-step corridor hinge is zero once each step is within its calibrated band, so it stops pushing and does not chase a proxy objective, preserving mode coverage. We expect comparable or better quality but markedly higher sample diversity than reward-based training, especially on prompts where the reward cue is absent.

**vs. EIC-DaRo with fixed τ** — On a case where the MMD estimator's own sampling variability differs across timesteps (high-noise steps noisier), a fixed corridor width is too tight at noisy steps and too loose at clean ones, over-constraining some steps and under-regularizing others. The permutation band tracks that per-step variability, so the hinge activates only where discrepancy exceeds genuine sampling noise. We expect the fixed-τ ablation to show localized degradation at high-variance timesteps that the calibrated version removes, with parity elsewhere.

**vs. EIC-DaRo with raw-latent kernel only (w_0=1.0)** — On a case where the raw-latent RBF kernel is characteristic but the encoder ensemble provides complementary separation along semantic directions, the raw-only variant may under-separate distributions that differ mainly in high-level content while the full mixture separates them. We expect the full mixture to outperform raw-only on semantic-shift subsets, with parity on low-level texture shifts where the raw kernel already separates well.

**vs. EIC-DaRo with K=1,2,3,5 encoders** — If the encoder ensemble contributes beyond the raw-latent kernel, performance should improve monotonically with K up to a saturation point (likely K=3), after which additional encoders add cost without separation gain. We expect K=3 to be near-optimal, with K=1 showing a measurable gap on encoder-blind subsets and K=5 showing no significant gain over K=3.

### What would falsify this idea

If EIC-DaRo's improvement over DaRo is uniform across all subsets rather than concentrated where the single encoder is demonstrably blind, the encoder-invariance claim is unsupported and the gain is attributable to something other than the kernel family. Likewise, if removing the permutation band (fixed τ) leaves results unchanged, the corridor-calibration mechanism is not doing the work we claim; and if the raw-latent-only ablation matches the full mixture on all subsets, the encoder-ensemble contribution is not established.

## References

1. The True Teacher Is Data: Matching Diffusion Rollouts to Data Distributions
