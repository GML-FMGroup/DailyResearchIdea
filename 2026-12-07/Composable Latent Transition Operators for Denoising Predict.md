# Composable Latent Transition Operators for Denoising Predictive Coding World Models

## Motivation

End-to-end stochastic world models such as DPC (Denoising Predictive Coding) learn a monolithic latent transition kernel by denoising future latents from past ones, but the denoising objective imposes no closure rule ensuring that latent transitions composed across sub-trajectories or novel action concatenations remain consistent with the learned kernel. This is a structural gap in the training signal itself, not a data-scarcity issue: because the transition is represented as one unconstrained mapping from (past latents, action) to future latents, nothing forces the composition of two valid transitions to itself be a valid transition, so the model can fit observed joint action sequences while silently violating consistency under recombination. The same absence of compositional closure recurs across programmatic world models like PoE-World, which composes programmatic experts but does not enforce that their product remains a consistent transition operator under chained execution.

## Key Insight

Enforcing an operator-composition closure rule on the latent transition kernel turns the denoising-trained dynamics into a semigroup over latent sub-states, so that consistency under action concatenation and sub-trajectory recombination becomes a checkable algebraic property of the learned operators rather than an emergent hope of the denoising loss.

## Method

**What it is.** We introduce CLOVER (Compositional Latent Operator World model with Enforced Recombination), an extension of DPC in which the latent transition kernel is factorized into a set of action-conditioned composable operators acting on latent sub-states, trained with the original denoising predictive-coding loss plus a closure-consistency loss that penalizes disagreement between (a) the operator composed over a chained action sequence and (b) the operator applied to the concatenated sequence's latent rollout. Inputs: past latent sub-state partition $z_{<t} = (z^1_{<t}, \dots, z^K_{<t})$, action sequence $a_{t:t+H}$, denoising noise $\epsilon$. Outputs: predicted future latents $\hat{z}_{t:t+H}$ and a per-operator consistency residual.

**Load-bearing assumption (stated explicitly).** CLOVER assumes the learned soft partition of the latent into $K$ sub-states is exact enough that each sub-state's dynamics are action-conditioned and self-contained, so that the per-sub-state operators $O_\theta^k(a)$ commute with action concatenation and the closure residual $\|z_b - z_c\|^2/\|z_c\|^2$ measures compositional error rather than cross-sub-state coupling error. This assumption fails when the partition head assigns a latent dimension to a sub-state whose dynamics depend on another sub-state (cross-sub-state coupling), in which case the residual reflects partition error rather than closure violation. We do not claim the assumption holds; we make it explicit and add a diagnostic (Phase 5) that regresses the closure residual against a held-out measure of partition quality so the two error sources are separable.

**How it works.**

```pseudocode
# Phase 1: operator factorization
partition latent z into K sub-states via a learned soft partition head P_phi (K=8 by default)
# P_phi: linear layer (latent_dim -> K*latent_dim) + softmax over K, temperature 1.0
for each sub-state k and action a:
    operator O_theta^k(a) : z^k -> z^k   # residual MLP, 2 layers, width 256, GeLU

# Phase 2: denoising predictive-coding step (inherited from DPC)
z_hat_{t+1} = Concat_k O_theta^k(a_t)(z^k_t) + sigma * eps   # eps ~ N(0, I), sigma=0.1
denoise_loss = || D_psi(z_hat_{t+1}) - sg(z_{t+1}) ||^2   # D_psi denoiser, sg = stop-grad

# Phase 3: closure-consistency loss (new)
for each sampled pair of sub-trajectories (tau_1, tau_2) with actions a_1, a_2:
    z_a = rollout( O_theta(a_1), z_start )
    z_b = rollout( O_theta(a_2), z_a )
    z_c = rollout( O_theta(concat(a_1, a_2)), z_start )
    closure_loss = || z_b - z_c ||^2 / max(|| z_c ||^2, 1e-3)   # relative, scale-invariant

# Phase 4: recombination loss (new)
for each recomposed action sequence a_recomb (swap sub-segments between two trajectories):
    z_r = rollout( O_theta(a_recomb), z_start )
    z_ref = denoise( D_psi, z_r )
    recomb_loss = || z_r - z_ref ||^2

total_loss = denoise_loss + lambda_c * closure_loss + lambda_r * recomb_loss
# lambda_c = 0.5, lambda_r = 0.2, tuned on held-out driving split

# Phase 5: partition-quality diagnostic (new, evaluation only, no gradient)
# For each held-out batch, compute:
#   partition_quality = 1 - (mean over k of within-cluster variance of z^k) / (total variance of z)
#   closure_residual = closure_loss on the same batch
# Fit a linear regression closure_residual ~ partition_quality across 512 held-out batches.
# Report R^2 and slope; a slope near zero indicates closure residual is not dominated by partition error.
```

**Why this design.** We chose an explicit operator factorization over a monolithic transition because the closure rule is only meaningful if transitions have algebraic structure to compose — a monolithic MLP has no notion of applying one transition after another except through repeated forward passes, and the denoising loss never sees the composition. We chose a relative (scale-invariant) closure residual over an absolute L2 residual because latent magnitudes drift across horizons, and an absolute penalty would be dominated by long-horizon scale rather than by compositional error; the cost is that near-zero latents make the relative residual noisy, which we mitigate by clamping the denominator at 1e-3. We chose to sample sub-trajectory pairs from the same episode rather than across episodes because cross-episode recombination introduces distribution shift that the denoiser cannot adjudicate; the cost is that closure is only enforced within-episode, leaving cross-episode composition as an open case. A domain expert would not describe this as "DPC plus a consistency regularizer" in the style of a generic auxiliary loss (e.g., a cycle-consistency term): the closure residual is defined on the operator semigroup, not on the denoiser's output, and it is the operator algebra — not the denoiser — that is being constrained, which is what makes recombination a well-posed test rather than a data-augmentation heuristic.

**Why it measures what we claim.** The closure residual $\|z_b - z_c\|^2 / \|z_c\|^2$ measures compositional consistency of the latent transition kernel because we assume the operator factorization is exact — that is, that the true environment dynamics restricted to the learned sub-state partition commute with concatenation of actions; this assumption fails when the partition head assigns a latent dimension to a sub-state whose dynamics depend on another sub-state (cross-sub-state coupling), in which case the residual reflects partition error rather than closure violation. The recombination residual $\|z_r - z_{ref}\|^2$ measures generalization to novel action sequences because we assume the denoiser $D_\psi$ is a calibrated judge of latent plausibility on off-distribution rollouts; this assumption fails when the denoiser has memorized training trajectories and assigns low residual to implausible recombinations, in which case the metric reflects denoiser overfitting rather than true compositional generalization. The denoising loss itself measures fit to observed joint sequences under the assumption that the stop-gradient target is an unbiased estimate of the next latent; this fails under stochasticity of the environment, in which case it reflects variance of the target rather than model error. The partition-quality diagnostic (Phase 5) measures the separability of the closure residual from partition error because we assume a linear relationship between the two; this assumption fails when the relationship is nonlinear, in which case the diagnostic reflects only first-order confounding rather than the full partition-error contribution.

## Contribution

['A compositional operator factorization of the DPC latent transition kernel with an explicit semigroup closure loss and a sub-trajectory recombination loss, yielding a world model whose dynamics are constrained to be consistent under action concatenation.', 'A design principle: closure consistency must be enforced on the operator algebra rather than on the denoiser output, because denoiser-based consistency conflates compositional error with denoiser overfitting.', 'A recombination benchmark protocol that constructs novel action sequences by swapping sub-segments between held-out trajectories, providing a controlled test of compositional generalization for latent world models.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | Real-world driving (DPC benchmark), reduced to 500 hours with documented power analysis | Matches the base model's validated regime; reduced scope makes the recomposed-sequence effect size detectable within compute budget |
| Primary metric | Long-horizon latent rollout error under recomposed action sequences | Directly probes compositional generalization |
| Baseline | DPC (monolithic transition) | Tests whether factorization itself buys closure |
| Baseline | DPC + generic cycle-consistency auxiliary loss | Tests whether operator-algebra placement matters |
| Baseline | Frozen-representation deterministic predictor | Tests against the base paper's weakest reference |
| Ablation-of-ours | CLOVER without closure loss (recombination loss only) | Isolates the closure term's contribution |
| Diagnostic | Closure residual of unmodified DPC on held-out recomposed sequences | Grounds the motivating gap: if DPC already exhibits low closure residual, the premise collapses |
| Diagnostic | Denoiser-calibration check: residual on known-implausible recombinations | Tests assumption A that $D_\psi$ is a calibrated plausibility judge |
| Diagnostic | Partition-quality regression (Phase 5) | Separates partition error from closure violation |

### Why this setup validates the claim

The central claim is that enforcing closure on the operator semigroup — rather than on the denoiser's output — is what makes recombination a well-posed test of compositional generalization. The dataset choice (real-world driving, the same regime where DPC was validated) holds the base architecture fixed, so any gain is attributable to the operator factorization and closure term rather than to a domain shift in the base model's favor. The primary metric — long-horizon latent rollout error on action sequences that were never observed jointly — is the right detector because it is exactly the quantity that a monolithic transition has no mechanism to constrain: repeated forward passes of a monolithic MLP through a chained sequence accumulate error with no pressure toward agreement with the concatenated-sequence rollout. The DPC baseline tests the sub-claim that factorization alone is insufficient; the generic cycle-consistency baseline tests the sub-claim that placement of the consistency penalty on the operator algebra (not the denoiser output) is what matters, since that baseline has the same auxiliary-loss budget but the wrong locus; the frozen-representation baseline anchors against the base paper's own weakest reference. The ablation without closure isolates whether the closure term — not merely the recombination term — is doing the compositional work. The unmodified-DPC closure-residual diagnostic grounds the motivating gap: if DPC already exhibits low closure residual on recomposed sequences, the premise that the denoising objective imposes no closure rule is empirically false. The denoiser-calibration diagnostic tests assumption A directly by measuring whether $D_\psi$ assigns high residual to known-implausible recombinations. The partition-quality regression separates partition error from closure violation, addressing the load-bearing assumption that the soft partition is exact enough. Together these form a falsifiable test: if factorization plus closure is the mechanism, gains must concentrate on recomposed-sequence subsets and vanish on in-distribution sequences.

### Expected outcome and causal chain

**vs. DPC (monolithic transition)** — On a case where a long action sequence is chained from two sub-segments seen only separately in training, the baseline produces a latent rollout that drifts from the true concatenated-sequence dynamics because its monolithic MLP has no algebraic notion of composing one transition after another — the denoising loss never sees the composition, so repeated forward passes accumulate unconstrained error. Our method instead applies factorized operators whose chained composition is explicitly penalized to agree with the concatenated-sequence rollout via the closure loss, so we expect a noticeable gap on recomposed long-horizon subsets with near-parity on short in-distribution sequences. The unmodified-DPC closure-residual diagnostic is expected to show high residual on recomposed sequences, grounding the gap.

**vs. DPC + generic cycle-consistency auxiliary loss** — On a case where the denoiser has partially memorized training trajectories, the baseline produces low cycle residual even for implausible recombinations because its consistency penalty is defined on the denoiser's output, which is exactly the overfit judge being tested. Our method instead constrains the operator algebra directly, so the closure residual reflects compositional error independent of denoiser calibration; we expect our gain to be concentrated where the denoiser is weakest (off-distribution recombinations) rather than uniform across all subsets. The denoiser-calibration diagnostic is expected to show that the generic cycle-consistency baseline assigns low residual to known-implausible recombinations, confirming the overfit-judge failure mode.

**vs. Frozen-representation deterministic predictor** — On a case where perceptual detail buries high-level structure, the baseline produces a deterministic latent rollout that cannot represent the stochasticity of the environment and inherits frozen features misaligned with the dynamics, because its representation was fixed before dynamics learning. Our method instead learns the representation end-to-end through denoising predictive coding with stochastic latents and factorized operators, so we expect a large gap on stochastic long-horizon prediction and a smaller but nonzero gap on deterministic next-step reconstruction.

### What would falsify this idea

If the gain over DPC is uniform across in-distribution and recomposed-sequence subsets rather than concentrated on recomposed long-horizon sequences, or if CLOVER without the closure loss matches CLOVER with it, then the operator-algebra closure is not the mechanism and the central claim is wrong. A second falsifier: if the generic cycle-consistency baseline matches CLOVER on off-distribution recombinations, then placement of the penalty on the operator semigroup rather than the denoiser output is not what matters. A third falsifier: if the unmodified-DPC closure-residual diagnostic shows low residual on recomposed sequences, the motivating gap is empirically false; if the partition-quality regression shows a slope near zero, the closure residual is not dominated by partition error and the load-bearing assumption is supported.

## References

1. Denoising Predictive Coding: End-to-End Generative World Models
