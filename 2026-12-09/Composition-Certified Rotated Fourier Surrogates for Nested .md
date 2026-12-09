# Composition-Certified Rotated Fourier Surrogates for Nested Pruning and Mixed-Precision Quantization

## Motivation

RFS, GETA, PARQ, and GMPQ-TE each analyze their quantization operator (or pruning/bit-width operator) in isolation: RFS certifies well-conditioned gradients for a standalone quantizer, GETA guarantees layer-wise bit constraints for joint pruning+QAT, and GMPQ-TE derives a per-layer bit assignment from topological entropy, but none states how the surrogate's conditioning survives when the quantizer is nested inside a pruning mask and a bit-width switch. The structural root cause is that each operator changes the effective Jacobian of the composed forward map, and a surrogate certified only against the identity-mapped STE derivative has no rule for whether its conditioning bound composes across these Jacobian multiplications. A practitioner stacking RFS inside GETA's QADG with GMPQ-TE bit assignments therefore has no basis to expect the standalone guarantee to hold.

## Key Insight

The RFS surrogate's well-conditioning is preserved under pruning-mask and bit-width composition because both operators act as diagonal scalings of the quantizer Jacobian, so the composed estimator's conditioning number is bounded by the product of per-operator condition numbers rather than by an unanalyzed interaction.

## Method

**What it is.** We introduce CRC-RFS (Composition-Certified Rotated Fourier Surrogate), a training procedure that takes a base network, a pruning mask schedule from a GETA-style quantization-aware dependency graph (QADG), and a per-layer bit-width vector from a GMPQ-TE-style topological-entropy assignment, and produces quantized weights whose gradient estimator is certified well-conditioned at every composition step. Its outputs are the trained weights and a per-layer composition-conditioning scalar that flags when the certification assumption is violated.

**How it works.**

```pseudocode
Input: network f_theta, QADG mask schedule {m_l}, TE bit-widths {b_l}, RFS surrogate S, epochs T
Output: trained theta, per-layer conditioning scalars {kappa_l}

1. For each layer l, build composed forward operator:
     F_l(x) = m_l * Q_{b_l}(x)            # Q_{b_l} = b_l-bit quantizer, m_l in {0,1}
   and record the diagonal Jacobian factors:
     J_l = diag(m_l) * diag(dQ_{b_l}/dx)

2. Initialize RFS surrogate S_l with rotation angle theta_l = pi/4 (default),
   frequency omega_l = 1/scale_l where scale_l = max|x_l| over a calibration minibatch of 512 examples.

3. Estimate per-layer composition condition number:
     kappa_l = cond(S_l) * (1 if m_l==1 else 0) * (2^{b_l-1} / 2^{b_l})^{-1}
   using the analytic bound from the diagonal-scaling argument.
   If kappa_l > kappa_max (default 1e3), mark layer l as UNSTABLE.

4. For each epoch t in 1..T:
     a. Forward pass with composed F_l for all layers.
     b. Backward pass: use S_l as gradient estimator at layer l;
        multiply by mask m_l and scale by 2^{-b_l} (bit-width normalization).
     c. If any layer UNSTABLE, apply surrogate damping: theta_l <- theta_l * 0.9,
        omega_l <- omega_l * 0.95 (reduces surrogate frequency, tightens conditioning).
     d. Update theta via Adam (lr=1e-4, weight_decay=1e-5).

5. Return theta and {kappa_l}.
```

**Why this design.** We chose to model pruning masks and bit-width switches as diagonal scalings of the quantizer Jacobian rather than as separate operators composed in sequence, because the diagonal structure is what makes the composition-conditioning bound multiplicative and therefore checkable per layer; the cost is that this assumption fails for non-diagonal pruning patterns (e.g., structured channel pruning that mixes activations across channels), which we handle by falling back to a per-block condition estimate. We chose to use RFS's rotated Fourier surrogate with a fixed default rotation angle rather than re-deriving a new surrogate per composition, because RFS already certifies standalone well-conditioning (E1) and re-derivation would discard that guarantee; the cost is that the surrogate must be damped when the composition bound is violated, which slows convergence on unstable layers. We chose a per-layer conditioning scalar with an explicit threshold rather than a global certificate, because GETA's QADG produces layer-wise masks and GMPQ-TE produces layer-wise bit-widths (E6, E7), so a global certificate would hide the layers that actually break the bound; the cost is that the threshold kappa_max is a hyperparameter that must be tuned per architecture. A domain expert would not describe this as 'RFS + GETA + GMPQ-TE' because the contribution is the composition-conditioning rule itself — the per-layer kappa_l and the damping schedule — which none of those three methods contains; each analyzes its operator in isolation and has no mechanism for detecting when the composition breaks the standalone guarantee.

**Why it measures what we claim.** The per-layer conditioning scalar kappa_l measures the composition-conditioning of the RFS estimator under pruning and bit-width nesting because the diagonal-scaling assumption makes the composed Jacobian a product of diagonal factors, so the condition number of the product equals the product of condition numbers; this assumption fails when the pruning mask is non-diagonal (structured pruning that mixes channels), in which case kappa_l reflects only the diagonal approximation and may underestimate the true composition conditioning. The surrogate damping schedule (theta_l, omega_l decay) measures the stability margin of the RFS surrogate because reducing frequency tightens the surrogate's Lipschitz constant relative to the quantizer step, making the estimator's conditioning bound easier to satisfy; this assumption fails when the quantizer step itself changes across bit-widths (which it does by construction), in which case the damping reflects a conservative over-estimate of the needed margin rather than the exact requirement. The UNSTABLE flag measures whether the standalone RFS guarantee survives composition because the threshold kappa_max is set from the standalone RFS conditioning bound (E1) scaled by the worst-case bit-width ratio; this assumption fails when the bit-width assignment from GMPQ-TE produces ratios outside the calibrated range, in which case the flag reflects a distribution shift in bit-widths rather than a genuine conditioning failure.

## Contribution

(1) A composition-conditioning rule for the RFS gradient estimator that expresses the composed pruning-mask and bit-width Jacobian as a product of diagonal scalings and yields a per-layer conditioning scalar with an explicit damping fallback. (2) A training procedure, CRC-RFS, that integrates this rule into a GETA-style QADG mask schedule and a GMPQ-TE-style bit-width assignment, with a concrete instability-detection and surrogate-damping mechanism. (3) An empirical design finding on when the standalone RFS well-conditioning survives composition and which pruning patterns (diagonal vs. structured) break the diagonal-scaling assumption.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | ImageNet with CIFAR-10 policy transfer | Tests generalization across scale, matches GMPQ-TE claim |
| Primary metric | Quantized top-1 accuracy vs. bit-width budget | Directly reflects conditioning-induced quality loss |
| Baseline | Standalone RFS + fixed uniform bit-widths | Isolates composition rule from surrogate alone |
| Baseline | GETA joint pruning-quantization | Tests whether diagonal-scaling certificate beats joint co-optimization |
| Baseline | GMPQ-TE bit-widths + STE gradients | Tests whether TE assignment needs RFS conditioning |
| Ablation-of-ours | CRC-RFS without damping schedule | Isolates the damping rule from the kappa_l flag |

### Why this setup validates the claim

The central claim is that composition of pruning masks and bit-width nesting can break RFS's standalone well-conditioning guarantee, and that a per-layer conditioning scalar plus damping recovers it. Each baseline removes exactly one ingredient of that claim. Standalone RFS with uniform bit-widths tests whether composition is even a problem: if RFS already matches CRC-RFS there, the composition rule adds nothing. GETA tests whether an existing joint co-optimizer already implicitly handles the composition, which would make our certificate redundant. GMPQ-TE with STE tests whether the specific RFS estimator matters under TE-assigned bit-widths or whether any gradient estimator suffices. The no-damping ablation isolates whether the kappa_l flag and damping schedule — not just the flag — drive any gain. Top-1 accuracy at matched bit-width budget is the right metric because the predicted effect is a quality loss concentrated in layers where the composition bound is violated; a metric that averages over all layers would dilute exactly the signal we predict.

### Expected outcome and causal chain

**vs. Standalone RFS + uniform bit-widths** — On a network where uniform bit-widths keep every layer's composition bound satisfied, standalone RFS produces accuracy near CRC-RFS because the standalone guarantee holds trivially. Our method instead also reports all layers as STABLE and applies no damping, so the two should be near-parity on this subset. We expect a noticeable gap only on the mixed-precision subset where bit-width ratios exceed the calibrated range, with parity on the uniform subset — a gap concentrated where the predicted failure mode lives, not spread uniformly.

**vs. GETA joint pruning-quantization** — On a case where structured channel pruning introduces non-diagonal mask interactions, GETA's joint co-optimizer produces a compressed model whose accuracy degrades because it has no per-layer signal identifying which layers' gradient estimation broke under composition. Our method instead flags those layers via kappa_l and damps their surrogate frequency, tightening the Lipschitz constant relative to the quantizer step, so we expect a gap concentrated on the structured-pruning subset with parity on unstructured masks where the diagonal assumption holds.

**vs. GMPQ-TE bit-widths + STE** — On a case where TE assigns extreme bit-width ratios across adjacent layers, STE produces biased gradients because the identity-mapped derivative discards the quantizer structure that the ratio amplifies. Our method instead uses the RFS surrogate scaled by 2^{-b_l}, preserving quantizer structure, so we expect a larger accuracy gap on layers with high bit-width ratio and near-parity on layers with uniform bit-widths — the gap should track the kappa_l ranking.

### What would falsify this idea

If CRC-RFS's accuracy gain over the strongest baseline is uniform across all layers rather than concentrated on the layers our kappa_l flags as UNSTABLE, the composition-conditioning mechanism is not the cause of any improvement and the central claim is wrong. Equally falsifying: if the no-damping ablation matches full CRC-RFS, the damping schedule is inert and the certificate alone carries no benefit.

## References

1. Quantization Everywhere with Rotated Fourier Surrogate
