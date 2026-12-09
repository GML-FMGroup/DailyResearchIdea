# Composition-Certified Fourier Surrogates for Nested Quantization Operators

## Motivation

Gradient estimators for quantized networks are validated only in isolation: RFS (arxiv:2612.00568) claims 'well-conditioned gradients' and 'favorable optimization properties' for a single quantizer, PARQ (icml:2025:9bf9266747af) interprets STE only in the asymptotic PAR limit, and GETA (arxiv:2502.16638) and GMPQ-TE (neurips:2025:9dfa249db27a) compose quantizers with pruning masks and per-layer bit-width switches without any statement about what happens to the backward-pass error under that composition. The structural root cause is that each estimator is specified as a pointwise derivative substitute, so when quantizers are nested inside masks and bit-width switches the surrogate is never checked against the composite discretization map that training actually differentiates through — the error can silently amplify with nesting depth while every individual estimator still looks well-conditioned.

## Key Insight

The backward-pass error of a Fourier surrogate is governed by the spacing of the composite discretization map, so a per-paradigm contraction certificate for a single quantizer composes into a certificate for nested quantizer-mask-bitwidth stacks exactly when the surrogate's spectral support is renormalized by the composite spacing — a property no isolated estimator definition can supply.

## Method

**What it is.** We introduce CCFS (Composition-Certified Fourier Surrogate), a gradient-estimator construction that takes a quantization program (a tree of quantizers, structured-pruning masks, and per-layer bit-width switches) plus the true discretization map and returns a surrogate derivative together with a scalar *contraction margin* ρ ≤ 1 that is checked, not assumed, at every training step.

**Load-bearing assumption (stated explicitly).** CCFS assumes that the backward-pass error of a Fourier surrogate under a nested quantizer-mask-bitwidth stack is governed by a single scalar composite spacing S(T) obtained by composing per-node spacings (with mask gaps and bit-width switches acting as spacing-widening operators), so that a per-edge union bound on normalized derivative deviation yields a valid, non-vacuous contraction certificate for the composite map. This assumption is load-bearing: if the composite map is not a staircase whose discontinuity spacing is a well-defined function of the tree, the certificate is vacuous. We therefore (i) derive S(T) explicitly for a two-level nest (Quant under Mask) from the true composite map, (ii) validate the predicted Fourier error bound against measured max deviation on 20 synthetic nested programs, and (iii) add a coverage diagnostic that flags when the probe-batch assumption fails.

**How it works.**

```pseudocode
INPUT: quantizer tree T (nodes = Quant(b), Mask(m), Switch(b)); activation range [a,b];
       Fourier order K=8; margin tolerance rho_max=0.98; probe batch size n=256;
       coverage threshold c_min=0.90; K-bump cap = 3

PHASE 1 - composite spacing extraction
  for each leaf node v in T:
      s_v = step_size(v)                      # b-level grid spacing (int or float paradigm)
      d_v = discontinuity_spacing(v)          # distance between quantization jumps
  for each internal node (Mask, Switch):
      s_v = max(s_child, mask_gap(m))         # pruning mask widens effective grid
  S(T) = compose_spacings(root)               # product-form composite spacing
  # Explicit derivation for two-level nest (Quant under Mask):
  #   Let q(x) = s * round(x/s) be the quantizer and M(x) = x * 1[|x| > tau] be the mask.
  #   The composite map C(x) = M(q(x)) is a staircase with jumps at x = (k+1/2)s for |x| > tau,
  #   and a zero region for |x| <= tau. The effective discontinuity spacing is
  #   S(T) = s * (1 + tau / s) = s + tau, i.e., the mask gap tau widens the grid by tau.
  #   For a Switch(b1 -> b2) at time t, S(T) becomes max(s1, s2) after the switch.

PHASE 2 - per-paradigm consistency condition
  fit Fourier surrogate f_hat with K harmonics of the TRUE quantizer on [a,b]
  rescale harmonics: omega_k <- omega_k * (2*pi / S(T))
  rho(T) = max over probe batch of |f_hat'(x) - g_true(x)| / (|g_true(x)| + eps)
  if rho(T) > rho_max: increase K by 2 and refit (at most 3 times)

PHASE 3 - composition rule
  for each nesting edge (parent p, child c):
      rho_edge = rho(c) + lip(p) * s_c / S(T)   # lip(p) = Lipschitz const of mask/switch
  rho_composite = 1 - prod over edges (1 - rho_edge)   # union-bound style composition
  if rho_composite > rho_max: flag node with largest rho_edge for K-bump in Phase 2

PHASE 4 - coverage diagnostic (flags when probe-batch assumption fails)
  compute activation mass within one grid spacing of a discontinuity:
      coverage = (1/n) * sum_i 1[ dist(x_i, nearest discontinuity) < s_v ]
  if coverage < c_min:
      log warning: rho reflects local rather than global consistency
      expand probe batch by sampling uniformly over [a,b] (up to n=512)

OUTPUT: surrogate derivative f_hat' for backward pass; rho_composite logged per step;
        coverage logged per step
```

**Why this design.** We chose to compute the composite spacing S(T) from the quantizer tree rather than from each quantizer independently because the backward error is a property of the map that training actually differentiates through, accepting the cost that tree traversal must be re-run whenever a bit-width switch fires. We chose a Fourier surrogate with a renormalized spectral support over a learned or MLP-based derivative head because the spacing-to-frequency relation is exact for band-limited approximations of a staircase, accepting the cost that K must be increased when ρ exceeds rho_max. We chose a union-bound composition rule over a joint end-to-end fit of the composite surrogate because the union bound yields a per-edge diagnostic that names which nesting edge is responsible for margin loss, accepting the cost that the bound is conservative and may trigger unnecessary K-bumps. Unlike STE and unlike the RFS of arxiv:2612.00568 — which fixes a surrogate per quantizer and reports well-conditioning without a spacing-dependent error term — CCFS makes the surrogate depend on the *composite* discretization map, so a domain expert would not describe it as a variant of RFS but as a certificate layer wrapped around any Fourier-family estimator.

**Why it measures what we claim.** The contraction margin ρ(T) measures backward-pass consistency under composition because it is computed as the normalized pointwise deviation between the surrogate derivative and the true subgradient of the composite map on a probe batch, under the assumption that the probe batch covers the activation range [a,b] densely enough that the max deviation is attained; this assumption fails when activations concentrate in a narrow interval far from the grid, in which case ρ reflects local rather than global consistency. The composite spacing S(T) measures nesting-induced error amplification because the Fourier approximation error of a staircase scales inversely with its discontinuity spacing, under the assumption that mask gaps and bit-width switches act as spacings that widen the effective grid; this assumption fails for non-uniform masks whose gaps vary by orders of magnitude, in which case S(T) reflects the coarsest gap rather than the average. The per-edge term ρ_edge measures each nesting edge's contribution to margin loss because it charges the parent's Lipschitz constant against the child's spacing fraction, under the assumption that mask and switch operators are Lipschitz on the activation range; this assumption fails for hard binary masks with near-zero margin, in which case the edge term over-attributes error to that edge. The coverage diagnostic measures whether the probe batch attains the global max deviation because it reports the fraction of activation mass within one grid spacing of a discontinuity, under the assumption that high coverage implies the max deviation is sampled; this assumption fails when activations are multimodal and the probe batch misses a mode, in which case coverage reflects only the sampled modes.

## Contribution

(1) CCFS, a gradient-estimator construction whose surrogate derivative is renormalized by the composite discretization spacing of a quantizer-mask-bitwidth tree and which emits a per-step contraction margin with a per-edge attribution. (2) A composition rule that turns per-node consistency conditions into a composite margin, together with the empirical finding — to be measured — of whether margin loss concentrates at mask edges or at bit-width switches. (3) A diagnostic protocol that flags which nesting edge is responsible when the margin degrades, usable as a debugging tool for joint pruning-quantization pipelines such as GETA.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | ImageNet with CIFAR-10 policy transfer | Tests generalization across scale, matches MPQ evidence |
| Primary metric | Quantized accuracy at fixed average bit-width | Isolates gradient quality from budget confounds |
| Secondary metric | Post-switch accuracy dip (Δacc after bit-width switch) | Tests ρ_composite as a training diagnostic |
| Baseline | STE | Canonical estimator CCFS must beat |
| Baseline | RFS (arxiv:2612.00568) | Strongest per-quantizer Fourier surrogate competitor |
| Baseline | PARQ (ICML 2025) | Proximal alternative to straight-through gradients |
| Ablation-of-ours | CCFS with per-quantizer ρ, no composition rule | Isolates composite-spacing contribution |
| Ablation-of-ours | CCFS without coverage diagnostic (Phase 4 disabled) | Tests whether coverage flag matters |
| Diagnostic validation | 20 synthetic nested programs (Quant under Mask, gap = 1x, 2x, 3x grid spacing) | Validates S(T) derivation and ρ bound correlation |

### Why this setup validates the claim

The central claim is that backward-pass error under composed discretization maps is governed by the composite spacing S(T), and that certifying this margin per step yields better quantized models than estimators that fix a surrogate per quantizer. STE tests the sub-claim that structure-blind identity gradients are the weakest link: if CCFS beats STE, the spacing-dependent correction matters. RFS tests the sharper sub-claim that even a structured Fourier surrogate fails when it ignores composition: since RFS fixes a surrogate per quantizer and reports well-conditioning without a spacing-dependent error term, any CCFS advantage over RFS on deeply nested programs is direct evidence for the composition thesis rather than for Fourier approximation in general. PARQ tests whether the gain is specific to surrogate construction or merely a benefit of better-conditioned optimization. The ablation is the decisive control: it keeps the Fourier surrogate and the ρ probe but drops the composite-spacing rescaling and union-bound edge terms, so if the ablation matches full CCFS, S(T) is doing no work and the composition claim collapses. The second ablation (coverage diagnostic disabled) tests whether the coverage flag is necessary to avoid local-consistency false positives. The synthetic-program diagnostic directly validates the S(T) derivation: for each of 20 nested programs with known mask gap, we compute the predicted Fourier error bound as a function of S(T) and compare to measured max deviation, reporting Pearson correlation; a high correlation supports the assumption that S(T) governs the error. Accuracy at fixed average bit-width is the right metric because it holds the compression budget constant, forcing any observed difference to come from gradient quality rather than from allocating more bits. The post-switch dip metric tests the practical value of ρ_composite as a diagnostic: we plot ρ_composite vs. observed dip across three architectures (ResNet-18, MobileNet-V2, ViT-S) and two bit-width schedules (4→2 bits, 8→4 bits), expecting a positive correlation.

### Expected outcome and causal chain

**vs. STE** — On a program nesting a 4-bit weight quantizer under a structured mask whose gaps are several times the grid spacing, STE's identity derivative ignores the widened effective grid entirely, so the backward pass propagates gradients as if the map were smooth and the masked weights drift toward values the forward pass cannot represent. CCFS instead extracts S(T) from the tree, rescales the Fourier harmonics to that composite spacing, and certifies ρ before trusting the gradient, so the backward pass tracks the true staircase. We expect a visible accuracy gap concentrated on the heavily nested, coarse-mask subset, with near-parity on shallow single-quantizer programs where composition is trivial.

**vs. RFS** — On a bit-width switch that fires mid-training, RFS keeps the surrogate it fit for the pre-switch quantizer, so its well-conditioning guarantee holds for a map training no longer differentiates through; the mismatch surfaces as oscillation right after the switch. CCFS re-runs tree traversal when the switch fires, recomputes S(T), and re-checks ρ, bumping K only if the margin actually degrades. We expect CCFS to show a smaller post-switch accuracy dip and faster recovery, with the advantage shrinking on static-bitwidth programs where no switch ever fires — the diagnostic signature that composition, not the Fourier family, drives the gain. Additionally, we expect ρ_composite to correlate positively with the observed post-switch dip across the three architectures and two schedules, establishing it as a reusable training diagnostic.

**vs. PARQ** — On a program with a near-hard binary mask, PARQ's piecewise-affine regularization clusters weights toward discrete values but its proximal step does not charge the parent mask's Lipschitz constant against the child's spacing, so error is attributed uniformly and the tightest nesting edge is never flagged. CCFS's per-edge term names the offending edge and triggers a targeted K-bump there. We expect CCFS to edge out PARQ specifically on near-hard-mask configurations while trailing or tying on smooth-mask ones, and to log ρ_edge maxima on exactly the edges our analysis predicts.

**vs. ablation (no composition rule)** — The ablation keeps the Fourier surrogate and the ρ probe but drops the composite-spacing rescaling and union-bound edge terms. If the ablation matches full CCFS on deeply nested programs, S(T) is doing no work and the composition claim collapses. We expect full CCFS to outperform the ablation specifically on programs with large composite spacing (mask gap ≥ 2x grid) and on switch-triggered programs, with near-parity on shallow programs.

**vs. ablation (no coverage diagnostic)** — Disabling Phase 4 means ρ is computed without flagging when the probe batch fails to cover the activation range. We expect this ablation to show occasional false-low ρ values (below rho_max) that coincide with accuracy degradation, especially on programs where activations concentrate off-grid; the coverage diagnostic should catch these cases and trigger probe expansion, leading to better accuracy on those programs.

### What would falsify this idea

If CCFS's accuracy gain over RFS and the ablation is uniform across shallow and deeply nested programs rather than concentrated where composite spacing is large and switches fire, then S(T) is not the causal variable and the composition-certificate claim is wrong. Likewise, if logged ρ_composite stays below rho_max on every step yet accuracy still degrades after bit-width switches, the margin is not measuring backward consistency. If the synthetic-program diagnostic shows low correlation between predicted Fourier error bound and measured max deviation, the S(T) derivation is invalid.

## References

1. Quantization Everywhere with Rotated Fourier Surrogate
