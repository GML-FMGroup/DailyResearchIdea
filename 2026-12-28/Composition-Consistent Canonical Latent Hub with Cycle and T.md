# Composition-Consistent Canonical Latent Hub with Cycle and Transitivity Constraints

## Motivation

Existing latent-space alignment methods treat alignment as a collection of pairwise or single-hop mappings: UniLatent onboards heterogeneous VAEs into a canonical hub U via anchor tuples and analytic phase cores, but its star topology imposes no constraint that composing two pairwise bridges preserves the semantic equivalence relation induced by the original anchor supervision, so multi-hop routes can accumulate semantic drift that two-hop routing evaluation does not bound. This structural gap recurs across the field—AlignVLM (E1) enforces only a single vision-to-language connector alignment, and CoRE (E6) aligns two city manifolds pairwise—leaving the composition closure of the induced alignment relation unconstrained.

## Key Insight

If the canonical hub is trained with a cycle-consistency objective over composed multi-hop routes against direct anchor-supervised routes plus a transitivity regularizer on the induced alignment relation, then the hub becomes closed under composition, so semantic equivalence is preserved along arbitrary-length paths rather than only at onboarding pairs.

## Method

**What it is.** Composition-Consistent Canonical Hub (CC-Hub) is a training-time regularization framework for UniLatent's canonical space U. Its inputs are anchor tuples (A_i, B_i, C_i) of aligned latents from heterogeneous VAEs, the existing analytic phase cores and symmetric grafting maps g_{X→U}, and held-out anchor pairs; its outputs are updated grafting/phase-core parameters and a composition-consistency score for any multi-hop route A→U→C versus the direct anchor-supervised route A→C.

**Load-bearing assumption (stated explicitly).** The cycle-consistency residual is treated as a measure of hub composition drift only under the assumption that the round-trip through the intermediate tokenizer B's decoder/encoder, g_{B→U}∘g_{U→B}, is semantically lossless on the anchor subspace, so that any residual can be attributed to misalignment of the grafting maps rather than to B's reconstruction fidelity. This assumption is not free: UniLatent's hub is pixel-free and optimized for routing/editing, and any VAE decoder is lossy by construction (rate-distortion), so g_{U→B}∘g_{B→U} is a lossy autoencoder whose error is a property of B. CC-Hub therefore does not take the raw residual at face value; it calibrates each tokenizer's round-trip error on anchor tuples and subtracts it as a per-codec noise floor (Phase 2b), and it reports a decoder-only control (Phase 2c) that isolates B's reconstruction error from hub composition error. The transitivity term is likewise treated as a measure of transitivity of the induced equivalence relation only under the assumption that anchor-supervised distances d_AB and d_BC are faithful proxies for semantic distance; this assumption fails when anchor tuples are noisy or when the latent metric is anisotropic, so an anchor-noise control is included.

**How it works.**

```pseudocode
# Phase 1: Direct anchor-supervised route (existing UniLatent objective)
for anchor tuple (A_i, B_i, C_i):
    u_A = g_{A->U}(A_i); u_B = g_{B->U}(B_i); u_C = g_{C->U}(C_i)
    L_anchor = sum_{X in {A,B,C}} || u_X - anchor_target_X ||^2   # existing

# Phase 2: Cycle-consistency over composed multi-hop routes
# For each ordered pair (A, C), compose A->U->C via intermediate tokenizer B
# and compare with the direct anchor-supervised A->C route.
for anchor triple (A_i, B_i, C_i) and held-out pair (A_j, C_j):
    # composed route: A -> U -> B -> U -> C (two-hop through U)
    u_A = g_{A->U}(A_j)
    b_hat = g_{U->B}(u_A)              # decode to B latent space
    u_C_composed = g_{C->U}( g_{B->U}(b_hat) )
    # direct route: A -> U -> C (single hop, anchor-supervised)
    u_C_direct = g_{C->U}( g_{A->U}(A_j) )   # via shared U semantics
    L_cycle = || u_C_composed - u_C_direct ||^2 / (||u_C_direct||^2 + eps)

# Phase 2b: Per-codec round-trip calibration (decoder-error noise floor)
# Estimate each tokenizer's reconstruction error on anchor tuples, then
# subtract it from the cycle residual so the loss targets hub drift.
for tokenizer X in {A, B, C}:
    r_X = mean over anchor tuples of || g_{X->U}( g_{U->X}( g_{X->U}(x) ) ) - g_{X->U}(x) ||^2
    # r_X is a per-codec scalar noise floor, computed once before Phase 2
L_cycle_cal = relu( || u_C_composed - u_C_direct ||^2 / (||u_C_direct||^2 + eps) - r_B )

# Phase 2c: Decoder-only control (diagnostic, not in the training loss)
# Replace the hub maps with identity to measure B's reconstruction error alone.
L_decoder_only = || g_{B->U}( g_{U->B}(u_A) ) - u_A ||^2

# Phase 3: Transitivity regularizer on induced alignment relation
# Alignment relation R: X ~ Y iff ||g_{X->U}(x) - g_{Y->U}(y)|| < tau
# Enforce: if A~B and B~C then A~C, via soft transitivity penalty
for triples (A_i, B_i, C_i) and (B_k, C_k) sharing B:
    d_AB = ||u_A_i - u_B_i||; d_BC = ||u_B_k - u_C_k||; d_AC = ||u_A_i - u_C_k||
    L_trans = relu(d_AC - (d_AB + d_BC))^2   # triangle inequality slack

L_total = L_anchor + lambda_cycle * L_cycle_cal + lambda_trans * L_trans
# lambda_cycle=0.5, lambda_trans=0.25, tau=0.1 (tuned on held-out anchors)
# r_X computed on 512 anchor tuples per tokenizer; eps=1e-8
# Optimize grafting/phase-core parameters with Adam, lr=1e-4, 20k steps
```

**Why this design.** We chose a cycle-consistency objective over composed multi-hop routes rather than adding more anchor tuples because UniLatent's star topology already saturates pairwise anchor supervision—what is missing is a constraint on the *composition* of maps, and adding anchors cannot enforce closure under composition without combinatorially many tuples, accepting the cost that cycle loss requires a differentiable decode step through the intermediate tokenizer's decoder. We chose a soft transitivity regularizer based on triangle-inequality slack over a hard equivalence-class assignment because hard clustering would break differentiability and mis-handle boundary anchors, accepting the cost that the slack term is a relaxation rather than an exact transitivity constraint. We chose to keep UniLatent's analytic phase cores and symmetric grafting frozen in their functional form and only update the grafting parameters, rather than replacing the hub with a learned MLP, because the analytic cores provide the phase-invariance property that makes the hub scale to unseen tokenizers; a learned replacement (as in AlignVLM's MLP connector) would be data-hungry and lose that property, accepting the cost that our regularization cannot fix structural errors in the phase cores themselves. We chose to calibrate the cycle residual by a per-codec round-trip noise floor r_X rather than using the raw residual, because the raw residual conflates B's decoder fidelity with hub composition drift and would otherwise be minimized by fitting B's decoder artifacts into the canonical space; this accepts the cost that r_X is a scalar approximation of a per-codec error subspace. A domain expert would not describe this as a variant of pairwise alignment (AlignVLM/CoRE) because the load-bearing mechanism is a composition-closure constraint on the *relation* induced by the hub, not another pairwise loss.

**Why it measures what we claim.** The calibrated cycle-consistency residual `L_cycle_cal` measures *composition consistency* of the alignment relation because it assumes that if the hub is semantically faithful, composing A→U→B→U→C must land near the direct anchor-supervised A→C target after subtracting B's round-trip noise floor r_B; this assumption fails when the intermediate tokenizer B's decoder introduces reconstruction error unrelated to alignment drift (high-reconstruction-error intermediates), in which case the residual reflects B's decoder fidelity rather than hub composition error—which is why the decoder-only control `L_decoder_only` is reported alongside. The transitivity slack `L_trans` measures *transitivity of the induced equivalence relation* because it assumes that anchor-supervised distances d_AB and d_BC are faithful proxies for semantic distance; this assumption fails when anchor tuples are noisy or when the latent metric is anisotropic, in which case the slack reflects anchor noise rather than a genuine transitivity violation—which is why an anchor-noise control is included. The held-out anchor-supervised route `u_C_direct` measures *the semantic equivalence oracle* because it assumes held-out anchors were not seen during onboarding; this assumption fails when held-out anchors share tokenizers with training anchors, in which case the direct route is memorized and the oracle overestimates consistency.

## Contribution

(1) A composition-consistency regularization framework (CC-Hub) for canonical latent hubs that adds a cycle-consistency objective over composed multi-hop routes and a differentiable transitivity regularizer on the induced alignment relation. (2) A design principle showing that enforcing composition closure on the hub's induced relation—rather than adding pairwise anchors—constrains semantic drift along arbitrary-length routes. (3) An anchor-held-out semantic equivalence evaluation protocol for measuring multi-hop drift in canonical latent spaces.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | UniLatent 13-VAE benchmark, unseen video tokenizers | Directly tests hub generalization to heterogeneous codecs |
| Primary metric | Calibrated composition-consistency residual on held-out multi-hop routes | Measures hub closure under composition, not pairwise fit |
| Baseline | UniLatent pairwise bridges (full-budget) | Tests whether composition closure adds beyond anchor supervision |
| Baseline | Learned MLP connector (AlignVLM-style) | Tests whether analytic phase-core structure is necessary |
| Baseline | CoRE-style manifold alignment | Tests whether cross-space manifold alignment suffices |
| Ablation-of-ours | CC-Hub without L_cycle and L_trans | Isolates contribution of composition constraints |
| Control | Decoder-only control (L_decoder_only) | Isolates intermediate VAE reconstruction error from hub drift |
| Control | Anchor-noise control (inject noise into anchor tuples) | Bounds anchor-noise confound in transitivity slack |

### Why this setup validates the claim

The central claim is that UniLatent's star-topology anchor supervision saturates pairwise alignment but leaves composition of grafting maps unconstrained, so a composition-closure regularizer should improve multi-hop route consistency without sacrificing pairwise anchor accuracy. The full-budget pairwise-bridge baseline tests exactly this: it has the same anchor supervision as our method but no cycle or transitivity term, so any gap on held-out multi-hop routes isolates the effect of composition closure. The MLP-connector baseline tests the structural sub-claim that analytic phase cores plus parameter updates are preferable to a learned replacement; if the MLP matches our composition residual, the phase-core argument is unnecessary. The CoRE-style manifold baseline tests whether generic cross-space manifold alignment already induces closure, which would undercut the need for an explicit relation-level constraint. The ablation without L_cycle and L_trans is the direct control: it shares our architecture and anchor objective but removes only the proposed constraints, so the metric's sensitivity to those terms is measured cleanly. The decoder-only control is the load-bearing-assumption check: it measures B's round-trip reconstruction error alone, so the calibrated residual can be attributed to hub composition drift rather than to B's decoder fidelity. The anchor-noise control bounds the confound in the transitivity slack. Composition-consistency residual is the right primary metric because it is computed on held-out anchor pairs through an intermediate tokenizer, directly operationalizing the composition-closure property the method claims to enforce, and it is not trivially reduced by better pairwise anchor fit.

### Expected outcome and causal chain

**vs. UniLatent pairwise bridges (full-budget)** — On a case where an unseen video tokenizer B sits between two anchor tokenizers A and C, the baseline produces a composed route A→U→B→U→C that drifts from the direct A→C anchor target because its star-topology objective never constrains the composition of grafting maps. Our method instead penalizes exactly this residual through L_cycle_cal and enforces triangle-inequality slack through L_trans, so we expect a noticeable reduction in calibrated composition-consistency residual on multi-hop routes involving unseen intermediates, while pairwise anchor error remains at parity with the baseline. The gap should be concentrated on routes with non-anchor intermediate tokenizers and shrink when the intermediate is already an anchor; the decoder-only control should show that the gap is not explained by B's reconstruction error alone.

**vs. Learned MLP connector (AlignVLM-style)** — On a case where a tokenizer is unseen at onboarding time, the baseline produces a connector that must extrapolate from limited anchor tuples and therefore shows larger composition drift and poorer phase invariance because it lacks analytic phase cores. Our method instead keeps the phase-invariant functional form and only updates grafting parameters under cycle and transitivity constraints, so we expect lower composition residual on unseen tokenizers and a smaller drop when moving from seen to unseen intermediates. The MLP may be competitive on seen tokenizers, but the predicted signal is a widening gap on the unseen-tokenizer subset.

**vs. CoRE-style manifold alignment** — On a case where three tokenizer spaces have anisotropic latent metrics and noisy anchor tuples, the baseline produces manifold-aligned embeddings whose induced alignment relation is not closed under composition because it aligns manifolds pairwise without a relation-level transitivity term. Our method instead adds soft transitivity slack over anchor triples, so we expect fewer transitivity violations and lower composition residual specifically on triples with shared intermediate tokenizers. The signal should be a gap on the transitivity-violation subset, with near-parity on clean, isotropic anchor subsets where the baseline's manifold alignment is already sufficient; the anchor-noise control should bound how much of the gap is attributable to anchor noise rather than transitivity violation.

### What would falsify this idea

The idea would be falsified if CC-Hub's gain in composition-consistency residual were uniform across all routes rather than concentrated on multi-hop routes with unseen or non-anchor intermediates, or if the ablation without L_cycle and L_trans matched the full method, indicating the constraints are not the causal driver. It would also be falsified if the MLP-connector baseline achieved equal or lower composition residual on unseen tokenizers, which would undercut the claim that analytic phase-core structure is necessary for composition closure, or if the decoder-only control showed that the calibrated residual is dominated by intermediate VAE reconstruction error rather than hub composition drift.

## References

1. UniLatent: Scalable Latent Alignment Across Heterogeneous Image and Video VAEs
