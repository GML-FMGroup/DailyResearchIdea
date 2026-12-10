# Compose-Decompose Consistent Part-Whole Object Tokens for Grounded Segmentation

## Motivation

SAMTok-v2 represents every object as an independent two-token code, so the token algebra has no rule relating a whole-object token to the tokens of its parts; consequently a model trained on DenseWorld-v2 masks cannot guarantee that composing part tokens yields the whole-object token or that decomposing a whole token yields part tokens consistent with the mask hierarchy. This missing composition/decomposition invariant is a structural gap in the token algebra itself, not a data or capacity limitation, and it blocks grounded segmentation from exploiting the part-whole structure that DenseWorld-v2 annotations already contain.

## Key Insight

Enforcing a round-trip invariant C(D(z_O)) = z_O and D(C(z_{p1},...,z_{pk})) = (z_{p1},...,z_{pk}) on the two-token object code turns the token algebra into a compositional one whose whole-object code is forced to be a function of its part codes, so part-whole consistency becomes a property of the representation rather than a post-hoc prediction.

## Method

**What it is.** We introduce CoDeTok, a compositional extension of the SAMTok-v2 two-token object tokenizer. Inputs are an image region (point, box, or mask prompt) plus, during training, a DenseWorld-v2 part-whole mask hierarchy; outputs are a whole-object two-token code, a set of part two-token codes, and decoded masks for both, with the invariant that composing part codes reproduces the whole code and decomposing the whole code reproduces the part codes.

**Load-bearing assumption (stated explicitly).** CoDeTok assumes the frozen SAMTok-v2 two-token code space is rich enough that a whole-object code is a deterministic, invertible function of its part codes (and vice versa) for DenseWorld-v2 part-whole hierarchies, so a small permutation-equivariant compose/decompose pair trained on top of frozen codes can achieve round-trip closure without retraining the encoder. This assumption is not verified a priori; it is tested by the code-collision diagnostic and the round-trip error decomposition described below. If the assumption fails (e.g., encoder collisions on small or visually similar parts), low round-trip error can be achieved by code memorization rather than algebraic closure, and the method's central claim is unsupported.

**How it works.**

```pseudocode
# Encoder E: image region -> two tokens (SAMTok-v2 tokenizer, frozen init)
# Decoder G: two tokens -> mask (SAMTok-v2 mask head, frozen init)
# Compose operator C_phi: k part codes -> one whole code
# Decompose operator D_psi: one whole code -> k part codes

for each training image with DenseWorld-v2 hierarchy (O, {p_1..p_k}):
    z_O      = E(mask_O)                      # whole-object code
    z_pi     = E(mask_pi) for i=1..k          # part codes

    # round-trip 1: compose then decompose
    z_O_hat  = C_phi(z_p1,...,z_pk)           # k x 2 tokens -> 2 tokens
    (z_p1_hat,...,z_pk_hat) = D_psi(z_O_hat)

    # round-trip 2: decompose then compose
    (z_p1_tilde,...,z_pk_tilde) = D_psi(z_O)
    z_O_tilde = C_phi(z_p1_tilde,...,z_pk_tilde)

    L_rt = ||z_O_hat - z_O||^2 + sum_i ||z_pi_hat - z_pi||^2 \
         + ||z_O_tilde - z_O||^2 + sum_i ||z_pi_tilde - z_pi||^2

    # mask-level consistency: decoded masks must agree with hierarchy
    L_mask = BCE(G(z_O_hat), mask_O) + sum_i BCE(G(z_pi_hat), mask_pi)

    # order-invariance of compose: C_phi must be permutation-equivariant
    # over parts (attention pooling with no positional code)
    L = L_rt + lambda_mask * L_mask        # lambda_mask = 1.0

train C_phi, D_psi only; E and G frozen after SAMTok-v2 mid-training.
```

C_phi is a 2-layer permutation-equivariant transformer pooling over the k part codes (k capped at 8, padded with a learned null token); D_psi is a 2-layer transformer that emits k part codes conditioned on the whole code and a learned part-count embedding. Both live in the same 2-token code space as SAMTok-v2, so G is reused unchanged.

**Why this design.** We chose to freeze E and G and train only C_phi and D_psi, over jointly fine-tuning the tokenizer, because the compositional invariant is a property of the *code space* and must hold for the codes SAMTok-v2 already produces — retraining E would let the encoder trivially satisfy the invariant by collapsing codes, accepting the cost that C_phi/D_psi cannot repair encoder errors on out-of-distribution regions. We chose a permutation-equivariant attention pool for C_phi over an ordered concatenation, because part-whole composition in DenseWorld-v2 hierarchies is unordered, accepting the cost that C_phi cannot exploit part spatial layout. We chose a symmetric round-trip loss over a one-directional compose loss, because a one-directional loss admits degenerate D_psi that ignores its input, accepting the cost of a harder optimization. A domain expert would not describe this as a variant of SAMTok-v2 or of standard part-whole segmentation heads (e.g., Mask2Former's masked attention): those predict parts and wholes as separate outputs with no algebraic relation between their codes, whereas CoDeTok makes the whole code a *function* of part codes and vice versa, verified by round-trip error — a property no prior tokenizer in the Idea Cards establishes.

**Why it measures what we claim.** Round-trip reconstruction error ||C_phi(D_psi(z_O)) - z_O||^2 measures *compositional closure* of the token algebra because we assume the DenseWorld-v2 mask hierarchy is a true part-whole decomposition, so a code space that respects it must be closed under compose/decompose; this assumption fails when a DenseWorld-v2 "part" is actually an unrelated co-occurring region, in which case the metric reflects memorization of annotation noise rather than algebraic closure. Mask-level BCE on decoded composed codes measures *grounded consistency* because we assume G is a faithful decoder of the SAMTok-v2 code space, so mask agreement implies code agreement in the grounded sense; this assumption fails for very small parts where G's mask head is under-resolved, in which case the metric reflects decoder resolution rather than code consistency. Permutation-equivariance of C_phi measures *order-invariance of composition* because we assume part sets in DenseWorld-v2 carry no canonical order; this assumption fails for hierarchies with explicit containment ordering, in which case the metric reflects a spurious invariance. The code-collision diagnostic (pairwise code distance distribution and rank of the part-code matrix before/after training C_phi/D_psi) measures the injectivity assumption A that the frozen SAMTok-v2 encoder is injective on the DenseWorld-v2 mask distribution (distinct masks map to distinct codes); this assumption fails when encoder collisions on small or visually similar parts make low round-trip error achievable by code memorization rather than algebra, in which case the metric reflects memorization rather than algebraic closure.

## Contribution

['A compositional two-token object algebra (CoDeTok) with learned compose and decompose operators that make the whole-object code a function of its part codes and vice versa, trained under a symmetric round-trip invariant on DenseWorld-v2 mask hierarchies.', 'A design principle showing that freezing the SAMTok-v2 encoder/decoder and training only the compose/decompose operators is sufficient to impose part-whole closure, isolating the algebraic property from encoder capacity.', 'A round-trip consistency metric family (code-level and mask-level) that operationalizes part-whole closure and can be applied to any two-token object tokenizer.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | DenseWorld-v2 part-whole hierarchies (plus Re-Refer subset) | Provides grounded part-whole masks with phrase links for code algebra. |
| Primary metric | Round-trip code reconstruction error ||C(D(z))−z||², with mask-BCE as the grounded check | Directly measures algebraic closure, the core claim. |
| Diagnostic metric | Code-collision diagnostic: pairwise code distance distribution and rank of the part-code matrix before/after training C_phi/D_psi | Tests injectivity assumption A; detects memorization vs algebra. |
| Baseline | SAMTok-v2 (frozen tokenizer, no compose/decompose) | Tests whether the token algebra exists without our operators. |
| Baseline | Mask2Former-style part-whole head | Tests whether separate-output heads implicitly satisfy the invariant. |
| Baseline | Ordered-concatenation compose (non-equivariant) | Tests whether permutation equivariance is needed for closure. |
| Ablation-of-ours | CoDeTok with one-directional compose loss | Tests whether the symmetric round-trip loss is load-bearing. |
| Ablation-of-ours | CoDeTok with code-collapse penalty (contrastive or variance term) added to L_rt | Tests whether collapse prevention is necessary for closure. |

### Why this setup validates the claim

The central claim is that the SAMTok-v2 code space is *closed* under part-whole composition — that a whole code is a recoverable function of its part codes and vice versa. The round-trip reconstruction error is the only metric that directly operationalizes this: it asks whether composing parts and re-decomposing the whole returns the original codes, which no baseline can produce because none defines a compose/decompose operator at all. SAMTok-v2 establishes the code space exists but has no algebra, so it tests the *necessity* of our operators; the Mask2Former-style head tests whether separate part/whole predictions accidentally induce closure (we predict they do not, since their codes are independent outputs); the ordered-concatenation variant isolates whether permutation equivariance matters for closure on unordered DenseWorld-v2 part sets. The one-directional-loss ablation isolates whether the symmetric round-trip is what prevents the degenerate decompose operator. The code-collision diagnostic directly tests the load-bearing injectivity assumption A: if distinct masks map to colliding codes, low round-trip error can be achieved by memorization rather than algebra, and the diagnostic will reveal this via a degenerate pairwise code distance distribution and low rank of the part-code matrix. Mask-BCE grounds the code-level metric so closure is not achieved in a decoder-agnostic vacuum.

### Expected outcome and causal chain

**vs. SAMTok-v2** — On a case where a whole object has three DenseWorld-v2 parts, SAMTok-v2 produces independent two-token codes for the whole and each part with no algebraic relation, because its tokenizer maps each mask to a code in isolation with no compose/decompose operator. Our method instead learns C_phi and D_psi over the frozen codes so that composing the three part codes and re-decomposing recovers both the whole and part codes, because the symmetric round-trip loss forces closure. We expect SAMTok-v2 to show near-zero closure (round-trip error comparable to between-object code distance) while CoDeTok shows a clear reduction concentrated on multi-part objects, with parity on single-part objects where composition is trivial. The code-collision diagnostic should show that CoDeTok's improvement is not accompanied by a collapse in pairwise code distance or rank of the part-code matrix.

**vs. Mask2Former-style part-whole head** — On a case where an occluded whole must be inferred from visible parts, the Mask2Former-style head produces separate whole and part masks as independent query outputs with no code-level relation, because masked attention predicts each mask from image features without an algebraic link between part and whole representations. Our method instead makes the whole code a function of part codes, so the whole is recoverable from parts by construction. We expect the baseline to match CoDeTok on mask IoU for well-resolved objects but to show a marked gap on code-level round-trip error and on the occluded/small-part subset, where independent heads cannot enforce consistency.

**vs. Ordered-concatenation compose** — On a case where the same part set is presented in a different enumeration order, the ordered-concatenation compose produces different whole codes for the two orderings, because concatenation is sensitive to part position while DenseWorld-v2 part sets are unordered. Our method instead uses permutation-equivariant attention pooling with no positional code, so both orderings yield the same whole code. We expect the ordered variant to show inflated round-trip error specifically under part-permutation stress tests, while CoDeTok stays flat — a gap that appears only on permuted inputs and vanishes on canonical-order inputs.

**vs. CoDeTok with one-directional compose loss** — On a case where the decompose operator is underconstrained, the one-directional-loss variant admits a degenerate D_psi that ignores its input, because a one-directional compose loss does not penalize D_psi for producing arbitrary part codes. Our method instead uses a symmetric round-trip loss that forces D_psi to be consistent with C_phi, so the degenerate solution is penalized. We expect the one-directional variant to show higher round-trip error and a more collapsed part-code distribution (lower rank of the part-code matrix) than the symmetric loss.

**vs. CoDeTok with code-collapse penalty** — On a case where the frozen encoder produces colliding codes for small or visually similar parts, the code-collapse penalty variant explicitly prevents the trivial collapse that the frozen encoder might otherwise allow, because the penalty term (contrastive or variance) maintains code diversity. Our method without the penalty relies on the frozen encoder's injectivity, which may fail. We expect the penalty variant to show lower round-trip error on the small-part subset and a higher rank of the part-code matrix, confirming that collapse prevention is necessary when the injectivity assumption is weak.

### What would falsify this idea

If CoDeTok's round-trip error gain over SAMTok-v2 is uniform across single-part and multi-part objects rather than concentrated on multi-part hierarchies, the closure claim is wrong — the improvement would reflect generic code regularization, not a genuine part-whole algebra. Likewise, if the one-directional-loss ablation matches the symmetric loss on round-trip error, the round-trip design is not load-bearing and the central mechanism is unsupported. Additionally, if the code-collision diagnostic shows that distinct masks map to colliding codes (low pairwise code distance, low rank of the part-code matrix) and round-trip error remains low, then the metric is rewarding memorization rather than algebraic closure, falsifying the injectivity assumption A.

## References

1. SAMTok-v2: A Flexible-Prompt Object Tokenizer with Dense Grounded Data at Scale
