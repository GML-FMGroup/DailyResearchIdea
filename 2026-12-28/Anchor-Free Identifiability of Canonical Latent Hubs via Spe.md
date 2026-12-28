# Anchor-Free Identifiability of Canonical Latent Hubs via Spectral Coverage Constraints

## Motivation

Existing latent alignment methods such as UniLatent, AlignVLM, and LABridge pin down cross-space correspondences using a finite set of anchor pairs or a single conditioning prior, leaving the semantic equivalence relation in non-anchor regions structurally unidentifiable: multiple latent maps can satisfy the same anchor supervision while disagreeing arbitrarily elsewhere. This shared residual gap arises because all three branches treat anchor reconstruction fidelity as the alignment objective, so they provide no constraint that forces the canonical correspondence to be unique outside anchor neighborhoods.

## Key Insight

Adding a spectral coverage constraint that forces the pullback of non-anchor source latents to span the canonical space's principal subspace—combined with anchor supervision—eliminates the null-space ambiguity that anchor-only alignment leaves free, making the correspondence identifiable wherever the coverage constraint is active.

## Method

**What it is.** We introduce **SpecID**, a post-hoc identifiability layer for UniLatent-style canonical latent hubs. Given a frozen hub backbone and anchor tuples, SpecID fine-tunes the per-codec grafting maps with an anchor reconstruction loss plus a spectral coverage regularizer over non-anchor latents, and outputs a canonical-space correspondence whose non-anchor ambiguity is diagnosed by a held-out spectral identifiability score. **Load-bearing assumption (stated explicitly):** SpecID assumes that the canonical latent space's semantic equivalence relation is concentrated in a low-dimensional principal subspace spanned by the anchor tuples, so that penalizing tail singular values of the non-anchor canonical covariance forces the grafting maps toward the unique semantically correct correspondence rather than merely toward an arbitrary low-rank projection. This assumption is verified, not presumed: before training we estimate the anchor span's effective rank r_anchor from a scree plot on anchor canonical embeddings and report the residual null-space dimension d − r_anchor; if r_anchor < r, the top-r subspace is not anchor-covered and the identifiability claim is restricted to the anchor span (reported as a diagnostic flag, not silently assumed).

**How it works.**

```pseudocode
Input: frozen hub backbone B, codec encoders {E_c}, anchor tuples A = {(z_c, z_d)},
       non-anchor source pool X = {x_i} (no paired targets), coverage rank r, weight λ
Output: adapted grafting maps {G_c}, identifiability diagnostics

0. Calibration (before any update):
   a. Compute anchor canonical embeddings U_A = {G_c(z_c) : (z_c,z_d) ∈ A} using the
      initial analytic phase cores and symmetric grafting.
   b. Scree plot of singular values of U_A; set r_anchor = number of singular values
      above the elbow (elbow = first k where σ_{k+1}/σ_k < 0.9, capped at d).
   c. Set r = r_anchor unless the user overrides; record residual null-space
      dimension n_null = d − r_anchor and flag anchor_coverage = (r_anchor ≥ r).

1. Initialize G_c from UniLatent's analytic phase cores and symmetric grafting.
2. For each training step (Adam, lr=1e-4, batch |X_b| = 256, 2,000 steps):
   a. Anchor loss: L_anchor = Σ_{(z_c,z_d)∈A} ||G_c(z_c) - G_d(z_d)||²
   b. Non-anchor coverage: sample batch X_b ⊂ X, compute canonical embeddings
      U_b = {G_c(x) : x ∈ X_b}. Compute covariance C = (1/|U_b|) U_b^T U_b.
      Spectral coverage loss: L_cov = Σ_{k=r+1}^{d} σ_k(C)²  (penalize energy
      outside top-r principal directions).
   c. Total loss: L = L_anchor + λ · L_cov, λ = 0.1 (swept over {0.01, 0.1, 1.0}).
      Update only {G_c} via Adam (lr=1e-4); backbone B frozen.
3. Identifiability diagnostic (held-out non-anchor probe, 20% of X held out):
   a. Compute canonical embeddings U_probe for held-out non-anchor latents.
   b. Compute the null-space energy ratio ρ = Σ_{k=r+1}^{d} σ_k(C_probe)² / Σ_{k=1}^{d} σ_k(C_probe)².
   c. Compute anchor-free cycle consistency: for random non-anchor pairs (x_c, x_d)
      from different codecs, measure ||G_c(x_c) - G_d(x_d)|| after projecting onto
      the top-r canonical subspace; report distribution of projected distances
      (median, 25th/75th percentiles).
   d. Report anchor_coverage flag and n_null alongside ρ so that a low ρ achieved
      by collapsing non-anchor latents onto the anchor span is visible as
      anchor_coverage = False.
4. Return adapted {G_c} and diagnostics (ρ, cycle-consistency quantiles,
   anchor_coverage, n_null).
```

**Why this design.** We chose a spectral coverage regularizer over an entropy or mutual-information regularizer because the null-space ambiguity in anchor-only alignment is exactly the energy that anchor supervision leaves unconstrained in directions orthogonal to the anchor span; penalizing tail singular values directly targets that specific free subspace, accepting the cost that the rank hyperparameter r must be set from the anchor span's effective rank (estimated via a scree plot on anchor canonical embeddings) and may be conservative when the true canonical manifold is higher-dimensional than the anchor span. We chose to adapt only the grafting maps while freezing the hub backbone rather than fine-tuning the full backbone because the backbone's analytic phase cores and spectral pullback were designed to preserve cross-codec structure; freezing them avoids destroying UniLatent's two-hop routing property, accepting the cost that the coverage constraint cannot reshape the backbone's internal basis and must work through the grafting maps alone. We chose a held-out spectral identifiability diagnostic over anchor reconstruction fidelity because anchor fidelity is precisely the quantity that anchor-only methods already optimize and therefore cannot distinguish an identifiable map from an arbitrary one that happens to fit the anchors; the diagnostic instead measures energy in the directions the anchors never constrained. This differs fundamentally from LABridge's mean-conditioned OU prior and AlignVLM's weighted text-embedding averaging, which impose a single conditioning prior rather than a subspace-coverage constraint on the non-anchor region.

**Why it measures what we claim.** The tail spectral energy ratio ρ measures non-anchor correspondence identifiability because, under the assumption that the canonical space's semantic structure is dominated by its top-r principal directions (which the anchor span is assumed to cover), any energy in the tail directions corresponds to source latents mapped into canonical directions that anchor supervision never pinned down—i.e., directions along which multiple correspondences consistent with the anchors can disagree; this assumption fails when the anchor span does not cover the true semantic principal subspace (e.g., anchors are clustered in a narrow region), in which case ρ reflects anchor-coverage deficiency rather than genuine correspondence ambiguity, which is why the anchor_coverage flag and n_null are reported alongside ρ. The anchor-free cycle-consistency distance between non-anchor pairs projected onto the top-r subspace measures whether the adapted maps agree on non-anchor regions without relying on anchor pairs, because under the assumption that the top-r subspace is the identifiable semantic subspace, two maps that agree there must map semantically equivalent non-anchor latents to nearby canonical points; this assumption fails when non-anchor latents from different codecs are not semantically paired (e.g., the pools are drawn from different data distributions), in which case the distance reflects distribution mismatch rather than map disagreement. Note that L_cov is invariant to orthogonal rotations within the top-r subspace, so ρ alone cannot distinguish a correct top-r basis from a rotated one; the projected cycle-consistency quantiles are the diagnostic that detects that residual freedom, and both are reported together.

## Contribution

['SpecID, a spectral coverage regularizer and held-out identifiability diagnostic for canonical latent hubs that constrains non-anchor correspondence ambiguity left free by anchor-only alignment.', 'A design principle showing that anchor reconstruction fidelity and non-anchor identifiability are separable quantities requiring distinct supervision signals, operationalized through tail spectral energy and anchor-free cycle consistency.', 'An evaluation protocol for reporting identifiability diagnostics on non-anchor regions of canonical latent spaces rather than only anchor reconstruction fidelity.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | UniLatent 13-VAE anchor suite | Matches canonical hub setting with unseen tokenizers |
| Dataset (secondary) | Synthetic controlled latent hub with known ground-truth correspondence | Validates ρ against actual correspondence error |
| Primary metric | Held-out spectral identifiability ρ | Directly measures unconstrained tail energy |
| Secondary metric | Projected cycle-consistency distance (median, IQR) | Detects top-r basis rotation that ρ cannot see |
| Secondary metric | Anchor reconstruction error | Confirms parity on the shared objective |
| Baseline | Full-budget pairwise bridges | Tests whether anchors alone suffice |
| Baseline | Anchor-only grafting (no coverage loss) | Isolates contribution of spectral regularizer |
| Baseline | LABridge-style single-prior alignment | Tests subspace constraint vs conditioning prior |
| Baseline | CCA / Procrustes rank-constrained alignment | Tests classical subspace alignment on same anchors |
| Ablation-of-ours | SpecID without L_cov | Confirms regularizer drives diagnostic gain |
| Ablation-of-ours | SpecID with r = r_anchor vs r = r_anchor + 1 | Tests sensitivity to anchor-coverage calibration |

### Why this setup validates the claim

The central claim is that anchor-only alignment leaves a free subspace that can be diagnosed and constrained by penalizing tail spectral energy. The full-budget pairwise bridge baseline tests whether dense supervision already removes that ambiguity; if it does, SpecID's coverage regularizer is unnecessary. The anchor-only grafting baseline tests the specific sub-claim that anchor reconstruction alone is insufficient, since it optimizes exactly the anchor loss SpecID shares. The LABridge-style prior baseline tests whether a single conditioning prior substitutes for an explicit subspace-coverage constraint. The CCA/Procrustes rank-constrained baseline tests whether classical subspace alignment already achieves the same identifiability on the same anchor tuples, which is the direct comparison the novelty claim requires. The no-L_cov ablation isolates the regularizer's causal contribution from the shared grafting adaptation. Held-out ρ is the right primary metric because it is computed on non-anchor latents in directions anchor supervision never touched, so it can separate an identifiable map from one that merely fits anchors; anchor reconstruction fidelity cannot make that distinction by construction. Because L_cov is invariant to orthogonal rotations within the top-r subspace, ρ is always reported jointly with projected cycle-consistency quantiles and with the anchor_coverage flag and residual null-space dimension n_null from the scree-plot calibration, so that a low ρ obtained by collapsing non-anchor latents onto the anchor span is visible rather than scored as success. The synthetic controlled hub, where the true canonical correspondence is known, provides the ground-truth check that ρ and cycle consistency track actual correspondence error across varying anchor coverage and manifold dimensionality.

### Expected outcome and causal chain

**vs. Full-budget pairwise bridges** — On a case where an unseen tokenizer must be routed through the canonical hub using only anchor tuples, the bridge baseline produces low anchor error but leaves non-anchor tail directions unconstrained, because its supervision never covers the manifold regions where anchor pairs are absent. Our method instead penalizes tail singular values of the non-anchor canonical covariance, pushing energy into the anchor-covered top-r subspace. We expect SpecID to show a clear ρ reduction on unseen-tokenizer probes with anchor fidelity roughly at parity, since both fit anchors comparably.

**vs. Anchor-only grafting (no coverage loss)** — On a case where anchors cluster in a narrow semantic region, the anchor-only baseline produces a map that fits anchors tightly yet scatters held-out non-anchor latents along unconstrained directions, because nothing penalizes energy outside the anchor span. Our method instead applies L_cov over the non-anchor pool, compressing that free energy into the top-r canonical directions. We expect a noticeable ρ gap concentrated on clustered-anchor subsets and near-parity on well-spread anchor subsets, which is the predicted failure-mode signature; on clustered-anchor subsets we also expect the anchor_coverage flag to be False and n_null > 0, so the gap is reported as anchor-coverage deficiency rather than as a pure identifiability gain.

**vs. LABridge-style single-prior alignment** — On a case where non-anchor latents span a broader manifold than the conditioning prior assumes, the prior baseline produces a map that collapses diverse non-anchor points toward a single conditioned region, because a mean-conditioned prior imposes one global bias rather than a subspace constraint. Our method instead constrains only tail energy while leaving the top-r subspace free to preserve non-anchor structure. We expect SpecID to retain lower projected cycle-consistency distance on broad-manifold probes while the prior baseline degrades there.

**vs. CCA / Procrustes rank-constrained alignment** — On the same anchor tuples, the classical linear subspace baseline is expected to match SpecID on anchor reconstruction but to leave the top-r basis free up to an orthogonal rotation, because a rank constraint alone is rotation-invariant. We expect comparable ρ but worse projected cycle-consistency quantiles for the classical baseline on non-linear codec grafting with frozen analytic cores, where the linear map cannot represent the grafting geometry; this is the setting in which SpecID is expected to differ from classical subspace alignment.

**Synthetic ground-truth check** — On the controlled hub with known correspondence, we expect ρ and projected cycle-consistency distance to increase monotonically with actual correspondence error as anchor coverage decreases and as true manifold dimensionality exceeds r, and we expect the anchor_coverage flag to fire exactly when the anchor span fails to cover the true principal subspace.

### What would falsify this idea

If SpecID's ρ gain is uniform across anchor-clustered and anchor-well-spread subsets rather than concentrated where the predicted free subspace exists, or if the no-L_cov ablation matches SpecID on held-out ρ, then the spectral coverage mechanism is not doing the claimed work and the central claim is wrong. Additionally, if on the synthetic ground-truth hub ρ fails to track actual correspondence error, or if SpecID's projected cycle-consistency quantiles are no better than the CCA/Procrustes baseline, then the identifiability claim does not hold beyond the anchor span.

## References

1. UniLatent: Scalable Latent Alignment Across Heterogeneous Image and Video VAEs
