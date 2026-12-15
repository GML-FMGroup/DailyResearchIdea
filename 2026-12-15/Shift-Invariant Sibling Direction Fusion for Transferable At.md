# Shift-Invariant Sibling Direction Fusion for Transferable Attacks

## Motivation

Existing sibling-alignment attacks establish readout-level directional agreement only across targets adapted from the same public checkpoint family, so their fused perturbation direction is never required to survive target-side distribution shift; the ensemble transferability-error decomposition likewise assumes targets remain on the surrogate manifold. Across both the sibling-alignment branch (Cheap to Adapt, Easy to Attack) and the ensemble-theory branch (Understanding Model Ensemble in Transferable Adversarial Attack), the shared structural assumption is that source and target live in the same checkpoint or model space, which breaks when held-out targets leave the shared-backbone manifold.

## Key Insight

A perturbation direction that is simultaneously readout-aligned across heterogeneous sibling witnesses and invariant under a broadened distribution-shift witness bank occupies a shared decision-surface subspace that persists off the shared-backbone manifold, whereas agreement among same-family siblings alone is a manifold-local artifact.

## Method

**What it is.** Shift-Invariant Sibling Fusion (SISF) takes a bank of public witness models (in-family siblings plus cross-family, cross-readout, and shift-augmented witnesses), a surrogate model, and a set of input-distribution perturbations, and outputs a single image perturbation direction whose readout-level alignment is enforced both across siblings and across simulated target-side shifts. It is trained/selected, not merely averaged.

**Load-bearing assumption (stated explicitly).** SISF assumes that the span of readout Jacobians of the simulated-shift witness bank approximates the true target-side decision subspace, so that penalizing the component of the fused direction outside that span removes shift-vanishing components. This assumption is not guaranteed: invariance over a finite, hand-chosen shift family does not imply invariance under an unmodeled shift, and the residual is only guaranteed small on the simulated family. SISF therefore treats the shift family as a calibration set rather than a guarantee: it splits the shift operators into a fit set and a held-out set, selects the projection rank and shift weight by held-out residual, and reports transfer to a shift operator never used in fitting.

**How it works.**

```pseudocode
Input: surrogate f_s; witness bank W = {w_1..w_K} partitioned into
       W_sib (same-checkpoint siblings), W_xfam (other backbone families),
       W_read (different decision-readout types); shift operators
       T = {style transfer, domain randomization, label-shift reweighting}
       split into T_fit (|T_fit| = 2) and T_hold (|T_hold| = 1), rotated
       leave-one-shift-out over 3 folds; perturbation budget eps = 8/255
       (L_inf); weights lambda_sib = 1.0, lambda_xfam = 0.5,
       lambda_read = 0.5, lambda_shift in {0.1, 0.3, 1.0} selected on T_hold,
       lambda_eps = 1e-3; projection rank r in {1, 2, 4, 8} selected on T_hold;
       PGD steps = 20, step size = 2/255

1. For each shift operator t in T and each witness w in W:
       compute readout Jacobian J_{w,t}(x) = d(decision_readout_w(t(x)))/dx
       (first-order Jacobian-vector products; subsample 16 witnesses per
       step when K > 16)
2. Directional agreement loss:
       L_align = sum_{w in W_sib} cos(J_{w,t}, J_{w,t'})  over t,t' in T_fit
       L_xfam  = mean_{w in W_xfam} ||proj_{J_sib}(J_{w,t})||  (cross-family alignment)
       L_read  = mean_{w in W_read}  cos(readout_dir_w, readout_dir_sib)
3. Shift-invariance objective on the fused direction d:
       L_inv = sum_{t in T_fit} || d - Proj_{span_r{J_{w,t}}}(d) ||^2
       where span_r is the top-r singular directions of the stacked
       Jacobian matrix; penalize components of d that vanish under
       simulated shifts. For each leave-one-shift-out fold, also compute
       L_inv^{(-t)} against the span of the remaining shifts and take the
       worst-case (max) residual over folds, so d is not merely orthogonal
       to the dominant directions of one pooled span.
4. Fuse: d* = argmin_d  L_align + lambda_xfam*L_xfam + lambda_read*L_read
                          + lambda_shift*L_inv + lambda_eps*||d||_2
       Select (r, lambda_shift) by minimizing L_inv on T_hold; report the
       selected values and the held-out residual.
5. Iterate PGD steps on surrogate f_s with objective:
       max_{||delta||<=eps}  CE(f_s(x+delta), y) - lambda_shift * L_inv(delta)
6. Return delta* = d* scaled to eps
```

**Why this design.** We chose a *broadened witness bank spanning backbone families and readout types* over a same-family sibling bank because the sibling advantage in Cheap to Adapt, Easy to Attack crystallizes only at the final decision readout and is therefore manifold-local; broadening witnesses forces the direction to align on shared decision-surface structure rather than checkpoint-specific features, accepting the cost that cross-family Jacobians are noisier and require more witnesses to average out. We chose an *explicit shift-invariance projection penalty* over implicit data augmentation because augmentation only reshapes the input distribution while the projection term directly constrains the perturbation direction to lie in the intersection of shifted decision subspaces, accepting the cost of a second-order projection computation per PGD step. We chose *readout-Jacobian cosine alignment* over logit-margin alignment because cosine is scale-free and readout-agnostic (handles heterogeneous readout types in the bank), accepting the cost that it discards magnitude information that could otherwise weight high-confidence witnesses. A domain expert would not describe SISF as a variant of Cheap to Adapt, Easy to Attack because that method fuses same-checkpoint siblings and never constrains the direction under distribution shift; SISF's load-bearing term is the shift-projection invariance penalty, which has no counterpart in the sibling-fusion rule. Because the invariance penalty is only as good as the shift family it is fit on, we fit it on T_fit and select its strength and rank on T_hold, and we report transfer to a shift operator held out entirely.

**Why it measures what we claim.** The readout-Jacobian cosine agreement `L_align` measures *shared decision-surface alignment* because under the assumption that witnesses adapted from the same checkpoint retain aligned perturbation directions at the readout (established empirically in Cheap to Adapt, Easy to Attack), cosine agreement is equivalent to directional persistence; this assumption fails when a witness has diverged in readout type, in which case `L_align` reflects readout-scale mismatch rather than shared sensitivity. The shift-projection residual `L_inv` measures *distribution-shift invariance of the fused direction* because under the assumption that the span of shifted witness Jacobians approximates the target-side decision subspace, small residual means the direction survives the shift; this assumption fails when the simulated shift operators do not cover the true target shift (e.g., an unseen domain), in which case `L_inv` reflects invariance only to the simulated shift family. The cross-family term `L_xfam` measures *off-manifold generalization* because under the assumption that cross-family witnesses share only decision-surface structure with the surrogate, projection magnitude onto their Jacobians is equivalent to transferable directional support; this assumption fails when cross-family witnesses are adversarially misaligned, in which case `L_xfam` reflects spurious correlation rather than shared structure.

## Contribution

(1) Shift-Invariant Sibling Fusion (SISF), a training/selection procedure that jointly enforces readout-level directional agreement across heterogeneous witnesses and invariance of the fused perturbation direction under simulated target-side distribution shifts. (2) A design principle: broadening the witness bank across backbone families, readout types, and shift operators yields perturbation directions that persist off the shared-backbone manifold, unlike same-family sibling fusion. (3) An evaluation protocol that tests whether the ensemble transferability-error decomposition still predicts held-out target success when targets leave the shared-backbone manifold, using distribution-shifted and cross-family held-out targets.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Typed decision benchmarks with held-out targets (Hateful Memes, FinMME, KIE, DecisionRobust) plus ImageNet-1k classification | Matches sibling/readout setting; tests transfer across types and modalities |
| Primary metric | Attack success rate on held-out targets | Directly measures transferability, the target claim |
| Baseline | Sibling-fusion attack | Tests whether shift-invariance adds beyond sibling alignment |
| Baseline | Single-source transfer attack | Tests whether witness-bank fusion beats one surrogate |
| Baseline | Input-augmentation PGD | Tests explicit projection against implicit augmentation |
| Baseline | Cross-family ensemble attack (same broadened bank, no L_inv) | Isolates shift-projection from witness-bank broadening |
| Ablation-of-ours | SISF without shift-projection penalty | Isolates the load-bearing invariance term |
| Ablation-of-ours | SISF with pooled-span L_inv (no leave-one-out worst case) | Tests whether worst-case span matters |
| Diagnostic | Correlation of L_inv residual with held-out ASR under controlled shifts; correlation of L_xfam projection with transfer success | Grounds the claimed equivalences empirically |
| Unseen-shift test | ASR on a shift operator never used in T_fit or T_hold (e.g., unseen domain) | Tests whether invariance generalizes beyond simulated family |

### Why this setup validates the claim

The central claim is that enforcing readout-level alignment across a broadened witness bank *and* an explicit shift-projection invariance penalty yields a perturbation direction that transfers better than sibling-only fusion, single-source attacks, or augmentation-only training. The sibling-fusion baseline tests the sub-claim that broadening beyond same-checkpoint siblings and adding shift invariance is necessary; if sibling fusion already matches SISF, the broadened bank and projection term are not load-bearing. The single-source baseline tests whether the witness bank adds anything beyond a strong surrogate. The augmentation baseline tests whether explicit projection in Jacobian space beats implicit input-distribution reshaping. The cross-family ensemble baseline uses the same broadened witness bank without L_inv, so any gap between it and full SISF isolates the shift-projection penalty rather than the witness bank. The ablation removes only the shift-projection penalty, so any gap between it and full SISF isolates the invariance term rather than the witness bank. The leave-one-out ablation tests whether the worst-case span is doing work beyond a single pooled span. The diagnostic correlations test whether L_inv residual and L_xfam projection magnitude actually track held-out ASR, as the method's measurement claims assert. The unseen-shift test is the key check on the load-bearing assumption: if SISF's gain appears only on the simulated shift family and not on an unseen shift operator, the invariance penalty is overfitting to the simulated family rather than capturing a target-side decision subspace. Attack success rate on held-out targets is the right primary metric because the claim is about transferability to unseen models, not clean accuracy or surrogate loss; a method that improves only surrogate-side alignment without raising held-out ASR would not support the claim.

### Expected outcome and causal chain

**vs. Sibling-fusion attack** — On a case where the private target is adapted from a different readout type or has shifted input statistics, sibling fusion produces a direction aligned only to same-checkpoint readout geometry because it fuses same-checkpoint siblings without any distribution-shift constraint. Our method instead projects the fused direction onto the span of shifted witness Jacobians via the invariance penalty, so components that vanish under simulated shifts are suppressed. We expect a noticeable ASR gap on cross-readout and shifted-domain subsets, with near-parity on same-readout, unshifted targets where sibling fusion already has the right manifold.

**vs. Single-source transfer attack** — On a case where the single surrogate overfits checkpoint-specific non-robust features, the single-source attack produces perturbations that flip the surrogate but fail on held-out targets because it has no diversity signal. Our method instead averages readout-Jacobian agreement across in-family, cross-family, and cross-readout witnesses, forcing the direction onto shared decision-surface structure. We expect a consistent ASR gain across held-out targets, largest where the single source is most overfit, and a smaller but positive gain even on same-family targets.

**vs. Input-augmentation PGD** — On a case where the target-side shift is a domain or style change not covered by the augmentation distribution, augmentation PGD produces a direction that reshapes inputs but still retains components orthogonal to the shifted decision subspace because augmentation never constrains the perturbation direction itself. Our method instead penalizes the residual of the direction outside the shifted witness Jacobian span, directly removing shift-vanishing components. We expect SISF to outperform augmentation PGD specifically on unseen-shift subsets, with parity or a small gap where the augmentation family already covers the shift.

**vs. Cross-family ensemble attack (same broadened bank, no L_inv)** — On a case where the broadened bank already supplies cross-family diversity, the ensemble attack produces a direction aligned across witnesses but with no constraint that the direction survive a shift, because it averages Jacobians without any projection residual. Our method instead adds the shift-projection penalty on top of the same bank, so any gap between the two isolates the invariance term rather than the witness bank. We expect the gap to be concentrated on shifted and cross-readout subsets and to shrink on unshifted same-family targets, where the bank alone already suffices.

### What would falsify this idea

If SISF's gain over sibling fusion and augmentation PGD is uniform across all target subsets rather than concentrated on cross-readout and shifted-domain cases, or if removing the shift-projection penalty leaves ASR unchanged, then the central claim that shift-invariant readout alignment drives transferability is wrong. Additionally, if SISF's gain appears only on the simulated shift family and vanishes on a shift operator never used in fitting, or if L_inv residual does not correlate with held-out ASR under controlled shifts, then the load-bearing assumption that shifted witness Jacobian spans approximate the target-side decision subspace is unsupported.

## References

1. Cheap to Adapt, Easy to Attack: Shared Adversarial Vulnerabilities Across Typed Decision Models
