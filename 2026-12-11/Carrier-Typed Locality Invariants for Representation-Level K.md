# Carrier-Typed Locality Invariants for Representation-Level Knowledge Edits

## Motivation

The latent-knowledge framework in 'Understanding and Harnessing Latent Knowledge in Large Foundation Models' types knowledge by content and internal carrier, and BaFT (E1/E6) shows that representation-level edits achieve a better editing-locality trade-off empirically — yet neither work predicts which carriers an edit actually perturbs. Locality is measured only as a benchmark outcome (post-edit accuracy on unrelated probes), so the field cannot distinguish an edit that is structurally confined to one carrier from one that merely happens to score well on the sampled unrelated set; this is a structural gap, not a tuning gap, because the carrier taxonomy and the edit intervention live in separate formalisms with no shared coordinate system.

## Key Insight

Because BaFT's edit is a weight over basis vectors that span a learned subspace, the edit's perturbation footprint is exactly the set of carriers whose basis coefficients are nonzero — so confining an edit to a carrier type is equivalent to a support constraint on the basis-weight vector, making locality an algebraic property of the edit rather than a post-hoc benchmark statistic.

## Method

**What it is.** CARL (Carrier-Anchored Representation Locality) is a procedure that assigns each basis vector of BaFT's learned subspace to a latent-knowledge carrier type, then constrains edits to a chosen carrier's basis support and reports the measured perturbation footprint per carrier. Inputs: a frozen LLM, a set of edit facts, a probe bank labeled by carrier type, and BaFT's learned subspace basis. Outputs: a carrier-support edit vector, a per-carrier footprint matrix, and a measured locality invariant.

**Load-bearing assumption (stated explicitly).** CARL assumes that each BaFT subspace basis vector b_i is functionally monosemous with respect to latent-knowledge carrier type: that a probe-loading argmax assignment A[i,c] correctly identifies which carrier an edit through b_i will perturb, so that a hard support mask over basis vectors is equivalent to confinement of perturbation to one carrier. This assumption is not proven; it is the object of the validation in Phase 1b and the surface-matched control in Phase 3. If it fails (basis vectors are polysemous across carriers, as superposition and polytope geometry suggest), the mask will either dump most vectors into 'shared' or arbitrarily split polysemous vectors, and the measured leakage L will reflect probe-set overlap rather than true carrier leakage.

**How it works.**

```pseudocode
# Phase 1: carrier typing of the subspace basis
B = BaFT_subspace_basis(model)            # shape [d_sub, d_model], from E1
for each probe p in probe_bank:            # probes typed by carrier (parametric / implicit / behavioral-access)
    c_p = carrier_label(p)                 # content x internal-carrier typing from E3
    r_p = residual_stream(model, p)        # representation at edit layer
# assign each basis vector b_i to the carrier whose probes load on it most
A[i, c] = mean_{p: c_p=c} |<r_p, b_i>|    # loading matrix [d_sub, n_carriers]
assign b_i -> argmax_c A[i, c]  if max_c A[i,c] > tau (tau=0.3*median loading)
                               else b_i -> 'shared'   # explicitly tagged, not silently dropped

# Phase 1b: causal validation of the loading-faithfulness assumption
for a held-out set of basis vectors b_i (random 10% of d_sub):
    ablate b_i (zero its coefficient in the residual stream at the edit layer)
    measure Delta_logit_i(p) for all probes p
    causal_effect[i, c] = mean_{p: c_p=c} |Delta_logit_i(p)|
report corr(A[i,c], causal_effect[i,c]) over held-out i and all c
# if corr < 0.3, the argmax assignment is not grounded; report and do not proceed to Phase 2

# Phase 2: carrier-support-constrained edit
for edit fact f with target carrier c_f:
    w = BaFT_input_dependent_weight(f)     # [d_sub], from E1/E6
    w_masked = w * support_mask(c_f)       # zero out basis vectors not assigned to c_f
    apply representation update delta = B^T (w_masked)   # rank-restricted edit

# Phase 3: footprint measurement
for each carrier c in carriers:
    F[c_f, c] = mean_{p in probes(c)} |Delta_logit(p)|   # measured perturbation, not predicted
# invariant check: is F[c_f, c] ~ 0 for c != c_f ?
report F, and the off-support leakage ratio  L = mean_{c!=c_f} F[c_f,c] / F[c_f,c_f]

# Phase 3b: surface-matched control to bound lexical confound
for each edit fact f:
    construct surface-matched but carrier-mismatched probes p' (same lexical overlap with f, different carrier label)
    F_control[c_f, c] = mean_{p' in probes(c)} |Delta_logit(p')|
report L_control = mean_{c!=c_f} F_control[c_f,c] / F_control[c_f,c_f]
# if L_control ~ L, the measured leakage is lexical overlap, not carrier leakage
```

**Why this design.** We chose to assign basis vectors to carriers by probe loading (Phase 1) rather than to train a disentanglement head, because the basis is already fixed by BaFT and the loading is a measurable sufficient statistic — accepting the cost that carriers with weak probe signal get tagged 'shared' and cannot be edited in isolation. We chose a hard support mask over a soft penalty on off-carrier weights because a hard mask makes the locality claim falsifiable as an exact zero-support statement; the cost is that edits needing cross-carrier coordination must be applied as multiple sequential masked edits. We chose to measure footprints empirically (Phase 3) rather than infer them from the mask, because the mask constrains the edit vector but not downstream propagation through MLPs (E4); the cost is that the invariant is measured, not proven, and can fail — which is the point. A domain expert would not describe this as a variant of BaFT: BaFT optimizes an editing-locality trade-off with an unconstrained input-dependent weight (E1), whereas CARL treats the weight's support as the object of study and asks whether carrier typing predicts that support.

**Why it measures what we claim.** The off-support leakage ratio L measures carrier confinement because the named assumption is that probe loading A[i,c] is a faithful proxy for which carrier basis vector b_i encodes — this assumption fails when a basis vector is polysemous across carriers (loads on two carriers above tau), in which case L reflects probe-set overlap rather than true leakage. The measured footprint F[c_f,c] measures the perturbation of carrier c because the assumption is that the probe bank for c is representative of c's carrier content — this fails when probe items are confounded with the edit fact's surface form, in which case F reflects lexical overlap. The support mask measures 'structural confinement' because the assumption is that BaFT's representation update at one layer is the dominant causal channel — this fails when MLP specialization (E4) routes information around the edited layer, in which case the mask reflects an incomplete intervention rather than a guarantee. The surface-matched control L_control measures the lexical confound because the assumption is that surface-matched but carrier-mismatched probes isolate lexical overlap — this fails when the control probes are not truly surface-matched, in which case L_control underestimates the confound.

## Contribution

(1) A carrier-anchored basis-typing procedure that maps BaFT's learned subspace basis vectors to latent-knowledge carrier types via probe loading, producing an explicit 'shared' residual class instead of forcing every basis vector into a carrier. (2) A carrier-support-constrained editing mechanism whose locality is stated as a support constraint on the basis-weight vector, together with a measured per-carrier footprint matrix and off-support leakage ratio that turn 'locality' from a benchmark score into a per-carrier measurable quantity. (3) An empirical design principle: whether an edit confined to carrier c leaves other carriers unperturbed is decidable per carrier, and the failure cases localize to polysemous basis vectors and MLP routing rather than to the edit magnitude.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | BaFT editing benchmarks (five scenarios, three LLMs) | Same substrate as the method's basis source |
| Primary metric | Off-support leakage ratio L per carrier | Directly measures the confinement claim |
| Secondary metric | Loading-faithfulness correlation corr(A, causal_effect) | Tests whether probe loading predicts causal effect |
| Baseline | Unconstrained BaFT | Tests whether carrier masking adds confinement over free weight |
| Baseline | Parameter-based editing (layer-localized) | Tests whether representation support beats global parameter effects |
| Baseline | Behavioral-comparison evidence only | Tests whether probe/intervention evidence beats answer-change detection |
| Ablation-of-ours | CARL with soft penalty instead of hard mask | Tests whether exact zero-support is doing the work |
| Control | Surface-matched carrier-mismatched probes (L_control) | Bounds lexical confound in L |

### Why this setup validates the claim

The central claim is that carrier typing of BaFT's subspace basis predicts which basis vectors carry which kind of latent knowledge, so that a support-constrained edit confines perturbation to the target carrier. The unconstrained BaFT baseline tests the sub-claim that the input-dependent weight alone does not confine edits: if BaFT already achieved low off-support leakage, carrier support would be redundant. The parameter-based editing baseline tests the sub-claim that the confinement problem is about representation support rather than parameter locality, since parameter edits have a global effect by construction (E1/E6). The behavioral-only baseline tests whether probe-and-intervention evidence (E3) detects leakage that answer-change comparisons miss. The soft-penalty ablation isolates the hard mask: if soft penalties match hard masks, the falsifiable zero-support statement is not what produces confinement. The loading-faithfulness correlation directly tests the load-bearing assumption: if predicted loading A[i,c] does not correlate with the measured causal effect of ablating b_i on carrier-c probes, then the argmax assignment is not grounded and L cannot be interpreted as carrier confinement. The surface-matched control L_control bounds the lexical confound: if L_control is close to L, the measured leakage is driven by surface-form overlap rather than carrier perturbation. The off-support leakage ratio L is the right metric because it is a ratio of measured perturbations, so it can fail in the direction the claim predicts rather than being a training-loss proxy.

### Expected outcome and causal chain

**vs. Unconstrained BaFT** — On a case where an edit fact targets one carrier (say a parametric fact) but BaFT's input-dependent weight spreads loading across shared and off-carrier basis vectors, BaFT produces measurable logit change on probes of unrelated carriers because its weight is unconstrained over the whole subspace. Our method instead zeroes the off-carrier support via the carrier mask, so we expect a clear drop in L for CARL relative to BaFT, concentrated on edits whose BaFT weight has high off-carrier mass, with parity on edits already confined. We also expect the loading-faithfulness correlation to be positive (corr > 0.3) on held-out basis vectors, confirming that probe loading predicts causal effect; if not, the comparison is uninterpretable.

**vs. Parameter-based editing** — On a case where a layer-localized parameter edit is applied to install a fact, the baseline produces broad perturbation because edited parameters affect all inputs indiscriminately, so probes of unrelated carriers shift even when the fact is unrelated. Our method instead restricts the representation update to the target carrier's basis support, so we expect CARL to show near-zero off-support footprints where the parameter baseline shows nonzero leakage, with the gap largest on edits whose target carrier is well-separated in probe loading. The surface-matched control L_control should be substantially lower than L for CARL but not for the parameter baseline, indicating that CARL's confinement is not a lexical artifact.

**vs. Behavioral-comparison evidence only** — On a case where a rephrased question disrupts factual recall but the underlying knowledge is intact, the behavioral baseline reports a knowledge change because it only sees answer flips, missing that the carrier was never perturbed. Our method instead measures perturbation directly on carrier-typed probes, so we expect CARL's footprint matrix to show low off-support leakage on cases where behavioral comparison would falsely flag a change, revealing the baseline's blind spot rather than a difference in editing success. The loading-faithfulness correlation and surface-matched control together ensure that this low leakage is attributable to carrier confinement rather than probe-set overlap or lexical confound.

### What would falsify this idea

If CARL's off-support leakage ratio L is uniform across carrier pairs and matches unconstrained BaFT, rather than being concentrated low where probe loading separates carriers and high where basis vectors are polysemous, then carrier typing does not predict basis support and the central claim is wrong. A second falsifier: if the soft-penalty ablation matches the hard mask on L, the exact zero-support statement is not what produces confinement. A third falsifier: if the loading-faithfulness correlation is weak (corr < 0.3) or if L_control is close to L, then L reflects probe-set overlap or lexical overlap rather than carrier leakage, and the method's diagnostic is not grounded.

## References

1. Understanding and Harnessing Latent Knowledge in Large Foundation Models
