# Certified Subspace Distillation for Cross-Business Non-Interference in Retail Multimodal LLMs

## Motivation

Progressive multi-business recipes such as the one in JoyAI-Retail-VL (arxiv:2612.16321) treat cross-business consolidation conflicts as a data-ordering problem, relying on iterative SFT, RL, and multi-business on-policy distillation to 'balance' domain mastery and general capability. Because parameter updates from a new business are unconstrained in the shared parameter space, previously certified business capabilities can drift even when the aggregate loss is non-increasing; the recipe offers no structural guarantee of cross-business non-interference. This is the same gap visible across the multimodal-LLM branch (e.g., SymDPO, arxiv:2411.11909, must force models to actually use multimodal context rather than textual shortcuts), where capability retention is assumed rather than enforced.

## Key Insight

If each business's certified capability set is associated with a fixed low-dimensional parameter subspace estimated from its own certified-data gradients, then projecting every new-business distillation update onto the orthogonal complement of previously certified subspaces makes non-interference a structural invariant of the update rule rather than an emergent property of data ordering.

## Method

**(A) What it is.** Certified Subspace Distillation (CSD) is a wrapper around the multi-business on-policy distillation stage of JoyAI-Retail-VL. Inputs: the current model family checkpoint θ, a set of previously certified business capability sets {B_1,...,B_{k-1}} each with a held-out certified evaluation set D_i (|D_i| = 512 examples) and its recorded pass vector, and a new business B_k with its distillation data. Outputs: an updated checkpoint θ' together with a per-business certificate (subspace basis U_i, drift bound, measured certified accuracy).

**(B) How it works.**

```pseudocode
# Phase 1: certify existing businesses (once per business, at its certification time)
for each certified business i in {1..k-1}:
    # gradient sketch on certified data: fixed 2k-sample subset of D_i, rank r_i <= 64 via randomized SVD
    G_i = stack( grad_theta( loss(x) ) for x in D_i[:2048] )        # 2048 x P
    U_i = randomized_svd_top_r_left(G_i, r_i=min(64, energy=0.90))   # P x r_i, orthonormal
    acc_i = eval(model, D_i)                                         # certified pass vector
    store certificate C_i = (U_i, acc_i, D_i hash)

# Phase 2: constrained distillation for new business k
# Load-bearing assumption (stated explicitly): the top singular directions of G_i (energy 0.90)
# span the parameter directions that control business i's certified accuracy, so that projecting
# new-business updates onto their orthogonal complement leaves business i's certified capability
# unchanged. This assumption is verified empirically in Phase 2b below, not asserted.
theta <- theta0                                             # start from pre-distillation checkpoint
for step t in 1..T:                                         # T=2000, lr=1e-5
    batch = sample(distill_data_k, on_policy=True)          # rollouts from current theta
    g = grad_theta( distill_loss(batch) )                   # P-dim gradient
    # project out every previously certified subspace
    for i in 1..k-1:
        g <- g - U_i (U_i^T g)                              # exact orthogonal projection
    theta <- theta - lr * g
    # Phase 2b: causal verification loop (every 200 steps)
    if t % 200 == 0:
        for each previous business i:
            acc_i' = eval(model, D_i)
            if acc_i' < acc_i - eps:                        # eps=0.5 pt
                # expand U_i by the measured update directions responsible
                delta = theta - theta0
                # re-estimate subspace from the actual parameter delta that changed D_i predictions
                G_i' = stack( grad_theta( loss(x) ) for x in D_i[:2048] )  # on current model
                U_i <- orthonormalize( [U_i, top_r_left_singular_vectors(G_i', energy=0.90)] )
                # add offending gradient directions to U_i
                U_i <- orthonormalize( [U_i, delta] )
                # re-project current theta to remove newly identified sensitive directions
                theta <- theta - U_i (U_i^T (theta - theta0))

# Phase 3: post-hoc certificate emission
for each previous business i:
    acc_i' = eval(model, D_i)
    drift_i = || theta' - theta0 restricted to span(U_i) ||_2
    emit certificate(C_i, acc_i', drift_i, pass = acc_i' >= acc_i - eps)   # eps=0.5 pt
```

**(C) Why this design.** We chose to estimate each business's subspace from gradients on its own certified data rather than from a learned disentanglement head, because the certified data is the only distribution on which the capability claim is made, so the subspace is intended to contain the directions in which that claim is sensitive; the cost is that the subspace is data-dependent and must be recomputed if the certified set changes. We chose exact orthogonal projection over a soft penalty (e.g., KL-to-previous-checkpoint or gradient-conflict weighting as in PCGrad), because a soft penalty only biases the update and cannot yield a per-business certificate, accepting that hard projection may slow new-business learning when the new and old subspaces genuinely overlap. We chose a fixed energy threshold (0.90) for subspace rank rather than a fixed rank, because different businesses have different intrinsic dimensionalities (a 4B dense vs. 35B-A3B MoE), accepting that rank estimation introduces a hyperparameter that must be validated per business. We chose on-policy rollouts during distillation (retaining JoyAI-Retail-VL's recipe) rather than offline distillation, because the conflict the recipe targets is distributional; this keeps the constraint applied to the actual update distribution, at the cost of higher compute. A domain expert would not describe CSD as a variant of PCGrad or of DPO-style preference optimization: those methods *reweight or reorder* conflicting gradients, whereas CSD *removes* the certified-sensitive directions from the update and emits a per-business certificate whose validity is checked post hoc.

**(D) Why it measures what we claim.** The computational quantity `U_i^T g` measures the component of the new-business update that can alter business i's certified capability because the assumption is that the certified loss landscape near θ0 is locally quadratic with curvature captured by the top singular directions of the certified-data gradient matrix; this assumption fails when the certified evaluation is highly nonlinear in θ (e.g., a capability that flips discontinuously under a small perturbation), in which case `U_i^T g` reflects only first-order sensitivity and the post-hoc drift_i check is the actual arbiter. The quantity `drift_i = ||θ' - θ0 restricted to span(U_i)||` measures certified-capability preservation because the assumption is that movement within span(U_i) is the dominant cause of certified-accuracy change; this fails when a business's capability depends on parameters outside span(U_i) (e.g., shared visual encoder features), in which case drift_i under-reports and the measured acc_i' is the ground truth. The quantity `acc_i' >= acc_i - eps` measures the certificate's validity because the assumption is that D_i is a representative held-out sample of the certified capability; this fails under distribution shift in the certified set, in which case the certificate reflects performance on a stale distribution rather than the deployed business capability. The Phase 2b causal verification loop operationalizes the load-bearing assumption by empirically checking acc_i' after each projection step and expanding U_i when the assumption fails, so the certificate is emitted only after empirical confirmation rather than asserted from first-order geometry.

## Contribution

['A constrained distillation mechanism (CSD) that estimates per-business certified subspaces from certified-data gradients and projects new-business distillation updates onto their orthogonal complement, converting cross-business non-interference from a data-ordering artifact into a structural property of the update rule.', "A per-business capability-preservation certificate emitted at training time, pairing each business's subspace basis with a post-hoc measured drift and certified-accuracy delta, giving deployment a checkable artifact rather than an aggregate loss curve.", 'A design principle for retail multimodal foundation-model families: capability sets should be certified jointly with the subspace on which they are defined, so that later business additions are constrained by construction rather than by re-tuning the progressive recipe.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Sequential multi-business e-commerce certification suite (5 businesses, |D_i|=512 held-out per business) | Stresses sequential capability stacking with held-out per-business sets |
| Primary metric | Worst-business certified accuracy retention | Captures the guarantee CSD claims, not average |
| Baseline | JoyAI-Retail-VL sequential distillation (no constraint) | Tests whether unconstrained updates actually cause drift |
| Baseline | PCGrad-style gradient conflict reweighting | Tests whether reweighting suffices versus removal |
| Baseline | KL-to-previous-checkpoint soft penalty | Tests whether soft bias yields certificate-level preservation |
| Baseline | GEM/OGD-style gradient-episodic-memory projection | Tests whether standard projection suffices versus CSD's certificate |
| Baseline | Null-space projection continual learning | Tests whether any null-space method yields per-business certificate |
| Ablation-of-ours | CSD with random orthonormal subspaces | Tests whether certification depends on gradient-derived subspaces |
| Ablation-of-ours | CSD with energy threshold 0.99 vs. 0.90 | Tests sensitivity of rank choice |

### Why this setup validates the claim

The central claim is that projecting out gradient-derived certified subspaces preserves each prior business's certified accuracy while still permitting new-business learning, and that this preservation is *certifiable* rather than incidental. The dataset must therefore be a sequence of businesses with disjoint held-out certified sets, so that drift on business i can be measured after business k is learned; a single mixed benchmark would confound drift with transfer. The primary metric is worst-business retention rather than mean accuracy, because the claim is a per-business guarantee: a method could raise the mean while silently degrading one business, which is exactly the failure CSD targets. The unconstrained JoyAI-Retail-VL baseline tests whether drift is real; PCGrad tests whether reweighting (the soft alternative) is sufficient; the KL baseline tests whether any soft regularizer suffices; the GEM/OGD and null-space baselines test whether standard projection methods already achieve the same retention without the certificate, so that CSD's novelty is scoped to the certificate construction; the random-subspace ablation tests whether the gradient-derived basis is doing the work or whether any projection helps. If CSD's advantage is uniform across all baselines and all businesses, the mechanism story is wrong.

### Expected outcome and causal chain

**vs. JoyAI-Retail-VL sequential distillation** — On a case where business k's distillation data overlaps in parameter sensitivity with business i's certified set (e.g., both depend on fine-grained visual attribute recognition), the unconstrained baseline updates those shared directions freely, so certified accuracy on business i drops noticeably after k is trained. Our method instead removes exactly those directions from the gradient because U_i captures them, so we expect near-parity on business i's certified set with a visible gap concentrated on the overlapping businesses, and no gap on businesses whose subspaces are near-orthogonal to k's update.

**vs. PCGrad-style reweighting** — On the same overlapping case, PCGrad detects the conflict and reweights the update, but reweighting only reduces the magnitude of the conflicting component rather than eliminating it, so repeated steps accumulate drift on business i. Our method instead zeroes the component in one projection, so we expect the baseline to show gradual monotone degradation across steps while ours stays flat, with the divergence widening as the number of sequential businesses grows.

**vs. KL-to-previous-checkpoint penalty** — On a case where business k genuinely needs to move in a direction that also matters for business i, the KL penalty trades off new-business learning against retention with a single scalar weight, so it either under-constrains (drift persists) or over-constrains (business k underfits). Our method instead constrains only the certified-sensitive subspace and leaves the orthogonal complement free, so we expect a better retention/new-business frontier: comparable new-business accuracy with strictly better worst-business retention at matched new-business performance.

**vs. GEM/OGD-style gradient-episodic-memory projection** — GEM/OGD stores past gradients and projects updates to avoid increasing past losses, but it does not emit a per-business certificate or use an energy-thresholded rank per business. On the same sequential suite, we expect GEM/OGD to achieve retention comparable to CSD on businesses whose sensitive directions are captured by its memory, but to lack the certificate's actionable drift bound; thus CSD's advantage is in certificate validity (correctly predicting which businesses degrade) rather than raw retention alone.

**vs. Null-space projection continual learning** — Null-space methods project onto the null space of past inputs' gradients, which may over-constrain new-business learning when the null space is small. We expect CSD to match or exceed null-space retention while allowing better new-business accuracy because CSD projects only the certified-sensitive subspace (energy 0.90) rather than the full null space, and to provide a certificate that null-space methods do not.

**vs. CSD with random subspaces (ablation)** — If any orthonormal projection preserved certification, the random-subspace variant would match ours. We expect it to fail on businesses whose certified sensitivity lies in low-rank gradient directions that random subspaces miss, producing retention gaps on those businesses specifically, which would confirm the basis must be gradient-derived.

**vs. CSD with energy threshold 0.99** — Raising the energy threshold increases rank r_i, potentially over-constraining new-business learning. We expect 0.99 to yield slightly better retention but worse new-business accuracy, confirming the 0.90 threshold as a trade-off point.

### What would falsify this idea

If CSD's retention advantage over the unconstrained baseline is uniform across all businesses rather than concentrated on businesses whose certified subspaces overlap the new update, the mechanism story is wrong and the gain is attributable to something other than certified-subspace projection. Equally falsifying: if the random-subspace ablation matches CSD on all businesses, the gradient-derived subspace is not doing the work the claim requires.

## References

1. JoyAI-Retail-VL: E-Commerce Native Multimodal Foundation Models
