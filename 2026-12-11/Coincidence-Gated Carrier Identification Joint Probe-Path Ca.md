# Coincidence-Gated Carrier Identification: Joint Probe-Path Causal Agreement for Latent Knowledge

## Motivation

The latent-knowledge framework of 'Understanding and Harnessing Latent Knowledge in Large Foundation Models' (arxiv:2612.17246) treats probe recovery and component/path interventions as complementary evidence, so a concept's 'internal carrier' is never forced to be a single object: a probe may decode a value from one direction while targeted interventions implicate a different computational path, and the framework has no criterion to reject the pair as non-identifying. This is structural, not incidental — the two evidence types are collected under different access conditions and never placed in a joint causal test, so latent knowledge remains observational and the framework's taxonomy stays descriptive rather than an identified causal-carrier theory. The same gap recurs across the tree: geometry work (E2) recovers linear concept directions without testing whether those directions are the paths the model actually uses, and editing work (E1, E6) intervenes on representations without requiring the intervened subspace to coincide with a probe-recoverable concept direction.

## Key Insight

A concept has a single identified carrier exactly when the probe-decoded direction and the intervention-implicated path are the same object under a joint counterfactual — activation patching along the path must reproduce the probe-decoded value and probe-direction ablation must reproduce the path's causal effect — and this coincidence is a testable invariant, not an assumption.

## Method

**What it is.** CGC (Coincidence-Gated Carrier identification) takes a model M, a concept c with probe-recoverable values, and a candidate component/path set {P_k}, and outputs either a single identified carrier (a direction d* together with a path P*) or a rejection verdict stating that no single carrier is identified for c. It operationalizes the latent-knowledge framework's 'internal carrier' as a coincidence condition between two independently measured causal quantities.

**Load-bearing assumption (stated explicitly).** The probe→path term in Phase 3b assumes that linear ablation of the probe direction d* at layer l* removes exactly the concept component of the activation and nothing else, so that any drop in a path's causal effect delta_k after ablation is attributable to mediation by d* rather than to collinearity with other task-relevant directions at that layer. This assumption is generically false under superposition and non-orthogonal concept geometry (E2 shows categorical concepts form polytopes and hierarchical concepts are non-orthogonal; E1/E6 show representation-level linear updates have global, non-local effects). CGC therefore does not use a raw ablation ratio; it uses a collinearity-controlled mediation contrast (Phase 3b below), and it reports the raw ratio only as a diagnostic.

**How it works.**

```pseudocode
INPUT: model M, concept c with labeled probe set D_c (n=200 examples, 50/50 split train/held-out),
       candidate path set {P_k}, layer set L (all residual-stream layers)
OUTPUT: identified carrier (d*, P*) or REJECT(c)

PHASE 1 — Probe direction recovery (independent of paths):
  for each layer l in L:
    fit linear probe w_l on activations a_l(x) for x in D_c        # logistic regression, L2=1e-3, no bias
    record held-out probe accuracy acc_l on the 100 held-out examples
  d* = w_{l*} where l* = argmax_l acc_l, with acc_{l*} >= 0.85 required
  (if no layer reaches 0.85: REJECT(c) — no probe-recoverable direction)
  # Collinearity control set: at layer l*, collect the top-r (r=10) principal directions
  # of the held-out activation covariance that are NOT d*; call this subspace C_{l*}.
  # Also record a matched-norm random direction u (sampled uniformly on the sphere,
  # rescaled to ||d*||) and a matched-norm orthogonal control direction v = d*_perp
  # (the component of a random direction orthogonal to d*).

PHASE 2 — Path imputation (independent of probe):
  for each candidate path P_k (attention head set + MLP block set, enumerated over
      all layers and all heads/neurons in the top-2 layers by probe accuracy):
    run activation patching: replace P_k's outputs with those from a
      contrastive input x' (opposite concept value), measure logit-diff delta_k
      (mean over 100 contrastive pairs; delta_k = logit(target) - logit(source))
  rank paths by |delta_k|; retain top-m paths (m=3) with delta_k >= 0.1

PHASE 3 — Joint coincidence test (the gate):
  For each retained P_k and the probe direction d*:
    (3a) Path->Probe: patch P_k along the contrastive input; decode the
         patched activation with the frozen probe w_{l*}; require the decoded
         value to flip to x'’s value in >= 80% of patched trials (100 trials).
    (3b) Probe->Path (collinearity-controlled mediation):
         Compute four ablation conditions on a_{l*}:
           (i)   ablate d* only:            delta_k^{d*}
           (ii)  ablate C_{l*} only:        delta_k^{C}
           (iii) ablate d* while projecting out C_{l*}: delta_k^{d*|C}
           (iv)  ablate matched-norm random u: delta_k^{u}
           (v)   ablate matched-norm orthogonal v: delta_k^{v}
         Define the mediation contrast:
           M_k = (delta_k - delta_k^{d*|C}) - max( delta_k - delta_k^{u}, delta_k - delta_k^{v} )
         Require M_k / delta_k >= 0.70 (i.e., the concept-specific drop exceeds
         the generic-perturbation drop by at least 70% of the unablated effect).
         Report raw ratio (1 - delta_k^{d*}/delta_k) as a diagnostic only.
  Coincidence score kappa_k = min( (3a flip rate), (M_k / delta_k) )
  IF max_k kappa_k >= 0.75:  return (d*, P_{argmax kappa})
  ELSE: REJECT(c)  # probe and path disagree on the carrier
```

**Why this design.** We chose a two-sided coincidence gate over the latent-knowledge framework's one-sided evidence aggregation (probe recovers, intervention implicates, treat as complementary) because a single-sided test cannot distinguish a carrier from a coincidental correlate — accepting the cost that some concepts with genuine but noisy carriers are rejected. We chose a frozen probe at a fixed layer over a jointly trained probe-and-path model because joint training would let the probe drift toward whatever the path happens to encode, manufacturing agreement rather than testing it, accepting the cost that layer selection is greedy and may miss multi-layer carriers. We chose a symmetric min() over the two coincidence directions rather than an average, because an average lets a strong path-to-probe match mask a weak probe-to-path match, accepting the cost that kappa is conservative and the 0.75 threshold is set by held-out calibration rather than derived. We chose a collinearity-controlled mediation contrast (M_k) over a raw ablation ratio because the load-bearing assumption of clean single-direction ablation is generically false under non-orthogonal concept geometry (E2) and global linear-update effects (E1/E6), so the raw ratio conflates mediation with collateral damage; the contrast subtracts the drop produced by matched-norm random and orthogonal control directions, accepting the cost that the mediation test now requires three additional ablation passes per path. A domain expert would not describe CGC as a variant of the latent-knowledge synthesis (arxiv:2612.17246), because that framework never places probe and intervention evidence in a joint counterfactual — it compares them as separate evidence types — whereas CGC's output is undefined unless the two agree, which is a different object than either evidence type alone.

**Why it measures what we claim.** The coincidence score kappa measures 'single identified carrier' because the assumption that activation patching along P_k is a valid intervention on the concept (i.e., P_k is on the concept's causal path and not merely correlated with it) makes the patched probe decode equivalent to a counterfactual on the carrier; this assumption fails when P_k is a downstream readout that happens to correlate with the concept, in which case kappa reflects path-concept correlation rather than path-concept causation. The mediation contrast M_k / delta_k measures 'the path's causal effect is mediated by the probe direction' because the assumption that the concept-specific drop (delta_k - delta_k^{d*|C}) exceeds the generic-perturbation drop (delta_k - delta_k^{u} or delta_k - delta_k^{v}) only when d* mediates the path's effect makes the contrast equivalent to mediation net of collinearity; this assumption fails when d* is correlated with other task-relevant directions at the same layer AND those directions are not captured by the top-r covariance subspace C_{l*}, in which case the contrast reflects residual collinearity rather than mediation. The probe flip rate in (3a) measures 'the probe direction is sufficient to carry the concept through the path' because the assumption that the contrastive input differs only in the concept value makes the flip attributable to the concept; this assumption fails when the contrastive pair differs in incidental surface features, in which case the flip rate reflects surface-feature sensitivity rather than concept transport.

## Contribution

["A coincidence-gated carrier identification procedure (CGC) that converts the latent-knowledge framework's descriptive 'internal carrier' into a testable single-carrier object via a symmetric two-sided joint counterfactual (path-to-probe decode and probe-to-path ablation), with an explicit rejection verdict when the two evidence types disagree.", 'A design principle: probe-path agreement is a necessary condition for an identified carrier, and rejecting concepts with kappa below threshold yields a subset of concepts on which the latent-knowledge taxonomy is causally identified rather than merely descriptive.', 'A reusable audit protocol — the kappa score and rejection verdict — that can be applied to any probe-plus-intervention study to report whether its claimed carrier is single or aggregated.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset (primary) | Synthetic concepts with known injected carriers: 100 concepts, each defined by a random direction d_true injected into a designated MLP block P_true of a 2-layer transformer trained on a controlled task; ground-truth carrier is (d_true, P_true) by construction. | Makes precision computable: the true carrier is known, so a returned carrier is a true positive iff it matches both d_true (cosine similarity >= 0.9) and P_true (exact block match). |
| Dataset (secondary) | WordNet concept hierarchy, stratified subset of 100 concepts across 5 hierarchy depths (20 per depth), drawn from the 900+ set used in E2/E8. | Tests whether the gate generalizes beyond synthetic injection to natural hierarchical concepts; stratification ensures depth coverage. |
| Dataset (tertiary) | One multi-valued categorical concept set (e.g., 5-way animal category) using the polytope formalization from E2: 50 examples per category, 250 total. | Tests whether the identification criterion extends beyond binary contrasts to categorical concepts. |
| Primary metric | Carrier-identification precision on held-out concepts (true positives / returned carriers), with ground truth from synthetic injection (primary) or from the WordNet depth-stratified labeling protocol (secondary). | Directly tests the coincidence gate's central claim; precision is the quantity that moves only if the gate discriminates carriers from correlates. |
| Secondary metric | Coverage (fraction of concepts for which a carrier is returned, i.e., not REJECT). | Required to interpret precision: a method that rejects everything has undefined precision. |
| Baseline | One-sided probe-only carrier attribution (returns d* at l* whenever acc_l* >= 0.85; path set to the top patched path without Phase 3). | Tests whether joint coincidence beats probe evidence alone. |
| Baseline | One-sided intervention-only carrier attribution (returns top patched path P_k whenever delta_k >= 0.1; direction set to the probe direction without Phase 3). | Tests whether joint coincidence beats patching evidence alone. |
| Baseline | Latent-knowledge evidence aggregation (separate evidence types: accept if probe accuracy >= 0.85 OR delta_k >= 0.1, with no joint counterfactual). | Tests claim that joint counterfactual differs from aggregation. |
| Ablation-of-ours | CGC with averaged kappa instead of symmetric min. | Tests conservatism claim of the min() gate. |
| Ablation-of-ours | CGC with raw ablation ratio (1 - delta_k^{d*}/delta_k) instead of collinearity-controlled M_k / delta_k. | Tests whether the collinearity control is doing the work claimed. |
| Calibration | Sweep each threshold (probe accuracy 0.70–0.95 in steps of 0.05; delta_k 0.05–0.30 in steps of 0.05; flip rate 0.60–0.95 in steps of 0.05; mediation drop 0.50–0.90 in steps of 0.05; kappa 0.50–0.90 in steps of 0.05) on a held-out concept split (20 synthetic + 20 WordNet concepts), report precision-coverage curves. | Grounds the chosen operating points empirically rather than asserting them. |
| Compute budget | Primary synthetic experiment: 1 GPU (A100 40GB), ~4 GPU-hours for training 100 injected models + ~2 GPU-hours for CGC evaluation. WordNet subset: ~6 GPU-hours on one A100 for probe fitting and patching across 100 concepts. Multi-valued set: ~2 GPU-hours. Total ~14 GPU-hours. | Feasible for a grad student before scaling to the full 900+ set. |

### Why this setup validates the claim

The design pits CGC's joint counterfactual against the three evidence regimes it claims to improve on, and it makes the precision claim measurable by constructing synthetic concepts with known injected carriers so that a returned carrier can be scored as a true positive or false positive against ground truth. The probe-only baseline tests the sub-claim that probe recovery alone cannot separate carriers from correlates: it will attribute a direction wherever the probe is accurate, including directions that patching shows are downstream readouts. The intervention-only baseline tests the symmetric sub-claim: patching implicates paths without checking that the probe direction mediates them, so it will accept paths whose effect survives d* ablation. The latent-knowledge aggregation baseline is the closest prior object, and it tests whether placing the two evidence types in a joint counterfactual (output undefined unless they agree) buys anything over treating them as complementary. The averaged-kappa ablation isolates the min() gate, and the raw-ratio ablation isolates the collinearity control, so any gain attributable to conservatism or to mediation-net-of-collinearity is visible rather than confounded with the coincidence test itself. Precision on held-out concepts is the right metric because the claim is about identification, not coverage: a method that returns carriers liberally can score high recall while violating the very carrier/correlate distinction CGC exists to enforce, so precision is the quantity that moves only if the gate actually discriminates. Coverage is reported alongside precision so that the reader can see the rejection cost, and the calibration sweep on a held-out split ensures the operating points are empirically grounded.

### Expected outcome and causal chain

**vs. One-sided probe-only carrier attribution** — On a synthetic concept whose probe direction is accurate at layer l* but whose top patched path is a downstream readout (i.e., P_true is not the top patched path), the probe-only baseline returns that direction as the carrier because high held-out probe accuracy is its entire acceptance criterion. Our method instead runs Phase 3b, ablating d* and requiring the concept-specific mediation contrast M_k / delta_k to reach 0.70, so the downstream readout fails the mediation test and is rejected. We expect a noticeable precision gap concentrated on concepts where probe accuracy and path effect dissociate, with near-parity on concepts where the two coincide.

**vs. One-sided intervention-only carrier attribution** — On a concept where patching a path produces a large logit-diff but the patched activation does not decode to the contrastive value under the frozen probe, the intervention-only baseline accepts the path because |delta_k| alone clears its threshold. Our method instead requires the 3a flip rate to reach 80%, so a path that shifts logits without transporting the concept through the probe direction is rejected. We expect the gap to concentrate on concepts with strong path effects but weak probe transport, and parity where flip rate and delta agree.

**vs. Latent-knowledge evidence aggregation** — On a concept where probe evidence is strong and intervention evidence is weak (or vice versa), the aggregation baseline combines them into a positive verdict because it treats the two as complementary evidence types. Our method instead returns REJECT(c) whenever max_kappa falls below 0.75, since its output is undefined without agreement. We expect aggregation to show higher coverage but lower precision, with the divergence concentrated on concepts where the two evidence types disagree — exactly the subset where a carrier claim is least defensible.

**vs. CGC with averaged kappa** — On a concept where the path→probe flip rate is high (0.95) but the probe→path mediation contrast is low (0.40), the averaged-kappa ablation returns a carrier because the average (0.675) is close to the 0.75 threshold and may clear it under calibration, whereas the symmetric min() returns 0.40 and rejects. We expect the averaged-kappa ablation to show higher coverage but lower precision on the dissociation subset, confirming the conservatism claim.

**vs. CGC with raw ablation ratio** — On a concept where d* is collinear with other task-relevant directions at layer l* (as expected under E2's non-orthogonal geometry), the raw ratio (1 - delta_k^{d*}/delta_k) is inflated by collateral damage and may clear 0.70 even when the concept-specific mediation contrast M_k / delta_k is below 0.70. We expect the raw-ratio ablation to show higher precision than the one-sided baselines but lower precision than the collinearity-controlled CGC on the collinear subset, confirming that the control is doing the work claimed.

### What would falsify this idea

If CGC's precision gain over the one-sided baselines is uniform across concepts rather than concentrated on the subsets where probe accuracy and path effect dissociate, the coincidence gate is not doing the discriminating work claimed and the improvement is attributable to something else. Equivalently, if the averaged-kappa ablation matches the symmetric min() gate on those dissociation subsets, or if the raw-ratio ablation matches the collinearity-controlled CGC on the collinear subset, the corresponding design argument fails.

## References

1. Understanding and Harnessing Latent Knowledge in Large Foundation Models
