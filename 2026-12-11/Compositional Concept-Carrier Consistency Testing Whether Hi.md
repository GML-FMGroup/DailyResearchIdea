# Compositional Concept-Carrier Consistency: Testing Whether Hierarchical Concept Geometry Predicts Multi-Hop Knowledge Carriers in LLM MLPs

## Motivation

Across the geometric-representation line (E2 estimates polytopes and directions for 900+ WordNet concepts but never tests whether these compose across hierarchical depth) and the latent-knowledge framework (E3, which invokes path-level and multi-hop carriers but supplies no geometric operationalization of them), no existing work establishes that localized concept representations actually compose into the carriers multi-hop reasoning invokes. The specialization line (E4/E7) shows MLP parameters cluster by knowledge type but does not connect that clustering to any geometric or compositional structure, so the field has three disconnected vocabularies for the same underlying phenomenon and cannot tell whether 'composed concept direction' and 'multi-hop carrier' name the same object. This is a structural gap, not a local limitation: each branch assumes its own representation is the load-bearing one without a cross-branch consistency test.

## Key Insight

If concept geometry is the substrate that multi-hop carriers are built from, then the representation estimated for a parent concept must be recoverable as a specific composition of its children's representations along the exact MLP-parameter path the model uses at the deeper reasoning step, and this recoverability is a falsifiable invariant that either holds or fails per concept pair.

## Method

**What it is.** C4 (Compositional Concept-Carrier Consistency) is a measurement-and-intervention procedure that, for each hierarchically related concept pair (parent c_p, child set {c_i}) from WordNet, estimates child concept vectors/directions, estimates the parent vector, and then tests whether the parent representation is recoverable as a path-composition of child representations through the specific MLP parameter subset the model actually routes through on multi-hop probes — producing a per-pair consistency score and a causal-necessity verdict.

**Load-bearing assumption (stated explicitly).** C4 assumes that the parent concept's residual-stream representation is recoverable, up to a fixed cosine-weighted linear composition, as the product of the MLP weight matrices along the activation-magnitude-localized multi-hop path applied to the children's concept vectors — i.e., that concept geometry composes linearly through the same MLP blocks the probe routes through. This assumption is not verified by E2 (which formalizes binary/categorical geometry but never compositional closure under MLP weight products), is in tension with E1/E6 (parameter-level updates have global, input-indiscriminate effects), and is challenged by E4/E7 (MLP knowledge is distributed by specialization, not concentrated in a k_paths=8 subset). C4 therefore treats this assumption as falsifiable per pair and reports the verdicts that expose its failure; the calibration and null-model checks below are part of the method, not post-hoc analysis.

**How it works.**

```pseudocode
INPUT: model M (Gemma-2-9B, LLaMA-3-8B), WordNet hierarchy H, probe set P
HYPERPARAMS: n_concepts=900, layer_band=[l0..l1] (all MLP layers; pilot scan on 100 concepts selects middle-to-late subset for full run), tau_consistency=0.6, k_paths=8, n_null_shuffles=100, n_random_paths=20, calib_split=0.2

PHASE 0 — Calibration and null models (run before any consistency score):
  split H into fit_split (80%) and heldout_split (20%) by WordNet subtree
  for each probe p in P:
    path(p) = top-k_paths MLP parameter blocks by |a_l(p)| aggregated over p's tokens
    # activation-magnitude localization (proxy); causal patching validation below
  build null_path_random(p): 20 size-matched random MLP block subsets
  build null_hierarchy_shuffled: 100 random re-assignments of child sets to parents
  # operator calibration: fit a held-out linear composition operator W_calib on fit_split
  #   W_calib = argmin sum_{(c_p,{c_i}) in fit_split} || v_cp - sum_i w_i (W_path(p) @ v_ci) ||^2
  #   with w_i = softmax_i(v_ci . v_cp) FIXED; W_calib is a single global linear map
  #   (no per-pair training) used only to check that the fixed cosine-weighted sum is
  #   not trivially dominated by an arbitrary operator; report cos(v_hat_p, v_cp) with
  #   and without W_calib on heldout_split

PHASE 1 — Estimate concept representations (per E2 protocol):
  for each concept c in H:
    v_c = mean residual-stream activation over contrastive prompts for c
    d_c = direction for binary-contrast children (e.g. male/female)
    Poly_c = convex hull of {v_c'} for categorical children c' of c

PHASE 2 — Localize the carrier path for each multi-hop probe:
  for each probe p in P (two-hop: 'A is-a B, B has-property X'):
    run p; record per-MLP-layer activation contribution a_l(p)
    path(p) = top-k_paths MLP parameter blocks by |a_l(p)| aggregated over p's tokens
    # causal-patching validation: for each block in path(p), patch its activation from
    # a no-op run and record the change in probe logit; retain only blocks whose
    # patching effect exceeds the 95th percentile of the random-path null distribution
    # (n_random_paths=20); blocks failing this are dropped from path(p)
    # this is the 'carrier' the latent-knowledge framework (E3) invokes

PHASE 3 — Test compositional recoverability:
  for each (c_p, {c_i}) with a multi-hop probe p that requires c_p:
    v_hat_p = Compose({v_ci}, path(p))   # see Compose below
    score(c_p) = cos(v_hat_p, v_cp)
    # Compose: v_hat_p = sum_i w_i * (W_path(p) @ v_ci), where
    #   W_path(p) = product of the MLP weight matrices in path(p),
    #   w_i = softmax over children of (v_ci . v_cp), FIXED (no training)
    # null check: score_null(c_p) = cos(Compose({v_ci}, null_path_random(p)), v_cp)
    #   averaged over n_random_paths; report score - score_null as the calibrated score
    # hierarchy null: score_shuf(c_p) = cos(Compose({v_cj}, path(p)), v_cp) where {c_j}
    #   are children of a randomly chosen other parent; averaged over n_null_shuffles

PHASE 4 — Causal-necessity intervention:
  for each pair with calibrated score >= tau_consistency:
    ablate path(p) MLP blocks; re-measure score and task accuracy
    # controls (run alongside target ablation):
    #   (a) size-matched random MLP block subset (n_random_paths=20)
    #   (b) localized path of a semantically unrelated concept c' (same size)
    #   report score-drop and accuracy-drop for target and both controls
    if target score-drop > 95th percentile of control score-drops AND
       target accuracy-drop > 95th percentile of control accuracy-drops -> CONSISTENT
    if target score-drop > 95th percentile of controls but accuracy-drop does not
       exceed controls -> DECOUPLED
    if neither exceeds controls -> INCONCLUSIVE

OUTPUT: consistency_score(c_p) in [-1,1] (calibrated against random-path and shuffled-hierarchy nulls), causal_verdict in {CONSISTENT, DECOUPLED, INCONCLUSIVE}
```

**Why this design.** We chose a *fixed* composition rule (weighted sum of path-projected child vectors, weights from cosine similarity) over a *learned* composition head because a learned head would absorb the very signal we are testing for and make the consistency score circular; the cost is that a genuinely nonlinear composition would be scored as inconsistent, which we accept as a conservative bias toward falsification. We chose to localize the carrier path by activation magnitude over the *actual* multi-hop probe rather than over a synthetic single-hop prompt because E3's framework explicitly distinguishes path-level carriers from component-level ones, and a single-hop localization would test the wrong object; the cost is higher variance in path localization, which we mitigate with k_paths=8 and with the causal-patching validation in Phase 2. We chose an *ablation* causal-necessity check over a probe-only check because E3 itself argues that probes recover information absent from answers without proving use; the cost is that ablation on large MLPs can produce off-distribution damage, so we require both score-drop and accuracy-drop to fire jointly and to exceed size-matched random-path and unrelated-concept controls before declaring CONSISTENT. We chose to calibrate the fixed operator against a held-out linear map W_calib and against random-path and shuffled-hierarchy nulls because E1/E6 show parameter-level effects are globally entangled and E4/E7 show MLP knowledge is distributed, so a raw cosine score could reflect shared prompt statistics rather than compositional geometry; the cost is additional compute (one global linear fit on 80% of pairs, 100 hierarchy shuffles, 20 random paths per probe), which we bound by precomputing path weight products once per probe rather than per concept pair. This differs from E2 (which estimates geometry but never composes or intervenes) and from E4/E7 (which measure specialization but never link it to a geometric composition); a domain expert would not describe C4 as a variant of either because neither estimates a path-conditioned composition operator.

**Why it measures what we claim.** The consistency score `cos(v_hat_p, v_cp)` measures *compositional recoverability* because the named assumption is that the parent concept's representation is, up to a linear map, the path-projected sum of its children's representations; this assumption fails when the model encodes a parent concept via a feature that is not decomposable into its WordNet children (e.g., a parent defined by a negation or a disjunction), in which case the score reflects lexical-hierarchy mismatch rather than model geometry. The ablation-induced score drop measures *causal carrier use* because the assumption is that ablating the localized MLP path removes only the carrier for that concept; this fails when the ablated blocks are shared by many concepts, in which case the drop reflects general capacity loss rather than concept-specific necessity — which is why the verdict requires the target drop to exceed the size-matched random-path and unrelated-concept control drops. The joint CONSISTENT verdict (both drops exceeding controls) measures *the motivation-level claim that geometry and carriers coincide* because the assumption is that a representation which is both compositionally recoverable and causally necessary is the same object the latent-knowledge framework calls a carrier; this fails when recoverability and necessity are driven by different sub-circuits, in which case the verdict reflects a coincidental overlap rather than identity. The calibrated score (raw score minus random-path null score, checked against shuffled-hierarchy null) measures *compositional geometry rather than shared prompt statistics* because the assumption is that the path-projected composition carries concept-specific signal; this fails when the score is matched by random paths or shuffled hierarchies, in which case the score reflects prompt-level co-occurrence rather than compositional structure.

## Contribution

(1) A measurement-and-intervention procedure, C4, that produces per-concept-pair compositional-consistency scores and causal-necessity verdicts linking geometric concept representations to path-localized MLP carriers, with a fixed (non-learned) composition operator that avoids circularity. (2) An empirical design principle: the joint CONSISTENT/DECOUPLED/INCONCLUSIVE taxonomy that separates 'geometry predicts carrier' from 'geometry is epiphenomenal' and makes the latent-knowledge framework's carrier claim falsifiable per concept. (3) A reusable per-concept consistency-and-causality dataset over 900+ WordNet concepts for Gemma-2-9B and LLaMA-3-8B, with path localizations and ablation verdicts, enabling cross-model comparison of where composition holds and where it breaks.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | WordNet hierarchical concepts (900+) with multi-hop is-a/attribute probes; 80/20 subtree split for operator calibration | Matches E2's validated concept set and hierarchy depth |
| Primary metric | Joint CONSISTENT-verdict rate (target drops exceeding size-matched random-path and unrelated-concept control drops) plus score-drop/accuracy-drop concordance | Tests whether recoverability and causal necessity coincide |
| Baseline | E2 geometry-only (no composition, no intervention) | Isolates whether composition adds beyond static geometry |
| Baseline | E4/E7 specialization-only (MLP knowledge distribution, no composition) | Tests whether specialization predicts carrier-path composition |
| Baseline | Behavioral comparison (answer-change probing) | Prior standard for knowledge detection, no internal carrier |
| Ablation-of-ours | C4 with single-hop path localization instead of multi-hop | Tests whether probe-conditioned carrier localization matters |
| Control ablation | Size-matched random MLP block subset (n=20 per probe) and semantically unrelated concept's localized path | Grounds CONSISTENT verdict against a null distribution |
| Null calibration | Random-path null (n=20) and shuffled-hierarchy null (n=100) subtracted from raw score | Separates compositional geometry from prompt statistics |

### Why this setup validates the claim

The central claim is that geometric compositional recoverability and causal carrier use coincide on the same MLP path for hierarchically related concepts. Each baseline removes exactly one sub-claim so the test is falsifiable. E2 geometry-only measures whether parent vectors are recoverable from children geometrically but never intervenes, so if it matches C4's verdicts, composition and causality add nothing and the claim collapses to static geometry. E4/E7 specialization-only measures whether MLP parameters cluster knowledge but never links clustering to a path-conditioned composition operator, so if specialization alone predicts verdicts, our path localization is redundant. The behavioral baseline is the prior standard for detecting knowledge changes (per E3) and cannot distinguish a recoverable representation from an epiphenomenal one, so it establishes the floor the internal-carrier claim must beat. The single-hop ablation is the key diagnostic: it holds everything fixed except path localization, so any verdict degradation is attributable to using the actual multi-hop carrier rather than a synthetic single-hop proxy. The size-matched random-path and unrelated-concept control ablations are required because E1/E6 show parameter-level effects are globally entangled and E4/E7 show MLP knowledge is distributed; without these controls, a CONSISTENT verdict could reflect general capacity loss rather than concept-specific necessity. The random-path and shuffled-hierarchy nulls are required because a raw cosine score could reflect shared prompt statistics rather than compositional geometry. The joint metric is right because the claim is about coincidence, not about geometry alone or causality alone — a method that scores high on recoverability but low on necessity, or vice versa, is precisely the failure the metric is designed to expose.

### Expected outcome and causal chain

**vs. E2 geometry-only** — On a case where a parent concept like a superordinate category is expressed through a multi-hop probe that routes through specific MLP blocks, the geometry-only baseline produces a recoverability score that ignores which blocks the model actually uses, because it estimates vectors from contrastive prompts without conditioning on the probe's activation path. Our method instead composes child vectors through the path-localized weight product, because we condition the composition operator on the carrier the probe actually engages, so we expect a noticeable verdict gap on concepts whose probes route through a concentrated MLP subset, with near-parity on concepts whose probes are diffuse across layers.

**vs. E4/E7 specialization-only** — On a case where MLP parameters are highly specialized for a knowledge type but the parent concept is encoded via a feature not decomposable into its WordNet children, the specialization baseline produces a high knowledge-capability signal that says nothing about compositional recoverability, because it measures parameter clustering without estimating any composition operator. Our method instead returns a low calibrated consistency score and an INCONCLUSIVE or DECOUPLED verdict for exactly those pairs, because the fixed composition rule cannot recover a parent encoded by negation or disjunction, so we expect specialization to correlate with verdicts only on decomposable pairs and to decouple on the non-decomposable subset.

**vs. Behavioral comparison** — On a case where rephrasing a question disrupts factual recall (the E3 latent-knowledge trigger), the behavioral baseline produces an answer change that it cannot attribute to knowledge access versus prompt cuing, because it observes only outputs and never internal carriers. Our method instead localizes the path, tests compositional recoverability against random-path and shuffled-hierarchy nulls, and ablates against size-matched random-path and unrelated-concept controls to check necessity, because it operates on the internal carrier rather than the surface answer, so we expect behavioral flips to occur on both CONSISTENT and DECOUPLED pairs while only C4 separates them — a dissociation pattern, not a uniform accuracy gain.

**vs. C4 with single-hop path localization** — On a case where the multi-hop probe routes through a different MLP subset than a synthetic single-hop prompt, the single-hop ablation produces a path that is mislocalized for the multi-hop carrier, because it conditions on the wrong probe. Our method instead localizes on the actual multi-hop probe and validates blocks by causal patching against the random-path null, so we expect the single-hop ablation to yield lower CONSISTENT-verdict rates and more INCONCLUSIVE verdicts on concepts whose multi-hop and single-hop paths diverge.

### What would falsify this idea

If C4's CONSISTENT verdicts are uniformly distributed across decomposable and non-decomposable concept pairs, or if the single-hop ablation matches multi-hop localization verdicts, or if the target-path score-drop and accuracy-drop do not exceed the size-matched random-path and unrelated-concept control distributions, then the claimed coincidence of geometric recoverability and causal carrier use is not being measured and the central claim is wrong.

## References

1. Understanding and Harnessing Latent Knowledge in Large Foundation Models
