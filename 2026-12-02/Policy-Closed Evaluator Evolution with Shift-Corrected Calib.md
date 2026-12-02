# Policy-Closed Evaluator Evolution with Shift-Corrected Calibration

## Motivation

EvalOpt (E6/E12) evolves open-ended evaluators by mining disagreement-based decisive pairs, but its feedback distribution is endogenous: the evaluator's own query policy selects which pairs and granularities are labeled, so the evolved evaluator is calibrated only on a feedback distribution it itself induces, not on the distribution it will face at deployment. This is the same exogenous-feedback assumption that ordinal reward modeling (E1) and multi-type reward learning (E3) inherit from canonical RLHF, where annotator queries are treated as fixed; when the query policy actively selects decisive pairs, the assumption fails structurally because the labeled set is a policy-dependent selection of the evaluation surface, and no held-out decisive-pair accuracy on that selected surface detects the resulting miscalibration on unselected granularities.

## Key Insight

Treating the evaluator's query-generation policy as part of the learning system yields a closure invariant — the solicited feedback set must be closed under the policy's own selection map — and the residual violation of that invariant is exactly the distribution shift that an importance-weighted calibration term can correct, so calibration on self-induced feedback becomes a property of the loop rather than an untested assumption.

## Method

```pseudocode
Input: seed evaluator E_0 (frozen base weights), feedback budget B, closure tolerance tau=0.05, calibration weight lambda=0.1, refinement cap k=3, weight clip C=10, anchor-set size A=256
Output: evolved evaluator E* with shift-corrected calibration

0. Anchor set: draw A=256 (pair, granularity) tuples uniformly at random from the
   full (pair, granularity) space, independent of pi_E, and label them once at
   the start. Denote this set D_anchor. It is held out from all fitting and used
   only for (i) estimating the granularity-conditional label-bias term and
   (ii) the anchor-gap diagnostic in step 3.

1. Initialize E <- E_0; buffer D <- empty; closure_violation <- inf
2. While budget B remains and closure_violation > tau:
   a. Query policy pi_E: sample candidate response pairs (x, y1, y2) and a
      granularity g in {binary, 3-level, 5-level, ordinal-rank} from the
      disagreement score of E on (y1, y2). Record the empirical solicitation
      distribution pi_E(pair,g) over the joint (pair, granularity) space.
   b. Closure check (bounded surrogate): for each solicited (pair, g), take the
      top-k=3 granularity refinements g' ranked by E's disagreement score on
      (pair, g'); add any missing (pair, g') to the solicitation set S. This
      replaces hypothetical-update enumeration with a fixed-k surrogate.
   c. Collect human labels on S; append to D.
   d. Fit shift-corrected calibration on the joint (pair, granularity) space:
      - Selection ratio: w_sel(pair,g) = pi_E(pair,g) / pi_ref(pair,g), where
        pi_ref is the uniform-granularity reference policy over the same pair
        space. Clip w_sel at C=10.
      - Label-bias term: b(g) = mean over D_anchor of (E(pair,g) - y_anchor)
        restricted to tuples with granularity g; this is the granularity-
        conditional annotator bias estimated on the uniformly-solicited anchor
        set, not on pi_E-selected data.
      - Combined weight: w(pair,g) = w_sel(pair,g) * (1 + b(g)).
      - Minimize
          L(E) = L_pref(E; D) + lambda * sum_{(pair,g) in D} w(pair,g) *
                 (E(pair,g) - E_ref(pair,g))^2
        with lambda=0.1 fixed, E_ref the frozen seed evaluator.
   e. Update E by depth-first revision; recompute closure_violation =
      TV(pi_E, pi_{E'}) over the granularity marginal.
3. Return E* = best E on validation decisive-pair accuracy subject to
   closure_violation <= tau. Report the anchor-set gap
   |acc_heldout(E*) - acc_anchor(E*)| as a diagnostic; if the gap exceeds 0.05,
   report that w alone does not close the deployment shift and flag the
   residual as label-shift not captured by the selection ratio.
```

**Why this design.** We chose an explicit closure check over a passive held-out validation set because EvalOpt's disagreement mining makes the feedback distribution a function of the current evaluator, so a passive split measures accuracy only on the selected surface; the cost is that each evolution step must enumerate refinements, roughly doubling the solicitation set in the worst case, which we bound by capping refinements at k=3 per solicited tuple. We chose an importance-weighted calibration regularizer over a plain accuracy objective because the density ratio w(pair,g) directly corrects for the policy's selection bias toward decisive pairs; the trade-off is variance in w when pi_ref is far from pi_E, which we bound by clipping w_sel at 10. We chose to freeze E_ref as the seed evaluator rather than a running average because a fixed anchor makes the calibration target stationary, accepting that early evolution steps are penalized more heavily than later ones. We chose to decompose w into a selection ratio and a granularity-conditional label-bias term b(g) estimated on a uniformly-solicited anchor set of A=256 tuples because importance weighting over the observed selection variable alone cannot correct for annotator bias that is correlated with the policy's selection of decisive pairs; the anchor set provides the uniformly-solicited reference needed to estimate b(g) without that correlation. This is not a variant of EvalOpt (E6): EvalOpt treats its mined pairs as an exogenous training set and reports held-out decisive-pair accuracy, whereas our mechanism couples the query policy to the calibration objective through a closure invariant that EvalOpt does not define.

**(D) What each quantity measures.** The selection ratio w_sel(pair,g) measures the pair-and-granularity selection bias of pi_E relative to the uniform-granularity reference pi_ref because it is the Radon–Nikodym derivative of the solicitation distribution with respect to the reference; this assumption fails when disagreement mining concentrates on hard pairs within every granularity (i.e., pi_E(pair|g) != pi_ref(pair|g)), in which case w_sel reflects only the granularity marginal and under-corrects pair-level selection. The label-bias term b(g) measures the granularity-conditional annotator bias because it is estimated on the uniformly-solicited anchor set D_anchor, which is independent of pi_E; this assumption fails when annotator bias is correlated with pair difficulty within a granularity, in which case b(g) reflects only the marginal bias and the anchor-gap diagnostic in step 3 will exceed 0.05. The closure_violation TV(pi_E, pi_{E'}) measures the drift of the query policy across revisions because it is the total-variation distance between the granularity marginals before and after an update; this assumption fails when the pair marginal drifts while the granularity marginal is stable, in which case closure_violation under-reports the true shift and the stopping rule tau=0.05 triggers early.

## Contribution

["A policy-closure invariant for evaluator evolution: a formal condition that the solicited feedback set be closed under the evaluator's own query policy, together with an operational closure-violation statistic (total variation of the granularity marginal) that the loop drives below a tolerance.", 'A shift-corrected calibration objective that estimates an importance-weighted density ratio from disagreement-mined pairs and anchors the evolved evaluator to a frozen seed reference, converting the endogenous feedback distribution from an unexamined assumption into a corrected training signal.', 'An evolution procedure that interleaves closure expansion with depth-first evaluator revision, yielding evaluators selected on validation accuracy subject to a closure constraint rather than on the self-induced feedback surface alone.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | EvalOpt's 19 open-ended domains, held-out decisive pairs | Matches EvalOpt's own evaluation surface for direct comparison |
| Dataset | Uniformly-solicited anchor set of A=256 (pair, granularity) tuples per domain | Provides label-bias reference independent of pi_E |
| Primary metric | Held-out decisive-pair accuracy under matched feedback budget | Measures alignment with human preference, not proxy fit |
| Secondary metric | Anchor-set gap \|acc_heldout - acc_anchor\| per domain | Diagnostic for residual label shift not captured by w_sel |
| Secondary metric | Empirical overlap: fraction of q-mass where pi_E > 0, per domain | Tests the support/overlap assumption of the density ratio |
| Baseline | Seed evaluator (E_0) | Lower bound: no evolution, no calibration |
| Baseline | GEPA | Strongest existing evolutionary baseline per EvalOpt |
| Baseline | EvalOpt (disagreement mining, no closure, no calibration) | Isolates our two added mechanisms from mining alone |
| Ablation-of-ours | Ours without closure check (calibration only) | Tests whether closure invariant drives the predicted gain |
| Ablation-of-ours | Ours without label-bias term b(g) (selection ratio only) | Tests whether the anchor-set correction is load-bearing |

### Why this setup validates the claim

The central claim is that coupling the query policy to the calibration objective through a closure invariant, plus importance-weighted correction of the disagreement-mined feedback distribution that decomposes selection shift from annotator bias, yields an evaluator that generalizes better than one trained on the same mined pairs without those mechanisms. The design is falsifiable because each baseline removes exactly one link in that causal chain: the Seed evaluator tests whether evolution matters at all; GEPA tests whether our specific evolution beats generic search under matched budgets; EvalOpt tests whether closure and shift-corrected calibration add anything over disagreement mining alone; the no-closure ablation tests whether the closure invariant, rather than the calibration regularizer, is the load-bearing component; and the no-label-bias ablation tests whether the anchor-set term b(g) is necessary or whether the selection ratio w_sel alone suffices. Held-out decisive-pair accuracy is the right metric because it is measured on pairs the query policy did not select, so it directly exposes selection bias — the exact failure mode the density ratio is meant to correct. The anchor-set gap is the right diagnostic for the load-bearing assumption because it compares accuracy on the policy-selected surface to accuracy on the uniformly-solicited surface; a small gap supports the claim that w corrects deployment shift, while a large gap flags residual label shift. If our mechanism works, gains should be concentrated on pairs where the mining policy and the reference policy disagree most, not spread uniformly, and the anchor-set gap should shrink relative to EvalOpt.

### Expected outcome and causal chain

**vs. Seed evaluator (E_0)** — On a case where the seed evaluator's disagreement scores concentrate on a narrow band of easy, high-margin pairs, the seed produces near-chance accuracy on held-out pairs outside that band because it never received feedback there. Our method instead solicits granularity refinements around those pairs and reweights toward the uniform-granularity reference via w(pair,g), because the closure check forces solicitation of refinements the updated evaluator would have requested. We expect a substantial gap on out-of-band held-out pairs, with parity on the easy band the seed already handles.

**vs. GEPA** — On a case where GEPA's search wanders across revisions without a stationarity anchor, it produces an evaluator whose accuracy on the validation surface improves while held-out decisive-pair accuracy plateaus or regresses, because its revisions are driven by mined feedback whose distribution shifts with each step. Our method instead anchors calibration to the frozen seed E_ref with lambda=0.1 and rejects revisions violating the closure tolerance tau=0.05, because the stationary target penalizes drift away from the reference distribution. We expect GEPA to lead early and ours to overtake it by a clear margin on held-out pairs as budget grows.

**vs. EvalOpt** — On a case where EvalOpt treats its mined pairs as an exogenous training set, it produces an evaluator overfit to the decisive-pair surface, because nothing corrects the density mismatch between pi_E and the uniform-granularity reference. Our method instead fits the importance-weighted calibration regularizer with w_sel clipped at 10 and the label-bias term b(g) estimated on the A=256 anchor set, because the density ratio corrects selection bias while b(g) corrects annotator bias correlated with that selection. We expect a noticeable gap concentrated on pairs where pi_E and pi_ref disagree most, with near-parity where they agree — the diagnostic signature of bias correction rather than uniform improvement — and we expect the anchor-set gap to be smaller for our method than for EvalOpt by at least 0.02 on domains where the empirical overlap exceeds 0.8.

**vs. Ours without label-bias term b(g)** — On a case where annotator noise is correlated with the policy's selection of decisive pairs, the selection-ratio-only variant produces an evaluator whose held-out accuracy improves less than the full method and whose anchor-set gap remains large, because w_sel corrects only the observed selection variable and not the label-generating process. Our method instead adds b(g) estimated on the uniformly-solicited anchor set, because that set breaks the correlation between annotator bias and pi_E. We expect the full method to outperform the selection-ratio-only variant by a margin that grows with the empirical correlation between annotator disagreement and pair difficulty, with near-parity on domains where that correlation is low.

### What would falsify this idea

If our gain over EvalOpt is uniform across held-out pairs rather than concentrated where the mining policy and reference policy disagree, then the density-ratio calibration is not doing the causal work and the claim collapses to "more feedback helps." Likewise, if the no-closure ablation matches full performance, the closure invariant is not load-bearing and the central mechanism is wrong; and if the no-label-bias ablation matches full performance while the anchor-set gap remains small, then the anchor-set correction is unnecessary and the load-bearing assumption holds without it.

## References

1. EvalOpt: Evolving Evaluators for Open-Ended Tasks with Human Feedback
