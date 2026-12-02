# Calibrated Evaluator Evolution: Monotone Ordinal Consistency as a Revision Gate for Human-Feedback Evaluator Search

## Motivation

Adaptive evaluator-evolution methods such as EvalOpt optimize held-out decisive-pair accuracy without any invariant tying successive revisions to a stable preference signal, so an evolved evaluator can become sharper on decisive pairs while drifting away from the aggregated human judgment it is supposed to represent. The ordinal reward-modeling literature (Reward Modeling with Ordinal Feedback: Wisdom of the Crowd) supplies a marginal-unbiasedness condition that certifies when finer-grained preference distinctions remain consistent with crowd-aggregated feedback, but only for a fixed probability model and a fixed annotation granularity; it has no mechanism for certifying a sequence of self-modified evaluators. The structural gap is therefore that evolution loops and ordinal calibration theory live on separate surfaces: EvalOpt's depth-first search has no per-iteration calibration constraint, and the ordinal invariant has no adaptive search to constrain.

## Key Insight

If each evolution revision is admitted only when the finer ordinal distinctions it induces are marginally unbiased against a wisdom-of-the-crowd aggregate computed on the same feedback pool, then decisive-pair accuracy improvements and calibration consistency become jointly necessary for acceptance, so the search cannot purchase accuracy by silently coarsening or re-biasing its decision boundary.

## Method

**What it is.** COCO-Eval (Calibrated Ordinal Consistency for Evaluator Evolution) is a revision-gated wrapper around EvalOpt-style depth-first evaluator evolution. Its inputs are a fixed base model, a pool of human pairwise/tie judgments, a held-out decisive-pair validation set, and an initial seed evaluator; its output is the best evaluator that passed both the accuracy gate and the per-revision monotone ordinal calibration (MOC) gate.

**Load-bearing assumption (stated explicitly).** The MOC gate compares a candidate evaluator's per-bin preference rate p_b against a crowd aggregate a_b. For this comparison to certify calibration rather than fit pool noise, we require: (A1) the bin partition is fixed by the seed evaluator's margins, not by the candidate's, so bin membership is invariant across revisions; (A2) the crowd aggregate a_b is estimated on a held-out calibration split F_cal that is disjoint from the feedback pool F_guide used for revision guidance, so repeated gating does not select on the same pool noise; (A3) F_cal is exchangeable with the evaluator's induced margin distribution (same prompt distribution, response-order randomized), and annotator errors are marginally symmetric within each bin. If A1–A3 hold, a_b is a stationary, evaluator-independent estimate of the true ordinal comparison probability in each bin, and MOC(e') <= tau certifies that e' has not drifted from that target. If A1 fails, a_b is recomputed on a moving stratum and the 'stationary target' claim is false; if A2 fails, gating on F induces winner's-curse selection; if A3 fails (e.g., position bias), p_b reflects annotator order effects rather than evaluator calibration.

**How it works.**

```pseudocode
Input: seed evaluator e0, feedback pool F (pairs + ties, optionally graded),
       held-out calibration split F_cal (disjoint from F, |F_cal| >= 5*K*m),
       validation set V (decisive pairs), revision budget B, patience P,
       bins K=5, calibration tolerance tau=0.05, min stratum size m=30

1. Fix bin edges from the seed evaluator: compute e0 score differences on F_cal,
   set K=5 quantile bin edges {q_1,...,q_{K-1}} at quantiles 0.2,0.4,0.6,0.8.
   These edges are frozen for all revisions (A1).
2. Fit seed calibration map: for each ordinal stratum s in {strong,weak,tie}
   (or graded levels), estimate crowd aggregate a_s = mean signed preference
   over F_cal restricted to s, with bootstrap CI (1000 resamples).
3. best <- e0; best_acc <- Acc(e0, V); history <- []
4. for t = 1..B:
   a. candidate e' <- EvalOpt.revise(best, history)   # depth-first revision, guidance from F_guide
   b. acc' <- Acc(e', V)
   c. MOC check on e' using FROZEN bin edges from step 1:
      - Assign each example in F_cal to bin b by its e0 score difference
        (not e' score difference).
      - For each bin b, compute empirical preference rate p_b under e'
        (sign of e' score difference) and crowd aggregate a_b from F_cal.
      - Monotone consistency statistic: MOC(e') = max_b |p_b - a_b| over
        bins with |b| >= m; also require sign(p_b) == sign(a_b).
      - Reject e' if MOC(e') > tau OR any sign mismatch in a bin with |b|>=m.
   d. if acc' > best_acc and MOC(e') <= tau:
         best <- e'; best_acc <- acc'
      else:
         history.append(e')   # unsuccessful candidate guides next revision
5. return best
```

The MOC statistic is recomputed after every revision on the fixed calibration split F_cal with bin edges frozen by the seed evaluator, so the calibration constraint is a per-iteration invariant rather than a post-hoc check, and the target a_b is stationary across the search (A1, A2). The tolerance tau is set by a bootstrap upper quantile (95%) of MOC(e0) on F_cal, so the seed evaluator defines the admissible calibration band. Data-sufficiency fallback: if any domain has |F_cal| < K*m = 150, reduce K to the largest value with |F_cal| >= K*m (minimum K=2); if |F_cal| < 2*m = 60, skip the MOC gate for that domain and report it as 'gate-inactive'.

**Why this design.** We gate on a per-bin marginal-unbiasedness statistic rather than on a global correlation between evaluator scores and human labels because the ordinal invariant is a stratum-wise condition: a global correlation can be high while a single margin bin is systematically biased, which is exactly the failure mode the wisdom-of-the-crowd condition is meant to exclude. We freeze bin edges from the seed evaluator and estimate a_b on a calibration split disjoint from the revision-guidance pool so that the calibration target is stationary across the search and repeated gating does not select on pool noise; the cost is that F_cal must be large enough to populate K bins with m samples each, and that the gate cannot adapt its bin resolution to the candidate. We reject rather than penalize violating candidates because a soft penalty would let a sufficiently accurate revision trade calibration for accuracy, which is the behavior EvalOpt's unconstrained accuracy maximizer already exhibits; the cost is that some accuracy-improving revisions are discarded. We retain unsuccessful candidates as revision guidance (as EvalOpt does) rather than restarting from the seed, because the depth-first continuation is what makes the search sample-efficient under a matched feedback budget; the cost is that the search can spend budget on a lineage that the MOC gate will ultimately reject. A domain expert would not describe COCO-Eval as EvalOpt plus a regularizer: EvalOpt's acceptance rule is a scalar accuracy comparison, whereas COCO-Eval's acceptance rule is a conjunction of accuracy improvement and a stratum-wise unbiasedness certificate whose admissibility band is defined by the seed evaluator, so the search trajectory is constrained to the calibrated set rather than merely penalized near it.

**Why it measures what we claim.** The per-bin preference rate p_b measures the evaluator's induced ordinal preference at margin bin b because the bin is defined by the seed evaluator's score difference (frozen edges) and the sign convention is fixed by the pairwise feedback format; this assumption fails when the feedback pool contains position bias, in which case p_b reflects annotator order effects rather than evaluator calibration. The crowd aggregate a_b measures the wisdom-of-the-crowd marginal preference for that stratum because the marginal-unbiasedness condition of the ordinal reward-modeling framework states that the expected crowd preference equals the true ordinal comparison probability when annotator errors are marginally symmetric; this assumption fails when the annotator population is systematically skewed toward one response style, in which case a_b reflects the population's bias rather than the true preference. The MOC statistic max_b |p_b - a_b| measures monotone calibration consistency across preference granularity because the bin partition is a discretization of the seed evaluator's decision margin, so a revision that sharpens the boundary without changing the underlying ordinal ordering leaves p_b approximately invariant while a revision that re-biases the boundary shifts p_b in a specific bin; this assumption fails when K is too small to separate distinct margin regimes, in which case MOC reflects coarse-grained rather than fine-grained calibration. The rejection rule MOC(e') <= tau measures admissibility relative to the seed evaluator because tau is set from the seed's own bootstrap band on F_cal, so the invariant certifies that evolution has not moved the evaluator outside the calibration regime it inherited; this assumption fails when the seed evaluator is itself miscalibrated, in which case the band certifies consistency with a biased reference rather than with the crowd.

## Contribution

['COCO-Eval, a revision-gated evolution framework that makes a stratum-wise marginal-unbiasedness statistic a per-iteration admission condition for depth-first evaluator search, turning EvalOpt-style accuracy maximization into a constrained search over evaluators that remain calibrated to a stationary crowd-aggregated preference signal.', "A concrete design principle: the seed evaluator's own bootstrap calibration band defines the admissible calibration set, so evolution is certified relative to an inherited regime rather than to an absolute standard, which makes the gate applicable when no ground-truth preference distribution is available.", 'An operationalization of the ordinal marginal-unbiasedness condition as a margin-binned consistency statistic on a fixed feedback pool, including the bin-size and tolerance choices that make it computable under matched feedback budgets.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | EvalOpt 19-domain decisive-pair pool with ordinal strata, split into F_guide (revision guidance) and F_cal (calibration, disjoint, |F_cal| >= 150 per domain where possible) | Matches original evolution benchmark and exposes stratum bias; disjoint split satisfies A2 |
| Primary metric | Held-out decisive-pair accuracy on MOC-passing evaluators | Accuracy alone hides calibration drift; gate filters it |
| Baseline | EvalOpt depth-first evolution | Tests whether calibration gate adds value over accuracy-only search |
| Baseline | GEPA | Strongest reported accuracy optimizer; tests calibration vs raw fit |
| Baseline | Seed evaluator | Lower bound; tests whether evolution escapes the inherited band |
| Ablation-of-ours | COCO-Eval with global correlation gate instead of per-bin MOC | Isolates stratum-wise invariant from aggregate correlation |
| Ablation-of-ours | COCO-Eval with candidate-defined bin edges (A1 violated) | Tests whether freezing bin edges from the seed is necessary for stationarity |
| Ablation-of-ours | COCO-Eval with a_b estimated on F_guide (A2 violated) | Tests whether disjoint calibration split prevents winner's-curse selection |
| Control | Position-swap: measure p_b with and without response-order randomization on F_cal | Quantifies A3 violation (position bias) |

### Why this setup validates the claim

The central claim is that a stratum-wise marginal-unbiasedness gate, anchored to the seed evaluator's own calibration band and estimated on a calibration split disjoint from the revision-guidance pool, prevents depth-first evaluator evolution from trading ordinal calibration for accuracy while preserving most of EvalOpt's accuracy gains. The EvalOpt baseline tests the sub-claim that accuracy-only acceptance drifts calibration: since its acceptance rule is a scalar accuracy comparison, any gain it shows over COCO-Eval on accuracy should come with a measurable MOC violation, which the held-out decisive-pair metric alone cannot see but our gate-conditioned accuracy can. GEPA tests whether the gate is merely suppressing a stronger search: if GEPA's higher accuracy comes with MOC failures, the gate is doing real work rather than throttling optimization. The seed evaluator tests whether evolution escapes the inherited band at all, since tau is derived from it. The global-correlation ablation is the decisive control: it keeps the same wrapper but replaces the per-bin statistic with a global correlation, so if our gain is really due to stratum-wise detection, the ablation should show accuracy gains that pass the global check but fail MOC on a single margin bin. The candidate-defined-bin-edge ablation tests A1 directly: if MOC computed on moving bins admits revisions that the frozen-edge MOC rejects, then the stationarity claim is load-bearing. The F_guide-calibration ablation tests A2: if gating on the same pool used for guidance inflates MOC-passing accuracy relative to the disjoint-split version, winner's-curse selection is present. The position-swap control tests A3: if p_b shifts materially when response order is randomized, the gate is measuring annotator order effects. Held-out decisive-pair accuracy on MOC-passing evaluators is the right primary metric because it measures the quantity the gate is supposed to protect without letting calibration failures inflate the score.

### Expected outcome and causal chain

**vs. EvalOpt depth-first evolution** — On a case where the feedback pool contains a concentrated stratum of tied or weakly-separated pairs, EvalOpt's accuracy-only acceptance admits a revision that sharpens the decision boundary in that stratum, producing a wrong induced preference rate in one margin bin because its mechanism has no stratum-wise invariant. Our method instead rejects that revision at the MOC gate because the bin's p_b diverges from the crowd aggregate a_b by more than tau, so we expect a noticeable accuracy gap favoring EvalOpt on the full pool but a reversal on the weakly-separated stratum, with COCO-Eval retaining most of EvalOpt's overall gain.

**vs. GEPA** — On a case where GEPA's stronger search finds a revision that fits the decisive-pair validation set by re-biasing a single margin regime, GEPA produces higher held-out accuracy because it optimizes the scalar objective without any calibration certificate. Our method instead constrains the search trajectory to the seed's calibrated set, so the same revision is either rejected or never accepted, and we expect GEPA to lead on raw accuracy while COCO-Eval's MOC-passing evaluators show a smaller but calibration-consistent accuracy, with GEPA's margin-bin preference rates visibly mismatching the crowd aggregate.

**vs. Seed evaluator** — On a case where the seed evaluator is miscalibrated in one stratum, the seed produces a stable but biased reference band, and any evolution that stays inside tau inherits that bias because the admissible band is defined by the seed's own bootstrap quantile. Our method instead still improves accuracy within the band, so we expect COCO-Eval to beat the seed on held-out accuracy while both share the same residual stratum bias, which is the diagnostic signature that the gate certifies consistency with a reference rather than with the crowd.

**vs. COCO-Eval with candidate-defined bin edges (A1 ablation)** — If bin edges are recomputed from each candidate's score differences, the crowd aggregate a_b is estimated on a moving stratum, so a revision that shifts the margin distribution can pass the gate by redefining its own bins. We expect this ablation to show higher MOC-passing accuracy than the frozen-edge COCO-Eval on domains where revisions substantially change the margin distribution, with the gap concentrated in bins whose membership changes most across revisions; if no gap appears, A1 is not load-bearing.

**vs. COCO-Eval with a_b estimated on F_guide (A2 ablation)** — If the crowd aggregate is estimated on the same pool used for revision guidance, repeated gating selects on pool noise. We expect this ablation to show inflated MOC-passing accuracy relative to the disjoint-split COCO-Eval, with the inflation growing with the number of revisions B; if no inflation appears, A2 is not load-bearing.

**vs. Position-swap control (A3)** — If F_cal contains position bias, p_b reflects annotator order effects rather than evaluator calibration. We expect the position-swap control to show a measurable shift in p_b (reported as mean absolute change per bin) that is largest in the weakly-separated stratum; if the shift is below tau/2 in all bins, A3 is satisfied on this pool.

### What would falsify this idea

If COCO-Eval's accuracy gain over EvalOpt is uniform across strata rather than concentrated where the predicted single-bin bias occurs, or if the global-correlation ablation matches COCO-Eval's MOC-passing accuracy while failing the per-bin check on the same cases, then the stratum-wise invariant is not doing the work we claim and the central argument collapses. Additionally, if the A1 or A2 ablations match COCO-Eval's MOC-passing accuracy, the stationarity and disjoint-split assumptions are not load-bearing and the gate's validity claim is unsupported.

## References

1. EvalOpt: Evolving Evaluators for Open-Ended Tasks with Human Feedback
