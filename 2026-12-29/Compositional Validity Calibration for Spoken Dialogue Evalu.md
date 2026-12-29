# Compositional Validity Calibration for Spoken Dialogue Evaluation

## Motivation

Existing spoken-dialogue evaluations measure isolated capabilities—VoxDialogue scores 12 acoustic-attribute subsets, Talking Turns predicts turn-taking events, and Chronicle's WavAgentBench separately evaluates front-brain and full-system performance—yet none establishes whether passing these component-level tests composes into end-to-end task success. The root cause is structural: component benchmarks are scored on heterogeneous, non-aligned units (attribute subsets, event predictions, and sandbox outcomes) without a shared conditioning variable or interaction model, so the field implicitly treats isolated scores as proxies for overall competence and cannot diagnose where composition fails. Chronicle's harness-agnostic decoupling makes this gap especially visible because it reports standalone front-brain, cross-model generalization, and full-system performance without a composition function linking them.

## Key Insight

Component validity is compositional only when calibrated on the same interaction-conditioning surface, so a monotone, interaction-aware composition function fitted to shared per-dialogue covariates can predict end-to-end task success from component metrics and expose interactions that naive additive aggregation misses.

## Method

**What it is.** We propose **CVC (Compositional Validity Calibration)**, a monotone, interaction-aware composition function that maps a vector of component-level scores—a front-brain capability score, a turn-taking event score, and an acoustic-cue probe score, all computed on the same sandbox audio by the same pipeline—into a calibrated probability of end-to-end task success in Chronicle's WavAgentBench live sandboxes. Inputs are per-dialogue component metric vectors plus shared interaction covariates (turn count, overlap ratio, latency, task domain); output is a predicted success probability and a decomposition of component contributions and pairwise interactions.

**Load-bearing assumption (stated explicitly).** CVC assumes that the three component scores, measured on the same sandbox audio by the same pipeline, are jointly sufficient statistics for end-to-end task success conditional on the shared covariates, and that the monotone additive-plus-interaction form is correctly specified. If an unmeasured capability (e.g., back-channel timing not captured by any component probe) drives success, the composition gap reflects omitted-variable bias rather than genuine non-compositionality; if the model overfits sparse interaction cells, the interaction term reflects estimation noise rather than true coupling. We therefore do not claim that heterogeneous external benchmarks can be aligned into a per-dialogue sufficient-statistic vector; instead, all component measurements are purpose-built inside the WavAgentBench harness.

**How it works.**

```pseudocode
# Phase 0: Build a single purpose-built component suite inside the WavAgentBench harness
# All three probes are computed on the same sandbox audio by the same pipeline.
# Pilot scope: stratified subset of 258 end-to-end task instances (all available end-to-end tasks),
# stratified by domain (code / generalist) and turn count (single-turn / multi-turn).
for each dialogue d in WavAgentBench end-to-end subset (258 instances):
    x_acoustic[d] = acoustic-cue probe score on d's audio
                    (a single scalar: mean accuracy over the 12 VoxDialogue-style
                     acoustic attributes, scored by the same probe model on d's audio)
    x_turn[d]     = turn-taking judge score on d's turns
                    (the Talking Turns supervised judge, applied to d's audio;
                     scalar = mean event-prediction score over d's turns)
    x_front[d]    = Chronicle standalone front-brain score on d
    c[d]          = shared covariates (turn_count, overlap_ratio, latency_ms, domain)
    y[d]          = end-to-end task success in WavAgentBench (binary)

# Phase 1: Fit low-capacity monotone additive-plus-explicit-interaction model
# Monotone spline GAM with a small pre-specified set of interaction terms.
# Base additive terms: monotone splines (3 knots) on x_acoustic, x_turn, x_front,
#   turn_count, overlap_ratio, latency_ms; domain as a categorical term.
# Pre-specified interaction terms (exactly 3, chosen a priori from the domain prior):
#   x_acoustic * x_turn, x_turn * overlap_ratio, x_front * turn_count.
# Monotonicity: +1 constraint on x_acoustic, x_turn, x_front in the additive part only;
#   interaction terms are unconstrained so non-monotone coupling can be represented.
M = fit_monotone_gam(X=[x_acoustic, x_turn, x_front, c], y=y,
                     spline_knots=3,
                     monotone_constraints={'x_acoustic': +1, 'x_turn': +1, 'x_front': +1},
                     interaction_terms=[('x_acoustic','x_turn'),
                                        ('x_turn','overlap_ratio'),
                                        ('x_front','turn_count')],
                     n_folds=5, cross_fit=True)

# Phase 2: Calibrate predicted probabilities on held-out fold
# 5-fold cross-fitting: fit M on 4 folds, calibrate on the held-out fold.
calibrator = isotonic_regression(M.predict_proba(X_heldout), y_heldout)

# Phase 3: Decompose contributions and interactions (cross-fitted)
# Interaction terms are estimated by cross-fitting: fit M on 4 folds, evaluate
# the interaction contribution on the held-out fold, to avoid in-sample overfitting.
for each dialogue d:
    base = M.predict_proba(x_d)
    for each component j in {x_acoustic, x_turn, x_front}:
        delta_j[d] = base - M.predict_proba(x_d with component j set to floor)
    for each pre-specified pair (j,k):
        interaction_jk[d] = base - delta_j[d] - delta_k[d]
            + M.predict_proba(x_d with j,k set to floor)

# Phase 4: Report validity bridge
validity_report = {
    'calibrated_success_prob': calibrator(base),
    'component_contributions': delta,
    'interaction_terms': interaction,
    'composition_gap': y[d] - calibrator(base),
    'omitted_variable_caveat': 'composition_gap is a diagnostic residual, not a validity verdict'
}

# Phase 5: Sufficiency check (held-out predictive check)
# Compare Brier score of M with interaction terms vs. M without interaction terms
# on the 258 end-to-end tasks specifically; report the delta and its bootstrap CI.
# Also fit M with each component dropped in turn and report whether the residual
# composition gap correlates with a held-out capability probe (back-channel timing).
```

**Why this design.** We chose a monotone spline GAM with a small pre-specified set of interaction terms over a linear additive model because component scores can interact non-additively (e.g., strong acoustic understanding may not compensate for poor turn-taking), and monotonicity constraints encode the domain prior that higher component scores should not decrease predicted success, accepting the cost that the model cannot represent genuinely non-monotone effects in the additive part; the interaction terms are left unconstrained so that non-monotone coupling can still be represented. We chose a low-capacity GAM over a 500-tree depth-3 GBM because with 258 binary end-to-end labels a high-capacity model is severely under-determined and its interaction terms conflate genuine coupling with overfitting of sparse cells. We chose per-dialogue alignment on shared WavAgentBench instances over aggregate benchmark-level regression because aggregate scores confound dialogue difficulty with capability, accepting the cost of requiring component evaluations to be re-run on identical sandbox instances. We chose isotonic calibration over Platt scaling because the GAM's raw probabilities are not guaranteed calibrated and isotonic regression is non-parametric, accepting the cost of lower sample efficiency on small held-out folds. Unlike standard stacking or ensemble methods (e.g., Wolpert's stacked generalization), CVC does not merely combine predictors for accuracy: it enforces monotonicity as a structural constraint, aligns heterogeneous component measurements to a shared conditioning surface, and decomposes pairwise interactions to diagnose where composition fails—a diagnostic property stacking does not provide.

**Why it measures what we claim.** The calibrated success probability measures end-to-end compositional validity because the monotone interaction model assumes that component scores are sufficient statistics for task success conditional on shared covariates; this assumption fails when an unmeasured capability (e.g., back-channel timing not captured by any component probe) drives success, in which case the composition gap reflects omitted-variable bias rather than genuine non-compositionality. The pairwise interaction term measures compositional coupling between component capabilities because it assumes that deviations from additivity arise from genuine capability interactions rather than model misspecification; this assumption fails when the GAM overfits sparse interaction cells, in which case the interaction term reflects estimation noise rather than true coupling. The composition gap measures the residual unexplained by component scores because it assumes that aligned component evaluations capture all relevant capabilities; this assumption fails when component probes are misaligned to the sandbox task distribution, in which case the gap reflects distribution shift rather than missing composition. We report the composition gap as a diagnostic residual with an explicit omitted-variable caveat rather than as a validity verdict, and we test the sufficiency assumption empirically by fitting CVC with and without each component and checking whether residual composition gaps correlate with a held-out capability probe (back-channel timing).

## Contribution

(1) A compositional validity calibration framework (CVC) that aligns heterogeneous spoken-dialogue component benchmarks (VoxDialogue attribute subsets, Talking Turns event predictions, Chronicle front-brain scores) onto shared live-sandbox instances and fits a monotone interaction-aware composition function predicting end-to-end task success. (2) A diagnostic decomposition of component contributions and pairwise interaction terms that identifies where isolated capability evaluations fail to compose into full-system success. (3) A calibrated validity bridge with isotonic probability calibration and a composition-gap metric quantifying the residual between component-predicted and observed task outcomes.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | WavAgentBench end-to-end subset (258 live sandboxes), stratified by domain and turn count | Real end-to-end tasks with decoupled front-brain evaluation |
| Primary metric | Calibrated success probability (Brier score) | Tests probability validity, not just ranking |
| Baseline | Additive logistic composition | Tests whether interactions matter beyond linear additivity |
| Baseline | Unconstrained GBM stacking | Tests whether monotonicity constraint improves calibration |
| Baseline | Raw front-brain score alone | Tests whether component composition adds predictive value |
| Ablation-of-ours | CVC without pairwise interaction terms | Isolates contribution of interaction decomposition |
| Ablation-of-ours | CVC with each component dropped in turn | Tests sufficiency of the component suite |
| Negative control | CVC with a shuffled/random component score | Tests whether interaction terms reflect genuine coupling |

### Why this setup validates the claim

The central claim is that end-to-end spoken-dialogue success is a monotone, interaction-aware composition of component capabilities, and that CVC's calibrated probability plus interaction decomposition exposes where composition fails. WavAgentBench is the right dataset because its 258 end-to-end live sandboxes supply a shared conditioning surface where the purpose-built acoustic-cue probe, turn-taking judge, and front-brain scores can be aligned to the same dialogue and paired with an observed binary success label. The additive logistic baseline tests the sub-claim that interactions are non-negligible: if additivity matches CVC, the interaction machinery is unnecessary. The unconstrained GBM stacking baseline tests the sub-claim that monotonicity is a useful structural prior rather than a handicap: if unconstrained stacking calibrates equally well, the constraint buys nothing. The raw front-brain baseline tests whether composition adds information beyond the strongest single component. The ablation removes pairwise terms, isolating whether interaction decomposition—not just extra capacity—drives any gain. The component-drop ablation and negative-control component test the sufficiency and correct-specification assumptions: if dropping a component or shuffling it does not degrade Brier score, the component suite is not sufficient and the interaction terms are not measuring genuine coupling. Brier score is the right primary metric because the claim is about calibrated probability validity, not ranking; a method can rank well while being systematically overconfident, and Brier score penalizes exactly that miscalibration. A pre-registered power analysis on the 258 end-to-end tasks determines the minimum detectable Brier-score gap at 80% power.

### Expected outcome and causal chain

**vs. Additive logistic composition** — On a case where acoustic understanding is strong but turn-taking is poor—e.g., the front-brain parses the user's request correctly yet interrupts aggressively during a multi-turn delegation—the additive baseline produces an overconfident success probability because it lets high acoustic scores linearly offset low turn-taking scores. Our method instead captures the negative interaction between acoustic and turn-taking components through the pre-specified x_acoustic * x_turn term, so we expect a noticeable Brier-score gap concentrated on high-overlap, multi-turn sandboxes, with near-parity on single-turn snapshots where the interaction cannot fire.

**vs. Unconstrained GBM stacking** — On a sparse interaction cell—e.g., a rare combination of low latency and high overlap in the code domain—the unconstrained stacker produces erratic, sometimes non-monotone probabilities because it can fit noise in thin cells and invert the expected direction of a component. Our method instead enforces monotone constraints on the additive component terms, so we expect better calibration specifically in low-data cells and fewer probability inversions, with the largest Brier improvement on the smaller end-to-end task subset rather than the larger single-turn subset.

**vs. Raw front-brain score alone** — On a case where the standalone front-brain scores well but the full system fails—e.g., the front-brain handles direct chat but asynchronous delegation breaks because turn-taking timing is off—the raw score produces a confident success prediction because it ignores the turn-taking component entirely. Our method instead conditions on the aligned turn-taking and acoustic vectors, so we expect the raw baseline to show a large composition gap on delegation tasks and CVC to shrink it, with the gain concentrated where component scores diverge from end-to-end outcomes.

**vs. CVC without pairwise interaction terms (ablation)** — On the same high-overlap, multi-turn cases, the no-interaction ablation should match the additive logistic baseline and lose the Brier-score gain, confirming that the pre-specified interaction terms—not extra capacity—drive the improvement. We expect the gain to be concentrated on the 258 end-to-end tasks and to vanish on single-turn snapshots.

**vs. CVC with each component dropped (sufficiency check)** — If dropping the turn-taking judge or acoustic-cue probe leaves Brier score unchanged, the component suite is not sufficient and the composition gap reflects omitted-variable bias. We expect each drop to degrade Brier score, and we will report whether the residual composition gap correlates with the held-out back-channel timing probe.

**vs. Negative-control component (shuffled score)** — If a shuffled component score produces interaction terms of similar magnitude to the real component, the interaction decomposition is measuring noise rather than coupling. We expect the shuffled control to yield near-zero interaction terms and no Brier-score gain.

### What would falsify this idea

If CVC's Brier-score gain over additive composition is uniform across all sandboxes rather than concentrated on high-overlap, multi-turn, and sparse-cell cases where the predicted interaction and monotonicity failure modes occur, then the interaction-aware composition claim is wrong. Likewise, if the ablation without pairwise terms matches CVC everywhere, or if the negative-control component produces comparable interaction terms, the decomposition is not measuring genuine compositional coupling.

## References

1. Chronicle: A Unified Data, Post-Training, and Evaluation Framework for Real-Time Dual-Brain Voice Agents
