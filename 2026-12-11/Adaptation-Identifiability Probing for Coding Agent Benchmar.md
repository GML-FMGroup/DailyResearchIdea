# Adaptation-Identifiability Probing for Coding Agent Benchmarks

## Motivation

Existing coding-agent benchmarks, including Search-Engine Bench (E3), report a single held-out execution score that conflates what the agent actually learned from validation feedback with unrelated variance in harness, model priors, and task luck; the benchmark cannot say which validation-driven adaptations produced the reported success. This is a structural property recurring across benchmark trees — SWE-Bench-style repository benchmarks (E2) and software-level benchmarks like RSD-Bench (E1) share the same oracle-score-as-sufficient-statistic assumption — so no single benchmark's local fix repairs it. The root cause is that the validation-feedback loop is treated as an opaque internal of the agent rather than an observable, loggable trace that can be statistically linked to held-out outcomes.

## Key Insight

Because Search-Engine Bench already isolates public validation queries from private held-out queries, the validation-feedback loop is a natural intervention surface whose logged edits form an identifiable linear map onto held-out success, so the benchmark score can be decomposed into a fitted adaptation component and an unexplained residual rather than reported as a black-box aggregate.

## Method

**What it is.** AIP (Adaptation-Identifiability Probe) is a benchmark-side instrumentation layer that wraps any coding-agent harness on Search-Engine Bench, logs every validation-driven adaptation event as a feature vector, and fits a held-out-score regression on those features to report an identifiability coefficient alongside the raw score. Inputs: the agent's validation-loop trace and its held-out evaluation result. Outputs: a per-run feature vector, a fitted identifiability model, and an identifiability coefficient with bootstrap CI. The load-bearing assumption, stated plainly: the eight hand-specified trace features are assumed to span the causal channels through which validation-driven adaptation acts on held-out success, so that a linear Ridge fit on them yields an interpretable identifiability coefficient rather than an arbitrary projection. This assumption is made explicit and probed via the negative-control feature and the per-query ablation check described below; the coefficient is reported as a lower bound on identifiability under the fixed basis.

**How it works.**

```pseudocode
# Phase 1: Instrument the validation loop (no change to agent internals)
for each task t in SearchEngineBench(47 tasks):
    for each validation iteration i in agent.run(t):
        events[i] = parse_trace(
            changed_files   = diff(workspace_i, workspace_{i-1}),
            changed_params  = diff(pipeline_config_i, pipeline_config_{i-1}),
            queries_touched = set(validation_queries whose score changed in [i-1, i]),
            delta_val_score = val_score_i - val_score_{i-1},
            wallclock_i, tokens_i
        )

# Phase 1b: Per-query ablation attribution check (concrete, measured)
for each event i with non-empty queries_touched:
    for each query q in queries_touched:
        revert_only_edit_i(workspace_i) -> workspace_i^{-i}
        re-evaluate val_score(q) on workspace_i^{-i}
        if val_score(q) on workspace_i^{-i} == val_score(q) on workspace_{i-1}:
            mark q as causally_attributed_to_edit_i
    attribution_rate[i] = |causally_attributed| / |queries_touched|
# Report mean attribution_rate across all events as a diagnostic; only events with
# attribution_rate >= 0.5 are counted as genuine adaptation events in Phase 2.

# Phase 2: Build per-run adaptation feature vector (fixed, task-agnostic)
features(run) = [
    n_iterations,                          # loop depth
    sum_i |events[i].changed_files|,       # code churn
    sum_i |events[i].changed_params|,      # config churn
    fraction of validation queries touched at least once,   # coverage
    mean |delta_val_score| per iteration,  # feedback responsiveness
    slope of val_score over iterations,    # convergence direction
    fraction of iterations with delta_val_score <= 0,       # wasted edits
    held-out/validation query overlap proxy (embedding cosine, reported as diagnostic only),
    negative_control_churn = sum_i |edits_i that provably cannot affect any validation query|  # e.g., edits to files not imported by the validation pipeline, or to config keys not read by the scorer
]

# Phase 3: Fit identifiability model across runs, per task-family
#   y = held-out success (0/1 or normalized score), X = features(run)
#   Ridge regression with fixed lambda=1.0, 5-fold CV over runs
beta_hat = ridge_fit(X, y, lambda=1.0)
y_hat    = X @ beta_hat
R2       = 1 - SS_res(y, y_hat) / SS_tot(y, y)
partial_corr = corr(residualize(y, controls), residualize(X_j, controls))
#   controls = {model_family, harness_id, task_id fixed effects}

# Phase 3b: Held-out predictive check on disjoint run split
#   Split runs into fit-set (80%) and check-set (20%) stratified by task_id.
#   Report R2_check = 1 - SS_res(y_check, X_check @ beta_hat_fit) / SS_tot(y_check).
#   This separates fit (R2 on fit-set) from identification (R2_check on disjoint runs).

# Phase 3c: Pre-registered sensitivity analysis over feature-set variants
#   Variants: (a) full 9-feature set (primary); (b) drop negative_control_churn;
#   (c) add explicit interaction term changed_files * changed_params;
#   (d) drop overlap proxy. Report R2 and R2_check for each variant.
#   The identifiability coefficient is reported as a lower bound: min over variants of R2_check.

# Phase 4: Report
report(task_family) = { raw_heldout_score, R2, R2_check, partial_corr per feature,
                        attribution_rate_mean, bootstrap_CI(1000 resamples), n_runs }
```

**Why this design.** We chose a fixed, hand-specified feature set over a learned encoder because a learned encoder would reintroduce the black-box aggregate we are trying to eliminate, accepting the cost that we may miss adaptation signals the designer did not anticipate. We chose Ridge regression with a fixed penalty over a flexible gradient-boosted model because the goal is an interpretable identifiability coefficient, not maximal predictive accuracy, accepting the cost that R² will be conservative. We chose to residualize on model-family and harness fixed effects rather than pooling all runs because otherwise the coefficient would absorb between-model variance that is not adaptation, accepting the cost of reduced effective sample size per cell. We chose to log only validation-driven events (not all edits) because including non-feedback edits would let the feature vector encode model priors rather than adaptation, accepting the cost that some legitimate exploratory edits are excluded. We added a negative-control churn feature and a per-query ablation attribution check to make the load-bearing assumption explicit and measurable: the negative control tests whether the map isolates adaptation rather than generic churn, and the attribution rate measures the fraction of 'touched' events that survive a causal check, converting the coincidental-coupling caveat into a reported quantity. A domain expert would not describe this as a variant of Toolformer/Gorilla-style retrieval or of a learned disentanglement head: there is no retrieval library and no learned independence assertion — the coefficient is a fitted regression on an externally logged intervention trace, and the identifiability claim is conditional on the validation/held-out separation already built into Search-Engine Bench.

**Why this measures what we claim.** The computational quantity `fraction of validation queries touched at least once` measures adaptation coverage because we assume that an edit which changes a validation query's score is caused by feedback on that query — an assumption that fails when edits coincidentally change scores through shared pipeline code, in which case the feature reflects code coupling rather than targeted adaptation; the per-query ablation attribution check (Phase 1b) directly measures the fraction of touched events that survive this causal test, and only events with attribution_rate >= 0.5 are counted. The quantity `slope of val_score over iterations` measures feedback-driven convergence because we assume validation score is monotone in genuine capability improvement — an assumption that fails under validation overfitting, in which case the slope reflects memorization of public queries. The quantity `R2` of the Ridge fit measures identifiability of the adaptation mechanism from held-out success because we assume the linear feature map spans the causal channels through which adaptation acts — an assumption that fails when adaptation is strongly interactive (e.g., only file+param edits jointly matter), in which case R2 understates identifiability and the residual absorbs interaction terms; the pre-registered sensitivity analysis over feature-set variants (Phase 3c) reports the coefficient as a lower bound (min R2_check over variants), and the held-out predictive check on a disjoint run split (Phase 3b) separates fit from identification. The `partial_corr` after residualizing on model/harness fixed effects measures adaptation-specific association because we assume those controls capture all non-adaptation variance — an assumption that fails when a harness silently changes its own prompting across tasks, in which case the partial correlation reflects harness drift. The `negative_control_churn` feature measures generic non-adaptive churn because we assume edits that provably cannot affect any validation query are not part of the adaptation channel — an assumption that fails when the negative-control definition is incomplete (e.g., indirect imports), in which case the feature absorbs some genuine adaptation and the coefficient is conservative.

## Contribution

(1) AIP, an instrumentation-plus-regression probe that converts a coding-agent benchmark's validation-feedback loop into an identifiable feature map onto held-out success, reporting R² and per-feature partial correlations with bootstrap CIs. (2) A design principle: benchmark scores should be reported as a (raw score, identifiability coefficient) pair so that unexplained residual variance is visible rather than absorbed into a single aggregate. (3) A reusable trace schema and feature extractor for validation-driven adaptation events that can be attached to any harness on Search-Engine Bench without modifying agent internals.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Search-Engine Bench (47 tasks) | Built-in validation/held-out split enables trace logging |
| Primary metric | Identifiability coefficient (R²_check on disjoint 20% run split) | Directly quantifies whether adaptation predicts held-out success on unseen runs |
| Baseline | Raw held-out score only | Tests whether trace features add explanatory power beyond aggregate |
| Baseline | Aggregate-churn predictor (iterations + token count) | Tests whether fine-grained event features beat coarse effort proxies |
| Baseline | Post-hoc validation-score slope predictor | Tests whether our multi-feature map beats a single convergence scalar |
| Baseline | Negative-control-only predictor (negative_control_churn alone) | Tests whether adaptation signal is separable from generic churn |
| Ablation-of-ours | AIP minus feature residualization on model/harness | Tests whether controls isolate adaptation-specific variance |
| Ablation-of-ours | AIP minus per-query ablation filter (all touched events counted) | Tests whether causal attribution check improves identifiability |
| Diagnostic | Mean attribution_rate across events | Measures fraction of touched events surviving per-query ablation |

### Why this setup validates the claim

The central claim is that adaptation behavior logged during the validation loop carries identifiable, separable signal about held-out success — signal that raw scores and coarse effort proxies cannot expose. Search-Engine Bench is the right substrate because its public-validation/private-held-out separation is already built in, so a logged edit that touches validation queries is a genuine intervention rather than a confound with the evaluation set itself. The raw-score baseline tests the trivial sub-claim that aggregate performance alone is insufficient; the aggregate-churn baseline tests whether the fine-grained event decomposition (changed files, params, queries touched, per-iteration deltas) beats a crude effort proxy; the validation-slope baseline tests whether our multi-feature map captures structure a single convergence scalar misses; the negative-control-only baseline tests whether the adaptation signal is separable from generic churn that provably cannot affect validation queries. The ablation removing model/harness residualization is the load-bearing test: if removing it does not change the coefficient, then the identifiability signal is not adaptation-specific and the whole framing collapses. The ablation removing the per-query ablation filter tests whether the causal attribution check (Phase 1b) improves identifiability by excluding coincidental-coupling events. The identifiability coefficient is the right primary metric because it is exactly the quantity the idea promises — a fitted, interpretable map from adaptation events to held-out outcome — and it is falsifiable in a way raw score gaps are not: a null coefficient means the adaptation trace is uninformative, regardless of how the agent scores. Reporting R²_check on a disjoint 20% run split separates fit from identification, and the pre-registered sensitivity analysis over feature-set variants reports the coefficient as a lower bound.

### Expected outcome and causal chain

**vs. Raw held-out score only** — On a case where two runs from the same model family reach similar held-out scores but one converged through many small validation-guided edits and the other through a single lucky large edit, the raw-score baseline reports them as equivalent because it collapses the entire adaptation trajectory into one number. Our method instead logs the per-iteration event sequence and fits a regression on loop depth, churn, coverage, and feedback responsiveness, so the two trajectories land at different feature vectors with different predicted held-out outcomes. We expect a noticeable gap in explanatory power on tasks where trajectories diverge despite similar final scores, and near-parity on tasks where all runs converge trivially.

**vs. Aggregate-churn predictor** — On a case where an agent makes many low-value edits that churn files without touching validation queries, the aggregate-churn baseline attributes high effort to the run and predicts success because it counts tokens and iterations indiscriminately. Our method instead separates validation-touched queries from untouched churn and weights feedback responsiveness, so a high-churn but low-coverage run is correctly identified as non-adaptive. We expect our coefficient to be visibly higher on the subset of tasks where churn and adaptation coverage dissociate, with parity on tasks where churn and coverage co-vary.

**vs. Post-hoc validation-score slope predictor** — On a case where validation score rises monotonically because the agent memorizes public queries that overlap the held-out distribution only weakly, the slope baseline predicts success from a steep convergence curve and is fooled by overfitting. Our method instead combines slope with the wasted-edit fraction and the validation/held-out overlap diagnostic, so a steep slope paired with high wasted-edit fraction and high overlap flags a memorization pattern rather than genuine adaptation. We expect the largest gap on tasks with high public/private query overlap, where the slope baseline over-predicts and our multi-feature map does not.

**vs. Negative-control-only predictor** — On a case where an agent makes many edits that provably cannot affect any validation query (e.g., refactoring unused files), the negative-control-only baseline attributes high churn to the run and predicts success because it counts all non-adaptive edits indiscriminately. Our method instead includes negative_control_churn as a separate feature and the per-query ablation filter, so a high negative-control churn run is correctly identified as non-adaptive. We expect our coefficient to be visibly higher on the subset of tasks where negative-control churn and adaptation coverage dissociate, with parity on tasks where they co-vary.

### What would falsify this idea

If the identifiability coefficient (R²_check on the disjoint run split) is statistically indistinguishable from the aggregate-churn baseline's explanatory power across all task families, or if the ablation removing model/harness residualization leaves the coefficient unchanged, or if the mean attribution_rate is below 0.5 across all task families (indicating that most 'touched' events are coincidental coupling rather than targeted adaptation), then the adaptation trace carries no separable signal and the central claim is wrong. A gain that is uniform across subsets rather than concentrated where churn, slope, and coverage dissociate would also falsify the mechanism-specific prediction.

## References

1. Can Coding Agents Build Search Engines?
