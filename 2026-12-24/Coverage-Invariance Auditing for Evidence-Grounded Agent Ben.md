# Coverage-Invariance Auditing for Evidence-Grounded Agent Benchmarks

## Motivation

Evidence-map-grounded benchmarks such as See2Work treat evidence coverage as static sufficient ground truth: a rubric is derived from an evidence map, and an agent's final artifact is graded against that rubric, so a rubric pass rate can reflect how much evidence the task exposed as much as how capable the agent is. This is a structural confound rather than a dataset artifact: because the evidence map simultaneously defines the task's public query, the rubric, and the presumed ground truth, any deletion or masking of map entries changes both the information available to the agent and the validity of the rubric, and no existing benchmark reports whether scores remain calibrated under that change. The same static-ground-truth assumption recurs across the multimodal agent benchmark family, from See2Work's evidence maps to VisualAgentBench's unified standard setting and VideoWebArena's fixed video tutorials, so score-to-capability mapping is confounded with evidence coverage across the branch.

## Key Insight

Rubric pass rate is a valid capability estimate only if it is invariant along a matched counterfactual coverage ladder in which the underlying deliverable and rubric are held fixed, so the slope of pass rate against coverage—not the pass rate itself—identifies the coverage-normalized capability of an agent.

## Method

## CIVA: Counterfactual Invariance and Validity Audit

**(A) What it is.** CIVA takes a See2Work-style task (occupational workspace, evidence map, public query, grading rubric, production skill) and outputs a coverage-normalized capability estimate and a pass-rate sensitivity curve for each model-harness configuration, together with a calibration verdict on the rubric and on dual-agent adjudication. Its inputs are the original task bundle, a set of evidence-map entries with their support relations to rubric criteria, and a set of agent runs; its outputs are per-configuration coverage-normalized scores, invariance slopes, and adjudication agreement statistics across coverage levels.

**Load-bearing assumption (stated explicitly).** CIVA assumes the coverage ladder is a *matched counterfactual*: conditional on the retained evidence set E_c, the only thing that differs between coverage levels is which evidence entries are available, so that the slope of rubric pass rate on coverage is attributable to evidence coverage rather than to the co-varying changes the method itself induces — regenerated public queries Q_c, the per-level rotation of intervention types, and the dropping of tasks that become infeasible at low coverage. Three consequences are made first-class in the design below rather than left implicit: (i) the primary estimand is a *within-task, within-seed intervention-type contrast* over matched triples (same task, same seed, same retained set, DELETE vs MASK vs AMBIGUATE), not the pooled OLS slope; (ii) the c=0 intercept is dropped entirely and only slopes over the feasible range are reported; (iii) the infeasibility rate is reported as a first-class result, because the INFEASIBLE filter is a collider that selects on the very property (coverage sensitivity) being measured. Query regeneration is pre-registered and blinded, and its difficulty-neutrality is checked by a pilot measurement rather than assumed.

**(B) How it works.**

```pseudocode
# Phase 1: Evidence-support graph
for each task T:
    E = evidence_map(T)                     # entries e_1..e_m, each with modality, source, human-reviewed support
    R = rubric(T)                           # criteria r_1..r_k with weights w_j
    S = human_annotated_support(E, R)       # binary matrix S[j,i]=1 iff e_i is cited as support for r_j
    for each criterion r_j:
        if sum_i S[j,i] == 0: mark r_j as UNGROUNDED and exclude from audit
    # per-criterion coverage vector: c_j = (sum_i S[j,i] * 1[e_i in E_c]) / sum_i S[j,i]

# Phase 2: Matched counterfactual coverage ladder
for each task T:
    for coverage level c in {1.00, 0.75, 0.50, 0.25}:
        retain a subset E_c of size round(c * m) chosen by stratified sampling over
        (modality, rubric-criterion support multiplicity), with 1 seed per level
        (bootstrap over tasks instead of over seeds)
        for each deleted entry e in E \ E_c:
            apply one of three interventions, assigned by a fixed rotation:
              DELETE  -> remove e from the workspace and public query
              MASK    -> replace e with a modality-matched placeholder of equal length
              AMBIGUATE -> replace e with a human-written near-duplicate that
                           conflicts with e on one attribute
        hold R, the professional deliverable spec, and the production skill FIXED
        regenerate public query Q_c from E_c only (so the query cannot leak deleted evidence)
        # Q_c is produced by a pre-registered, blinded protocol: a fixed prompt template
        # applied by a single annotator who does not see the coverage level label c,
        # with the template and annotator instructions frozen before any agent runs
        verify with two human reviewers that R is still answerable from E_c
        if not answerable: record c as INFEASIBLE for T and drop from the ladder
        record infeasible(T, c) as a first-class outcome (not a silent drop)

# Phase 2b: Difficulty-neutrality pilot (checks the load-bearing assumption)
for each task T and coverage level c:
    collect human difficulty rating d(T, c) in {1..5} for Q_c on a 20% stratified
    sample of (T, c) cells, plus a model-based difficulty proxy on all cells
    report mean d(T, c) by c and the correlation between d(T, c) and c
    # if d(T, c) varies systematically with c, the slope is query-difficulty drift

# Phase 3: Agent runs and grading
for each configuration h in H (9 model-harness configs):
    for each (T, c, intervention):
        artifact a = run(h, workspace_c, Q_c, skill)
        grade g = dual_agent_verify(a, R)   # validity checks, content assessment,
                                            # dual-agent functionality verification,
                                            # stronger-model adjudication on disagreement
        record pass(h,T,c) = 1[g passes R]
        record adjudication_disagreement(h,T,c)
        record evidence_selection(h,T,c) = which retained entries the agent cites

# Phase 4: Sensitivity curves and coverage-normalized estimate
for each configuration h:
    # primary estimand: within-task fixed-effects contrast over matched intervention triples
    # (same T, same seed, same retained set E_c, DELETE vs MASK vs AMBIGUATE)
    fit pass(h,T,c) = alpha_T + beta_h * c + gamma_h * intervention + eps
        # task fixed effects alpha_T absorb task-level difficulty; no c=0 intercept reported
    report sensitivity_curve(h) = {(c, mean pass_rate, bootstrap 95% CI over tasks)}
    report invariance_slope(h) = beta_h
    report intervention_contrast(h) = gamma_h(MASK) - gamma_h(DELETE), gamma_h(AMBIGUATE) - gamma_h(DELETE)
    report coverage_elasticity(h) = beta_h / mean_pass_rate(h)
    report infeasibility_rate = fraction of (T, c) cells dropped as INFEASIBLE, by c
    # c=0 intercept alpha_h is NOT reported: it is an extrapolation outside the feasible region

# Phase 5: Calibration audit of the rubric and adjudication
for each coverage level c:
    compute inter-adjudicator agreement kappa(c) between the two verifiers
    compute fraction of passes whose artifact cites only retained evidence (grounded_pass)
    compute rubric-criterion-level pass rates to locate which criteria are coverage-sensitive
report calibration_verdict = {kappa(c) stable across c?, grounded_pass ~ pass across c?}
```

**(C) Why this design.** We chose matched counterfactual ladders with a fixed rubric over simply reporting pass rates at each coverage level because only holding the deliverable and rubric constant makes the coverage slope interpretable as a property of the agent rather than of the rubric; the cost is that some tasks become infeasible at low coverage and must be dropped, which shrinks the ladder and makes the infeasibility rate itself a reported outcome. We chose three distinct interventions (delete, mask, ambiguate) over a single deletion intervention because deletion changes the task's solvability while masking and ambiguating change only the agent's ability to select and disambiguate evidence; the cost is a 3x run budget, which we contain by fixing one intervention type per coverage level and rotating across tasks rather than within, and by using one seed per (task, coverage) with bootstrap over tasks. We chose a linear fit of pass rate against coverage over a nonparametric curve because the slope is directly reportable as a coverage-normalized capability estimate and because the ladder has only four levels; the cost is that nonlinear saturation at high coverage is absorbed into residual variance, which is why we report only slopes over the feasible range and drop the c=0 intercept. We chose to regenerate the public query from the retained evidence over leaving the original query fixed because a fixed query would leak deleted evidence through its wording; the cost is that query regeneration introduces a second source of variation, which we address by pre-registering a blinded regeneration protocol and by a difficulty-neutrality pilot rather than by a fixed-query ablation that cannot separate the two. This design is not a variant of See2Work's static evidence-map rubric evaluation: See2Work grades a single artifact against a fixed rubric derived from a fixed map, whereas CIVA intervenes on the map itself and treats the resulting pass-rate slope as the measured quantity, which no static rubric evaluation can produce.

**(D) Why it measures what we claim.** `invariance_slope(h)` measures the confound between evidence coverage and rubric score because the matched-ladder assumption—that the only difference between coverage levels is which evidence entries are available while the deliverable spec and rubric are identical—makes the slope equal to the score change attributable to coverage; this assumption fails when query regeneration changes task difficulty independently of coverage, in which case the slope reflects query-difficulty drift rather than coverage sensitivity. `coverage_normalized_score(h)` measures capability at zero evidence coverage because the linear intercept assumes pass rate is affine in coverage over the feasible range; this assumption fails when pass rate saturates near c=1, in which case the intercept over-extrapolates and reflects the saturation point rather than intrinsic capability — which is why the c=0 intercept is dropped and only slopes over the feasible range are reported. `adjudication_disagreement(h,c)` measures whether the dual-agent verification remains calibrated under partial observation because agreement between two independent verifiers on the same artifact is assumed to track rubric validity; this assumption fails when both verifiers share the same missing-evidence blind spot, in which case agreement reflects shared bias rather than validity. `grounded_pass(h,c)` measures whether the agent's evidence-selection behavior is actually scored because a pass is attributed to retained evidence only if the artifact cites retained entries; this assumption fails when agents produce correct artifacts from parametric knowledge without citing any evidence, in which case grounded_pass undercounts legitimate capability. `intervention_contrast(h)` measures whether the slope is driven by solvability loss (DELETE) or by evidence-selection and disambiguation difficulty (MASK, AMBIGUATE) because the matched triple holds task, seed, and retained set fixed; this assumption fails when the three interventions are not equally difficult at the same retained set, in which case the contrast reflects intervention difficulty rather than the mechanism it is meant to isolate.

**(E) Scope.** CIVA applies to tasks whose rubrics are human-annotated as grounded in an explicit evidence map and whose deliverables are gradeable from final artifacts; it does not apply to open-ended tasks with no evidence map or to tasks whose rubric criteria are ungrounded.

## Contribution

(1) A counterfactual evidence-coverage audit protocol (CIVA) that constructs matched delete/mask/ambiguate ladders over evidence maps while holding deliverables and rubrics fixed, and reports pass-rate sensitivity curves, invariance slopes, and coverage-normalized capability estimates instead of a single static rubric score. (2) A design principle for evidence-grounded agent benchmarks: score-to-capability mapping is identifiable only up to a coverage-invariance condition, and benchmarks should report coverage elasticity alongside pass rates. (3) An open audit toolkit and matched-ladder task variants derived from See2Work's evidence maps, with human-verified feasibility labels and adjudication-agreement statistics across coverage levels.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | See2Work task bundles (evidence maps, rubrics), stratified subset of ~30 tasks | Grounded rubrics enable counterfactual coverage ladders |
| Primary metric | Within-task fixed-effects coverage slope (invariance_slope) | Directly measures score dependence on evidence coverage |
| Secondary metric | Intervention-type contrast (MASK vs DELETE, AMBIGUATE vs DELETE) | Separates solvability loss from evidence-selection difficulty |
| Baseline | Static See2Work rubric grading | Tests whether fixed-map scoring hides coverage sensitivity |
| Baseline | Single-coverage pass rate (full evidence) | Tests whether full-coverage scores predict degraded-coverage behavior |
| Baseline | Deletion-only coverage ladder | Tests whether intervention type (mask/ambiguate) adds signal |
| Ablation-of-ours | CIVA with fixed original query | Isolates query-regeneration drift from true coverage effect |
| Ablation-of-ours | CIVA with c=0 intercept retained | Tests whether the extrapolated intercept adds anything over slopes |
| Diagnostic | Difficulty-neutrality pilot (human ratings on 20% of cells) | Checks the load-bearing matched-ladder assumption |
| Diagnostic | Infeasibility rate by coverage level | Reports collider selection as a first-class result |

### Why this setup validates the claim

The central claim is that static rubric evaluations of multimodal working agents conflate evidence coverage with capability, and that a matched counterfactual coverage ladder exposes this confound. See2Work task bundles are the right substrate because they already supply human-reviewed evidence maps and grounded rubrics, so coverage can be manipulated while the deliverable spec and grading criteria stay fixed. The static See2Work baseline tests the sub-claim that single-point full-coverage scoring cannot reveal a coverage slope; the single-coverage baseline tests whether full-evidence pass rates predict performance under partial evidence; the deletion-only ladder tests whether the mask and ambiguate interventions contribute beyond simple removal. The fixed-query ablation isolates the confound the design itself introduces: if query regeneration, not coverage, drives the slope, the fixed-query ablation will show the same slope. The difficulty-neutrality pilot and the infeasibility-rate diagnostic make the load-bearing matched-ladder assumption checkable rather than assumed: if human difficulty ratings of Q_c drift systematically with c, the slope is query-difficulty drift, and if the infeasibility rate is high at c=0.25, the surviving ladder is selected on coverage sensitivity and the slope is biased downward. The invariance slope is the right primary metric because it is the quantity the claim is about — a per-configuration sensitivity of rubric pass rate to evidence coverage — and it is falsifiable: configurations with equal full-coverage pass rates but different slopes would directly refute the idea that static scores suffice.

### Expected outcome and causal chain

**vs. Static See2Work rubric grading** — On a task where the workspace contains redundant evidence entries and the rubric rewards a professional judgment, the baseline produces a single pass rate at full coverage that cannot distinguish an agent that reasons from evidence from one that pattern-matches the query, because its mechanism gap is that the evidence map is never intervened on. Our method instead builds a matched ladder at 1.00, 0.75, 0.50, and 0.25 coverage with rubric and deliverable held fixed, so it expects configurations with similar full-coverage pass rates to separate visibly on invariance_slope, with the gap concentrated at the lower coverage levels and near parity at full coverage.

**vs. Single-coverage pass rate (full evidence)** — On a task where the decisive rubric criterion is supported by one evidence entry among many, the baseline produces a high full-coverage pass rate that predicts nothing about the same agent when that entry is masked or ambiguated, because its mechanism gap is that it never observes the agent under partial observation. Our method instead assigns DELETE, MASK, and AMBIGUATE interventions across the ladder and records pass rates at each level, so we expect a clear divergence between full-coverage rank order and coverage-normalized rank order, with the largest sensitivity on criteria whose support multiplicity is low.

**vs. Deletion-only coverage ladder** — On a task where deleted evidence is recoverable from context but masked or ambiguated evidence is not, the baseline produces a slope that understates sensitivity because deletion changes solvability while masking and ambiguating change only evidence selection and disambiguation, and its mechanism gap is that it uses one intervention type. Our method instead rotates all three interventions at each coverage level, so we expect the ambiguate condition to show the steepest slope and the deletion condition the shallowest, with the intervention-type spread itself being the observable signal.

**vs. CIVA with fixed original query (ablation)** — On a task where the original query names a deleted evidence entry, the fixed-query ablation produces a slope that is inflated by query-evidence mismatch rather than by coverage, because its mechanism gap is that the query leaks deleted evidence. Our method instead regenerates Q_c from E_c under a pre-registered blinded protocol and reports the difficulty-neutrality pilot alongside the slope, so we expect the fixed-query ablation to show a steeper slope than full CIVA and the pilot to show no systematic drift in human difficulty ratings across c; if the pilot instead shows drift, the slope is attributed to query difficulty rather than coverage.

### What would falsify this idea

If invariance_slope is near zero for every configuration and the fixed-query ablation reproduces the same slopes as full CIVA, then the measured sensitivity is query-regeneration drift rather than evidence coverage, and the central claim fails. Likewise, if configurations with equal full-coverage pass rates also have indistinguishable slopes across all intervention types, static rubric scoring would already capture what CIVA claims to expose.

## References

1. See2Work: Benchmarking Working Agents in Realistic Visual Workspaces
