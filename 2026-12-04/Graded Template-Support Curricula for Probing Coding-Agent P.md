# Graded Template-Support Curricula for Probing Coding-Agent Protein Folding

## Motivation

Dream-Folding-Bench (E6) evaluates coding agents on protein structure prediction under a binary open-book/closed-book toggle, reporting a dramatic GDT_TS drop from 56.9 to 24.1 when databases are removed. This endpoint-only comparison cannot distinguish genuine structural reasoning from template retrieval, because a single discontinuity conflates the agent's template-search pathway with its all-atom building step. The field therefore lacks any measurement of how agent folding degrades as template support is continuously withdrawn, leaving template reliance an unidentifiable confound in every reported agent score.

## Key Insight

If template support is varied continuously along a structural-similarity axis and the agent's retrieval decisions are logged, then the shape of the resulting GDT_TS-versus-support curve—its monotonicity and smoothness—identifies whether the agent's folding mechanism degrades gracefully or collapses at a template-availability threshold, a property invisible to any two-point open/closed comparison.

## Method

**What it is.** Graded-Template-Curriculum Folding (GTCF) is an evaluation protocol that replaces Dream-Folding-Bench's binary database toggle with a continuous template-support level τ ∈ [0,1] and instruments the agent's template-search and structure-building steps. Inputs: a CASP16 target sequence, a reference template library, and a support level τ. Outputs: a predicted all-atom structure, a GDT_TS score, and a structured trace of every retrieval and build decision.

**Load-bearing assumption (stated explicitly).** GTCF assumes that template similarity (TM-score to the target) is a sufficient statistic for 'template support,' such that a quantile-based threshold on template TM-score produces a monotone, interpretable axis along which the agent's GDT_TS degrades in a way attributable to structural reasoning rather than to template-set composition. This assumption is load-bearing because the entire curve-shape diagnostic depends on τ being a valid support axis. It fails when templates of similar TM-score differ in local structural relevance, in which case the curve reflects template-set composition rather than support level. We therefore (i) construct nested template sets by construction (τ=0 ⊂ τ=0.1 ⊂ ...) so that increasing τ provably removes structural information rather than reshuffling template composition, and (ii) report the curve only over targets where this nesting is validated by a calibration experiment (see Evaluation Setup).

**How it works.**

```pseudocode
procedure GTCF(target, library, tau_grid=[0.0,0.2,0.4,0.6,0.8,1.0], budget=3600s):
    templates = TM_align_rank(target, library)          # rank by TM-score to target
    nested_sets = build_nested_sets(templates)          # τ=0 ⊂ τ=0.2 ⊂ ... ⊂ τ=1.0
    for tau in tau_grid:
        allowed = nested_sets[tau]                      # provably nested template sets
        trace = run_agent(target, allowed, budget)      # agent predicts structure, logs steps
        score = gdt_ts(prediction, native)
        record(tau, score, trace)
    curve = fit_curve(tau_grid, scores)                 # monotone spline fit (3 knots)
    step_model = fit_step(tau_grid, scores)             # two-regime step function
    bic = BIC(curve, step_model)                        # formal model comparison
    return curve, traces, bic

procedure build_nested_sets(templates):
    # Sort templates by TM-score descending. For each τ, keep the top-k templates
    # such that the set is a superset of all lower-τ sets.
    sorted = sort_by_tm_desc(templates)
    nested = {}
    for tau in tau_grid:
        k = ceil(tau * len(sorted))
        nested[tau] = sorted[:k]                        # nested by construction
    return nested

procedure run_agent(target, allowed_templates, budget):
    trace = []
    while time_left(budget):
        action = agent.step(target, allowed_templates)
        if action.type == "template_search":
            trace.append({action, retrieved_ids, similarity_scores})
        if action.type == "build":
            trace.append({action, residues_built, template_used})
    return prediction, trace
```

Hyperparameters: τ grid of 6 points from 0.0 to 1.0 in steps of 0.2; fixed per-level time budget of 3600 s; template ranking by TM-score to the target sequence's predicted secondary-structure profile; monotone spline fit with 3 knots; step-function fit with two regimes (breakpoint estimated by grid search over τ).

**Why this design.** We chose a continuous nested template-support parameter over the binary open/closed toggle because the binary regime cannot separate the agent's retrieval decision from its building decision, accepting the cost that each target now requires 6 agent runs instead of 2. We chose to log retrieval and build events rather than only final GDT_TS because a curve fit alone cannot attribute degradation to retrieval failure versus building failure, accepting the cost of a richer instrumentation schema that agents must emit. We chose a monotone spline fit over a piecewise-linear fit because we want to test for graceful degradation (smooth monotone decline) versus collapse (step discontinuity), accepting the cost that the spline may smooth over genuine non-monotonicities. We chose nested template sets over a quantile-based selector because nesting guarantees that increasing τ removes structural information rather than reshuffling template composition, accepting the cost that the τ axis is now defined by set inclusion rather than by a fixed TM-score threshold. A domain expert would not describe this as a variant of Dream-Folding-Bench because Dream-Folding-Bench reports endpoint scores under two regimes; GTCF measures the functional form of degradation and the internal retrieval trace, which is a different object of measurement.

**Why it measures what we claim.** The GDT_TS-versus-τ curve measures graceful degradation of structural reasoning because the assumption that template similarity is the dominant axis of template support makes τ a sufficient statistic for available structural information; this assumption fails when templates of similar TM-score differ in local structural relevance, in which case the curve reflects template-set composition rather than support level. The logged retrieval-decision trace measures the agent's template reliance because the assumption that retrieval events are the causal pathway by which templates influence predictions makes the frequency and similarity of retrieved templates a proxy for reliance; this assumption fails when the agent retrieves templates but does not use them in building, in which case the trace reflects search behavior rather than reliance. The monotonicity of the fitted curve measures consistency of the folding mechanism because the assumption that a mechanism grounded in structural reasoning should degrade smoothly with information loss makes monotone decline equivalent to consistency; this assumption fails when the agent's building step has a threshold behavior independent of templates, in which case monotonicity reflects template availability rather than reasoning consistency. The BIC comparison between the monotone spline and the two-regime step function measures whether degradation is graceful or collapses because the assumption that a step discontinuity indicates a template-availability threshold makes BIC a formal discriminator; this assumption fails when the step function fits better due to noise rather than a true threshold, in which case BIC reflects overfitting rather than mechanism.

## Contribution

['A graded template-support curriculum protocol (GTCF) that replaces the binary open-book/closed-book toggle with a continuous similarity parameter and instruments retrieval and build decisions, yielding a degradation curve per agent.', 'A design principle for benchmarking coding-agent protein folding: the functional form of GDT_TS versus template support, not endpoint scores, identifies whether structural reasoning degrades gracefully or collapses.', 'An instrumented trace schema and curve-fitting procedure for attributing performance changes to template-search versus structure-building steps.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | CASP16 targets (pre-registered subset of 10 targets for full τ sweep; remaining targets for binary-endpoint comparison only) | Matches benchmark's native evaluation domain; keeps total agent-run budget tractable (10 targets × 6 τ levels × 3600 s = 60 agent-hours) |
| Primary metric | GDT_TS-vs-τ curve shape (monotone spline vs. two-regime step function, compared by BIC) | Captures functional form of degradation and formalizes collapse vs. graceful degradation |
| Baseline | Dream-Folding-Bench binary toggle | Tests whether continuous τ adds signal |
| Baseline | AlphaFold 3 (open/closed) | Tests against template-folding ceiling |
| Baseline | Best coding agent, closed-book | Tests retrieval-attribution against no-retrieval |
| Baseline | Retrieval-augmented AlphaFold variant (AlphaFold 3 with template library, open-book) | Tests whether curve-shape diagnostic generalizes to non-coding-agent model classes |
| Baseline | Template-free flow model (NeuralPLexer3, no template input) | Tests whether curve-shape diagnostic generalizes to non-coding-agent model classes |
| Ablation-of-ours | GTCF without trace logging | Tests whether traces attribute failure |
| Calibration | Hold template-set composition fixed, vary only TM-score threshold; measure GDT_TS response and residual variance attributable to composition | Converts the TM-score-as-support assumption into a measured one |

### Why this setup validates the claim

The central claim is that template support is a continuous axis whose functional form, not just its endpoints, reveals whether an agent's structural reasoning degrades gracefully or collapses, and that retrieval versus building can be separated by instrumentation. The Dream-Folding-Bench binary toggle is the direct foil: if GTCF's fitted curve is indistinguishable from a straight line interpolating the two binary endpoints, the continuous parameterization buys nothing and the claim fails. AlphaFold 3 anchors the ceiling, showing how much of the curve is attributable to template information versus model capacity. The closed-book coding agent anchors the floor, letting us ask whether the curve's shape is retrieval-driven or build-driven. The retrieval-augmented AlphaFold variant and the template-free flow model test whether the curve-shape diagnostic is a general tool for attributing template reliance across model classes, not just coding agents. The no-trace ablation isolates the attribution claim: without retrieval/build events, can curve shape alone localize failure? The calibration experiment directly validates the TM-score-as-support assumption: by holding template-set composition fixed and varying only TM-score, we measure whether GDT_TS responds monotonically to τ alone and report the residual variance attributable to composition. GDT_TS is the right metric because it is the benchmark's native score and is sensitive to both local and global structural error, so a step discontinuity versus a smooth decline is legible in it. The BIC comparison between the monotone spline and the two-regime step function formalizes the collapse-vs-graceful-degradation diagnosis rather than relying on visual inspection. Together these form a falsifiable test: the claim predicts a specific curve shape and a specific trace signature, and both must appear.

### Expected outcome and causal chain

**vs. Dream-Folding-Bench binary toggle** — On a target with a moderate-similarity template (TM around 0.5), the binary toggle forces the agent into either full-library retrieval (where it may grab a misleading high-similarity decoy) or no retrieval, so its two endpoint scores bracket a gap but reveal nothing about the middle. Our method instead sweeps τ over 6 nested template sets, exposing the intermediate regime where partial template support is available, because the nested selector admits templates by graded inclusion. We expect the fitted curve to show a smooth monotone rise with τ that is not linear — specifically, a plateau at low τ followed by a steeper rise near τ≈0.6 — a shape the binary endpoints cannot resolve, and we expect the BIC to favor the monotone spline over the two-regime step function on targets where degradation is graceful.

**vs. AlphaFold 3 (open/closed)** — On a target whose closest structural template is distant (no good match), AlphaFold 3 in open-book mode still folds well because its learned priors substitute for templates, whereas a coding agent in the same regime collapses. Our method does not compete with AlphaFold 3 on absolute score; instead it uses AlphaFold 3 as the ceiling to normalize the curve. We expect the GTCF curve to approach AlphaFold 3 parity at high τ and diverge sharply at low τ, with the divergence point marking where template information stops being the binding constraint — a diagnostic AlphaFold 3's endpoint scores cannot provide.

**vs. Best coding agent, closed-book** — On a target where the agent retrieves a template but builds a structure inconsistent with it (retrieval without use), the closed-book baseline cannot reveal this because it never retrieves, and the open-book baseline hides it because the final score may still be acceptable. Our method's trace instrumentation exposes the mismatch: retrieved template similarity high, but built residues low overlap with the template's local geometry. We expect the trace to show retrieval events decoupled from build decisions on a subset of targets, producing a curve whose monotonicity is driven by build-side threshold behavior rather than retrieval availability — a signature invisible to endpoint scoring.

**vs. Retrieval-augmented AlphaFold variant** — This baseline uses the same nested template sets but a non-coding-agent model. If the curve-shape diagnostic is a general tool, we expect the retrieval-augmented AlphaFold variant to show a smoother, more monotone curve than the coding agent, with BIC favoring the monotone spline across more targets, because its template-use pathway is architecturally constrained rather than learned ad hoc. A step-like curve here would indicate that the diagnostic is not specific to coding agents but reflects template-set composition, which the calibration experiment would corroborate.

**vs. Template-free flow model (NeuralPLexer3)** — This baseline receives no templates, so its GDT_TS should be flat across τ (since τ only affects the template library, which it ignores). We expect a flat curve with no significant slope, confirming that the τ axis does not leak template information into a model that does not use it. Any non-flat curve would indicate a confound in the τ manipulation (e.g., time budget interacting with template availability), which the calibration experiment would detect.

### What would falsify this idea

If the GDT_TS-versus-τ curve is statistically indistinguishable from a straight line through the binary endpoints across most targets (BIC favors the straight-line model over both spline and step), then the continuous parameterization adds no information and the central claim about functional form is wrong. If the retrieval-trace ablation yields identical curve-shape diagnoses as the full instrumentation, then the attribution claim — that traces separate retrieval from building failure — is falsified. If the calibration experiment shows that GDT_TS does not respond monotonically to τ when template-set composition is held fixed, then the TM-score-as-support assumption is invalid and the curve reflects composition rather than support level.

## References

1. Dream-Folding-Bench: Can Coding Agents Fold Proteins on Their Own?
