# Interface-Projection Calibration for Cross-Paradigm World Generation Benchmarks

## Motivation

Unified world-generation benchmarks such as WorldAtlas map each specification onto a model's native interface and then score all outputs on a single video-only surface, but the abstract-level evidence never establishes that a metric means the same thing when the same world is reached through a video-synthesis interface, a camera-conditioned interface, or an explicit 3D/4D interface. The root cause is structural: the next-state protocol standardizes the observation format while leaving the intervention path unstandardized, so unsupported-control records and differing native projections enter the score as unmodeled interface effects rather than as a controlled nuisance. The same fixed-surface assumption recurs in Video-Bench, which assumes MLLM scoring dimensions are comparable across generated videos, and in Goku, which reports a single VBench number across text-to-video generations; neither exposes how much of a score difference is attributable to the interface through which the world was produced.

## Key Insight

When the same world specification is pushed through multiple native-interface projections that are deliberately varied and recorded, the projection-induced component of a metric is identifiable as a within-specification variance term, so a per-metric calibration transform can separate interface artifacts from genuine capability differences without introducing a new scoring surface.

## Method

**What it is.** Interface-Projection Calibration (IPC) is a post-hoc audit-and-calibration layer that sits on top of WorldAtlas's next-state protocol. Its inputs are a set of world specifications, a model's native interface declaration, a set of counterfactual interface projections per specification, and the raw per-metric scores produced by the existing WorldAtlas metric suite; its outputs are invariant-adjusted scores per metric and an explicit interface-projection variance attribution for each model-specification pair.

**Load-bearing assumption (stated explicitly).** IPC assumes that a counterfactual interface projection of a world specification preserves the specification's identity and its task difficulty, so that only the native interface changes. Under this assumption the within-specification mean over projections is a valid estimate of interface-invariant capability and the residual projection variance is attributable to the interface. This assumption is not taken on faith: it is tested per projection axis before any calibration is fit, and axes that fail the test are handled as described in Phase 1b.

**How it works.**

```pseudocode
INPUT: specs S (WorldAtlas core + memory inputs)
INPUT: model M with native interface I_M (declared control set C_M)
INPUT: projection operators P = {p_1..p_K} over interface axes
       (camera control, action conditioning, duration/memory horizon, 3D/4D explicit state)
INPUT: existing WorldAtlas metric suite m_1..m_D

PHASE 0 - Projection-operator definition and difficulty-invariance audit
for each axis a in {camera, action, duration/memory, 3D/4D}:
    p_a = deterministic rewrite of spec s into the a-th interface form
          (same world content, same reference video; only the interface field changes)
    # Difficulty-invariance audit on a fixed audit subset A of 200 specs
    # (stratified over the 5,000 core specs and the 960 memory inputs):
    # 3 human raters per (s, p_a) judge "same world task?" (yes/no) and
    # rate task difficulty on a 1-5 Likert scale; report Krippendorff's alpha.
    # Axis a is difficulty-neutral if: >=80% "same task" agreement AND
    # |mean difficulty(p_a) - mean difficulty(identity)| <= 0.5 Likert points
    # with a paired bootstrap 95% CI excluding 1.0 points.
    keep a in P_neutral if difficulty-neutral; else a in P_difficulty

PHASE 1 - Counterfactual projection generation
for each spec s in S:
    for each projection p_k in P_neutral:
        s_k = project(s, p_k)                # rewrite spec to the k-th interface form
        rec[s, k] = record_unsupported(s_k, C_M)   # explicit unsupported-control ledger
        y[s, k] = evaluate(M, s_k)           # existing protocol, video-only output
    for each projection p_k in P_difficulty:
        s_k = project(s, p_k)
        rec[s, k] = record_unsupported(s_k, C_M)
        y[s, k] = evaluate(M, s_k)
        d[s, k] = difficulty_covariate(s_k)  # human-rated difficulty from Phase 0
                                             # (or reference-video difficulty proxy)

PHASE 2 - Within-specification decomposition
for each metric m_d:
    for each spec s:
        # Difficulty-adjusted mean over difficulty-neutral projections only
        mu[s, d] = weighted mean_k y[s,k,d] over k in P_neutral with rec[s,k] = empty,
                   weights w_k = 1 / (1 + d[s,k])   # difficulty covariate down-weights
                                                     # harder projections
        tau2[s, d] = var_k y[s,k,d] over k in P_neutral   # projection variance
        beta[s, d] = regression of y[s,k,d] on rec[s,k] indicator vector,
                     controlling for supported-control count |C_M| and a
                     capability proxy (mean raw score of M on specs where
                     rec[s,k] = empty) so beta is identified as an interface
                     penalty rather than a capability effect

PHASE 3 - Per-metric calibration fit (held-out split)
fit g_d: raw score -> invariant-adjusted score on calibration specs
    g_d = monotone isotonic map minimizing
         sum_s (g_d(y[s,k,d]) - mu[s,d])^2 + lambda * sum_k rec[s,k]^T beta[s,d]
    with lambda chosen by held-out spec split (default 0.1)
    calibration split: 70% of S for fitting g_d, 30% held out for evaluation;
    report calibration-curve sample-size requirement per metric (minimum specs
    for stable isotonic fit, estimated by bootstrap).

PHASE 4 - Reporting
for each (M, s, d):
    adj[s,d] = g_d(y[s,k,d])
    report (adj[s,d], tau2[s,d], beta[s,d], rec[s,k], d[s,k])
```

**Why this design.** We chose to intervene on the projection operator rather than to add a new metric because the research target is commensurability of the existing surface, and a new metric would reintroduce the same unverified comparability problem one level up; the cost is that IPC can only calibrate metrics already in the WorldAtlas suite and cannot repair a metric that is fundamentally interface-blind. We chose an isotonic monotone calibration map over a linear rescaling because metric orderings should be preserved while spacing is corrected, accepting the cost that isotonic maps are piecewise-constant and require enough calibration specifications per metric to avoid overfitting. We chose to retain and explicitly regress on the unsupported-control ledger rather than discard unsupported projections, because discarding them would hide exactly the interface mismatch that WorldAtlas records, accepting the cost that beta estimates are noisy when a model supports very few controls. We chose a held-out specification split for fitting g_d rather than fitting on all specifications, because in-sample calibration would absorb genuine capability differences into the interface term, accepting the cost of reduced calibration data. Unlike a generic post-hoc score normalization or a retrieval-style nearest-interface lookup, IPC uses counterfactual projections of the same world specification, so the calibration target is a within-specification invariant that no retrieval over interface descriptors can produce. We added the Phase 0 difficulty-invariance audit and the difficulty covariate in Phase 2 because the load-bearing assumption that projections preserve task difficulty is empirically testable and, when it fails, the within-specification mean would otherwise conflate capability with projection-induced difficulty; the cost is an audit subset of 200 specs with 3 human raters each and a per-projection difficulty covariate.

**Why it measures what we claim.** The within-specification mean mu[s,d] measures the interface-invariant capability of model M on specification s because the assumption is that projections preserve the world specification's identity and only change the native interface; this assumption fails when a projection changes the specification's difficulty (for example, a longer memory horizon makes the task genuinely harder), in which case mu reflects a mixture of capability and projection-induced difficulty rather than pure capability. The projection variance tau2[s,d] measures interface sensitivity because the assumption is that the projection operators span the interface axes that matter; this assumption fails when an unmodeled interface axis drives score changes, in which case tau2 understates true interface variance. The regression coefficient beta[s,d] on the unsupported-control ledger measures the score penalty attributable to unsupported controls because the assumption is that the ledger is an exogenous indicator of interface mismatch; this assumption fails when unsupported controls correlate with model quality, in which case beta reflects model capability rather than interface penalty. The calibrated score g_d(y) measures the invariant-adjusted score because the assumption is that the monotone map fitted on held-out specifications transfers to new specifications; this assumption fails under distribution shift in specification difficulty, in which case g_d reflects the calibration split rather than the target specification. The Phase 0 audit operationalizes the difficulty-invariance assumption by measuring whether projected specs are judged the same world task and at the same difficulty; when the audit fails for an axis, that axis is moved to P_difficulty and excluded from mu[s,d], so mu is defined only over axes empirically shown to be difficulty-neutral.

## Contribution

['Interface-Projection Calibration (IPC), a counterfactual projection audit and per-metric monotone calibration layer that decomposes benchmark scores into an interface-invariant component, a projection-variance term, and an unsupported-control penalty term.', 'A design principle for unified world-generation benchmarks: reporting invariant-adjusted scores together with explicit interface-projection variance makes cross-paradigm metric commensurability auditable rather than assumed.', 'An interface-projection variance attribution protocol over the WorldAtlas next-state protocol that can be applied to any model with a declared native interface and control set.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | WorldAtlas core + memory specifications, stratified subsample of 200 specs (160 core + 40 memory) × 8 models × 4 projections | Provides native-interface heterogeneity and reference videos at feasible scale |
| Primary metric | Human-agreement of invariant-adjusted ranking (Kendall tau vs. human preference on 200 specs) | Directly tests whether calibration improves comparability |
| Baseline | Raw WorldAtlas next-state scores | Tests whether calibration adds anything beyond unadjusted scores |
| Baseline | Per-model score normalization | Tests whether generic post-hoc scaling explains gains |
| Baseline | Interface-stratified reporting | Tests whether explicit stratification suffices |
| Ablation-of-ours | IPC without unsupported-control regression | Isolates value of the interface-mismatch ledger |
| Ablation-of-ours | IPC without Phase 0 difficulty-invariance audit (all axes in P_neutral) | Isolates value of the difficulty-invariance test |
| Validation | Phase 0 human audit: 200 specs × 4 axes × 3 raters, Krippendorff's alpha and difficulty Likert shift | Directly tests the load-bearing difficulty-invariance assumption |
| Cross-benchmark replication | VBench and Video-Bench dimensions on a 50-spec subset | Tests whether interface-projection variance generalizes beyond WorldAtlas |

### Why this setup validates the claim

The central claim is that interface-projection variance is a measurable confound in WorldAtlas scores and that a within-specification calibration layer improves cross-model comparability. Raw WorldAtlas scores test whether any calibration is needed; per-model normalization tests whether simple rescaling already fixes the problem; interface-stratified reporting tests whether merely separating models by interface type is enough. The ablation removes the unsupported-control regression, isolating whether the ledger contributes beyond projection averaging. The Phase 0 audit directly tests the load-bearing assumption that projections preserve specification identity and difficulty: if the audit shows that a projection axis changes human-rated task difficulty, that axis is excluded from the within-specification mean and the calibration target is defined only over difficulty-neutral axes. Human-agreement of the invariant-adjusted ranking is the right primary metric because the claim is about alignment with human judgments rather than about any single quality dimension. If IPC improves agreement only where projection variance is high and interface mismatch is recorded, the causal story is supported; if gains are uniform or absent, the mechanism is not doing the claimed work. The cross-benchmark replication on VBench and Video-Bench dimensions tests whether the phenomenon is a WorldAtlas artifact or a general property of video-generation benchmarks.

### Expected outcome and causal chain

**vs. Raw WorldAtlas next-state scores** — On a specification where a camera-conditioned model and an interactive world model are both evaluated through the shared next-state protocol, raw scores mix genuine capability with interface mismatch because unsupported controls are recorded but not removed from the score. Our method instead estimates the within-specification mean over supported, difficulty-neutral projections and calibrates the raw score toward that invariant, so we expect a noticeable agreement gain concentrated on specifications with high projection variance and non-empty unsupported-control ledgers, with near-parity on specifications where all models support all controls. The Phase 0 audit is expected to show that camera and action axes are difficulty-neutral (≥80% same-task agreement, ≤0.5 Likert shift) while duration/memory axes shift difficulty by ≥1 Likert point; if so, the gain should be concentrated on camera/action projections and absent on memory-horizon projections.

**vs. Per-model score normalization** — On a case where one model supports camera control but not action conditioning, per-model normalization rescales that model's scores globally and therefore preserves the interface-induced rank distortion because it has no within-specification counterfactual. Our method instead compares projections of the same specification and regresses on the unsupported-control ledger, so we expect normalization to leave the high-mismatch subset largely unchanged while IPC reduces the rank error specifically there, producing a gap between the two methods on mismatch-heavy specifications and parity elsewhere.

**vs. Interface-stratified reporting** — On a case where two models share the same declared control set but differ in how much a longer memory horizon changes task difficulty, stratification separates them by interface label yet cannot detect the projection-induced difficulty shift because it never varies the interface within a specification. Our method instead measures projection variance per specification and adjusts the score toward the within-specification mean over difficulty-neutral projections, so we expect IPC to improve agreement on specifications where interface labels are identical but projection variance is high, while stratified reporting shows no gain on that subset.

**vs. IPC without Phase 0 difficulty-invariance audit** — On a memory-horizon projection where the task is genuinely harder, the unaudited variant includes that projection in mu[s,d] and therefore mixes difficulty shift into the invariant, while the audited variant excludes it. We expect the audited variant to show higher human agreement on memory-heavy specifications and to report a smaller, better-identified tau2 on those specs.

**vs. IPC without unsupported-control regression** — On a model that supports few controls, the no-ledger variant cannot separate interface penalty from capability, while the full variant regresses on the ledger with capability controls. We expect the full variant to show higher agreement on low-control models and to report beta estimates that remain stable when the capability proxy is included.

### What would falsify this idea

If IPC's agreement gain is uniform across specifications rather than concentrated where projection variance is high and unsupported-control ledgers are non-empty, then the calibration is acting as a generic score transform rather than correcting interface mismatch. Likewise, if the ablation without the unsupported-control regression matches full IPC, the ledger is not contributing and the central mechanism claim is wrong. If the Phase 0 audit shows that no projection axis is difficulty-neutral, the contribution reduces to interface-stratified reporting and the calibration claim is not supported.

## References

1. WorldAtlas: A Unified Large-Scale Benchmark for World Generation toward World Intelligence
