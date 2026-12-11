# Typed IR with Backend Lowering for Counterfactual Execution-Equivalence in 3D Coding

## Motivation

The 3D Coding survey (arxiv:2612.17181) proposes a counterfactual protocol to test whether generated 3D programs preserve intended structure, but treats execution filtering, target cues, shared procedural templates, and geometric normalization as nuisance confounds rather than as representation-level properties, so the protocol remains an unvalidated proposal and reported scores across its 50 datasets and 71 benchmarks stay incomparable. The root cause is structural: a single taxonomy spanning sketches, parametric CAD, procedural geometry, and shaders has no shared execution semantics, so 'the same program under a perturbation' is undefined across sub-families. MeshCoder (f8bb83bc) sidesteps this by committing to one backend (Blender Python), which makes its execution semantics precise but non-transferable; ViewCraft3D (venue:neurips:2025:09f10421dccd) similarly embeds view-consistency in a pipeline rather than in a shared program semantics.

## Key Insight

A typed intermediate representation with explicit, per-backend lowering rules makes the four named confounds into first-class typed constructs (execution filtering as a partiality effect in the type, target cues as explicit input bindings, templates as polymorphic IR nodes, normalization as a typed coordinate transform), so counterfactual execution-equivalence becomes a checkable relation on IR derivations rather than a benchmark-level heuristic.

## Method

**What it is.** We introduce **TILR** (Typed IR for Lowered Representations), a backend-agnostic typed intermediate program representation for 3D coding with explicit lowering rules to four backends (sketch/vector, parametric CAD, procedural geometry, shader). Inputs: a generated program in any of the four sub-family surface languages plus a counterfactual perturbation specification. Outputs: a typed IR derivation, a backend-lowered executable, a per-perturbation execution-equivalence verdict with a typed reason when equivalence fails, and a per-perturbation invariance certificate that records whether the perturbation was certified geometry-preserving before being used as an intervention.

**Load-bearing assumption (stated explicitly).** The counterfactual protocol is sound only if each perturbation used as an intervention is geometry-preserving: it changes exactly one typed confound and leaves the program's intended geometry invariant after lowering. This is not assumed; it is checked per program and per backend by the invariance-certification step (Phase 4b) before any equivalence verdict is recorded. Perturbations that fail certification are dropped or re-tagged, and the equivalence verdict is reported as conditional on the certificate.

**How it works.**

```pseudocode
# Phase 1: Parse to surface AST
ast = parse_surface(program, subfamily)   # subfamily in {sketch, cad, procedural, shader}

# Phase 2: Type-check into TILR
# TILR core types: Geom, Param(n), Coord(frame), Partial(reason), Template(poly), Bind(name)
tir = infer_types(ast, backend_signature[subfamily])   # rejects ill-typed programs

# Phase 3: Lower to backend
# lowering rules are total functions TILR_node -> backend_term,
# each rule tagged with the confound it makes explicit
lowered = apply_lowering(tir, rules[backend])   # rules handle: Partial->exec filter, Bind->target cue,
                                                # Template->shared template, Coord->normalization

# Phase 4: Counterfactual perturbation on IR (not on surface code)
for pert in perturbation_set:            # e.g. rename, reorder-independent-ops, coord-frame swap, template instantiation
    tir_pert = apply_ir_perturbation(tir, pert)
    lowered_pert = apply_lowering(tir_pert, rules[backend])

    # Phase 4b: Invariance certification (per program, per backend)
    # Declared intended-geometry invariant: the set of surface samples within
    # tolerance 1e-3 on a 64^3 grid that are marked as "intended" by the
    # program's declared feature list (e.g., named parts, silhouette, bounding box).
    # Reference execution: run the unperturbed lowered program on the backend's
    # native evaluator to obtain reference samples S_ref.
    # Perturbed execution: run lowered_pert on the same evaluator to obtain S_pert.
    # Certificate passes iff the symmetric difference of S_ref and S_pert restricted
    # to the declared intended features is empty at tolerance 1e-3.
    cert = certify_invariance(lowered, lowered_pert, backend_semantics[backend],
                              intended_features=program.features,
                              tolerance=1e-3, sample_grid=64x64x64)
    if not cert.passed:
        record(pert, status="dropped", reason=cert.failure_reason)
        continue

    # Phase 5: Execution-equivalence check (only on certified perturbations)
    eq = execution_equivalent(lowered, lowered_pert, backend_semantics[backend],
                              tolerance=1e-3, sample_grid=64x64x64)
    record(pert, eq, typed_reason=diagnose(tir, tir_pert, eq), cert=cert)

# Phase 6: Cross-backend invariance
# For each pair of backends that share a TILR subterm, check that the
# equivalence verdict agrees after lowering both ways.
report = cross_backend_agreement(records_by_backend)
```

Perturbation set (fixed, 5 families): (i) alpha-renaming of bound parameters; (ii) commutation of order-independent geometric operations; (iii) coordinate-frame substitution (tests normalization); (iv) template instantiation swap at a polymorphic node (tests shared templates); (v) removal of an optional input binding (tests target cues). Execution filtering is tested by inserting a `Partial` node and checking that the backend's execution semantics either raises or short-circuits identically before and after perturbation. Each perturbation is passed through Phase 4b before use; the fraction of perturbations that pass certification is reported per backend and per family.

**Why this design.** We chose a typed IR over a surface-level AST rewrite because the four confounds named in the 3D Coding survey are only checkable if they appear as types, and a surface AST cannot distinguish a normalization from a template from a cue; the cost is that we must hand-author lowering rules for four backends, which we accept because rule authoring is a one-time cost that makes the counterfactual check backend-parametric. We chose IR-level perturbations over surface-code perturbations because surface perturbations confound syntax with semantics (a rename can change a shader's variable capture but not a CAD parameter's identity), and IR perturbations isolate semantics; the cost is that we cannot test perturbations that have no IR counterpart, which we accept as a scoped limitation. We chose a fixed sample-grid execution-equivalence check (64^3, tolerance 1e-3) over a symbolic equivalence checker because the four backends have different execution semantics (rasterization for shaders, B-rep evaluation for CAD) that no single symbolic theory covers; the cost is that we cannot certify equivalence, only detect inequivalence, which is exactly the direction the counterfactual protocol needs. We added the invariance-certification step (Phase 4b) because the perturbation set is not guaranteed geometry-preserving a priori; the cost is one extra backend execution per perturbation, which we accept because it converts the load-bearing assumption into a checked certificate and keeps the typed-reason diagnosis sound when a perturbation turns out to be geometry-changing. This is not a variant of retrieval-based tool selection (Toolformer/Gorilla) nor of a taxonomy-only unification like the 3D Coding survey: retrieval selects among existing programs, whereas TILR constructs a derivation whose typed confound tags are what the equivalence check intervenes on.

**Why it measures what we claim.** `execution_equivalent(lowered, lowered_pert, backend_semantics)` measures *counterfactual execution-equivalence* because the named assumption is that the IR perturbation set is a valid intervention on the program's intended structure — i.e., each perturbation changes exactly one typed confound and leaves the intended geometry invariant; this assumption is now checked by `certify_invariance` (Phase 4b), and it fails when a perturbation (e.g., coordinate-frame substitution) also changes the intended geometry because the original program was frame-dependent, in which case the perturbation is dropped or re-tagged and the metric is not computed on it. `typed_reason = diagnose(tir, tir_pert, eq)` measures *which confound caused the failure* because the assumption is that each confound is tagged at exactly one IR node kind and lowering rule; this fails when a single backend term conflates two confounds (e.g., a shader uniform that is both a cue and a normalization), in which case the diagnosis reflects the coarsest tag rather than the true cause. `cross_backend_agreement` measures *representation-family invariance* because the assumption is that shared TILR subterms have backend-independent lowering; this fails when a backend's execution semantics is non-total (e.g., shader precision), in which case agreement reflects numerical tolerance rather than semantic invariance. The 64^3/1e-3 equivalence proxy measures *structural preservation under perturbation* because the assumption is that every perturbation-induced structural change produces a sampled geometric divergence above 1e-3 at 64^3 resolution; this fails for thin-feature or high-frequency geometry (e.g., shader detail, thin CAD walls) whose divergence falls below the grid Nyquist limit, in which case the metric reflects grid resolution rather than structural instability — bounded by the resolution sweep in the experiment.

## Contribution

['TILR, a typed intermediate representation for 3D coding with explicit per-backend lowering rules to sketch, parametric CAD, procedural geometry, and shader sub-families, in which the four confounds identified by the 3D Coding survey (execution filtering, target cues, shared templates, normalization) are first-class typed constructs rather than benchmark-level nuisance factors.', "A counterfactual execution-equivalence procedure that operates on IR derivations (five fixed perturbation families) and produces a typed failure diagnosis per perturbation, turning the survey's proposed protocol into a checkable, backend-parametric relation.", 'A cross-backend agreement analysis that tests whether equivalence verdicts on shared TILR subterms are invariant across representation families, providing an empirical criterion for when taxonomy-level unification is sufficient and when typed lowering is required.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | 3D Coding catalog (50 datasets / 71 benchmarks) | Survey-curated coverage of all four sub-families and confounds |
| Primary metric | Counterfactual execution-equivalence rate (on certified perturbations only) | Directly measures whether IR perturbations preserve intended geometry, conditional on the invariance certificate |
| Secondary metric | Invariance-certification pass rate per backend and per perturbation family | Quantifies how often the load-bearing assumption holds and where it fails |
| Secondary metric | Typed-reason accuracy (per-program, per-node) | Measures whether diagnosis names the correct confound |
| Baseline | Surface-AST perturbation checking | Tests whether typing confounds is necessary vs. syntax-level rewriting |
| Baseline | Unguided per-backend equivalence (no TILR) | Tests whether a shared typed IR adds value over backend-local checks |
| Baseline | Reported-score comparability analysis (survey protocol) | Tests whether diagnosis beats confound-agnostic score auditing |
| Ablation-of-ours | TILR with confound tags removed | Isolates whether typed tags drive diagnosis, not just lowering |
| Ablation-of-ours | TILR without Phase 4b certification (assume all perturbations valid) | Isolates the effect of the invariance certificate on verdict soundness |
| Resolution sweep | 32^3, 64^3, 128^3 grids at tolerance 1e-3 | Bounds the sample-grid equivalence proxy and its failure mode on thin/high-frequency geometry |

### Why this setup validates the claim

The central claim is that the four confounds in the 3D Coding survey (execution filtering, extra target cues, shared procedural templates, geometric normalization) are only checkable when they appear as types in a shared IR, and that a typed IR therefore yields both higher counterfactual equivalence rates and correct confound attribution. The dataset choice matters because the catalog spans all four sub-families, so a single metric can be read per-backend and cross-backend; if TILR only worked on one sub-family, the catalog would expose that immediately. The primary metric — counterfactual execution-equivalence rate under the fixed five-family perturbation set, computed only on perturbations that pass Phase 4b invariance certification — is the right detector because each perturbation is designed to break exactly one typed confound, and the certificate ensures that the perturbation is a valid intervention before the verdict is recorded; a method that genuinely isolates confounds should show equivalence on perturbations that target confounds it handles and inequivalence (with correct typed reason) on those it does not. The certification pass rate is a direct measurement of the load-bearing assumption: if it is low for a perturbation family, the equivalence verdicts for that family are reported as conditional and the diagnosis is interpreted accordingly. The surface-AST baseline tests the sub-claim that typing is necessary; the unguided per-backend baseline tests the sub-claim that a shared IR (not just backend-local checking) is necessary; the survey comparability baseline tests the sub-claim that per-node diagnosis beats confound-agnostic auditing. The tag-stripped ablation is the load-bearing control: it keeps lowering but removes typed confound tags, so any gain that survives it cannot be attributed to typing, and any gain that vanishes localizes the mechanism to tags rather than to lowering coverage. The no-certification ablation isolates whether the certificate changes the verdict distribution, and the resolution sweep bounds the proxy's sensitivity to grid resolution. Together these form a falsifiable test: the claim predicts a non-uniform advantage concentrated on the confound-targeted subsets, not a uniform lift.

### Expected outcome and causal chain

**vs. Surface-AST perturbation checking** — On a case where a shader program renames a bound variable that is also captured by a uniform, the surface-AST baseline perturbs the surface text and sees the shader's variable capture change, so it reports inequivalence and cannot distinguish a rename from a semantic change because it has no notion of binding identity separate from syntax. Our method instead perturbs the `Bind(name)` node in TILR, where alpha-renaming is a typed, capture-avoiding operation, so the lowering preserves capture and the equivalence check returns true. We expect a noticeable gap on the shader and procedural subsets (where binding identity matters) but parity on the CAD subset (where parameter identity is already syntactic), which is the signature that typing, not lowering, is doing the work. The Phase 4b certificate is expected to pass for alpha-renaming on all backends, so the gap is not attributable to dropped perturbations.

**vs. Unguided per-backend equivalence (no TILR)** — On a case where a CAD program and a sketch program share a coordinate-frame substitution, the unguided baseline checks equivalence separately in each backend and gets two verdicts that disagree because each backend's normalization convention differs, and it has no shared subterm to reconcile them, so it reports backend-dependent instability that is really a normalization artifact. Our method lowers both from a shared `Coord(frame)` TILR node, so the frame substitution is applied once at the IR level and the cross-backend agreement check reconciles the two verdicts. We expect the unguided baseline to show high variance across backend pairs and our method to show agreement concentrated on pairs sharing a `Coord` subterm, with disagreement confined to the shader pair where precision is non-total. The Phase 4b certificate is expected to drop a fraction of coordinate-frame substitutions on frame-dependent programs; we report the pass rate and compute the agreement only on certified pairs, so the comparison is not confounded by invalid interventions.

**vs. Reported-score comparability analysis (survey protocol)** — On a case where a benchmark score is inflated by a shared procedural template, the survey protocol flags the benchmark as confounded but cannot say which program node caused it, because it audits scores rather than programs, so its output is a benchmark-level warning with no per-program attribution. Our method inserts a template-instantiation swap at the polymorphic TILR node and returns a typed reason naming the template confound, so the diagnosis is per-program and per-node. We expect the survey baseline to match our method on aggregate confound prevalence but to lag sharply on per-program diagnosis accuracy, with the gap concentrated on the template and cue perturbation families where node-level attribution is possible. The Phase 4b certificate is expected to pass for template swaps that preserve the declared feature list, and we report the pass rate so that the diagnosis accuracy is interpreted only on certified swaps.

**vs. TILR without Phase 4b certification** — On a frame-dependent program where a coordinate-frame substitution changes the intended geometry, the no-certification variant records an inequivalence verdict and attributes it to the normalization confound, even though the perturbation was not a valid intervention. Our method drops the perturbation and reports a certificate failure, so the equivalence rate is computed only on valid interventions. We expect the no-certification variant to show a higher apparent inequivalence rate on the normalization family and a higher misattribution rate in typed reasons, with the gap concentrated on frame-dependent programs; this isolates the certificate's contribution to verdict soundness.

**vs. Resolution sweep (32^3, 64^3, 128^3)** — On thin-feature or high-frequency geometry (e.g., shader detail, thin CAD walls), the 64^3/1e-3 proxy may miss structural changes whose divergence falls below the grid Nyquist limit, so the equivalence rate is expected to be highest at 32^3 and to decrease (more inequivalence detected) as resolution increases to 128^3, with the largest change on the shader and thin-CAD subsets. We report the equivalence rate and typed-reason accuracy at each resolution to bound the proxy's failure mode; if the rate is stable across resolutions, the proxy is not resolution-limited on this catalog, and if it changes, the 64^3 result is interpreted as an upper bound on equivalence.

### What would falsify this idea

If the tag-stripped ablation matched full TILR on counterfactual equivalence rate and on typed-reason accuracy across all four sub-families, then typed confound tags would not be doing the causal work and the central claim would be wrong. Likewise, if TILR's advantage over the surface-AST baseline were uniform across confound-targeted and confound-orthogonal perturbation subsets rather than concentrated where the predicted failure mode occurs, the mechanism story would be falsified even if the headline number looked good. Additionally, if the Phase 4b invariance-certification pass rate were near zero for a perturbation family on a backend, the counterfactual protocol would be untestable for that family on that backend, and the corresponding equivalence claims would be withdrawn.

## References

1. 3D Coding: Foundations, Representations, Methods, Benchmarks, and Applications
