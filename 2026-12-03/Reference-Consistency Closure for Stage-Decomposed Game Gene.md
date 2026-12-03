# Reference-Consistency Closure for Stage-Decomposed Game Generation Benchmarks

## Motivation

Stage-decomposed game-generation benchmarks such as 3AGameFactory-GameBench (E1) score white-box construction, asset generation, and playtest-refinement separately, yet report reference consistency only as an empirical observation rather than a checked property; consequently per-stage passes carry no compositional guarantee that the integrated game is valid, and asset identity is never verified against the refinement loop that consumes those assets (E9). The root cause is structural: the benchmark defines no closure rule linking stage predicates, so a system can pass every stage while producing a final game whose assets have silently drifted from their generated references. This is the same meta-level gap that recurs whenever generation pipelines are scored stage-wise — MCU (E4) similarly scores open-ended tasks without a cross-stage certificate.

## Key Insight

Reference consistency becomes a decidable closure property once asset identity is represented as a kernel that must be preserved by every refinement operator, so that stage predicates conjoined with kernel preservation certify the integrated game without requiring an expensive full-cycle judge.

## Method

**What it is.** We introduce **KAPPA** (Kernel-Anchored Predicate Pipeline Audit), a scoring layer that sits on top of 3AGameFactory-GameBench and converts its three stage scores into a single closure-certified verdict under a declared set of cross-stage couplings. Inputs: the benchmark's per-stage artifacts (white-box construction output, generated asset set with reference descriptors, and the refinement trace of playtest iterations) plus a declared coupling set `G` (default `G = {asset_identity}`; optional couplings `mechanics_action_consistency` and `scene_composition` are declared per case and reported separately). Output: a boolean closure certificate `CERT_G` together with a per-iteration kernel-preservation report and a per-coupling contribution report.

**Declared coupling set.** The certificate is a conjunction over an explicitly enumerated set `G` of cross-stage predicates, not over asset identity alone. The default `G` contains only `asset_identity`; cases may declare additional couplings `mechanics_action_consistency` (checked by comparing action-transition statistics between the construction artifact and the playtest trace) and `scene_composition` (checked by comparing the scene-graph descriptor of the construction artifact against the scene-graph descriptor of the final integrated game). `CERT_G` is reported as *closure under declared couplings*; the claim that `CERT_G` equals integrated-game validity is an empirical question bounded by a calibration study (Phase 5) that measures how much of the stage-conjunction gap each declared coupling explains on held-out cases.

**How it works.**

```pseudocode
# Phase 1: stage predicates (inherited from 3AGameFactory-GameBench)
P_white  = white_box_predicate(construction_artifact)      # existing stage check
P_asset  = asset_predicate(asset_set)                      # existing stage check
P_play   = playtest_predicate(refinement_trace)            # existing stage check

# Phase 2: asset-identity kernel construction
for each asset a in asset_set:
    K[a] = (reference_descriptor(a),                 # perceptual/structural vector, dim=512
            canonical_hash(normalize(a)))            # exact-identity anchor

# Phase 3: closure check at every refinement iteration
for t in 1..T:                                       # T = refinement iterations (inherited)
    for each asset a consumed at iteration t:
        a_t = refined_version(a, trace[t])
        drift_t[a] = d_perc(K[a].desc, reference_descriptor(a_t))   # cosine distance, dim=512
        hash_ok_t[a] = (canonical_hash(normalize(a_t)) == K[a].hash) or drift_t[a] <= tau[class(a)]
    INV_t = all(hash_ok_t[a] for a in consumed_assets(t))

# Phase 4: closure certificate under declared couplings G
CERT_G = P_white AND P_asset AND P_play AND (all(INV_t for t in 1..T))
         AND (all(coupling_predicate_g(construction_artifact, refinement_trace, asset_set) for g in G \ {asset_identity}))
score = 1 if CERT_G else 0

# Phase 5: coupling calibration (held-out cases)
for each g in G:
    gap_g = fraction of held-out cases where stage-conjunction passes but coupling g fails
    report gap_g alongside CERT_G
```

Hyperparameters: perceptual threshold `tau[class]` (default 0.05 for all classes; calibrated per asset class by a pre-registered pass on 200 held-out reference pairs per class, selected as pairs with human-annotated identity-preserving edits, `tau[class]` set to the 95th percentile of `drift_t` on that set). Refinement horizon `T` inherited from the benchmark's playtest loop. Descriptor dimension fixed at 512 (the benchmark's reference descriptor size).

**Why this design.** We chose a *declared kernel with an exact-hash anchor plus a perceptual tolerance* over a purely learned similarity score because the benchmark's own failure mode is silent identity drift during refinement (E1, E9), and a learned scorer would inherit the same drift it is meant to detect, accepting the cost that asset classes with legitimate stylistic variation need per-class `tau` calibration. We chose to evaluate the invariant at *every* refinement iteration rather than only at the end because drift can cancel out or be masked by later edits, accepting the cost of storing the full refinement trace. We chose to conjoin the kernel with the existing stage predicates rather than replace them because stage-level diagnosis is the benchmark's stated value (E1), accepting the cost that a system failing only the kernel is reported as failing the whole certificate rather than receiving partial credit. We chose to make the coupling set `G` explicit and to report per-coupling gap statistics rather than assert a single-kernel equivalence, because the benchmark's own design treats gameplay/mechanics validity and asset identity as separate axes (E1) and playable validity is a property of frame/action dynamics (E8), so the certificate is reported as *closure under declared couplings* and the equivalence to integrated-game validity is bounded empirically by Phase 5 rather than asserted. A domain expert would not describe KAPPA as a variant of retrieval-based consistency checkers: it does not retrieve a nearest reference but asserts that a *named algebraic invariant* (kernel preservation under the refinement operator) holds across a trace, which is a different object than any per-asset similarity lookup.

**Why it measures what we claim.** The closure certificate `CERT_G` measures *integrated-game validity under declared couplings* because the conjunction of stage predicates with kernel preservation and the declared coupling predicates is equivalent to the integrated game satisfying all stage criteria under the assumption that the declared set `G` contains all cross-stage couplings; this assumption fails when an undeclared coupling (e.g., mechanics/action consistency or scene composition) is violated while all declared couplings hold, in which case `CERT_G` reflects closure under the declared set rather than true integrated validity, and the Phase 5 per-coupling gap report quantifies how much of the stage-conjunction gap each declared coupling explains. The per-iteration drift quantity `drift_t[a]` measures *reference consistency at iteration t* because the perceptual distance between the kernel descriptor and the refined descriptor is equivalent to identity preservation under the assumption that the 512-dim descriptor is a sufficient statistic for asset identity; this assumption fails for assets whose identity lives in fine text or topology, in which case `drift_t[a]` reflects coarse appearance rather than identity. The boolean `hash_ok_t[a]` measures *exact identity preservation* because canonical hashing of the normalized asset is equivalent to byte-level identity under the assumption that normalization removes only rendering-irrelevant variation; this assumption fails when normalization strips meaningful content, in which case the hash reflects a lossy canonical form.

## Contribution

(1) KAPPA, a closure-certificate scoring layer that formalizes reference consistency as an asset-identity kernel preserved across every refinement iteration and conjoins it with the benchmark's stage predicates. (2) The design principle that stage-decomposed generation benchmarks can certify integrated validity without a full-cycle judge by requiring kernel preservation as an explicit closure rule. (3) A per-iteration kernel-preservation report that exposes where in the refinement trace asset identity first breaks, complementing the benchmark's stage-level diagnosis.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | 3AGameFactory-GameBench complex production cases (all cases with refinement traces; expected N≈40–60) | Full-pipeline cases with refinement traces enable closure audit |
| Primary metric | Closure-certificate pass rate `CERT_G` (default `G={asset_identity}`) | Boolean verdict matches closure-under-declared-couplings claim |
| Secondary metric | Per-coupling gap `gap_g` (fraction of held-out cases where stage-conjunction passes but coupling `g` fails) | Bounds the equivalence claim empirically |
| Baseline | Stage-conjunction only (no kernel) | Tests whether kernel adds anything beyond stage scores |
| Baseline | Final-iteration perceptual similarity | Tests whether per-iteration auditing matters |
| Baseline | Endpoint exact-hash match | Tests whether tolerance plus trace beats single check |
| Ablation-of-ours | KAPPA without hash anchor (perceptual only) | Isolates contribution of exact-identity anchor |
| Ablation-of-ours | KAPPA with `G={asset_identity, mechanics_action_consistency, scene_composition}` | Tests whether declaring additional couplings changes the certificate gap |
| Calibration | 200 held-out reference pairs per asset class for `tau[class]` (95th percentile of `drift_t`) | Pre-registered tau protocol |

### Why this setup validates the claim

The central claim is that integrated-game validity is not captured by stage predicates alone because identity drift can occur silently during refinement, and that a kernel-preservation invariant checked at every iteration detects this, with the certificate reported as closure under a declared coupling set `G` rather than as an asserted equivalence. The stage-conjunction baseline directly tests the sub-claim that conjoining existing stage scores is insufficient: if it matches KAPPA's certificate pass rate, the kernel adds nothing. The final-iteration perceptual baseline tests whether auditing only the endpoint misses drift that cancels or is masked, isolating the value of per-iteration evaluation. The endpoint exact-hash baseline tests whether a single strict check is too brittle or too permissive relative to the trace-based tolerance. The perceptual-only ablation isolates the exact-hash anchor's contribution from the tolerance mechanism. The `G`-expanded ablation tests whether declaring additional couplings (mechanics/action consistency, scene composition) changes the certificate gap, and the per-coupling gap `gap_g` measures how much of the stage-conjunction gap each declared coupling explains, bounding the equivalence claim empirically rather than asserting it. The closure-certificate pass rate is the right metric because the claim is about a boolean closure verdict, not a continuous similarity score; a metric that averaged drift would not be able to express the conjunction the method asserts. The tau calibration is pre-registered (200 held-out pairs per class, 95th percentile) so the calibration cost and its effect on conclusions are bounded and reproducible. Together these form a falsifiable test: the predicted pattern is a gap concentrated on cases with refinement-induced drift, with parity elsewhere, and a per-coupling gap report that attributes the stage-conjunction gap to the declared couplings.

### Expected outcome and causal chain

**vs. Stage-conjunction only (no kernel)** — On a case where an asset's reference descriptor is subtly altered across several playtest refinements while each stage predicate still passes, the baseline issues a pass because it never inspects cross-iteration identity. Our method instead records a per-iteration drift and hash check against the declared kernel, so the violation surfaces as a failed invariant even though stage scores are unchanged. We expect a noticeable certificate gap on drift-heavy cases and parity on cases with no meaningful refinement edits.

**vs. Final-iteration perceptual similarity** — On a case where an early refinement introduces a large drift that a later edit partially compensates, the baseline sees only a small endpoint distance and accepts the game, because drift cancellation is invisible to an endpoint check. Our method evaluates the invariant at every iteration, so the intermediate violation is retained and the certificate fails. We expect the gap to concentrate on cases whose refinement traces contain non-monotone edits, with parity on monotone traces.

**vs. Endpoint exact-hash match** — On a case where a legitimate stylistic recolor yields a different canonical hash but identical gameplay role, the baseline rejects a valid game, because a strict hash without tolerance conflates any byte change with identity loss. Our method admits the change when perceptual drift stays under the calibrated per-class threshold while still requiring the hash anchor elsewhere. We expect the baseline to show false rejections on style-variation subsets and KAPPA to recover those while matching on true drift cases.

**vs. KAPPA with `G={asset_identity, mechanics_action_consistency, scene_composition}`** — On a case where asset identity is preserved but the playtest trace's action-transition statistics diverge from the construction artifact's, the default `G={asset_identity}` certificate passes while the expanded-`G` certificate fails. We expect the per-coupling gap report to show that `mechanics_action_consistency` and `scene_composition` explain a non-zero fraction of the stage-conjunction gap, bounding the equivalence claim.

### What would falsify this idea

If KAPPA's certificate gains over stage-conjunction are uniform across all case subsets rather than concentrated on cases with refinement-induced identity drift, then the kernel is not detecting the predicted failure mode and the central claim is wrong. Likewise, if the perceptual-only ablation matches KAPPA everywhere, the exact-hash anchor contributes nothing and the closure argument collapses to a learned-similarity check. If the per-coupling gap report shows that undeclared couplings explain most of the stage-conjunction gap, then the default `G={asset_identity}` certificate is not a useful bound on integrated-game validity.

## References

1. 3AGameFactory-GameBench: A Benchmark for Evaluating LLMs' Real-World Game Development Capabilities
