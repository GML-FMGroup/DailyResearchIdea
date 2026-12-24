# Counterfactual Dimension Attribution for Embodied Generalization Failures

## Motivation

EmbodiGrade decomposes embodied generalization into 10 controlled dimensions and reports task-level success, safety, execution-quality, latency, and IWDE scores across few-shot, zero-shot, and ICL tracks, but those aggregates cannot identify which controlled dimension or underlying competency caused a failure. The same structural gap recurs in VLABench, Video Prediction Policy, and LAOF: outcome-level reporting over a curated task taxonomy cannot separate language grounding, spatial reasoning, and long-horizon planning mechanisms when multiple dimensions co-vary within one task. A per-failure attribution protocol is needed that turns each EmbodiGrade task into a controlled intervention surface rather than a single scalar outcome.

## Key Insight

A failure is attributable to a controlled dimension only when a minimal, independently verified counterfactual edit changes that dimension while holding the other nine fixed and flips the same execution trace from failure to success, making attribution an invariant of controlled intervention rather than a post-hoc correlation.

## Method

## CDA-Embodi (Counterfactual Dimension Attribution for EmbodiGrade)

**What it is.** CDA-Embodi takes an EmbodiGrade task instance, a policy's execution trace, and the benchmark's 10 controlled-dimension specification, and outputs a per-failure attribution vector over the 10 dimensions plus a competency-level decomposition into language grounding, spatial reasoning, and long-horizon planning. Its inputs are the original task program, the recorded trace (actions, observations, subgoal completions, safety events), and a bank of dimension-specific counterfactual task variants; its outputs are a minimal flip set, per-dimension causal necessity scores, and a competency attribution with trace-localized failure spans.

**Load-bearing assumption (stated explicitly).** CDA-Embodi assumes that EmbodiGrade's 10 controlled dimensions are independently manipulable at the edit level: a counterfactual task edit can change exactly one dimension while holding the other nine fixed, and the resulting success flip is therefore attributable to that dimension alone. This is an empirical assumption, not a construction-time guarantee — the benchmark's 10 dimensions are design axes realized through shared physical scene state, so edits can couple (a paraphrase changes the action distribution and hence contact geometry and safety events; a pose perturbation changes reachability and horizon length). We therefore do not assert independence; we measure it per task via an empirical cross-dimension response matrix and restrict reported attribution to tasks whose measured off-diagonal coupling falls below a stated threshold, reporting the rejected fraction as a coverage number.

**How it works.**

```pseudocode
INPUT: task T with dimension spec D = {d1..d10}, policy pi, trace tau = pi(T)
OUTPUT: attribution A[1..10], competency map C, failure spans S,
        coupling matrix K, coverage flag

1. TRACE INSTRUMENTATION
   for each timestep t in tau:
       record (action a_t, observation o_t, subgoal state g_t,
               safety flag s_t, contact/pose delta, language-grounding probe score)
   segment tau into subgoal spans using g_t transitions
   # language-grounding probe score: cosine similarity between the
   # instruction embedding and the policy's attended object/region embedding
   # at timestep t (computed from the policy's existing attention weights;
   # no new model is trained)

2. DIMENSION-VARIANT GENERATION
   for each d in D:
       V_d = generate_counterfactual_variants(T, d, k=3)
       # each variant edits ONLY d (e.g., paraphrase instruction for
       # language grounding; perturb object pose for spatial; extend
       # horizon for planning); other 9 dimensions held fixed by
       # construction and verified by a dimension-isolation checker
       # k=3 variants per dimension are drawn from the task's existing
       # parameter ranges: for each dimension, sample 3 values uniformly
       # from the benchmark's declared parameter interval for that axis
       # (e.g., 3 paraphrase templates; 3 pose offsets of magnitude
       # 0.05/0.10/0.15 m; 3 horizon extensions of +1/+2/+3 subgoals),
       # rejecting any variant whose edit script touches a second field
       assert dimension_isolation_check(T, V_d, d) == PASS
       # dimension_isolation_check is a script-level invariance test:
       # (i) diff the variant's task program against T and assert exactly
       # one dimension field changed; (ii) assert all other 9 dimension
       # fields are byte-identical; (iii) assert the scene's physical
       # state hash differs only in the fields owned by d. It certifies
       # edit-script isolation, NOT physical independence — physical
       # coupling is measured in step 3b.

3. COUNTERFACTUAL EXECUTION
   for each d, each v in V_d:
       tau_v = pi(v)
       flip_d(v) = (success(tau) == FAIL) and (success(tau_v) == SUCCESS)
       necessity_d = mean_v flip_d(v)

3b. EMPIRICAL COUPLING MEASUREMENT (cross-dimension response matrix)
   for each d, each v in V_d:
       for each d' != d:
           # measure whether editing d also moved d' in the executed trace
           # by comparing d'-owned trace statistics between tau and tau_v
           # (e.g., for spatial: mean contact/pose delta; for language:
           # probe-score drop; for planning: subgoal-span count)
           K[d, d'] = mean_v |stat_{d'}(tau_v) - stat_{d'}(tau)|
               / (|stat_{d'}(tau)| + eps)
   coupling(T) = max_{d != d'} K[d, d']
   # attribution is reported only if coupling(T) <= theta_coupling
   # (theta_coupling = 0.20, i.e. off-diagonal response at most 20% of
   # the diagonal response); otherwise the task is marked REJECTED and
   # counted in the reported coverage fraction

4. MINIMAL FLIP SET
   M = greedy_minimal_subset(D, necessity, tau)
   # iteratively remove dimensions whose removal preserves the flip
   # under re-execution; stop when no single removal preserves it
   # (re-execution uses the same k=3 variants per dimension; a removal
   # preserves the flip if mean_v flip over the remaining set >= 0.5)

5. COMPETENCY ATTRIBUTION
   for each d in M:
       span_d = align_failure_span(tau, tau_v, d)
       # first subgoal span where tau and tau_v diverge in g_t
       C[d] = map_dimension_to_competency(d, span_d)
       # language grounding / spatial reasoning / long-horizon planning

6. SAFETY AND EXECUTION DECOMPOSITION
   for each d in M:
       A[d] = (necessity_d, safety_delta_d, execution_quality_delta_d)
   return A, C, {span_d}, K, coverage_flag
```

**Why this design.** We chose controlled single-dimension counterfactual variants over post-hoc trace classifiers because EmbodiGrade's 10 dimensions are explicitly curated as controlled axes, so isolating one axis is structurally possible rather than a learned independence assumption; the cost is that variant generation must pass a dimension-isolation checker, which rejects some tasks where dimensions cannot be cleanly separated. We chose a greedy minimal flip set over reporting all dimensions with nonzero necessity because co-varying dimensions inflate attribution and obscure the primary cause; the cost is that greedy minimization requires re-execution and can miss interactions among three or more dimensions. We chose subgoal-span alignment over timestep-level saliency because EmbodiGrade tasks are long-horizon and competency attribution is meaningful at subgoal granularity; the cost is that failures occurring within a single subgoal are attributed at coarser resolution. We chose to reuse EmbodiGrade's existing IWDE and safety metrics as delta signals rather than inventing new outcome metrics because the benchmark's IWDE already matches closed-loop rankings with Pearson correlation above 0.90, keeping attribution anchored to validated outcomes; the cost is that IWDE is open-loop and may miss closed-loop safety failures. Unlike retrieval-based nearest-neighbor task matching or post-hoc failure classifiers, CDA-Embodi requires an actual counterfactual execution that flips the trace, so a dimension is never attributed without an intervening task edit that changes the outcome. We chose to measure cross-dimension coupling empirically (step 3b) rather than assert independence at construction time because the benchmark's dimensions are realized through shared physical scene state; the cost is that tasks with coupling above theta_coupling are rejected, reducing coverage, which we report explicitly.

**Why it measures what we claim.** The per-dimension necessity score `necessity_d` measures causal necessity of dimension d for the observed failure because the assumption that a single-dimension edit passing the isolation checker changes only that dimension makes a success flip equivalent to that dimension being necessary; this assumption fails when the policy's failure is an interaction effect between two dimensions that no single edit can flip, in which case the score reflects only single-dimension sufficiency and under-attributes. The minimal flip set `M` measures primary causal attribution because the assumption that greedy removal preserves the flip identifies the smallest sufficient dimension set makes M equivalent to the minimal cause; this assumption fails when dimensions are synergistic and no proper subset flips the outcome, in which case M reflects a minimal sufficient set rather than a unique cause. The subgoal span `span_d` measures competency localization because the assumption that the first subgoal divergence between original and counterfactual traces marks where the edited dimension acted makes span_d equivalent to the failure locus; this assumption fails when the policy diverges early for unrelated reasons, in which case span_d reflects the earliest observable divergence rather than the causal locus. The safety and execution-quality deltas measure whether the failure is a competency deficit rather than a safety violation because the assumption that EmbodiGrade's safety and execution metrics are independent of the dimension edit makes the delta attributable to the dimension; this assumption fails when a dimension edit also changes safety-relevant geometry, in which case the delta conflates competency and safety effects. The coupling matrix `K` measures physical cross-dimension leakage because the assumption that off-diagonal trace-statistic changes between tau and tau_v reflect the edited dimension's effect on other dimensions makes K an empirical independence check; this assumption fails when a trace statistic is noisy or policy-stochastic, in which case K over- or under-estimates coupling and the coverage threshold theta_coupling misclassifies tasks. The equivalence for `necessity_d` additionally assumes that the policy's success is deterministic given the task; this assumption fails under stochastic policies, in which case necessity_d reflects rollout variance rather than causal necessity — we therefore report necessity_d as the mean over k=3 variants and include a sensitivity analysis over multiple rollouts per variant.

## Contribution

['A counterfactual dimension attribution protocol (CDA-Embodi) that instruments EmbodiGrade failures with single-dimension task-variant interventions and trace-localized subgoal spans, producing per-dimension necessity scores and a minimal flip set rather than aggregate task-level outcomes.', 'A competency-level attribution mapping that decomposes each attributed dimension into language grounding, spatial reasoning, or long-horizon planning using the first subgoal divergence between original and counterfactual traces.', "A dimension-isolation checker and variant-generation recipe for EmbodiGrade's 10 controlled dimensions that makes controlled counterfactual editing reproducible across few-shot, zero-shot, and ICL tracks."]

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | EmbodiGrade (Lab + Real, zero-shot and few-shot tracks), scoped to 100 tasks across 3-4 dimensions for the initial evaluation | Provides controlled 10-dimension axes and validated outcome metrics; scoped subset keeps re-execution cost feasible |
| Primary metric | Attribution fidelity: agreement between predicted minimal flip set and ground-truth dimension edits | Directly tests causal attribution, not just task success |
| Secondary metrics | Coverage fraction (tasks passing coupling(T) <= theta_coupling = 0.20), off-diagonal coupling K, safety/execution-quality deltas, IWDE delta | Reports the empirical independence measurement and rejected fraction explicitly |
| Baseline 1 | Post-hoc trace classifier | Tests whether causal execution is needed over correlational attribution |
| Baseline 2 | Retrieval nearest-neighbor task matching | Tests whether single-dimension counterfactual edits beat similarity retrieval |
| Baseline 3 | All-dimension necessity reporting | Tests whether minimal flip sets reduce co-varying attribution inflation |
| Baseline 4 | Random single-dimension edits without isolation checker | Tests whether the isolation checker, not merely running variants, drives validity |
| Ablation-of-ours | CDA-Embodi without isolation checker | Isolates the contribution of dimension isolation to attribution validity |
| Ablation-of-ours | CDA-Embodi without coupling measurement (report all tasks) | Isolates the contribution of the empirical coupling gate to attribution validity |

**Cost note.** Variant generation uses the task's existing parameter ranges (3 values per dimension, k=3), so no new simulator is required; re-execution cost is 3 variants × 10 dimensions × 100 tasks = 3,000 rollouts plus greedy-minimization re-executions (at most 10 per task), estimated at ~0.5 GPU-hours per task on a single A100 for the scoped subset.

### Why this setup validates the claim

The central claim is that a dimension is attributable only when a single-dimension counterfactual edit, verified as isolated, actually flips the execution outcome. EmbodiGrade is the right dataset because its 10 dimensions are curated as controlled axes, so ground-truth single-dimension edits exist and attribution can be scored against them rather than against a proxy. The post-hoc trace classifier tests the sub-claim that correlational trace features are insufficient because they cannot distinguish necessity from co-variation. The retrieval baseline tests whether counterfactual execution adds anything beyond nearest-neighbor task matching. The all-dimension reporting baseline tests whether greedy minimal flip sets actually reduce attribution inflation. The random-edit baseline tests whether the isolation checker is doing real work beyond merely executing variants. The ablation without the isolation checker tests whether the isolation constraint, not merely running variants, drives validity, and the ablation without the coupling gate tests whether the empirical independence measurement is load-bearing. Attribution fidelity is the right primary metric because it directly measures whether the method identifies the dimension whose edit changes the outcome, which is the claim under test; success rate alone would not distinguish causal attribution from lucky task performance. Coverage fraction and the coupling matrix K are reported alongside attribution fidelity so that the load-bearing independence assumption is measured rather than asserted: a method that achieves high fidelity only on the low-coupling subset is distinguishable from one that achieves it on all tasks.

### Expected outcome and causal chain

**vs. Post-hoc trace classifier** — On a case where a long-horizon task fails after a paraphrase instruction and the trace shows both a language-grounding probe drop and a spatial pose anomaly, the classifier produces a diffuse attribution spread across correlated trace features because it learns co-occurrence rather than intervention. Our method instead executes an isolated paraphrase variant and an isolated pose variant, and only the dimension whose edit flips the outcome receives necessity credit, so we expect a noticeable attribution-fidelity gap concentrated on tasks with co-varying trace signals but parity on single-signal tasks.

**vs. Retrieval nearest-neighbor task matching** — On a case where a novel task instance resembles a retrieved task in surface instruction but differs in one controlled dimension such as object pose perturbation, retrieval produces the retrieved task's failure label because similarity does not isolate the causal axis. Our method instead generates and executes a single-dimension variant of the actual instance, so the flip is tied to the edited dimension, and we expect higher attribution fidelity on instances whose nearest neighbor differs in exactly one dimension, with parity where the neighbor is dimensionally identical.

**vs. All-dimension necessity reporting** — On a case where two dimensions co-vary and both show nonzero single-edit necessity, reporting all nonzero dimensions produces an inflated attribution set because it never tests whether a smaller subset preserves the flip. Our method instead greedily removes dimensions under re-execution and stops at the minimal flip set, so we expect smaller attributed sets with equal or better precision on multi-dimension failure cases, and no loss on single-dimension cases.

**vs. Random single-dimension edits without isolation checker** — On a case where a random edit touches a field outside the target dimension, the resulting flip is credited to the wrong dimension because no isolation check rejects the edit. Our method rejects such edits at the script-level invariance test, so we expect higher attribution fidelity on tasks where random edits frequently cross dimension boundaries, with parity where the task's parameter ranges are already disjoint across dimensions.

**Ablation: without coupling measurement** — On a case where a paraphrase edit also changes contact geometry (off-diagonal K above theta_coupling), reporting attribution without the coupling gate credits language grounding for a failure that is partly spatial. Our method marks the task REJECTED and excludes it from the reported attribution, so we expect higher precision on the retained subset and a reported coverage fraction below 1.0, with the rejected fraction concentrated on tasks whose dimensions share physical scene state.

### What would falsify this idea

If the attribution-fidelity gain over the post-hoc classifier is uniform across all EmbodiGrade subsets rather than concentrated on cases with co-varying trace signals and isolated single-dimension edits, then the causal-execution mechanism is not what produces the gain. Likewise, if removing the isolation checker leaves attribution fidelity unchanged, the central claim that verified single-dimension isolation is necessary for valid attribution is wrong; and if the coupling matrix K shows off-diagonal responses above theta_coupling on most tasks, the load-bearing independence assumption is empirically false and the method's coverage collapses.

## References

1. EmbodiGrade: Benchmarking Embodied Generalization from Lab Skills to Real-World Works
2. RoboTwin 2.0: A Scalable Data Generator and Benchmark with Strong Domain Randomization for Robust Bimanual Robotic Manipulation
