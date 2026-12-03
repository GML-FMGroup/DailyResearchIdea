# Compositional Generalization for 4D Dynamic-Property VQA via Factorized Primitive Operators

## Motivation

Existing 4D VQA benchmarks and models evaluate dynamic-property reasoning only on within-distribution question forms: DynSuperCLEVR (E5) generates factual, predictive, and counterfactual questions over a fixed set of physical concepts (velocity, acceleration, collisions), and NS-4DPhysics (E2) answers them with a monolithic neural-symbolic pipeline, while Quartet4D (E3) improves 4D QA by aligning trajectory perspective to the question but reports only aggregate gains on DSI-Bench and VLM4D. None of these protocols holds out novel object-interaction compositions or concept combinations, so a model can score well by memorizing surface co-occurrences of concepts rather than by composing reusable 4D physical primitives. The root cause is structural: the evaluation and the reasoning operator are both entangled — the benchmark does not separate concept-level from composition-level competence, and the model has no factorized state on which compositional generalization could even be measured.

## Key Insight

If 4D dynamic-property questions are answered by a factorized operator whose per-primitive outputs are individually supervised and whose composition is a fixed symbolic program over estimated 4D world states, then held-out concept-combination accuracy is a direct readout of primitive reuse rather than of surface co-occurrence, because the composition surface is disjoint from the primitive-learning surface by construction.

## Method

**What it is.** We introduce **CPO-4D** (Compositional Primitive Operator for 4D VQA), a question-answering system that takes a monocular video and a compositional 4D question, estimates a 4D world state, evaluates a small library of physically grounded primitives (velocity, acceleration, collision, contact, occlusion, support) on that state, and answers by executing a symbolic program that composes those primitive outputs. We pair it with **CG-4D**, a compositional-generalization benchmark and evaluation protocol that holds out concept combinations and object-interaction compositions.

**How it works.**

```pseudocode
# Inputs: video V (T frames), question q (text), held-out split spec S
# Outputs: answer a, primitive trace tau

1.  Parse q into a program skeleton P = (primitive nodes p_1..p_k, composition edges, target object ids, temporal window [t0,t1])
       via a grammar-constrained semantic parser (fixed grammar of 6 primitives + boolean/arithmetic/temporal combinators)

2.  4D world-state estimation:
       for each frame t in [t0,t1]:
           objects, tracks, 3D boxes = detector+tracker (open-vocabulary, frozen)
           depth, camera pose = monocular geometry module (frozen)
       fit per-object 4D state s_i(t) = (position, velocity, acceleration, extent) by
           a physics-prior smoother (constant-acceleration Kalman, process noise sigma_a=0.5 m/s^2)
       collision events = pairwise contact test on swept 3D boxes with margin epsilon=2 cm

3.  Primitive evaluation (each primitive is a deterministic function of the 4D state):
       tau[p] = f_p( {s_i(t)}, events )   for each primitive node p in P
       # f_velocity, f_acceleration, f_collision, f_contact, f_occlusion, f_support

4.  Composition execution:
       a = EXEC(P, tau)   # boolean/arithmetic/temporal combinators; deterministic

5.  Training signal (only on training split of CG-4D):
       per-primitive supervision on tau[p] with held-out-combination masking:
           loss = sum_p 1[(p,context) in TRAIN_COMBOS] * L_p(tau[p], tau*[p])
       # the parser and the 4D estimator are trained; the executor is fixed

6.  Diagnostic conditions (evaluation only, no training change):
       (a) Oracle-state condition: replace estimated s_i(t) with simulator ground-truth
           positions/velocities/accelerations before step 3, recompute tau and a.
       (b) Matched-marginal split check: verify that HELD-OUT_COMBOS and TRAIN_COMBOS
           have identical object-category and interaction-type marginals (chi-square p>0.05).
       (c) Primitive-error correlation diagnostic: for each held-out combination, record
           the 6x6 binary error-indicator covariance matrix across test examples and report
           the mean off-diagonal correlation.
```

CG-4D split construction: from the DynSuperCLEVR-style generator (E5) we enumerate (concept, object-interaction-type, temporal-window) triples and partition into TRAIN_COMBOS and HELD-OUT_COMBOS such that every primitive appears in training but every *combination* of ≥2 primitives with a given interaction type appears only at test time. The protocol reports (i) overall accuracy, (ii) per-primitive accuracy, (iii) composition-gap = train-combo accuracy − held-out-combo accuracy, and (iv) a *primitive-reuse* score = held-out-combo accuracy conditioned on all constituent primitives being individually correct. The load-bearing assumption is stated explicitly: **the held-out-combination split is disjoint at the composition level while every constituent primitive remains in-distribution, so any train-vs-held-out accuracy gap is attributable solely to composition rather than to perception/estimator distribution shift or correlated primitive errors.** This assumption is tested, not presumed, by the three diagnostic conditions in step 6: (a) the oracle-state condition measures composition-gap with estimator bias removed; (b) the matched-marginal check confirms object-category and interaction-type distributions are equal across splits; (c) the primitive-error correlation diagnostic reports whether f_collision errors co-vary with f_velocity errors through the shared Kalman state, and the primitive-reuse score is additionally reported stratified by the joint-correct vs. marginal-correct decomposition so correlated-error inflation is visible.

**Why this design.** We chose a fixed grammar-constrained parser over a free-form LLM program generator because the held-out-combination split is only meaningful if the composition surface is enumerable and disjoint from training; accepting the cost that the system cannot answer questions outside the six-primitive grammar. We chose a physics-prior Kalman smoother over a learned video-to-4D regressor because the primitive functions f_p must be deterministic and auditable for the composition-gap metric to attribute errors to composition rather than to estimator stochasticity, accepting the cost that fast non-constant-acceleration motion is mis-modeled. We chose per-primitive supervision with combination masking over end-to-end answer supervision because end-to-end training would let the model shortcut through surface co-occurrence — exactly the failure the benchmark is designed to detect — accepting the cost that primitive labels must be generated by the simulator. A domain expert would not describe CPO-4D as a variant of NS-4DPhysics (E2), because NS-4DPhysics supervises and evaluates the full question end-to-end through a single neural-symbolic pipeline with no held-out-combination split and no per-primitive reuse metric; CPO-4D's load-bearing property is the *disjointness* between the primitive-learning surface and the composition-evaluation surface, which NS-4DPhysics does not construct.

**Why it measures what we claim.** The composition-gap (train-combo accuracy minus held-out-combo accuracy) measures *compositional generalization* because the held-out combinations share every constituent primitive with training while differing in their joint occurrence, so any gap must come from composition rather than from primitive novelty; this assumption fails when the held-out combinations also introduce unseen object categories or interaction types, in which case the gap reflects distribution shift in perception rather than in composition — the matched-marginal check in step 6(b) tests exactly this. The primitive-reuse score measures *primitive reuse* because conditioning on constituent-primitive correctness removes primitive error from the numerator, so the residual is attributable to the composition operator; this assumption fails when primitive errors are correlated across a combination (e.g., a collision primitive that is wrong precisely when the velocity primitive is wrong), in which case the score reflects correlated error rather than composition failure — the primitive-error correlation diagnostic in step 6(c) and the joint-correct vs. marginal-correct stratification test exactly this. Per-primitive accuracy measures *primitive competence* because each f_p is a deterministic function of the estimated 4D state and its label is simulator-generated; this assumption fails when the 4D estimator's errors are systematic per-object, in which case per-primitive accuracy reflects estimator bias rather than the model's primitive knowledge — the oracle-state condition in step 6(a) tests exactly this.

## Contribution

(1) CG-4D, a compositional 4D VQA benchmark and evaluation protocol that partitions (concept, interaction-type, temporal-window) triples into disjoint train/held-out combination splits and reports composition-gap and primitive-reuse scores. (2) CPO-4D, a factorized primitive operator that answers 4D questions by executing a grammar-constrained symbolic program over a physics-prior-estimated 4D world state, with per-primitive supervision under combination masking. (3) A design principle: separating the primitive-learning surface from the composition-evaluation surface is necessary for any 4D VQA score to be interpretable as compositional generalization rather than surface co-occurrence.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | CG-4D (DynSuperCLEVR-style generator) | Held-out primitive combinations isolate composition from primitive novelty. |
| Primary metric | Composition-gap (train-combo minus held-out-combo accuracy) | Directly quantifies generalization to unseen combinations. |
| Secondary metric | Primitive-reuse score (held-out accuracy | all constituent primitives correct) | Isolates composition-operator failure from primitive error. |
| Diagnostic metric | Oracle-state composition-gap (simulator ground-truth 4D states) | Removes estimator bias from the gap measurement. |
| Diagnostic metric | Primitive-error correlation matrix (6x6, per held-out combo) | Tests independence assumption behind primitive-reuse score. |
| Baseline | NS-4DPhysics | Neural-symbolic 4D QA without held-out-combination split. |
| Baseline | Quartet4D-style trajectory MLLM | Question-aligned trajectory evidence, end-to-end answer supervision. |
| Baseline | End-to-end VLM (no primitive decomposition) | Tests whether symbolic primitive structure is necessary. |
| Ablation-of-ours | CPO-4D w/o combination masking (end-to-end answer loss) | Tests whether disjoint primitive/composition surfaces drive the gain. |
| Ablation-of-ours | CPO-4D with oracle 4D states | Tests whether gap survives without estimator bias. |

### Why this setup validates the claim

The central claim is that a disjoint primitive-learning surface plus a composition-evaluation surface yields measurable compositional generalization on 4D questions. CG-4D is the right dataset because its generator lets us hold out every ≥2-primitive combination with a given interaction type while keeping every individual primitive in training, so held-out-combo errors cannot be attributed to unseen primitives. The composition-gap metric is the right detector because it differences two accuracies that share primitives but differ in joint occurrence; a method that merely memorizes surface co-occurrence will show a large gap, while one that composes primitives will not. NS-4DPhysics tests whether the held-out-combination construction itself matters: it supervises answers end-to-end and has no disjointness, so if our gain is real it should appear as a gap difference, not a uniform accuracy shift. The Quartet4D-style baseline tests whether question-aligned trajectory evidence alone closes the gap; if it does, our primitive decomposition is redundant. The no-decomposition VLM baseline tests whether symbolic primitive structure is load-bearing at all. The combination-masking ablation is the decisive control: it keeps our estimator, parser, and grammar but trains end-to-end, so any collapse of the composition-gap under this ablation attributes the effect to the disjointness design rather than to the 4D estimator or grammar. The oracle-state ablation and the primitive-error correlation diagnostic are the controls for the load-bearing assumption: if the composition-gap survives on oracle states and the correlation matrix shows low off-diagonal error covariance, the gap is attributable to composition rather than to estimator bias or correlated primitive errors; if the gap vanishes on oracle states or the correlation matrix shows high off-diagonal covariance, the attribution fails and the contribution reduces to a benchmark-construction exercise.

### Expected outcome and causal chain

**vs. NS-4DPhysics** — On a case where a held-out combination pairs collision with a future-prediction query over a fast-moving object, NS-4DPhysics produces the wrong answer because it supervises the full question end-to-end and can shortcut through surface co-occurrence of "collision" tokens with the wrong temporal window. Our method instead evaluates the collision primitive on the estimated 4D state and executes the temporal combinator deterministically, so the held-out combination is answered by composing correct primitives. We expect a noticeable composition-gap for NS-4DPhysics but near-zero gap for CPO-4D, with parity on single-primitive questions. Under the oracle-state condition, we expect CPO-4D's gap to remain near-zero while NS-4DPhysics's gap persists, confirming the gap is not an estimator artifact.

**vs. Quartet4D-style trajectory MLLM** — On a case where the question asks about support relations under occlusion while the target moves, the trajectory MLLM produces a plausible but wrong answer because question-aligned trajectories encode motion evidence but no explicit contact/support primitive, so the composition of occlusion and support is answered by pattern matching. Our method instead computes occlusion and support primitives from the 4D state and composes them symbolically, so the held-out occlusion-support combination is answered from auditable primitive outputs. We expect the trajectory baseline to show a large gap concentrated on multi-primitive held-out combinations, while CPO-4D shows a small gap and high primitive-reuse score. The primitive-error correlation matrix for CPO-4D is expected to show low off-diagonal covariance (<0.2 mean absolute correlation) on held-out combinations, supporting the independence assumption behind the reuse score.

**vs. End-to-end VLM (no primitive decomposition)** — On a case where a held-out combination requires chaining velocity, contact, and a counterfactual temporal query, the end-to-end VLM produces an answer driven by co-occurrence statistics because it has no explicit intermediate representation to compose. Our method instead executes the program over primitive traces, so the composition is computed rather than inferred. We expect the end-to-end VLM to be near chance on held-out multi-primitive combinations but comparable on single-primitive ones, producing a large composition-gap that our method does not exhibit. The matched-marginal check is expected to confirm equal object-category and interaction-type distributions across splits (chi-square p>0.05), ruling out distribution shift as the source of the gap.

### What would falsify this idea

If CPO-4D's composition-gap is statistically indistinguishable from the end-to-end VLM baseline's gap, or if the combination-masking ablation leaves the gap unchanged, then the disjoint primitive/composition surface is not doing the work and the central claim is wrong. Likewise, if the primitive-reuse score is low precisely on combinations where constituent primitives are individually correct, or if the oracle-state condition eliminates CPO-4D's gap advantage, or if the primitive-error correlation matrix shows high off-diagonal covariance, the residual is composition failure or correlated error we cannot explain, which would falsify the attribution.

## References

1. Seeing Motion from the Right Perspective: Improving MLLMs with Question-Aligned Relative Trajectories for 4D Understanding
