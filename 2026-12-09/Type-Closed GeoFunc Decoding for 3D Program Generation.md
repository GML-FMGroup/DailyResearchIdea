# Type-Closed GeoFunc Decoding for 3D Program Generation

## Motivation

Existing image-to-program 3D shape generators, such as Code Any Shape (Code-Any-Shape), emit flat GeoFunc token sequences whose compositional well-formedness is guaranteed only by the coverage of the CAS-600K corpus; nothing in the decoder enforces that arbitrary nesting of parametric operations yields a closed geometric composition, and articulation hierarchies have no representation at all. The root cause is structural: a flat program grammar without a type discipline cannot distinguish a solid from a surface from an articulated part, so composition rules are implicit in data rather than enforced at generation time, leaving well-formedness under nesting unestablished. This limitation recurs across the program-as-shape tree (ArtFormer's tree-of-tokens likewise lacks a compositionality invariant), indicating a meta-level gap in the field's trajectory toward programmatic 3D generation.

## Key Insight

A type discipline over GeoFunc operations, checked incrementally during constrained decoding, makes compositional closure a decidable property of the emitted token sequence rather than an empirical hope pinned on corpus coverage, because each operation's geometry type determines exactly which parent contexts admit it and which sub-compositions it can close.

## Method

**What it is.** We introduce **TyGeo**, a grammar-constrained decoding layer that augments a vision-language model generating GeoFunc programs from a single image. TyGeo takes as input an image and a GeoFunc operation vocabulary annotated with geometry types (Solid, Surface, Part, Articulation), and outputs only token sequences that type-check as closed geometric compositions under arbitrary nesting, including articulation hierarchies.

**Load-bearing assumption (stated explicitly).** TyGeo's closure claim rests on the assumption that the GeoFunc type annotation is *sound*: for every operation, the declared result type equals its geometric semantics (e.g., an op declared `Solid` produces a closed, manifold solid on all admissible inputs). This assumption is not guaranteed by the type system; it is an empirical property of the hand-annotated vocabulary. We therefore (i) audit the annotation against execution outcomes and report the annotation error rate, and (ii) make the Phase-3 verifier check *evaluated* geometric closure (manifoldness, watertightness, acyclicity of the evaluated joint graph) rather than declared-type equality alone. If the audit reveals mislabeled ops, the mask enforces syntactic type-correctness while geometric closure is measured empirically; the headline claim is then demoted accordingly.

**How it works.** TyGeo runs in three phases inside the VLM's autoregressive loop.

```pseudocode
# Phase 1: type annotation (offline, once)
for op in GeoFunc_vocabulary:            # ~N operations
    type_of[op] = (arg_types, result_type)   # e.g., extrude: (Surface, Real) -> Solid
    composition_rule[op] = admissible_parent_types(result_type)
# Annotation audit: for each op, execute on 32 sampled argument geometries
# from CAS-600K; record fraction where evaluated closure matches declared type.
# Ops with mismatch rate > 5% are flagged and re-annotated or excluded.

# Phase 2: constrained decoding (per image, per token)
stack = [Goal(Solid)]                    # goal type from task spec
while stack not empty:
    ctx = stack.top()
    logits = VLM(prefix_tokens, image)    # standard next-token logits
    mask = { op : type_of[op].result_type == ctx.expected_type
             and composition_rule[op] admits ctx.parent_type }
    p = softmax(logits + log(mask))       # zero out ill-typed ops
    tok = sample(p)                       # or argmax at eval
    stack.push(arg_types of tok)          # push expected arg types
    if tok is a leaf: stack.pop_until_nonleaf()

# Phase 3: closure verifier (at each completed sub-composition)
for subtree in completed_subtrees:
    assert type_of(subtree) == subtree.expected_type
    assert all_children_types_match(subtree)
    # Evaluated geometric closure check (execution-grounded):
    geom = execute(subtree)               # run GeoFunc interpreter
    assert is_manifold(geom) and is_watertight(geom)
    if subtree is Articulation: assert hierarchy_is_acyclic_and_rooted(geom.joint_graph)
```

Hyperparameters: mask temperature τ=1.0 at training, τ=0.7 at inference; maximum nesting depth D=12; articulation depth cap A=4. Prototype milestone: D≤6, A≤2 on a 10K subset of CAS-Bench with a single open VLM backbone (e.g., LLaVA-1.5-7B), with the tokenizer-to-stack synchronization protocol unit-tested (100% token-stack alignment on 1K held-out programs) before scaling to D=12, A=4.

**Why this design.** We chose a hard type mask over a soft penalty because a soft penalty still admits ill-typed sequences with nonzero probability, which defeats the closure claim; the cost is that early decoding can be over-constrained when the VLM's preferred op is ill-typed, so we accept a small loss in likelihood on CAS-600K. We chose incremental stack-based type checking over a post-hoc verifier because a post-hoc verifier can only reject, not steer, and rejection sampling over a flat decoder (the approach implicit in Code-Any-Shape's single forward pass) would require many resamples for deeply nested programs; the cost is that the stack must be maintained in lockstep with the VLM's tokenizer, adding engineering coupling. We chose geometry types (Solid/Surface/Part/Articulation) over a single 'shape' type because articulation hierarchies require a distinct Part type to enforce acyclicity and rootedness; the cost is a coarser type lattice than full dependent types, so some ill-formed programs (e.g., a Solid composed with a Surface at a joint) remain expressible if the programmer mislabels. A domain expert would not describe TyGeo as a variant of Code-Any-Shape because Code-Any-Shape's mechanism is a flat autoregressive decoder trained with execution-grounded rewards, whereas TyGeo's load-bearing mechanism is a type-indexed masking scheme whose correctness is independent of the training signal.

**Why it measures what we claim.** The type-mask coverage — the fraction of decoding steps at which the mask is non-empty — measures **compositional closure** because the named assumption is that the GeoFunc type annotation is sound (every well-typed program denotes a closed geometric composition); this assumption fails when an operation's declared result type does not match its geometric semantics (e.g., a 'loft' declared Solid but producing an open surface), in which case the mask reflects a syntactic type discipline rather than geometric closure. The articulation acyclicity check measures **hierarchy well-formedness** because the assumption is that the Part type is assigned exactly to sub-components that participate in kinematic joints; this fails when a Part is used for a static sub-component, in which case the check reflects a conservative over-approximation of articulation structure. The verifier pass rate measures **end-to-end well-formedness** because the assumption is that the VLM's image conditioning is sufficient to determine the goal type at the root; this fails for ambiguous or occluded inputs, in which case the pass rate reflects the goal-type prior rather than image fidelity. The evaluated geometric closure check (manifoldness/watertightness) measures **geometric validity** because the assumption is that the GeoFunc execution engine correctly reports manifoldness; this fails when the engine's tolerance settings misclassify near-degenerate geometry, in which case the check reflects engine tolerance rather than true closure.

## Contribution

['(1) TyGeo, a type-indexed grammar-constrained decoding layer over GeoFunc that enforces compositional closure and articulation-hierarchy well-formedness at generation time, independent of training-corpus coverage.', '(2) A design principle: geometry-typed operation vocabularies with incremental stack-based type checking make programmatic 3D shape generation robust to out-of-distribution nesting depth, because closure becomes a decoding invariant rather than a data property.', '(3) A typed GeoFunc annotation schema covering Solid, Surface, Part, and Articulation types, with composition rules that admit arbitrary nesting up to depth D=12 and articulation depth A=4.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | CAS-600K / CAS-Bench | Same image-3D-code corpus as Code-Any-Shape for fair comparison |
| Primary metric | Verifier pass rate on nested programs (declared-type + evaluated closure) | Directly measures compositional closure, the claimed mechanism |
| Secondary metric | Depth-stratified pass-rate gap (bins: depth 1-2, 3-4, 5-6, 7-8, 9-12) | Tests concentration prediction directly |
| Secondary metric | Annotation error rate (audit of 32 executions per op) | Grounds the soundness assumption empirically |
| Secondary metric | Downstream watertight mesh export rate | Ties significance to industry-relevant outcome |
| Baseline | Code-Any-Shape (flat decoder) | Tests whether type mask beats unconstrained autoregression |
| Baseline | Rejection sampling over Code-Any-Shape | Tests whether steering beats post-hoc rejection at depth |
| Baseline | Soft type-penalty decoder | Tests whether hard mask is load-bearing versus soft bias |
| Baseline | Generic CFG-constrained decoder (no geometry types) | Tests whether geometry-specific type discipline adds value beyond grammar masking |
| Ablation-of-ours | TyGeo without articulation acyclicity check | Isolates contribution of hierarchy well-formedness enforcement |
| Ablation-of-ours | TyGeo with declared-type verifier only (no evaluated closure) | Isolates contribution of execution-grounded closure check |

### Why this setup validates the claim

The central claim is that a hard, type-indexed decoding mask produces closed geometric compositions that a flat decoder cannot reliably reach. CAS-Bench is the right testbed because it contains naturally nested GeoFunc programs spanning the same five domains as Code-Any-Shape, so any gap cannot be attributed to distribution shift. Code-Any-Shape is the essential baseline: it isolates the decoding mechanism while holding data and VLM backbone fixed, so a gain is attributable to masking rather than training signal. Rejection sampling tests the specific sub-claim that steering beats post-hoc filtering as nesting depth grows; if rejection sampling matches TyGeo, the incremental-stack argument is wrong. The soft-penalty baseline tests whether hardness matters or merely type awareness. The generic CFG-constrained decoder tests whether the geometry-specific type lattice adds value beyond off-the-shelf grammar masking; if it matches TyGeo, the type discipline is not load-bearing. The ablation removes the articulation check, so if acyclicity violations persist at the same rate, that check is decorative. The second ablation removes the evaluated closure check, so if pass rates are unchanged, the execution-grounded verifier is not needed. Verifier pass rate is the right primary metric because it directly operationalizes closure, whereas geometric accuracy could improve for reasons unrelated to type discipline. The annotation audit and depth-stratified gap analysis directly test the load-bearing soundness assumption and the concentration prediction.

### Expected outcome and causal chain

**vs. Code-Any-Shape (flat decoder)** — On a case requiring a Solid composed from a Surface via extrude inside a Part joint, the baseline emits a plausible-looking but ill-typed token sequence because its flat decoder has no state tracking expected argument types, so it can terminate a sub-composition early or splice a Surface where a Solid is required. Our method instead masks every step to ops whose result type matches the stack's expected type, so ill-typed continuations are impossible by construction. We expect a large verifier pass-rate gap concentrated on programs with nesting depth above roughly four, with near-parity on shallow single-op programs. Depth-stratified analysis will show the gap widening from depth 1-2 (≤5 points) to depth 9-12 (≥25 points).

**vs. Rejection sampling over Code-Any-Shape** — On a deeply nested program where the correct continuation has low flat-decoder probability, rejection sampling must resample many times and, under a fixed budget (e.g., 100 samples), returns either a truncated or ill-typed program because its acceptance region shrinks exponentially with depth. Our method instead restricts the sample space at each step, so the first sample is already type-consistent. We expect rejection sampling to close part of the gap at shallow depth but to fall sharply behind TyGeo as articulation depth approaches the cap, producing a widening gap rather than a uniform offset.

**vs. Soft type-penalty decoder** — On a case where an ill-typed op is strongly favored by the VLM prior, the soft penalty assigns it nonzero probability and occasionally samples it, yielding a program that fails the closure verifier because the penalty biases but does not eliminate. Our method instead zeroes the ill-typed logits outright, so the offending token has probability exactly zero. We expect the soft baseline to show a small residual verifier failure rate that persists regardless of depth, while TyGeo's failure rate stays near the floor set by type-annotation soundness (measured by the audit).

**vs. Generic CFG-constrained decoder** — A CFG-constrained decoder enforces syntactic well-formedness but has no geometry types, so it can emit a Surface where a Solid is required as long as the grammar admits it. We expect TyGeo to outperform the CFG baseline on the evaluated closure metric, with the gap concentrated on programs requiring type-directed composition (e.g., extrude of a closed profile). If the CFG baseline matches TyGeo, the geometry-specific type lattice is not load-bearing.

### What would falsify this idea

If TyGeo's verifier pass-rate gain over the flat decoder is uniform across nesting-depth and articulation-depth subsets rather than concentrated on deep, nested programs where the type mask is predicted to bite, then the masking mechanism is not what produces the improvement and the central claim fails. A second falsifier: if the soft-penalty baseline or the generic CFG-constrained decoder matches TyGeo's pass rate, hardness or geometry-specific typing is not load-bearing and the design rationale collapses. A third falsifier: if the annotation audit reveals an error rate above 5% for more than 10% of operations, the soundness assumption is violated and the closure claim must be demoted to syntactic type-correctness.

## References

1. Code Any Shape: Feedforward 3D Program Generation from a Single Image
