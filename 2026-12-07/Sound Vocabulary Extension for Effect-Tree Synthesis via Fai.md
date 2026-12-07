# Sound Vocabulary Extension for Effect-Tree Synthesis via Failure-Driven Subtree Abstraction

## Motivation

Closed-vocabulary program synthesis systems such as Inverse VFX (E3) treat the effect-tree grammar as a fixed set supplied externally: their render-in-the-loop data engine only recombines nodes already present in the tutorial corpus, so the hypothesis class cannot express novel effect recombinations that require primitives absent from that corpus, and the LLM is grammar-constrained to a vocabulary that is structurally incomplete for the specification. This is not a data-scaling failure but a closure failure of the hypothesis class itself — no amount of tutorial recombination yields a tree whose leaves lie outside the fixed node set.

## Key Insight

A candidate primitive is admissible exactly when its abstraction is a conservative extension of the deterministic executor — i.e., every tree that uses the new node compiles and renders identically to the tree obtained by macro-expanding it — so vocabulary growth preserves executable semantics by construction rather than by post-hoc validation.

## Method

**What it is.** SOUND-VX (Sound Vocabulary Extension for VFX trees) takes a specification (text description plus optional reference frames) and a closed-vocabulary effect-tree grammar G0 with deterministic executor E, and returns either a tree in G0 or a tree in an extended grammar G+ whose new nodes were each admitted by a soundness check against E. Its outputs are always executable: every admitted primitive has a macro expansion into G0 nodes that E renders identically.

**How it works.**

```pseudocode
INPUT: spec s, grammar G0, executor E, renderer R, checklist C, LLM M, corpus D
OUTPUT: effect tree t*, possibly over extended grammar G+

PHASE 1 — Attempt closed-vocabulary synthesis
  t0 ~ M(. | s, G0)                      # grammar-constrained decoding
  if R(E(t0)) passes C(s): return t0
  failures F <- {t0} ; G+ <- G0

PHASE 2 — Failure-driven subtree mining
  for i in 1..K_max (=8):
    t_i ~ M(. | s, G+)                   # decode over current extended grammar
    if R(E(t_i)) passes C(s): return t_i
    F <- F ∪ {t_i}
  # collect recurring failing subtrees: subtrees that appear in >= tau (=2)
  # distinct failures AND whose local render diverges from the spec's
  # checklist region they were intended to satisfy
  S <- MineRecurringSubtrees(F, tau)

PHASE 3 — Candidate primitive proposal
  for each recurring subtree pattern p in S (ranked by frequency):
    # abstract p into a parameterized node: free constants become parameters
    cand <- Abstract(p)                  # e.g. (ParticleBurst n color) -> macro
    # require the macro body to be a G0 tree, so expansion is well-defined
    if not Expandable(cand, G0): continue

PHASE 4 — Soundness verification (the gate)
    # conservative-extension check: expansion is a semantic identity on E
    # The load-bearing assumption is that E is a deterministic, state-free total
    # function on G0 trees, so macro-expansion is a well-defined substitution and
    # render-equality is a sufficient condition for semantic identity. This
    # assumption fails when a candidate's expansion depends on engine state not
    # captured in the tree (e.g., frame-order-dependent particle seeding), in
    # which case render-equality reflects only single-frame coincidence.
    # To make the check a proof over the state space rather than a 64-sample
    # coincidence test, we require each candidate's expansion to be expressed as
    # a pure function of an explicit engine-state tuple carried in the tree, and
    # we verify equivalence by exhaustive enumeration over the finite state/RNG
    # domain the executor exposes (or restrict admission to primitives whose
    # expansion is provably state-invariant).
    holdout <- SampleExecutableContexts(G+, n=64)  # random G+ trees with a hole
    ok <- True
    for ctx in holdout:
      t_new <- Fill(ctx, cand)           # tree using the candidate node
      t_exp <- Fill(ctx, Expand(cand))   # same tree with macro expansion
      if E(t_new) != E(t_exp):           # byte-level render equality
        ok <- False; break
    if ok:
      G+ <- G+ ∪ {cand}                  # admit only sound primitives
      # regenerate training corpus for M over G+ via render-in-the-loop
      D <- D ∪ Recombine(G+, tutorials)
      M <- FineTune(M, D)
  return best tree over G+ (or report no sound extension found)
```

Hyperparameters inline: K_max=8 synthesis attempts before mining; tau=2 recurrence threshold; n=64 soundness holdout contexts; expansion depth capped at 3 to keep E calls bounded; max 3 admissions per specification; LoRA refits only (rank=16, α=32, lr=1e-4, 1 epoch over D).

**Why this design.** We chose macro-expansion-based soundness verification over "render the candidate and eyeball the checklist" because the latter conflates a primitive's semantic validity with a particular specification's satisfaction, accepting cost that some genuinely useful primitives whose effect only manifests in rare contexts are rejected; the holdout-context check is the cheaper, sound surrogate. We chose failure-driven mining over an LLM directly proposing new node names because free-form proposal produces nodes with no defined expansion, making soundness unverifiable — accepting the cost that the mined vocabulary is bounded by what the LLM actually emitted in failing trees, which is exactly the regime Inverse VFX (E3) operates in. We chose to regenerate the render-in-the-loop corpus and refit M after each admission rather than keep the original fine-tune, because a grammar-constrained LLM that has never seen the new node cannot use it; the cost is one refit per admitted primitive, which we bound by capping admissions per specification at 3. A domain expert would not describe this as "Inverse VFX plus a novelty module": the load-bearing operation is a conservative-extension check that makes the hypothesis class grow while keeping E a total function on it — a property Inverse VFX's fixed grammar does not have and does not attempt to establish.

**Why it measures what we claim.** The quantity `E(t_new) == E(t_exp)` (byte-equality of renders under the deterministic executor) measures **semantic admissibility of the candidate primitive** because the assumption that E is a deterministic, total function on G0 trees makes macro-expansion a well-defined substitution and render-equality a sufficient condition for the new node to denote the same effect; this assumption fails when a candidate's expansion depends on engine state not captured in the tree (e.g., frame-order-dependent particle seeding), in which case render-equality reflects only single-frame coincidence, not semantic identity — we mitigate by sampling holdout contexts across the seeded RNG states recorded in E. The quantity `MineRecurringSubtrees(F, tau)` measures **structural incompleteness of G0 relative to the specification distribution** because the assumption that recurring failing subtrees concentrate probability mass on missing primitives holds when failures are caused by vocabulary gaps rather than by LLM search error; this assumption fails when the LLM repeatedly emits the same wrong-but-in-vocabulary subtree, in which case the mined pattern is a search artifact and Phase 4 correctly rejects it (no expansion exists). The quantity `Fill(ctx, cand)` over 64 holdout contexts measures **generalization of the candidate beyond the failures that motivated it** because the assumption that contexts drawn uniformly from G+ trees are representative of deployment contexts holds when the specification distribution is broad; this assumption fails for narrow specifications, in which case the check certifies soundness but not usefulness, and the primitive is admitted but may not be selected by M.

**Contribution.** (1) A soundness-preserving vocabulary-extension rule for render-in-the-loop program synthesis, in which candidate effect primitives are admitted only after a conservative-extension check against the deterministic executor over sampled holdout contexts, turning a fixed effect-tree grammar into an open but semantically closed hypothesis class. (2) A failure-driven subtree-abstraction procedure that converts recurring grammar-constrained decoding failures into parameterized macro candidates, providing a concrete mechanism by which the hypothesis class grows in response to specification pressure rather than in response to external vocabulary curation. (3) An empirical design finding on whether sound vocabulary extension improves compositional coverage on VFX-Bench prompts whose specifications lie outside the tutorial corpus, with ablations isolating the soundness gate from the mining step.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | VFX-Bench out-of-tutorial prompts (n=200) | Tests specs beyond fixed-grammar coverage |
| Primary metric | Checklist pass rate on rendered video | Judges executable output, not tree text |
| Secondary metric | Mining precision: fraction of mined subtrees labeled vocabulary-gap (oracle in-vocabulary tree exists) vs. search-artifact | Grounds the 'structural incompleteness' claim |
| Secondary metric | State-sensitivity divergence rate: fraction of admitted primitives whose render diverges under RNG seed perturbation (10 seeds) | Probes the load-bearing assumption |
| Baseline | Inverse VFX fixed-grammar tree model | Tests whether closed vocabulary is the bottleneck |
| Baseline | Coding agent (grammar-unconstrained) | Tests whether soundness gate beats free-form code |
| Baseline | Retrieval over tutorial effect trees | Tests whether recombination suffices without extension |
| Baseline | Anti-unification over failing trees without soundness gate | Isolates the gate from the abstraction step |
| Ablation-of-ours | SOUND-VX minus soundness gate | Isolates the conservative-extension check |
| Ablation-of-ours | SOUND-VX with sampled gate (n=64) vs. exhaustive state enumeration | Tests whether the gate certifies coincidence or equivalence |

### Why this setup validates the claim

The central claim is that sound vocabulary extension raises compositional coverage on specifications the fixed grammar cannot express, and that the soundness gate is what makes this safe rather than merely permissive. VFX-Bench out-of-tutorial prompts are the right dataset because they are precisely where a fixed grammar G0 should fail: the checklist metric only credits renders that actually satisfy the prompt, so a model cannot win by emitting syntactically valid but semantically wrong trees. The Inverse VFX baseline tests the sub-claim that G0 is the binding constraint; if our method beats it only on prompts whose failures mined new primitives, that supports the vocabulary-gap story. The coding-agent baseline tests whether unconstrained code generation, which can invent arbitrary behavior, is beaten by our gated extension, isolating the value of soundness over raw expressivity. The retrieval baseline tests whether extension is needed at all versus recombination of tutorials. The anti-unification baseline tests whether the abstraction step alone (without the gate) suffices, isolating the gate as the novel load-bearing element. The no-gate ablation is the load-bearing control: if removing the gate does not hurt, the soundness check is decorative and the claim collapses. The mining-precision diagnostic labels each mined subtree by checking whether an oracle in-vocabulary tree exists for the failing prompt, so the 'structural incompleteness' claim is empirically grounded rather than assumed. The state-sensitivity probe perturbs RNG seeds and reports divergence rate, directly testing whether byte-level render equality measures semantic identity or single-frame coincidence.

### Expected outcome and causal chain

**vs. Inverse VFX fixed-grammar tree model** — On a prompt requiring a layered effect whose constituent primitives never co-occur in the tutorial corpus, the baseline emits the closest in-vocabulary tree and fails the checklist because its grammar cannot denote the required composition. Our method mines the recurring failing subtree, abstracts it into a parameterized macro, admits it after the holdout render-equality check, and refits M so the new node becomes decodable. We expect a pronounced checklist-pass gap concentrated on prompts whose successful trees contain at least one admitted primitive, with near-parity on prompts solvable in G0.

**vs. Coding agent (grammar-unconstrained)** — On a prompt where the natural code-level implementation silently misuses an engine interface, the baseline produces code that compiles but renders an effect that misses the checklist region, because errors pass silently in a vast API. Our method instead keeps every admitted node tied to a G0 macro expansion verified by byte-level render equality across sampled contexts, so invented behavior cannot enter the vocabulary. We expect the coding agent to occasionally match us on easy prompts but to show a higher rate of silently-wrong renders on checklist regions requiring precise parameterization.

**vs. Retrieval over tutorial effect trees** — On a prompt whose specification is a novel combination with no close tutorial neighbor, the baseline retrieves the nearest tree and fails the region that the combination uniquely demands, because retrieval cannot create structure absent from the corpus. Our method grows G+ in response to the specific failure, so the missing structure becomes expressible and decodable after refit. We expect retrieval to be competitive on in-distribution prompts and to fall behind specifically on out-of-tutorial prompts where mining triggered an admission.

**vs. Anti-unification over failing trees without soundness gate** — On a prompt where the recurring failing subtree is a search artifact (LLM repeatedly emits the same wrong-but-in-vocabulary pattern), the baseline abstracts it into a new node without checking expansion, admitting a primitive with no defined semantics; the resulting tree may pass syntax but fail the checklist or crash the executor. Our method rejects such candidates in Phase 4 because no G0 expansion exists. We expect the anti-unification baseline to show higher variance and lower checklist pass rate on prompts where mining precision is low, isolating the gate as the load-bearing element.

### What would falsify this idea

If SOUND-VX's gain over the fixed-grammar baseline is uniform across in-grammar and out-of-tutorial prompts rather than concentrated where vocabulary gaps were mined and admitted, the extension mechanism is not doing the work and the central claim is wrong. Equally, if the no-gate ablation matches the full method on checklist pass rate, the soundness gate is not load-bearing.

## References

1. Inverse VFX: Recovering Executable Effect Trees from Text and Video
