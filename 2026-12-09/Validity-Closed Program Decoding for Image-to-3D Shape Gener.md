# Validity-Closed Program Decoding for Image-to-3D Shape Generation

## Motivation

Across both program-based and SDF-based 3D shape generators, geometric validity is assumed to emerge from an expressive prior rather than being enforced by the generator: Code Any Shape relies on the VLM prior over GeoFunc plus execution-grounded rewards that score visual-geometric alignment but never check watertightness, self-intersection, or parameter realizability, while ArtFormer similarly delegates validity to an SDF shape prior over decomposed parts. The structural root cause is that the decoding objective and the reward are defined on rendered appearance, so a program that renders plausibly but executes to a non-manifold, self-intersecting, or unrealizable solid receives the same reward as a valid one; validity is thus a property of the execution trace that is never observed by the training signal.

## Key Insight

Geometric validity is a decidable property of the GeoFunc execution trace, so it can be computed exactly at each decoding step and used as a hard feasibility mask and as a dense reward — making valid-solid closure a generator-level invariant rather than a hoped-for byproduct of the language prior.

## Method

**What it is.** VCPD (Validity-Closed Program Decoding) wraps the Code Any Shape image-to-GeoFunc generator with a validity oracle over the *partial execution trace*: at every autoregressive step it executes the prefix program, computes three validity predicates on the resulting intermediate solid, and uses them (i) to mask out next-token continuations whose prefix is validity-dead under a bounded completion search, and (ii) to supply a dense per-step reward for the RL stage.

**Load-bearing assumption (stated explicitly).** The method assumes that validity of a GeoFunc program is *prefix-monotone* and *decidable on the executed partial trace*, so that executing a syntactically complete prefix yields a solid whose watertightness, self-intersection, and realizability predicates are faithful to the final program's topology and non-increasing along any valid continuation. This assumption is structurally false for CSG/boolean languages: a prefix that unions two overlapping primitives is self-intersecting and non-manifold, but a later difference/subtraction token removes the intersection and yields a valid solid. To make the assumption hold operationally, we replace hard prefix masking with a *lookahead-consistent feasibility check*: a token is masked only if the prefix is validity-dead under a bounded completion search over the remaining op slots (beam search of depth D=4 with beam width B_look=4, or a symbolic interval/CSG-validity analysis over the remaining slots when the program is affine). The per-step dense reward is replaced by a terminal validity bonus plus a potential-based shaping term defined on the final executed program, so the reward is invariant to temporary invalid intermediate states. Oracle fidelity is raised from res-128 voxelization to analytic triangle-level intersection and boundary-edge tests on the true executed mesh, with a voxel fallback only for non-manifold inputs that cannot be triangulated.

**How it works.**

```pseudocode
Input: image I, GeoFunc vocabulary V, policy pi_theta, oracle O, beam B=8,
       lookahead depth D=4, lookahead beam B_look=4, mask threshold tau=1
Output: image-aligned, validity-closed GeoFunc program p

1. prefix = []  # token sequence
2. for step t = 1..T_max:
3.     logits = pi_theta(prefix | I)                      # VLM forward pass
4.     for each candidate token v in top-K(logits, K=32):
5.         prefix_v = prefix + [v]
6.         trace_v  = execute(prefix_v)                  # partial GeoFunc execution
7.         if trace_v is not syntactically complete: continue
8.         if not lookahead_feasible(prefix_v, D, B_look): mark v dead  # bounded completion search
9.     sample v ~ softmax(logits_masked)                 # masked decoding
10.    prefix = prefix + [v]
11.    store (prefix, execute(prefix)) for RL update
12. return finalize(prefix)

lookahead_feasible(prefix, D, B_look):
    # returns True if any completion of length <= D yields a validity-passing program
    frontier = [prefix]
    for d = 1..D:
        next_frontier = []
        for p in frontier:
            for v in top-B_look(pi_theta(p | I)):
                p_v = p + [v]
                if p_v is syntactically complete and O(execute(p_v)).validity_score >= tau:
                    return True
                if p_v is not syntactically complete:
                    next_frontier.append(p_v)
        frontier = next_frontier
    return False

Oracle O(trace):
    mesh = triangulate(trace)                                # exact mesh from CSG evaluation
    w = watertightness(mesh)      # Euler characteristic + boundary-edge count == 0 (exact)
    s = 1 - self_intersection_ratio(mesh)                    # exact triangle-triangle overlap volume / total (CGAL)
    r = parameter_realizability(trace)                       # every op arg within declared domain
    return (w, s, r)

RL reward (per rollout):
    R = lambda_align * visual_alignment(render(p), I)
      + lambda_valid * validity_bonus(p)                     # terminal bonus: 1 if all three predicates pass, else 0
      + lambda_shape * potential_shaping(p)                  # potential-based: gamma * Phi(s_T) - Phi(s_0), Phi(s) = O(execute(s)).validity_score
    with lambda_align = 1.0, lambda_valid = 0.5, lambda_shape = 0.2, gamma = 0.99, PPO clip = 0.2
```

**Why this design.** We chose an *exact geometric oracle over the prefix execution trace* rather than a learned validity classifier because the predicates (boundary-edge count, triangle-triangle overlap, argument-domain membership) are decidable on the executed mesh and a learned head would reintroduce the same prior-coverage assumption we are trying to remove, accepting the cost that exact triangle-level intersection is slower than voxelization and requires a robust CSG evaluator. We chose *lookahead-consistent masking during decoding* over post-hoc repair because repair operates after the invalid commitment is already made and cannot recover a valid topology, accepting the cost that the bounded completion search multiplies inference compute by roughly K×D×B_look; this is mitigated by only searching on syntactically complete prefixes and by memoizing sub-trace execution. We chose *terminal validity bonus plus potential-based shaping* over a per-step dense validity reward because per-step validity is not prefix-monotone under CSG, so a per-step signal would penalize temporary invalid intermediate states that are later repaired; the potential-based term preserves reward invariance to such temporary states while still crediting progress toward validity. This is not a variant of VinePPO or process-reward-model step scoring: those estimate *value* from Monte-Carlo rollouts, whereas here the terminal bonus is an *exact decidable predicate on the final executed program* and the shaping term is a potential difference on the same exact predicate, so no value model is trained and no rollout is needed for the reward — the matched prior methods (VinePPO, PRM) cannot produce a hard feasibility mask because they score prefixes by sampled future return, not by a property of the prefix itself.

**Why it measures what we claim.** `watertightness(mesh)` measures *manifold closure* because the assumption that boundary-edge count equals zero is equivalent to the surface being a closed 2-manifold; this assumption fails when the exact triangulation produces degenerate triangles at CSG seams, in which case the metric reflects triangulation artifacts rather than the true program topology. `1 - self_intersection_ratio(mesh)` measures *self-intersection-freeness* because the assumption that triangle-triangle overlap volume is zero is equivalent to the embedded surface being injective; this assumption fails for numerically near-coincident triangles below the CGAL tolerance (1e-9), in which case the metric reflects tolerance-limited intersection rather than true geometric intersection. `parameter_realizability(trace)` measures *program realizability* because the assumption that every op argument lies in its declared domain is equivalent to the program being executable to a finite solid; this assumption fails for programs whose intermediate results overflow the numeric domain despite in-domain arguments, in which case the metric reflects argument-domain membership rather than full numerical realizability. The terminal validity bonus plus potential-based shaping measures *validity closure of the generation trajectory* because the assumption that the potential difference telescopes to the final validity score is equivalent to validity being a terminal property of the executed program; this assumption fails when the shaping term is computed on a prefix that is later repaired, in which case the reward reflects potential differences along a non-monotone path rather than final-program validity.

## Contribution

['A validity-closure wrapper for autoregressive GeoFunc decoding that executes the program prefix at every step and applies exact decidable geometric predicates (watertightness, self-intersection-freeness, parameter realizability) as a hard feasibility mask and as a dense RL reward.', 'A design principle: validity of program-based 3D generators should be enforced as a prefix-closed invariant on the execution trace rather than delegated to the language-model prior or corpus coverage.', 'An execution-trace validity oracle that operates on partial programs, enabling rejection and reward shaping before a full program is generated.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | CAS-600K / CAS-Bench | Image-to-code triples with validity-relevant geometry |
| Primary metric | Validity-closed success rate | Jointly measures alignment and decidable validity |
| Baseline | Code-Any-Shape (unmasked) | Isolates effect of lookahead-consistent masking |
| Baseline | Agent-based render-and-compare | Tests whether oracle masking beats iterative repair |
| Baseline | VinePPO-style step scoring | Tests exact terminal predicate vs sampled value reward |
| Ablation-of-ours | VCPD minus validity reward | Isolates terminal bonus + shaping from masking |
| Ablation-of-ours | VCPD with voxel oracle (res=128) | Quantifies disagreement between exact and voxel predicates |
| Ablation-of-ours | VCPD with hard prefix masking (no lookahead) | Tests whether lookahead is necessary for boolean-heavy programs |

### Why this setup validates the claim

The central claim is that exact decidable predicates over the executed prefix, combined with a lookahead-consistent feasibility check and a terminal validity bonus with potential-based shaping, let us prune validity-dead continuations and credit the final program's validity, yielding programs that are both image-aligned and validity-closed. CAS-Bench is the right testbed because it supplies image-code pairs whose programs can actually be executed and triangulated, so the oracle predicates are computable rather than proxied. The primary metric, validity-closed success rate, is deliberately conjunctive: a program counts only if it is visually aligned and passes all three decidable predicates, so a method that trades validity for alignment cannot win by gaming one axis. Each baseline isolates one sub-claim. The unmasked Code-Any-Shape baseline tests whether lookahead-consistent masking contributes anything beyond the base generator's prior. The agent-based render-and-compare baseline tests whether exact prefix predicates beat iterative post-hoc repair, which is the design choice we argue is fundamentally weaker. The VinePPO-style step-scoring baseline tests whether an exact terminal predicate reward beats a sampled-future-return reward on the same generator. The ablation removing the validity reward isolates masking from reward shaping, so a gain attributable to one mechanism cannot be misread as the other. The voxel-oracle ablation quantifies the disagreement rate between the exact mesh-level predicates and the res-128 voxel proxy, directly testing the decidability half of the load-bearing assumption. The hard-prefix-masking ablation tests whether the lookahead repair is necessary to avoid pruning boolean-heavy programs that are temporarily invalid. Together these form a falsifiable factorial: if the mechanism story is right, gains should concentrate on the validity-broken subsets and vanish when the corresponding component is removed.

### Expected outcome and causal chain

**vs. Code-Any-Shape (unmasked)** — On a case where the generator emits an early token whose argument pushes a later boolean op into a self-intersecting configuration, the unmasked baseline samples that token because its prior was trained on aligned-but-occasionally-invalid programs, and no mechanism stops the commitment. Our method instead executes the prefix, runs the bounded completion search, and masks that continuation only if no completion of depth D=4 yields a validity-passing program. We expect a clear gap in validity-closed success rate concentrated on programs with many boolean operations, with near-parity on simple single-primitive shapes where the prior rarely errs.

**vs. Agent-based render-and-compare** — On a case where a thin feature is rendered plausibly but the underlying program has a non-manifold junction, the agent baseline accepts it because its render-and-compare loop cannot see topology, only pixels, and its iterative repair starts after the invalid commitment. Our method instead rejects the prefix at the manifold-closure predicate during decoding, so the invalid junction is never formed. We expect our method to match the agent baseline on visual alignment while pulling ahead on the watertight subset, with the largest margin on thin-feature shapes where rendering hides the defect.

**vs. VinePPO-style step scoring** — On a case where a long program is valid until step 20 and then breaks, the VinePPO-style baseline assigns near-uniform step scores because sampled future returns from early valid prefixes are noisy and do not localize the break. Our method instead assigns a terminal validity bonus of zero for that rollout and a potential-based shaping term that telescopes to the final validity score, so the reward is invariant to the temporary invalid state at step 20. We expect the ablation removing the validity reward to show slower convergence and a higher rate of validity-breaking tokens surviving to the final program, with the gap widening as program length grows.

**vs. VCPD with voxel oracle (res=128)** — On a case with a thin feature thinner than one voxel, the voxel oracle merges two near-touching sheets and reports a watertightness failure that the exact mesh-level oracle does not, or vice versa. We expect the exact oracle to yield a higher validity-closed success rate on thin-feature subsets, and we will report the disagreement rate between the two oracles on CAS-Bench as a direct measure of the voxel proxy's fidelity.

**vs. VCPD with hard prefix masking (no lookahead)** — On a boolean-heavy program where an early union of overlapping primitives is temporarily self-intersecting but later repaired by a difference token, hard prefix masking prunes the valid continuation, while the lookahead-consistent check retains it. We expect the lookahead variant to outperform hard masking specifically on boolean-heavy subsets, confirming that the non-monotonicity of CSG is a real failure mode that the lookahead repair addresses.

### What would falsify this idea

If the gain in validity-closed success rate is uniform across simple and boolean-heavy subsets rather than concentrated where the predicted prefix-validity failures occur, or if removing the validity reward leaves the masking gain unchanged, or if the lookahead-consistent masking does not outperform hard prefix masking on boolean-heavy programs, then the claimed causal mechanism is wrong and the improvement must come from something other than exact prefix-level validity closure.

## References

1. Code Any Shape: Feedforward 3D Program Generation from a Single Image
