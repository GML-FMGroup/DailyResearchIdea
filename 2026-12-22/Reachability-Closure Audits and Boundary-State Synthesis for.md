# Reachability-Closure Audits and Boundary-State Synthesis for Replay-Mined Lean Proof Data

## Motivation

Replay-mined training corpora such as Riemann-8K verify each generated pair against the original Lean statement, which certifies soundness but leaves distributional coverage over proof states unmeasured: every training goal is by construction a state that already occurred along a replayable proof path, so the dataset cannot reveal which nearby goal states the library cannot reach. Alchemy expands the corpus by symbolic mutation of Mathlib statements and miniCTX evaluates repository-anchored contexts, but neither computes reachability over the proof-state transition graph induced by available lemmas and tactics, so all three branches can only extend coverage inside regions the existing library already reaches. The structural cause is that verification is local to a statement while coverage is a property of the transition graph, and no existing pipeline exposes that graph as an auditable object.

## Key Insight

Verification against the original statement and reachability from the replayed library are independent properties, so the set of Lean-checked goals whose proof states lie outside the replay-induced reachable closure is a well-defined, computable complement that no statement-level mutation or verification scheme can enumerate on its own.

## Method

**What it is.** RCAB (Reachability-Closure Audit and Boundary Synthesis) takes a replayable Lean project, its replay-derived goal set, and a tactic-and-lemma inventory, and outputs (i) a reachability-closure report partitioning mined goals into reachable and boundary states, and (ii) a set of newly synthesized, Lean-verified training problems anchored at boundary states. It never replaces the existing replay-and-verification pipeline; it consumes its goals and reuses its verification step.

**Load-bearing assumption (stated explicitly).** RCAB assumes that the one-step transition graph built by expanding each replayed goal with the available (lemma, tactic) pairs faithfully represents the proof actions available to a prover in this library, so that the complement B = G* \ R is a genuine coverage gap rather than an artifact of inventory incompleteness and capped expansion. This assumption is not taken on faith: it is bounded by the calibration and saturation procedures in PHASE 2b and PHASE 2c below, and B is reported as an interval rather than a point estimate.

**How it works.**

```pseudocode
INPUT: Lean project P; replayed goals G = {g_i} with local contexts C_i;
       lemma inventory L (Mathlib + project); tactic set T; budget B_expand;
       branching cap k=64; depth cap D_max=4; saturation sample rate s=0.10

PHASE 1 - Graph construction (relevance-filtered, budgeted)
  for each g in G:
     candidate lemmas L_g = top-8 lemmas retrieved by embedding similarity
        between normalized goal g and lemma statement embeddings
        (fallback to full L if |L_g| < 8)
     for each (lemma, tactic) pair in L_g x T:
        expand g one step; keep successor g' only if Lean accepts the action
        and g' is syntactically distinct from g under goal normalization
        (whnf + alpha-equivalence)
     -> successors S(g) = { (g', action) : ... }
     cap per-goal branching at k=64 (ordered by retrieval score, then
        by tactic priority: exact/apply/rw/simp/omega/linarith/ring_nf)
  G* = G union {all discovered g'}, edges E = {(g, action, g')}
  deduplicate by normalized goal hash
  record per-phase wall-clock and Lean-call counts

PHASE 1b - Automation-tactic atomic edges
  treat each high-fanout automation tactic in T
     (simp, aesop, omega, linarith, nlinarith, field_simp, ring_nf)
     as a single atomic edge whose closure is computed by Lean itself
     (run the tactic, record the resulting goal state or 'closed')
     rather than enumerated over L; this prevents R from being
     artificially small due to invisible internal rewrite chains

PHASE 2 - Reachability closure
  R = forward-reachable set from the replay entry states under E
  (BFS over E; entry states = goal states occurring at step 0 of any replay)
  B_upper = G* \ R                      # boundary states under capped graph
  for each b in B_upper: compute distance d(b, R) = shortest path length to R

PHASE 2b - Inventory-completeness calibration
  take a held-out set H of 512 known Mathlib proof steps (not in G)
  run PHASE 1 expansion with L x T on H
  report fraction of H steps not reproducible by any single (lemma, tactic)
     pair -> inventory_incompleteness_rate
  augment L with the missing steps and re-run PHASE 1-2 on a 10% sample
     of G -> B_lower
  report B as the interval [B_lower, B_upper]

PHASE 2c - Saturation run (unbounded branching on sampled subset)
  on a random 10% subset of G (s=0.10), run PHASE 1 with unbounded
     branching (no k cap) and full L x T
  compute R_sat and B_sat = G* \ R_sat on that subset
  report fraction of B_upper states that remain in B_sat
     -> boundary_survival_rate
  only states that remain in B under the saturated run are eligible
     for synthesis in PHASE 3

  audit_report = (|R|, |B_lower|, |B_upper|, histogram of d,
                  per-repository breakdown, inventory_incompleteness_rate,
                  boundary_survival_rate, cost-vs-coverage curve for
                  k in {8, 16, 32, 64})

PHASE 3 - Boundary-state synthesis
  for each b in B_sat with d(b,R) <= D_max (default 4):
     context = normalized local context C_b + enclosing file context (<= 8k tokens)
     statement = construct a closed theorem whose proof obligation is b,
                 by binding C_b's hypotheses and quantifying free metavariables
     candidates = 4 teacher models each propose a proof term for statement
     for each candidate: Lean-check against statement (original pipeline check)
     keep verified (b, statement, proof); record which lemma/tactic in L
     was first used along the verified proof -> tag as boundary-crossing
     (tag is defined relative to the saturated closure R_sat, not the
      replay trace, so it cannot fire merely because a path was unrecorded)

PHASE 4 - Expansion loop
  add verified boundary problems to G; re-run PHASE 1-2 on the augmented
  graph; repeat until |B_new| / |B_old| < 0.05 or B_expand exhausted
OUTPUT: audit_report, boundary_problem_set, expansion_trace
```

**Why this design.** We chose an explicit one-step transition graph over a learned difficulty or novelty score because reachability is a graph-theoretic property that a scalar predictor cannot certify, accepting the cost that graph construction requires running Lean on every candidate (lemma, tactic) pair and is therefore bounded by a relevance-filtered candidate set (top-8 retrieved lemmas), a branching cap k=64, and a depth cap D_max=4 rather than being exhaustive. We chose to anchor synthesis at boundary states computed as the complement of the replay closure rather than at randomly mutated statements as in Alchemy, because mutation samples the statement space while the complement samples the transition-graph frontier that mutation cannot see; the cost is that boundary states near the frontier are often ill-typed or trivially closable, so we filter by distance d(b,R) <= D_max, require survival under the saturation run, and require at least one boundary-crossing lemma in the verified proof. We chose to reuse the existing four-teacher Lean verification step rather than train a new generator, because the audit's claim is about coverage of verified data and changing the verifier would confound coverage with generator quality; the cost is that synthesis yield is limited by teacher capability at hard boundary states. A domain expert would not describe this as a variant of Riemann-8K's replay mining, Alchemy's symbolic mutation, or miniCTX's context evaluation: those methods sample goals or statements, whereas RCAB computes the complement of a reachability closure over the proof-state graph and treats that complement as the synthesis target, a quantity none of them computes.

**Why it measures what we claim.** The reachability-closure audit operationalizes distributional coverage: the fraction of mined goals in B measures coverage gap because the assumption is that the one-step transition graph induced by L x T faithfully represents the proof actions available to a prover in this library; this assumption fails when a proof requires a multi-step tactic macro or a lemma not in L, in which case B over-counts unreachable states and reflects inventory incompleteness instead of genuine coverage gap — which is why B is reported as the interval [B_lower, B_upper] and calibrated by inventory_incompleteness_rate. The distance d(b,R) measures how far a boundary state lies from the replayed library because the assumption is that shortest-path length in the transition graph is a monotone proxy for proof-search difficulty from the library; this assumption fails when a single high-fanout lemma collapses distance, in which case d reflects graph degree rather than difficulty. The boundary-crossing tag on a verified proof measures whether synthesis actually extends reachability because the assumption is that a verified proof using a lemma absent from the replay closure implies the new problem's state was outside the closure; this assumption fails when the same state is reachable by an alternative unrecorded path, in which case the tag reflects replay incompleteness rather than true extension — which is why the tag is computed against the saturated closure R_sat and boundary_survival_rate is reported.

## Contribution

['RCAB, a reachability-closure audit that constructs the one-step Lean proof-state transition graph induced by a lemma-and-tactic inventory and partitions replay-mined goals into reachable and boundary states with distance-to-closure annotations.', 'A boundary-state synthesis loop that constructs closed theorem statements from boundary local contexts and filters candidate proofs by Lean verification plus a boundary-crossing lemma tag, producing verified training problems targeted at the computed coverage frontier rather than at sampled statements.', 'An expansion-trace analysis procedure that reports how the reachable set and boundary set change across synthesis rounds, exposing which library regions are closed under the available inventory.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | Replay-mined Lean projects (Riemann-8K-style), plus a 1-repository ~1k-goal pilot slice | Provides goals and contexts for closure audit. |
| Primary metric | Boundary-problem verified yield rate (verified boundary problems / boundary states attempted) | Directly tests whether frontier synthesis adds usable data. |
| Secondary metric | boundary_survival_rate (fraction of B_upper remaining in B_sat) | Bounds how much of B is a cap artifact. |
| Secondary metric | inventory_incompleteness_rate (fraction of 512 held-out Mathlib steps not reproducible by one (lemma, tactic) pair) | Quantifies inventory truncation. |
| Baseline | Replay mining (Riemann-8K-style) | Tests whether frontier targeting beats replay sampling. |
| Baseline | Alchemy symbolic mutation | Tests whether graph complement beats statement mutation. |
| Baseline | miniCTX context-conditioned prompting | Tests whether closure structure beats context alone. |
| Ablation-of-ours | RCAB without boundary anchoring | Isolates the contribution of reachability complement. |
| Ablation-of-ours | RCAB with k in {8, 16, 32, 64} and saturation run | Measures cost-vs-coverage and cap sensitivity. |

### Why this setup validates the claim

The central claim is that the complement of a replay-derived reachability closure identifies a synthesis frontier that existing goal-sampling methods cannot see, and that problems anchored there are both verifiable and genuinely reachability-extending. The dataset supplies replayable goals with local contexts, which is exactly what the audit consumes; without replay-derived goals the closure is undefined. The primary metric, verified boundary-problem yield rate, is the right detector because the claim is about coverage of verified training data, not about raw proof-search accuracy: a method that produces many candidates but few Lean-verified boundary problems has not extended coverage. Replay mining tests whether ordinary sampling already reaches the same frontier; Alchemy tests whether statement-space mutation substitutes for transition-graph complement; miniCTX tests whether context conditioning alone closes the gap. The ablation removes boundary anchoring while keeping graph construction and verification, so any residual gain must come from targeting the complement rather than from the surrounding pipeline. The calibration and saturation runs are load-bearing: inventory_incompleteness_rate and boundary_survival_rate directly bound the assumption that B is a genuine coverage gap rather than an artifact of the capped L x T expansion, and the k-sweep cost-vs-coverage curve shows whether the audit is runnable within a realistic compute envelope.

### Expected outcome and causal chain

**vs. Replay mining (Riemann-8K-style)** — On a case where a mined goal sits just outside the replayed library, replay mining samples intermediate theorems from the same library and produces problems whose proofs stay inside the closure, because it has no notion of a frontier and samples the visited region. Our method instead computes the complement of the closure and anchors synthesis at states with small distance to it, so we expect a noticeable yield gap concentrated on boundary states and near-parity on already-reachable states, with the gap growing as the replay library is truncated. We also expect boundary_survival_rate to be reported alongside this comparison so the gap can be read as a lower bound on genuine frontier yield.

**vs. Alchemy symbolic mutation** — On a case where a boundary state requires a specific lemma-tactic step not present in the statement, Alchemy mutates the statement by rewriting terms and produces syntactically novel but semantically adjacent theorems whose proofs remain inside the original closure, because mutation samples statement space rather than transition space. Our method instead reads the frontier from the transition graph and synthesizes problems whose verified proofs must cross the boundary, so we expect higher verified yield on boundary-crossing subsets and comparable yield on ordinary mutations.

**vs. miniCTX context-conditioned prompting** — On a case where the needed fact lives in an enclosing file context but the goal state is far from the replay closure, miniCTX conditions on long context and produces plausible proofs that still reuse closure lemmas, because context access does not certify reachability extension. Our method instead tags verified proofs by the first lemma used outside the closure, so we expect a clear advantage on boundary-crossing problems and parity where context alone suffices.

### What would falsify this idea

If the verified-yield gain over replay mining and Alchemy is uniform across reachable and boundary subsets rather than concentrated on boundary states, or if boundary_survival_rate is low (most B_upper states disappear under the saturated run) or most verified boundary problems are tagged boundary-crossing only via alternative unrecorded paths, then the closure complement is not identifying a genuine synthesis frontier and the central claim is wrong.

## References

1. Riemann-8K: Mining a Riemann Hypothesis Formalization for High-Quality Verified Training Data
