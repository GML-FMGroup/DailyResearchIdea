# Closure-Consistent Score Decomposition for Hierarchical Game-Generation Benchmarks

## Motivation

Hierarchical game-generation benchmarks aggregate scores across a difficulty/genre/task tree without any rule guaranteeing that the aggregate preserves the meaning of the per-item score: AAAWorld's Efficient Elimination Evaluation rolls per-game Reference Attainment up across Easy/Medium/Hard tiers, and MCU composes 3,452 atomic tasks into infinitely many composite tasks, yet neither establishes that a tier-level RA or a composed-task score is consistent with the per-game or per-atomic scores it is built from. Structurally this fails because the aggregation operator is never specified as a function of the item scores, so cross-tier and cross-task comparisons are ill-defined whenever the composition of items is non-additive — a tier average can rank two models differently than every game in that tier ranks them. The root cause is that the benchmark defines item-level measurement (play-before-judge RA in AAAWorld, atomic-task success in MCU) but leaves the hierarchy-to-item map implicit, so 'difficulty tier' and 'composed task' become free parameters rather than measured quantities.

## Key Insight

If tier-level RA is required to satisfy an explicit weighted-closure identity — the tier score is exactly the weight-normalized sum of per-game RA with weights fixed by a pre-registered difficulty/genre design — then the aggregate is a sufficient statistic of the item scores, and any violation of the identity is a directly measurable, model-attributable inconsistency rather than an untested assumption.

## Method

**What it is.** CLOSURE-RA (Closure-Linked Ordinal Score Reconciliation for Aggregated RA) takes as input a set of per-game (or per-atomic-task) scores, a pre-registered hierarchy (AAAWorld: 15 primary × 42 secondary genres × Easy/Medium/Hard; MCU: 11 categories × 41 subcategories × 3,452 atomic tasks), and a composition operator, and outputs a closure residual per node plus a re-aggregated tier score that is guaranteed consistent with the item scores. It is a measurement-audit procedure, not a new generator.

**Load-bearing assumption (stated explicitly).** CLOSURE-RA assumes that per-item scores (AAAWorld Reference Attainment, MCU atomic-task success) are measured on a common interval scale within each tier, with pre-registered weights w_i, so that the weighted-mean tier score is a linear sufficient statistic of the item scores. Under this assumption, any deviation of the declared aggregate A_declared from the item-decomposed sum A_leaf is attributable to the aggregation operator C rather than to the scores themselves. If scores are only ordinal across genres, the absolute residual R = |A_declared − A_leaf| is confounded with scale incommensurability; therefore we add a scale-invariant, order-only closure test (Phase 3b) and restrict the linear weighted-mean reference operator to tiers where an interval-scale calibration has first been established (Phase 0). AND-node operator mismatch is reported as a categorical flag, not a numeric residual.

**How it works.**

```pseudocode
INPUT: items i=1..N, per-item score s_i in [0,1] (RA or atomic success),
       hierarchy H (leaf -> tier), composition operator C (AND / OR / weighted-mean),
       design weights w_i (pre-registered, sum to 1 within each tier)

PHASE 0  Interval-scale calibration (per tier)
  # Establish that s_i are on a common interval scale within tier t.
  # Calibration set: 512 items per tier (drawn from AAAWorld's 979 playable
  # versions; for MCU, 512 atomic tasks per category).
  # Method: per-genre anchor set of 5 reference games (or 5 reference atomic
  # tasks) scored by the same certified annotators; fit a monotone (isotonic)
  # linking transform f_g: s_i -> s_i' for each genre g, anchored to the
  # tier-level reference. Report the calibration residual
  #   c_t = mean_i |f_g(s_i) - s_i'|
  # Tiers with c_t <= 0.05 are declared interval-calibrated; others are
  # flagged ordinal-only and excluded from the numeric R test (Phase 3a).

PHASE 1  Item-score stabilization
  for each item i: estimate s_i as the mean of K=3 independent rating rounds
  (play-before-judge for AAAWorld; scripted atomic rollouts for MCU)
  record per-item variance v_i; flag items with v_i > tau_var = 0.05 as unstable

PHASE 2  Declared aggregation
  for each internal node n with children ch(n):
     A_declared(n) = C( {s_c : c in ch(n)} , {w_c} )
  # C is fixed per node type: weighted-mean for genre tiers,
  # min (AND) for MCU conjunctive composites, max (OR) for disjunctive

PHASE 3a  Numeric closure test (interval-calibrated tiers only)
  for each tier t and each model m:
     A_leaf(t,m) = sum_{i in t} w_i * s_i(m)        # item-decomposed
     R(t,m)      = | A_declared(t,m) - A_leaf(t,m) |  # closure residual
  compute rank-consistency: Kendall tau between tier ranking by
  A_declared and by A_leaf; report tau per tier

PHASE 3b  Order-only closure test (all tiers, including ordinal-only)
  # Scale-invariant: compare the ordering induced by A_declared against the
  # ordering induced by A_leaf under all monotone rescalings of s_i.
  # Concretely: for each pair of models (m1, m2) in tier t, check whether
  # sign(A_declared(t,m1) - A_declared(t,m2)) equals
  # sign(A_leaf(t,m1) - A_leaf(t,m2)) for all monotone transforms f in a
  # pre-registered family F (isotonic, affine with positive slope, and
  # rank-preserving piecewise-linear with 5 knots).
  # Report the maximal Kendall discrepancy
  #   D(t) = max_{f in F} |tau(A_declared, f(A_leaf)) - 1|
  # D(t)=0 means the declared aggregate is order-consistent with the item-
  # decomposed sum under every monotone rescaling; D(t)>0 is a genuine
  # order violation, not a scale artifact.

PHASE 4  Re-aggregation under closure
  if R(t,m) <= eps_closure = 0.02: accept A_leaf as the tier score
  else: attribute residual to the operator choice; recompute tier score
        with C replaced by weighted-mean (the only C satisfying closure
        for additive weights) and report the operator-mismatch magnitude
  # AND-node mismatch is reported as a categorical flag (AND_MISMATCH=1)
  # rather than a numeric residual, because min is not a linear operator.

OUTPUT: per-node closure residual R (interval-calibrated tiers only),
        per-tier order-only discrepancy D, per-tier Kendall tau,
        closure-corrected tier scores, categorical AND-node flags,
        list of items driving residual (leave-one-item-out delta)
```

Hyperparameters: K=3 rating rounds, tau_var=0.05, eps_closure=0.02, calibration set size 512 per tier, calibration residual threshold c_t=0.05, monotone-transform family F = {isotonic, affine positive-slope, rank-preserving piecewise-linear with 5 knots}, leave-one-out attribution threshold delta>0.01.

**Why this design.** We chose a pre-registered weighted-mean as the closure-satisfying reference operator over letting the benchmark report whatever aggregate it likes, because weighted-mean is the unique operator for which the tier score is a linear sufficient statistic of item scores, accepting the cost that genuinely conjunctive MCU tasks (all subtasks must succeed) are not faithfully represented by a mean and must be reported as a separate AND-node flag. We chose to measure the closure residual R as the primary quantity over reporting only tier rankings, because a ranking can be rank-consistent while the underlying scores are inconsistent (tau=1 with a 0.3 offset), accepting the cost that R requires the benchmark to expose per-item scores that AAAWorld and MCU currently report only in aggregate. We chose leave-one-item-out attribution over a global variance decomposition because attribution must name which specific game or atomic task drives an inconsistency for the residual to be actionable, accepting the cost of N re-aggregations per tier. We added the Phase 0 calibration and Phase 3b order-only test because the absolute residual R is only interpretable when scores are on a common interval scale; the order-only discrepancy D is the scale-invariant fallback for tiers where calibration cannot be established. A domain expert would not describe this as a variant of standard benchmark aggregation (e.g., the mean-of-means reporting used in AAAWorld's EEE or the composite-task scoring in MCU) because those methods never test whether their aggregate equals the item-decomposed quantity; CLOSURE-RA's load-bearing output is the residual itself, which those pipelines cannot produce.

**Why this measures what we claim.** The closure residual R(t,m) measures hierarchy-score inconsistency because the assumption that the declared operator C and the item-decomposed sum coincide is exactly what 'the tier score means the average of its games' asserts; this assumption fails when C is conjunctive (MCU AND-nodes) or when genre weights are unequal, in which case R reflects operator mismatch rather than measurement noise. The order-only discrepancy D(t) measures whether the declared aggregate is order-consistent with the item-decomposed sum under all monotone rescalings because the assumption that model ordering is aggregation-invariant holds when scores are on a common interval scale; this assumption fails when RA is only ordinal across genres, in which case D reflects genuine order violations rather than scale artifacts. The per-item variance v_i measures rating reliability because the assumption that K=3 independent rounds bracket annotator noise holds when annotators are certified and blinded; this assumption fails when a single annotator dominates a game's ratings, in which case v_i reflects annotator identity rather than item ambiguity. The Kendall tau between A_declared and A_leaf measures whether cross-model comparisons survive aggregation because the assumption that model ordering is aggregation-invariant holds when scores are on a common interval scale; this assumption fails when RA is only ordinal across genres, in which case tau reflects scale artifacts rather than genuine rank instability. The leave-one-out delta measures item-level causal contribution to inconsistency because the assumption that removing one item isolates its effect holds under additive aggregation; this assumption fails under AND-nodes, in which case delta reflects the minimum-child bottleneck rather than the removed item. The calibration residual c_t measures whether a tier's scores are on a common interval scale because the assumption that the per-genre anchor set spans the score range holds when anchors are chosen to bracket the observed RA distribution; this assumption fails when anchors cluster at one end, in which case c_t reflects anchor placement rather than scale incommensurability.

## Contribution

(1) A closure-audit framework, CLOSURE-RA, that turns the implicit hierarchy-to-item aggregation in game-generation benchmarks into an explicit, testable identity and outputs a per-node closure residual plus rank-consistency statistic. (2) A design principle: conjunctive (AND) composite tasks in MCU-style benchmarks are not closure-satisfiable under weighted-mean aggregation and must be reported as separate residual-bearing nodes, giving benchmark designers a concrete rule for which operator to declare per node type. (3) An attribution procedure (leave-one-item-out delta) that names the specific games or atomic tasks responsible for tier-level inconsistencies, enabling targeted benchmark repair rather than wholesale re-collection.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | AAAWorld 979 playable versions, 15×42 genres, E/M/H tiers | Human-grounded RA with per-tier structure to audit; 512-item calibration set per tier drawn from these versions |
| Dataset | MCU 3,452 atomic tasks, 11×41 categories | Supplies conjunctive AND-nodes to stress closure; 512-task calibration set per category |
| Primary metric | Closure residual R (interval-calibrated tiers only) plus per-tier order-only discrepancy D and Kendall tau | R measures hierarchy-score inconsistency on calibrated tiers; D is the scale-invariant fallback for ordinal-only tiers |
| Baseline | AAAWorld EEE aggregate RA | Existing mean-of-means reporting pipeline |
| Baseline | MCU composite-task scoring | Existing conjunctive composite scoring |
| Baseline | Auto checklist / LLM-as-judge scores | Programmatic check baseline named in AAAWorld; used as a separate proxy-validity analysis, not as a closure baseline |
| Ablation-of-ours | CLOSURE-RA with C fixed to declared operator, no re-aggregation | Isolates the re-aggregation step's contribution |
| Ablation-of-ours | CLOSURE-RA without Phase 0 calibration (R computed on all tiers) | Tests whether R is confounded with scale incommensurability |

### Why this setup validates the claim

The central claim is that existing game-generation benchmarks report tier aggregates that are not equal to the item-decomposed quantity, and that this inconsistency is measurable, attributable, and correctable. AAAWorld supplies the ordinal RA scores and pre-registered genre/tier hierarchy where unequal genre weights make operator mismatch likely; MCU supplies genuinely conjunctive atomic-task composites where a mean cannot faithfully represent AND semantics. The two existing aggregation pipelines (AAAWorld EEE and MCU composite scoring) serve as baselines that test the sub-claim 'current aggregates are inconsistent' — if their R is near zero on interval-calibrated tiers, there is nothing to correct. The Auto-checklist baseline is reframed as a separate proxy-validity analysis: it tests whether the residual is merely a programmatic-check artifact versus a genuine hierarchy inconsistency, but it is not used to validate closure itself. The ablation locking C to the declared operator and skipping Phase 4 tests whether re-aggregation actually reduces R rather than the residual being irreducible noise. The ablation without Phase 0 calibration tests whether the numeric residual R is confounded with scale incommensurability: if R is large on ordinal-only tiers but D is near zero, the residual is a scale artifact, not an operator mismatch. Closure residual R is the right primary metric on calibrated tiers because it is the only quantity that operationalizes the assumption 'tier score equals average of its games'; the order-only discrepancy D is the right primary metric on ordinal-only tiers because it is invariant to monotone rescaling and therefore isolates genuine order violations from scale artifacts. Kendall tau alone would miss the offset case the design explicitly targets.

### Expected outcome and causal chain

**vs. AAAWorld EEE aggregate RA** — On a case where genre tiers carry unequal pre-registered weights and EEE reports a mean-of-means, the baseline produces a tier score that drifts from the item-decomposed sum because its pipeline never checks the two against each other. Our method instead computes both A_declared and A_leaf on interval-calibrated tiers and reports their difference, so we expect a nonzero R concentrated in tiers with the most unequal weights, near-zero R in balanced tiers, and a re-aggregated score that shifts most for the high-imbalance genres. On ordinal-only tiers (calibration residual c_t > 0.05), we expect R to be large but D to be near zero if the drift is a scale artifact; a nonzero D would indicate a genuine order violation.

**vs. MCU composite-task scoring** — On a case where a conjunctive atomic-task composite requires all subtasks to succeed, the baseline's composite score is driven by the minimum child, so its aggregate diverges sharply from any weighted mean of item successes. Our method instead flags the AND-node mismatch categorically (AND_MISMATCH=1) and reports the operator-mismatch magnitude separately, so we expect a large categorical flag rate on conjunctive nodes but parity on disjunctive and weighted-mean nodes, with leave-one-out attribution naming the bottleneck child.

**vs. Auto checklist / LLM-as-judge scores** — On a case where a model scores high on programmatic checks but low on human RA, the baseline produces an inflated aggregate because its mechanism never grounds scores in play. Our method instead reconciles per-item human scores through the hierarchy, so we expect the residual to be small for the checklist itself but the closure-corrected tier score to diverge from the checklist ranking, exposing the checklist as an inconsistent proxy rather than a closure violation. This is reported as a separate proxy-validity analysis, not as a closure baseline.

### What would falsify this idea

If the closure residual R is uniformly near zero across all interval-calibrated tiers and both benchmarks — including conjunctive MCU nodes and high-imbalance AAAWorld genres — and the order-only discrepancy D is also near zero on ordinal-only tiers, then the claimed inconsistency does not exist and the method has nothing to correct. Likewise, if re-aggregation under closure leaves R unchanged while Kendall tau shifts, the residual would be scale artifact rather than operator mismatch, falsifying the causal story.

## References

1. AAAWorld: How Far Are We From Generating AAA Games With a Single Prompt?
