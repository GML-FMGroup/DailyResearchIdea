# Calibrated Competency Factor Analysis for Heterogeneous World-Model Benchmarks

## Motivation

World-model evaluation has fragmented into benchmarks that each report a single scalar or a flat profile: LongWM-Bench aggregates five dimensions into capability profiles from 12 models, MMWorld reports one QA accuracy (GPT-4o at 62.5%), and WorldSimBench reports human-preference and action-consistency scores — yet none establishes a measurement model that links heterogeneous per-item signals (checklist ticks, QA correctness, preference ratings) to a shared latent competency space. The structural problem is that every benchmark independently assumes its per-item signals are interchangeable indicators of 'world-model quality', so two models with identical aggregates can have opposite underlying profiles (LongWM-Bench itself observes that models with similar appearance consistency differ substantially in revisit retention), and no benchmark can detect when its aggregate masks this. This recurs across all three paper-trees because none of them contains a calibration layer that tests whether its composite is even identifiable.

## Key Insight

If per-item signals from different benchmarks are modeled as noisy categorical observations of a small shared set of latent competencies, then the loadings matrix's rank and rotation-invariance conditions determine whether per-competency scores are identifiable at all — so the diagnostic (whether an aggregate is meaningful) is a property of the estimated loading geometry, not an extra assumption layered on top.

## Method

**What it is.** We propose CCFA (Calibrated Competency Factor Analysis), a cross-benchmark measurement layer. Inputs: a sparse matrix of per-item outcomes from multiple world-model benchmarks (binary checklist ticks from LongWM-Bench, binary QA correctness from MMWorld, ordinal 1–5 preference ratings from WorldSimBench's HF-Embodied evaluator), plus a model×benchmark incidence mask. Outputs: per-competency factor scores per model, a loading matrix over items, and identifiability diagnostics (rank test, rotation-stability interval, aggregate-masking flags).

**Load-bearing assumption (stated explicitly).** CCFA assumes that per-item outcomes pooled across benchmarks are conditionally independent noisy indicators of a small shared set of latent world-model competencies, so that a single loading matrix Lambda[i,k] fitted jointly across benchmarks is identified and its rank/rotation geometry is a property of the data rather than of the benchmark-specific item construction. This assumption is testable via the incidence-graph diagnostic below; when the model×benchmark mask is near-block-diagonal, cross-benchmark loadings are identified only through models appearing in multiple benchmarks, and the diagnostic reports which competencies are identified only within-benchmark versus across-benchmark.

**How it works.**

```pseudocode
INPUT: item outcomes Y[m, i] in {binary, ordinal-1..5}, mask M[m,i]
       item->benchmark map b(i), K_max = 8 latent competencies
OUTPUT: factor scores S[m, k], loadings Lambda[i, k], diagnostics D

# Phase 0: incidence-graph diagnostic
# Build bipartite graph G between models and benchmarks from M.
# For each competency k, compute the set of benchmarks B_k whose items load on k.
# A competency is 'cross-benchmark identified' if there exist at least two models
# that appear in >=2 benchmarks and load on k; otherwise 'within-benchmark only'.
# Report D.incidence = {k: identified_scope} for all k.

# Phase 1: ordinal probit likelihood with benchmark-specific thresholds
for each item i:
    tau_i <- ordered thresholds (K_i-1 cutpoints), initialized by empirical quantiles
    Lambda[i, :] ~ N(0, 0.5^2)   # weak prior, K_max columns

# Phase 2: EM with a probit link, missing-at-random over M
repeat until ELBO change < 1e-4 or 500 iters:
    E-step: for each (m,i) in M, compute posterior mean/var of latent z[m,i]
            given S[m,:] . Lambda[i,:] and tau_i  (truncated-normal moments)
    M-step: S <- (Lambda' Lambda + 1e-2 I)^-1 Lambda' Z_hat   # ridge = 1e-2
            Lambda <- ridge-regression of Z_hat on S, columns orthogonalized
            tau_i <- 1-D grid search maximizing item likelihood (50 grid pts)

# Phase 3: identifiability diagnostics
D.rank      <- rank(Lambda) via SVD singular-value gap (> 1e-2 relative)
D.rot_stab  <- for 20 random orthogonal rotations Q, refit S; report
               max pairwise Procrustes distance between rotated S sets
D.masking   <- for each model pair (m, m') with |aggregate(m)-aggregate(m')| < eps
               (eps = 0.02 of aggregate range), compute cosine(S[m,:], S[m',:])
               and flag pairs with cosine < 0.5 as 'aggregate-masked opposites'
D.per_comp  <- bootstrap (200 resamples over items) SD of each S[m,k]

# Phase 3b: rotation-stability set for masking
# For each of the 20 random orthogonal rotations Q used in D.rot_stab,
# compute the rotated factor scores S_Q = S Q (after Procrustes alignment to a reference).
# For each aggregate-tied pair (m, m'), compute cosine(S_Q[m,:], S_Q[m',:]) for all Q.
# Report D.masking_rot = {pair: (min_cos, max_cos, mean_cos)} over the 20 rotations.
# Flag pair as 'aggregate-masked opposite' only if max_cos < 0.5 (i.e., low cosine
# under all rotations in the stability set).
```

**Why this design.** We chose an ordinal probit factor model over a linear Gaussian one because LongWM-Bench checklist ticks and MMWorld QA are binary/ordinal, and treating them as continuous inflates apparent loading magnitudes; the cost is a slower EM with truncated-normal moments. We chose to fix K_max=8 and select the effective rank from the SVD gap rather than fixing K by cross-validation because cross-validation over models is unreliable when the model set is small (12 in LongWM-Bench); the cost is that rank selection is a heuristic that can under- or over-estimate K when items are few. We chose to report rotation-stability intervals rather than committing to a single rotation (e.g., varimax) because factor scores are only identified up to rotation, and a hard rotation would smuggle in an assumption that a particular competency basis is canonical; the cost is that per-competency scores are reported as equivalence classes, not point values. We chose to define the masking flag by cosine similarity of factor-score vectors rather than by a learned classifier because cosine is a closed-form, auditable criterion that a reviewer can recompute; the cost is that it ignores scale differences across competencies. We added the incidence-graph diagnostic (Phase 0) because the load-bearing assumption of a single pooled loading matrix is only valid when the model×benchmark mask is not near-block-diagonal; the diagnostic reports which competencies are identified only within-benchmark versus across-benchmark, making the assumption explicit and testable. A domain expert would not describe this as 'factor analysis applied to benchmarks' because the load-bearing output is the identifiability diagnostic (rank gap + rotation stability + masking flags + incidence scope), which standard factor analysis does not produce and which is what answers the motivation's question of whether an aggregate is meaningful.

**Why this measures what we claim.** The per-competency factor score S[m,k] measures latent competency k because the probit loading assumption states that each item's outcome depends on the model only through a linear combination of latent factors plus item-specific threshold noise; this assumption fails when an item is contaminated by benchmark-specific artifacts (e.g., a checklist tick that reflects annotator leniency rather than world-model behavior), in which case S[m,k] reflects annotator bias rather than competency. The masking flag (cosine of factor-score vectors for aggregate-tied model pairs, computed over the rotation-stability set) measures 'aggregate masks opposite profiles' because the assumption is that two models with near-identical aggregates but low factor-score cosine under all rotations genuinely differ in competency composition rather than in measurement noise; this fails when the aggregate is dominated by one high-loading item family, in which case the flag reflects item-imbalance rather than a true profile inversion. The rotation-stability interval measures identifiability because the assumption is that if the likelihood surface is flat under orthogonal rotation, then no rotation is preferred by the data; this fails when the item set is small enough that the flatness is driven by sampling noise rather than true non-identifiability, in which case the interval overstates uncertainty. The incidence-graph diagnostic (D.incidence) measures cross-benchmark identifiability because the assumption is that a competency is identified across benchmarks only if models appear in multiple benchmarks and load on that competency; this fails when the incidence graph is near-block-diagonal, in which case the diagnostic correctly reports 'within-benchmark only' and prevents over-interpretation of cross-benchmark loadings.

## Contribution

(1) CCFA, a cross-benchmark measurement layer that fits an ordinal probit factor model to heterogeneous per-item signals from LongWM-Bench, MMWorld, and WorldSimBench and reports per-competency factor scores plus identifiability diagnostics (rank gap, rotation-stability interval, aggregate-masking flags). (2) A design principle: reporting whether a benchmark's composite score is identifiable — via the loading-matrix rank gap and rotation stability — should precede reporting the composite itself, because aggregate-tied models can have opposite competency profiles. (3) An open diagnostic protocol and reference implementation for flagging aggregate-masked opposite model pairs across heterogeneous world-model benchmarks.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Synthetic generator with known latent competencies and known aggregate-tied inversions (primary); real-data descriptive study on obtainable item-level subsets from LongWM-Bench, MMWorld, WorldSimBench (secondary) | Synthetic gives ground truth for recovery; real data reports coverage/missingness |
| Primary metric | Aggregate-masked model-pair recovery rate (on synthetic ground truth) | Directly tests whether diagnostics reveal hidden profile inversions |
| Baseline (aggregate-only) | Mean benchmark aggregate ranking | Tests claim that aggregates hide competency composition |
| Baseline (linear Gaussian FA) | Standard factor analysis on binarized outcomes | Tests claim that ordinal probit is needed for checklist ticks |
| Baseline (varimax single rotation) | Fixed-rotation factor scores | Tests claim that rotation-stability intervals matter for identifiability |
| Ablation-of-ours | CCFA with masking flag disabled | Isolates diagnostic contribution from factor-score estimation |
| Ablation-of-ours (incidence) | CCFA with incidence-graph diagnostic disabled | Tests whether incidence scope prevents over-interpretation |

### Why this setup validates the claim

The central claim is that world-model aggregates are only meaningful when paired with identifiability diagnostics, and that these diagnostics recover competency structure that aggregate rankings conceal. The synthetic generator provides known latent competencies and known aggregate-tied inversions, so recovery rate can be measured against ground truth; this addresses the feasibility concern that real data lacks ground truth. The real-data descriptive study reports coverage and missingness explicitly, showing which item-level subsets are actually obtainable and how the incidence-graph diagnostic flags within-benchmark-only competencies. The aggregate-only baseline tests the sub-claim that aggregates mask opposite competency profiles: if our masking flag finds model pairs whose aggregates tie but whose factor-score cosines diverge under all rotations in the stability set, and this pattern is invisible to the aggregate baseline, the sub-claim holds. The varimax baseline tests whether committing to one rotation manufactures false confidence; if its recovered profiles flip under alternative rotations while ours report honest equivalence classes, the identifiability sub-claim holds. The ablation isolates the diagnostic layer from the estimator: if removing the masking flag collapses recovery of aggregate-tied pairs while leaving factor scores intact, we know the diagnostic—not the factor model—is doing the work. The incidence-graph ablation tests whether the load-bearing assumption of a single pooled loading matrix is correctly guarded by the Phase 0 diagnostic. Recovery rate is the right primary metric because it is the only quantity that directly measures whether an aggregate-tied pair is correctly flagged as compositionally distinct, which is the load-bearing output.

### Expected outcome and causal chain

**vs. aggregate-only ranking** — On a synthetic case where two models tie on mean aggregate (say, both near 0.6 overall) but one excels at revisit retention while the other excels at camera response, the aggregate-only baseline produces identical ranks and reports no distinction, because its mechanism collapses all competency dimensions into one scalar. Our method instead fits a probit factor model that separates the two competencies into distinct loading columns, then flags the pair via low cosine between factor-score vectors under all rotations in the stability set, because the masking diagnostic is defined precisely on that composition gap. We expect a noticeable recovery gap on aggregate-tied pairs (high flag accuracy) but near-parity on pairs with clearly separated aggregates, where masking is trivially unnecessary.

**vs. linear Gaussian factor analysis** — On a synthetic case where an MMWorld item is a binary QA correctness tick and a LongWM-Bench item is a binary checklist tick, the linear Gaussian baseline produces inflated loading magnitudes because it treats 0/1 outcomes as continuous and misattributes variance to the factor, because its likelihood ignores the threshold structure. Our method instead places item-specific ordered thresholds and uses truncated-normal moments in the E-step, because the probit link absorbs the binary discretization. We expect a concentrated advantage on binary-heavy item subsets (MMWorld and LongWM-Bench) and near-parity on the WorldSimBench ordinal subset, where the Gaussian approximation is less damaging.

**vs. varimax single rotation** — On a synthetic case where the item set is small (a few dozen checklist items), the varimax baseline produces a single confident competency basis that flips its interpretation under an alternative orthogonal rotation, because its mechanism commits to one rotation without checking flatness. Our method instead reports rotation-stability intervals from random orthogonal refits and Procrustes distances, because it treats factor scores as equivalence classes. We expect a visible divergence between the varimax and CCFA interpretations on small-item subsets but convergence on large-item subsets, where the likelihood surface is genuinely peaked.

### What would falsify this idea

If the masking-flag recovery rate is uniform across aggregate-tied and aggregate-separated model pairs—rather than concentrated on the tied pairs where the predicted failure mode lives—then the central claim that aggregates mask opposite profiles is wrong. Likewise, if the ordinal probit advantage is uniform across binary and ordinal subsets rather than concentrated on the binary-heavy subsets, the claimed mechanism is not doing the work. If the incidence-graph diagnostic does not flag within-benchmark-only competencies on the real-data descriptive study, then the load-bearing assumption of a single pooled loading matrix is not adequately guarded.

## References

1. LongWM-Bench: Benchmarking Persistent and Navigable Worlds over Long-Horizon Interaction
