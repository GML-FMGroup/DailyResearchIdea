# Copy-Resolved, Capacity-Normalized Scoring for DNA Language Model Benchmarks

## Motivation

Codar-DNA-Bench shows that fixed-decoder DNA language model scores are not comparable across model capacity or sequence context: after decoder calibration, Evo 2 40B scores 4.18 points below Evo 2 7B, and no model recovers all copy boundaries in any of 100 windows. The root cause is structural: absolute sequence likelihoods confound model capacity, phylogenetic/sampling bias, and local sequence composition, while a single global variant score cannot identify which paralog or repeat copy contains a variant. Existing benchmarks (Codar-DNA-Bench, Nucleotide Transformer, Genomic Benchmarks) therefore measure a composite of scoring-interface artifacts and biological signal rather than copy-resolved variant effect.

## Key Insight

A variant's effect is identifiable only through a matched-context likelihood ratio whose null is drawn from the same model's capacity-dependent score distribution and whose alignment is determined by sparse copy-distinguishing bases, making the resulting score invariant to model scale and decoder choice while resolving variant-to-copy identity.

## Method

**What it is.** We introduce **CASCADE** (Capacity- and Context-Adjusted Sparse-Copy Assignment via Decoder-invariant Evidence), a scoring interface that takes a DNA language model, a reference locus with k annotated paralog/repeat copies, and a set of variants, and outputs for each variant a copy-resolved, scale-invariant effect score. It replaces the fixed-decoder absolute likelihood with a calibrated log-likelihood ratio against a matched null panel and an explicit copy-assignment step driven by sparse distinguishing bases.

**Load-bearing assumption (stated explicitly).** CASCADE assumes that a matched null panel of B=64 sequences, drawn from the same GC/length/repeat-interruption stratum and scored by the same model M, yields a null distribution whose mean and standard deviation absorb M's capacity- and context-dependent scoring bias, so that the resulting z-score is invariant to model scale and decoder choice. This assumption is load-bearing and is not assumed to hold by construction: it is tested directly by the external-anchor calibration and the shuffled-stratum ablation below. If the null stratum is too coarse (e.g., repeat interruptions not represented in the panel), the z-score reflects residual compositional bias rather than biological effect; if the model's capacity-dependent distortion is non-affine (a ranking reversal rather than a mean/variance shift), a mean/std z-score cannot remove it, and we therefore also fit a monotone rank-based calibration against externally anchored neutral variants and treat z-scores as within-model ranks only.

**How it works.**
```pseudocode
Input: model M, locus L with annotated copies C_1..C_k (sequences, repeat length, interruption positions),
       variants V, null-panel size B=64, bootstrap reps R=200, match radius r=32 bp,
       external neutral anchor set N (held-out known-neutral variants: common polymorphisms or
       synonymous sites, stratified by the same GC/length/repeat-interruption features)

# Phase 1: Capacity- and context-normalized scoring
for each variant v in V:
    for each copy C_i in C_1..C_k:
        x_ref  = C_i
        x_alt  = apply_variant(C_i, v)
        # matched null: B sequences sampled from same GC/length/repeat-interruption stratum
        # drawn from the model's own reference distribution at this context
        null_scores = [logP_M(x_null) - logP_M(x_ref) for x_null in sample_matched_nulls(L, C_i, B)]
        raw_delta   = logP_M(x_alt) - logP_M(x_ref)
        # capacity-invariant z-score: center/scale by the model's own null distribution
        z_i(v)      = (raw_delta - mean(null_scores)) / (std(null_scores) + 1e-6)
        # external-anchor monotone calibration: fit a rank-based (quantile) map from z_i(v)
        # to the empirical CDF of z-scores of neutral variants in N within the same stratum,
        # so the transform is invariant to non-affine capacity-dependent distortion
        rank_i(v)   = empirical_CDF_N_stratum(z_i(v))

# Phase 2: Sparse copy resolution
for each variant v:
    candidates = []
    for each copy C_i:
        # sparse distinguishing bases: positions where C_i differs from >=1 other copy
        D_i = distinguishing_positions(C_i, {C_j}_{j!=i})
        # variant must fall in or within r bp of a distinguishing base to be assignable
        support_i = count(v.pos in D_i within r) + repeat_structure_support(v, C_i)
        candidates.append((i, support_i, z_i(v), rank_i(v)))
    # closed-form assignment rule: argmax support; ties broken by smallest |z| (most conservative)
    i* = argmax_i support_i  (tie: min |z_i|)
    if max support_i == 0: mark v as unresolved (copy-ambiguous)
    else: emit (v, i*, z_{i*}(v), rank_{i*}(v), confidence = support_{i*} / sum support)

# Phase 3: Decoder-invariant aggregation
for each locus L:
    # bootstrap over variants and null draws to get calibrated interval
    score_L = mean over resolved variants of rank_{i*}(v)   # within-model rank scale only
    CI_L    = bootstrap_percentile(score_L, R=200)
    # report null-panel size needed for target CI width: B_needed = ceil((z_{1-alpha/2} * sigma_null / target_halfwidth)^2)
Output: per-variant (copy_id, z-score, rank, confidence, resolved flag), per-locus calibrated score + CI
```

**Why this design.** We chose a matched-null z-score over raw likelihood differences because raw log-likelihoods scale with model capacity and training-set composition, which is exactly the failure Codar-DNA-Bench reports (Evo 2 40B below 7B after decoder calibration); the cost is that null sampling requires B=64 forward passes per variant-copy pair, which we accept because it removes the dominant confound. We chose an explicit sparse distinguishing-base assignment over a learned copy-classification head because the task's ground truth is defined by a small number of distinguishing bases and repeat-interruption structure, so a closed-form support rule is auditable and cannot overfit; the cost is that variants in perfectly identical copy regions are marked unresolved rather than guessed. We chose a decoder-invariant likelihood ratio (same M for ref and alt) over cross-model or cross-decoder normalization because decoder choice is an arbitrary interface parameter, not a property of the model; the cost is that we cannot compare scores across different models directly, only within-model calibrated z-scores, which we accept because the benchmark's claim is about model ranking after calibration. This is not a variant of LFB-style score averaging (E1) or retrieval-based copy matching: LFB marginalizes phylogenetic drift by averaging over selective-pressure-matched sequences, whereas CASCADE conditions on the model's own capacity-dependent null distribution and resolves copy identity from sparse distinguishing bases, a coupling between calibration and assignment that neither LFB nor nearest-neighbor copy lookup provides.

**Why it measures what we claim.** The matched-null z-score measures capacity- and context-invariant variant effect because the null panel is drawn from the same model's score distribution in the same GC/length/repeat stratum, under the assumption that the null distribution captures the model's capacity-dependent and context-dependent scoring bias; this assumption fails when the null stratum is too coarse (e.g., repeat interruptions not represented in the panel), in which case the z-score reflects residual compositional bias rather than biological effect. The external-anchor rank calibration measures capacity-invariant effect because neutral variants in N share the model's capacity-dependent distortion, under the assumption that neutral variants are exchangeable with the variant under test within a stratum; this assumption fails when the neutral anchor set is compositionally mismatched, in which case the rank reflects anchor-set bias rather than biological effect. The sparse distinguishing-base support measures copy identity because a variant is assignable to a copy only if it lies near a base that distinguishes that copy from its paralogs, under the assumption that distinguishing bases are the sufficient statistic for copy identity; this assumption fails when a variant falls in a region where copies are identical except for structural repeat-length differences not captured by base-level support, in which case the support reflects sequence proximity rather than true copy membership. The bootstrap CI measures score stability because it resamples both variants and null draws, under the assumption that variant and null sampling are exchangeable within a locus; this assumption fails when variants are clustered in one repeat copy, in which case the CI reflects within-copy variance rather than locus-level uncertainty.

## Contribution

(1) CASCADE, a scoring interface that jointly normalizes DNA language model likelihoods against a matched null panel and resolves variants to specific paralog/repeat copies via sparse distinguishing-base support, producing decoder-invariant z-scores with calibrated intervals. (2) A design principle: capacity-invariant variant effect scores require conditioning on the model's own null score distribution in the same compositional stratum, and copy-resolved assignment requires an explicit support rule over distinguishing bases rather than a global variant score. (3) An open evaluation protocol and reference implementation that reports per-variant copy assignment, unresolved-variant rate, and calibrated locus scores on homologous and repetitive human genome regions.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Codar-DNA-Bench controlled items (555 items) | Targets paralog discrimination, copy localization, tandem repeats |
| Dataset | Nucleotide Transformer / Genomic Benchmarks subset | Second benchmark family for ranking-change check |
| Dataset | Synthetic OU-evolution loci (known capacity/phylogenetic bias) | Grounds capacity-invariance claim by construction |
| Primary metric | Copy-resolved effect AUROC | Tests assignment and calibrated scoring jointly |
| Secondary metric | Model-ranking Spearman ρ vs. raw likelihood | Tests whether calibration changes model ordering |
| Baseline | Raw log-likelihood delta | Represents current fixed-decoder scoring practice |
| Baseline | LFB score averaging | Tests whether calibration alone suffices |
| Baseline | Nearest-neighbor copy lookup | Tests whether learned assignment beats sparse support |
| Ablation-of-ours | CASCADE without matched-null z-score | Isolates capacity normalization contribution |
| Ablation-of-ours | CASCADE with shuffled-stratum null (model-agnostic) | Tests whether capacity-dependent null is the novel ingredient |
| Ablation-of-ours | CASCADE without external-anchor rank calibration | Isolates non-affine calibration contribution |

### Why this setup validates the claim

Codar-DNA-Bench is the right substrate because its items are built around the exact failure modes CASCADE claims to address: paralog discrimination, copy localization, rearrangements, haplotype recombination, and tandem repeats with distinguishing bases and interruption structure. The metric choice is deliberate: a copy-resolved effect AUROC can only be high if both the assignment step and the calibrated score are correct, so it detects the coupling the idea claims, whereas a locus-level aggregate could hide assignment errors behind averaging. Raw log-likelihood delta tests the sub-claim that uncalibrated scores are capacity- and context-confounded; LFB tests whether phylogenetic averaging alone removes that confound; nearest-neighbor lookup tests whether sparse distinguishing-base support is a better assignment rule than embedding similarity. The matched-null ablation is the key falsifier: if removing capacity normalization does not degrade performance, the central calibration claim is unsupported regardless of overall numbers. The shuffled-stratum null ablation directly tests the load-bearing assumption that the capacity-dependent null is the novel ingredient rather than generic z-scoring. The external-anchor rank calibration ablation tests whether non-affine capacity-dependent distortion (the Evo 2 40B vs. 7B ranking reversal) is removed by a monotone transform rather than a mean/std shift. The synthetic OU-evolution experiment grounds the capacity-invariance claim by construction, where capacity and phylogenetic bias are known. The second benchmark family (Nucleotide Transformer / Genomic Benchmarks subset) tests whether model rankings change relative to raw likelihood, establishing community-level impact.

### Expected outcome and causal chain

**vs. Raw log-likelihood delta** — On a case where a variant sits in a repeat whose GC content and length differ from the model's pretraining mode, the baseline produces a large raw delta driven by compositional surprise rather than the distinguishing base, because its score scales with model capacity and training-set composition. Our method instead centers and scales that delta against a matched null panel drawn from the same stratum, so the compositional component cancels and the residual reflects the variant's effect. We expect a clear gap on composition-shifted repeat items with near-parity on composition-matched items.

**vs. LFB score averaging** — On a case where two paralogs differ at a few bases but share selective pressure, the baseline produces an averaged score that blurs which copy the variant belongs to, because LFB marginalizes drift over selective-pressure-matched sequences without resolving copy identity. Our method instead assigns the variant to a copy using sparse distinguishing-base support before scoring, so the averaged quantity is conditioned on the correct copy. We expect the gap to concentrate on copy-localization and paralog-discrimination items rather than on simple effect-size items.

**vs. Nearest-neighbor copy lookup** — On a case where a variant lies near a repeat interruption that distinguishes copies structurally but not by local sequence similarity, the baseline produces an assignment to the wrong copy, because embedding proximity reflects overall sequence similarity rather than the sparse bases that define copy identity. Our method instead requires support from distinguishing positions within the match radius or repeat-structure support, and marks ambiguous cases unresolved rather than guessing. We expect higher assignment precision on interrupted-repeat items and a higher unresolved rate on genuinely identical regions.

**vs. CASCADE without matched-null z-score** — On a composition-shifted repeat item, the ablation retains the raw delta and therefore inherits the capacity- and context-dependent bias; we expect its AUROC to fall toward the raw-likelihood baseline on composition-shifted items while remaining close to full CASCADE on composition-matched items. If the ablation matches full CASCADE across all subsets, the central calibration claim is unsupported.

**vs. CASCADE with shuffled-stratum null** — On a locus where the model's capacity-dependent score distribution differs from a model-agnostic shuffled-stratum distribution, the shuffled null cannot absorb the capacity-dependent bias; we expect its z-scores to be less invariant across model sizes (larger spread of per-model AUROC) than the capacity-dependent null. If the shuffled null matches the capacity-dependent null, the novel ingredient is generic z-scoring rather than the capacity-dependent null.

**vs. CASCADE without external-anchor rank calibration** — On the Evo 2 40B vs. 7B comparison where the distortion is a ranking reversal rather than a mean/variance shift, the mean/std z-score alone cannot remove the non-affine distortion; we expect the rank-calibrated version to reduce the 40B-minus-7B gap relative to the uncalibrated z-score. If the rank calibration does not change the ranking gap, the non-affine calibration claim is unsupported.

### What would falsify this idea

If the matched-null ablation performs as well as full CASCADE across all subsets, or if CASCADE's gain over raw log-likelihood delta is uniform across composition-matched and composition-shifted items rather than concentrated where the predicted capacity and context confound occurs, the central calibration claim is wrong. Likewise, if nearest-neighbor lookup matches CASCADE on interrupted-repeat items, the sparse distinguishing-base assignment mechanism is not doing the work claimed; and if the shuffled-stratum null matches the capacity-dependent null, the capacity-dependent null is not the novel ingredient.

## References

1. Codar-DNA-Bench: systematic evaluation of DNA language models on homologous and repetitive regions of the human genome
