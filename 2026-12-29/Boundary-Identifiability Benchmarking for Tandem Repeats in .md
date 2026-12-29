# Boundary-Identifiability Benchmarking for Tandem Repeats in DNA Language Models

## Motivation

Existing genomic benchmarks evaluate DNA language models on fixed task outputs, and Codar-DNA-Bench reports that alignment recovered all copy boundaries in 81 of 100 windows while no tested DNA language model did so in any window. This failure is structurally confounded because the benchmark scores fixed-decoder outputs without separating whether a model cannot identify a boundary from whether the boundary is actually identifiable under repeat-length padding and AGG/interruption variation, while locus-level summaries such as STRchive assume repeat-array length and locus annotation are sufficient descriptors. The field therefore lacks an explicit identifiability criterion that distinguishes genuine boundary-recovery ability from repeat-array length and interruption effects.

## Key Insight

A model's boundary-recovery ability is identifiable only when its predicted copy boundaries remain invariant across controlled repeat-length padding and AGG/interruption perturbations of the same underlying repeat item, so scoring boundary invariance under these interventions isolates boundary identification from array-length and interruption confounds.

## Method

## BIB-R (Boundary-Identifiability Benchmark for Repeats)

**(A) What it is.** BIB-R is a benchmark and scoring protocol that takes a set of controlled tandem-repeat items, each with a ground-truth copy-boundary annotation and a pair of controlled perturbations (repeat-length padding and AGG/interruption substitution), and outputs a per-model boundary-identifiability score that separates true boundary recovery from length and interruption effects. Inputs are repeat items, perturbation pairs, and model boundary predictions; outputs are an identifiability score, an invariance score, and a boundary-recovery score.

**Load-bearing assumption (stated explicitly).** BIB-R assumes that appending k repeat units and inserting an AGG/AAG interruption are coordinate-transform-equivalent interventions that leave the ground-truth copy-boundary structure unchanged, so any change in a model's mapped boundary predictions is attributable to its boundary representation rather than to the intervention itself or to the decoder. This assumption is not assumed to hold automatically: it is tested per item by an annotation-stability check (Phase 2b) and per model by a decoder-equivariance control (Phase 3b), and items or models that fail these checks are flagged rather than scored as if the assumption held.

**(B) How it works.**

```pseudocode
# Phase 1: Construct controlled repeat items
for each locus in {FMR1, RFC1, ATXN, ...}:
    item = (reference_sequence, copy_boundary_positions, interruption_sites)
    # Ground truth boundaries from alignment-based annotation
    # (alignment recovers boundaries; used only as annotation, not as model)
    # Item count: 200 items across 5 loci (pre-registered); pilot on 20 items
    # to estimate annotation effort before scaling.
    # Annotation protocol: two independent alignment tools; items with
    # inter-annotator boundary disagreement > 1 bp are flagged unstable.

# Phase 2: Generate controlled perturbation pairs
for each item:
    padded = item.sequence with k copies of the repeat unit appended
             (k in {1, 2, 4}; boundary positions shifted by k*unit_length)
    interrupted = item.sequence with AGG/AAG interruption inserted at
                  a specified site (interruption_site in item)
    # Each perturbation preserves the underlying copy-boundary structure
    # up to a known coordinate transform.
    # Interruption sites are restricted to positions verified by alignment
    # to lie strictly inside a repeat unit and at least 1 bp away from any
    # annotated boundary; sites overlapping a boundary are excluded.

# Phase 2b: Annotation-stability filter (tests the load-bearing assumption)
for each item:
    apply the same padding and interruption transforms to the
    alignment-derived annotations; measure fraction of items where
    alignment boundaries shift under the transforms.
    # Items whose alignment boundaries shift under either transform are
    # flagged annotation-unstable and excluded from the identifiability
    # score; the flag is reported per item.

# Phase 3: Elicit boundary predictions
for each model M and each sequence S in {item, padded, interrupted}:
    pred_boundaries = M.predict_boundaries(S)   # fixed decoder
    # Map predicted boundaries back to the item's coordinate frame
    # using the known coordinate transform (shift for padding;
    # identity for interruption).

# Phase 3b: Decoder-equivariance control (calibrates coordinate bias)
for each model M:
    apply the same padding shift to non-repeat control sequences with
    unambiguous boundaries; measure baseline drift = normalized boundary
    distance between mapped predictions on shifted vs. original controls.
    # Subtract baseline drift from the padding invariance term so that
    # distance reflects boundary representation rather than decoder
    # coordinate bias.

# Phase 4: Compute boundary-identifiability scores
for each item (excluding annotation-unstable items):
    recovery = F1(pred_boundaries(item), gt_boundaries(item))
    invariance_pad = 1 - max(0, normalized_boundary_distance(
        mapped(pred_boundaries(padded)), pred_boundaries(item))
        - baseline_drift(M))
    invariance_int = 1 - normalized_boundary_distance(
        mapped(pred_boundaries(interrupted)), pred_boundaries(item))
    identifiability = recovery * min(invariance_pad, invariance_int)
    # Report recovery and invariance as separate axes alongside the
    # multiplicative score; run a rank-agreement test against recovery F1.

# Aggregate per model
score(M) = mean over items of identifiability
```

The controlled perturbation pairs are the core operation: padding shifts every ground-truth boundary by a known offset and interruption inserts a known sequence change without altering the copy-boundary structure, so any prediction change under these interventions is attributable to the model's boundary representation rather than to the repeat's length or interruption content. The annotation-stability filter and decoder-equivariance control make the load-bearing assumption explicit and testable: items where alignment boundaries shift under the transforms are excluded, and each model's coordinate bias is estimated on non-repeat controls and subtracted before the padding invariance term is computed.

**(C) Why this design.** We chose controlled perturbation pairs over raw fixed-decoder scoring because Codar-DNA-Bench's fixed-decoder evaluation cannot separate boundary-recovery failure from length or interruption sensitivity, accepting the cost that perturbation construction requires curated repeat items with reliable boundary annotations. We chose a multiplicative identifiability score (recovery times minimum invariance) over an additive composite because a model that is invariant but wrong should not score well, accepting the cost that the score is sensitive to the weaker of the two invariance axes. We chose alignment-derived boundary annotations as ground truth over model-generated pseudo-labels because alignment recovered all boundaries in 81 of 100 windows in Codar-DNA-Bench, accepting the cost that alignment itself can fail on some repeat structures. We chose a fixed decoder over fine-tuned decoders because the benchmark targets pretrained boundary representations, accepting the cost that fine-tuning effects are measured separately rather than folded into the main score. We chose to add an annotation-stability filter and a decoder-equivariance control because the load-bearing assumption that perturbations are coordinate-transform-equivalent is not guaranteed for FMR1/RFC1-like loci or for non-translation-equivariant decoders, accepting the cost that some items and some model variance are excluded from the main score and reported separately. A domain expert would not describe BIB-R as a variant of Codar-DNA-Bench's fixed-decoder scoring because BIB-R introduces an intervention-based invariance criterion that Codar-DNA-Bench does not compute.

**(D) Why it measures what we claim.** The normalized boundary distance between mapped predictions on padded and original sequences measures boundary identifiability because the padding transform is a known coordinate shift that preserves ground-truth boundary structure, making any prediction change attributable to length sensitivity; this assumption fails when the model's decoder is not translation-equivariant, in which case the distance reflects decoder coordinate bias rather than boundary representation. The decoder-equivariance control estimates this bias on non-repeat controls and subtracts it, so the padding invariance term reflects boundary representation rather than coordinate bias; this calibration fails when control sequences differ from repeat sequences in a way that changes decoder behavior, in which case residual bias remains. The normalized boundary distance under interruption measures interruption-invariant boundary recovery because the interruption is inserted at a known site without altering copy-boundary structure, making any change attributable to interruption sensitivity; this assumption fails when the interruption site overlaps a true boundary, in which case the distance reflects annotation ambiguity rather than model failure. The annotation-stability filter tests whether alignment-derived annotations themselves shift under the same transforms; items that fail are excluded, so the score reflects model capability rather than annotation error; this filter fails when alignment is stable but wrong in a way that is not exposed by the transforms. The multiplicative identifiability score measures the conjunction of recovery and invariance because a boundary-identifying model must both recover boundaries and do so invariantly; this assumption fails when recovery and invariance are negatively correlated, in which case the product understates models that trade one for the other, which is why recovery and invariance are also reported as separate axes with a rank-agreement test against recovery F1.

## Contribution

(1) BIB-R, a boundary-identifiability benchmark and scoring protocol for tandem repeats that uses controlled repeat-length padding and AGG/interruption perturbation pairs to separate true copy-boundary recovery from length and interruption effects. (2) A design principle that boundary-recovery evaluation must be scored under intervention invariance rather than fixed-decoder output alone, with a multiplicative identifiability score combining recovery and invariance. (3) A curated set of controlled tandem-repeat items with ground-truth copy-boundary annotations and perturbation pairs for benchmarking DNA language models.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Codar-DNA-Bench tandem-repeat items (200 items, 5 loci; pilot 20) | Controlled repeat items with ground-truth boundaries |
| Primary metric | Boundary-identifiability score (decoder-calibrated, annotation-filtered) | Couples recovery with perturbation invariance |
| Baseline | Codar-DNA-Bench fixed-decoder scoring | Separates our invariance criterion from raw scoring |
| Baseline | Raw boundary-recovery F1 | Tests whether invariance adds signal beyond recovery |
| Baseline | Alignment-based boundary annotation | Reference ceiling for boundary recovery |
| Ablation-of-ours | Additive recovery-plus-invariance score | Tests multiplicative conjunction versus additive tradeoff |
| Ablation-of-ours | No decoder-equivariance calibration (raw padding invariance) | Tests whether coordinate-bias subtraction changes ranking |
| Ablation-of-ours | No annotation-stability filter (all items scored) | Tests whether unstable items confound identifiability |
| Control | Decoder-equivariance control on non-repeat sequences | Estimates coordinate bias separately from boundary representation |

### Why this setup validates the claim

The central claim is that boundary identifiability is a conjunction of two separable properties—true boundary recovery and invariance to controlled length/interruption perturbations—and that existing fixed-decoder scoring conflates these. Codar-DNA-Bench supplies the controlled repeat items and alignment-derived boundaries that make this testable: alignment recovers all boundaries in 81 of 100 windows, so it serves as a reference ceiling rather than a model. Raw boundary-recovery F1 tests the first sub-claim alone and should reward models that recover boundaries but drift under padding or interruption, while Codar-DNA-Bench fixed-decoder scoring tests whether our invariance criterion detects a failure mode that aggregate scoring misses. The multiplicative ablation tests whether conjunction, rather than additive tradeoff, is the right composition. The decoder-equivariance control and annotation-stability filter test the load-bearing assumption directly: if coordinate bias or annotation instability drives the invariance term, the calibrated and filtered scores will rank models differently from the uncalibrated and unfiltered scores. If the identifiability score does not separate models that recovery F1 and fixed-decoder scoring rank similarly, the claim that perturbation invariance is a distinct, measurable property fails.

### Expected outcome and causal chain

**vs. Codar-DNA-Bench fixed-decoder scoring** — On a tandem-repeat item where a model recovers the repeat array but shifts predicted boundaries when copies are appended, fixed-decoder scoring yields a high aggregate score because it never probes the length perturbation. Our method instead maps padded predictions back through the known coordinate shift, subtracts the decoder-equivariance baseline drift estimated on non-repeat controls, and computes normalized boundary distance, so the same length sensitivity directly lowers the invariance term. We expect a noticeable gap between identifiability and fixed-decoder scores concentrated on length-sensitive models, with parity on models already translation-equivariant.

**vs. Raw boundary-recovery F1** — On an item where AGG interruption is inserted inside a repeat unit, a model that recovers boundaries on the original but moves them near the interruption site still earns high recovery F1. Our method instead compares mapped interrupted predictions against original predictions, so interruption-induced drift reduces the invariance term even when recovery on the unperturbed sequence is high. We expect identifiability to rank such models lower than recovery F1 does, with the gap largest on interruption-sensitive items and near zero on models whose boundaries are interruption-invariant.

**vs. Alignment-based boundary annotation** — On a repeat structure where alignment mislabels a boundary, the annotation baseline produces a boundary set that no model can match, and recovery F1 penalizes every model equally. Our method instead treats alignment as annotation and exposes this through the annotation-stability filter: items whose alignment boundaries shift under the same padding and interruption transforms are flagged and excluded, so identifiability separates annotation-ambiguous items from genuinely model-sensitive items and gives a cleaner model ranking than raw F1 against alignment.

**vs. Ablation-of-ours (additive score)** — On an item where a model has high recovery but low invariance, the additive score can rank it above a model with moderate recovery and high invariance, while the multiplicative score penalizes the weaker axis. We expect the multiplicative score to rank models with both properties higher and to show a larger separation between models that trade recovery for invariance.

**vs. Ablation-of-ours (no decoder-equivariance calibration)** — On a model whose decoder is not translation-equivariant, the uncalibrated padding invariance term will be dominated by coordinate bias, producing a distance that does not reflect boundary representation. We expect the calibrated score to rank such models differently from the uncalibrated score, with the difference concentrated on models with high baseline drift on non-repeat controls.

**vs. Ablation-of-ours (no annotation-stability filter)** — On items where alignment boundaries shift under the transforms, the unfiltered score will penalize all models equally and inflate variance. We expect the filtered score to produce a cleaner ranking and to reduce the fraction of items where identifiability disagrees with recovery F1.

**vs. Decoder-equivariance control** — On non-repeat sequences with unambiguous boundaries, the control measures each model's coordinate bias under the same padding shift. We expect baseline drift to be near zero for translation-equivariant models and non-zero for models whose padding invariance term is otherwise confounded; subtracting it should increase the correlation between identifiability and held-out copy-localization performance.

### What would falsify this idea

If the identifiability score ranks models identically to raw recovery F1 and fixed-decoder scoring across all perturbation subsets, then the invariance criterion adds no diagnostic signal and the central claim that boundary identifiability is a separable conjunction is wrong. Likewise, if the additive ablation matches or outperforms the multiplicative score uniformly, or if the decoder-equivariance control and annotation-stability filter do not change rankings, the conjunction and calibration claims are falsified.

## References

1. Codar-DNA-Bench: systematic evaluation of DNA language models on homologous and repetitive regions of the human genome
