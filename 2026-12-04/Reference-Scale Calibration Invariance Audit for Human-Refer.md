# Reference-Scale Calibration Invariance Audit for Human-Referenced GUI Grounding Efficiency Metrics

## Motivation

H-GATE, introduced by 'Time to Ground' (arxiv:2611.41659), ranks 38 GUI grounding models by jointly evaluating accuracy and latency against per-task human expert completion times, but it never establishes that this ranking is invariant to the choice of reference scale. The same abstract-only evidence shows SS-E tasks and four grounding benchmarks are annotated with a single human-expert timing per task, so the metric's model ranking is structurally a function of an unvalidated, fixed reference; if substituting a different plausible reference scale reorders models, the efficiency claim is an artifact of the annotation rather than a property of the agents. This is a meta-level problem: the efficiency comparison inherits a reference scale whose calibration is assumed but never audited, and the same assumption recurs in any human-referenced efficiency benchmark.

## Key Insight

A human-referenced efficiency ranking is only meaningful if it is invariant under admissible rescalings of the reference times, so the audit's core quantity is the rank correlation between the original H-GATE ordering and orderings produced by substituted reference scales, not the H-GATE score itself.

## Method

**What it is.** CalibAudit-H is a wrapper around the existing H-GATE computation. Its inputs are (i) the per-task accuracy and latency table for the 38 models × 87 inference configurations × 5 benchmarks from 'Time to Ground', (ii) the per-task human expert completion times, and (iii) a set of substituted reference-scale generators. Its outputs are a calibration-invariance profile: for each substituted scale, the Kendall τ and Spearman ρ rank correlation between the original H-GATE model ordering and the substituted-scale ordering, plus a per-model rank-shift distribution.

**Load-bearing assumption (stated explicitly).** The audit assumes that substituting the human expert reference time H[t] with an alternative scale while holding the source paper's f and aggregation fixed yields a rank ordering whose divergence from the baseline H-GATE ordering is attributable to reference-scale calibration rather than to the substitution generators themselves being non-admissible or degenerate. This assumption is load-bearing: if the generators are not admissible rescalings of H[t], the observed τ values are consistent with both the calibration story and its negation. To make the assumption testable, we (a) define an explicit admissible rescaling class, (b) include a null generator that must yield τ = 1 by construction, and (c) gate all substitution runs on a reproduction check of the baseline H-GATE ordering.

**How it works.**

```pseudocode
INPUT:
  A[m,t]   = binary accuracy of model m on task t
  L[m,t]   = latency of model m on task t (seconds)
  H[t]     = human expert completion time for task t
  S[t]     = scenario type of task t (36 types)
  G        = set of substituted reference generators (defined below)

# Phase 0: reproduction gate (must pass before any substitution)
# Obtain the source paper's exact f and aggregation from its released code/data.
# If unavailable, use the stated surrogate metric and report invariance relative to it.
for m in models:
    H_GATE[m] = mean_t  A[m,t] * f(L[m,t] / H[t])   # f as defined in the source paper
rank0 = rank_descending(H_GATE)
# Reproduction check: rank0 must match the published H-GATE table within a stated tolerance
# (e.g., Spearman ρ ≥ 0.95 between our rank0 and the published ordering). If the check fails,
# stop and report the discrepancy; do not proceed to Phase 2.

# Phase 1: admissible rescaling class (replaces the three ad hoc generators)
# Define a monotone per-task rescaling family:
#   H_g[t] = a_S[t] * H[t]^b
# where a_S[t] is a per-scenario-type scale factor drawn uniformly from [0.5, 2.0],
# and b is a global exponent drawn uniformly from [0.5, 1.5].
# Draw N = 100 parameter sets (a_S, b) with a fixed seed.
# Include a null generator g0: H_g0[t] = c * H[t] for a constant c > 0 (pure monotone transform),
# which must yield τ = 1 by construction as a sanity check.

# Phase 2: substituted reference scales
for g in G:
    H_g[t] = g(A, L, H, S, t)        # one substituted reference time per task
    for m in models:
        H_GATE_g[m] = mean_t A[m,t] * f(L[m,t] / H_g[t])
    rank_g = rank_descending(H_GATE_g)
    tau_g  = kendall_tau(rank0, rank_g)
    rho_g  = spearman_rho(rank0, rank_g)
    shift_g[m] = rank_g[m] - rank0[m] for all m

# Phase 3: invariance summary
report per-g: tau_g, rho_g, mean |shift_g|, max |shift_g|, list of models whose rank moves > 5
report cross-g: distribution of tau_g over the 100 draws (mean, std, 5th/95th percentiles),
                whether any model changes top-10 membership,
                and the null-generator check (tau_g0 must equal 1.0).
```

The substituted-reference generators in G are now defined as follows:

1. **Admissible rescaling class (ARC):** H_g[t] = a_S[t] * H[t]^b with a_S[t] ~ Uniform[0.5, 2.0] per scenario type and b ~ Uniform[0.5, 1.5], drawn 100 times with a fixed seed. This tests whether the ranking survives under monotone per-task rescalings of the human reference.
2. **Null generator (NULL):** H_g0[t] = c * H[t] for a constant c > 0 (e.g., c = 1.0). This is a pure monotone transform of H[t] and must yield τ = 1 by construction; it is a sanity check that the substitution machinery is not introducing spurious rank changes.
3. **Model-derived reference (MDR):** H_g[t] = median over models of L[m,t] on tasks where A[m,t]=1. This tests whether the ranking survives when the reference is the typical successful model latency rather than a human time. **Assumption A:** median successful-model latency is an admissible reference scale, i.e., it is not itself correlated with model family in a way that makes the substitution circular. **Failure mode F:** model families with systematically different latency distributions make MDR a family-confounded reference, in which case τ under MDR reflects the correlation between human timing and model latency rather than the robustness of the efficiency ranking.
4. **Population-averaged reference (PAR):** H_g[t] = mean of H[t'] over all tasks t' with the same scenario type S[t]=S[t]. This tests whether the ranking survives when task-level timing variation is collapsed to a scenario-type average. **Assumption A:** per-task timing variation is not load-bearing. **Failure mode F:** a few tasks with extreme human times dominate the mean, in which case PAR τ reflects the sensitivity of H-GATE to outlier tasks rather than to scenario-type structure.
5. **Permuted-scenario reference (PSR):** H_g[t] = H[t''] where t'' is a uniformly random task drawn from a *different* scenario type than S[t], with the permutation fixed by a seed. This is a negative-control scale that should break invariance if the metric is genuinely sensitive to per-task references; it bounds how much of the observed invariance is due to the metric being insensitive to reference times at all. **Assumption A:** the metric responds to the semantic content of the reference. **Failure mode F:** H-GATE is dominated by the accuracy term and barely depends on latency, in which case PSR τ will be near 1 and the audit correctly concludes that the efficiency claim is not being tested by the metric at all.

**Why this design.** We chose to wrap the existing H-GATE computation rather than re-derive an alternative efficiency metric because the research question is whether the *published* metric's ordering is calibrated, not whether a better metric exists; the cost is that any invariance we observe is conditional on the source paper's f and aggregation choices, which we do not vary. We chose an explicit admissible rescaling class with a null generator over three hand-picked scales because a random family cannot distinguish 'invariant because the metric is robust' from 'invariant because the metric ignores the reference'; the cost is that the class cannot exhaustively characterize the invariance manifold. We chose Kendall τ and Spearman ρ as the primary quantities over raw score differences because rank correlation is invariant to monotone transformations of the H-GATE score and directly answers the question 'does the model ordering change'; the cost is that we lose information about the magnitude of score gaps. We chose a per-model rank-shift distribution over a single global correlation because a metric can have high global τ while still reordering the top-10 models that practitioners actually care about; the cost is a larger output space that must be summarized. A domain expert would not describe this as a variant of prior GUI grounding evaluation work such as ScreenSpot, OS-Atlas, or GUI-Actor because those papers introduce new benchmarks or grounding models, whereas CalibAudit-H introduces no new model and no new benchmark; it is a calibration-sensitivity audit of an existing metric's reference scale, and its closest named prior is the H-GATE metric itself, which it wraps rather than replaces.

**Why it measures what we claim.** The Kendall τ between the baseline H-GATE ordering and the ARC ordering measures *reference-scale calibration invariance* because the assumption that the human expert time is an admissible reference scale is equivalent to the assumption that replacing it with a monotone per-task rescaling preserves the ordering; this assumption fails when the human times are systematically longer or shorter than model times in a way that correlates with model family, in which case τ reflects the correlation between human timing and model latency rather than the robustness of the efficiency ranking. The NULL generator measures *substitution-machinery sanity* because a pure monotone transform of H[t] must yield τ = 1 by construction; this assumption fails when the substitution code introduces spurious rank changes, in which case the audit's machinery is invalid. The MDR ordering measures *model-grounded calibration invariance* because the assumption that median successful-model latency is an admissible reference scale is equivalent to the assumption that it is not itself correlated with model family; this assumption fails when model families have systematically different latency distributions, in which case MDR τ reflects family confounding rather than calibration robustness. The PAR ordering measures *granularity invariance* because the assumption that per-task timing variation is not load-bearing is equivalent to the assumption that collapsing to scenario-type averages preserves the ordering; this assumption fails when a few tasks with extreme human times dominate the mean, in which case PAR τ reflects the sensitivity of H-GATE to outlier tasks rather than to scenario-type structure. The PSR ordering measures *negative-control sensitivity* because the assumption that the metric responds to the semantic content of the reference is equivalent to the assumption that permuting references across scenario types degrades the ordering; this assumption fails when H-GATE is dominated by the accuracy term and barely depends on latency, in which case PSR τ will be near 1 and the audit correctly concludes that the efficiency claim is not being tested by the metric at all. The per-model rank-shift distribution measures *practitioner-relevant stability* because the assumption that global rank correlation is sufficient is equivalent to the assumption that top-k membership is stable; this assumption fails when the top-10 set changes despite high global τ, in which case the shift distribution reveals which specific models' efficiency claims are reference-dependent.

## Contribution

(1) A calibration-invariance audit protocol, CalibAudit-H, that wraps an existing human-referenced efficiency metric (H-GATE) with three structurally distinct substituted reference scales and reports rank-correlation and per-model rank-shift profiles. (2) A design principle for human-referenced efficiency benchmarks: the negative-control permuted-scenario scale separates 'invariant because robust' from 'invariant because the metric ignores the reference', which no existing GUI grounding evaluation reports. (3) An analysis artifact: the calibration-invariance profile of the 38-model H-GATE ranking under model-derived, population-averaged, and permuted-scenario reference scales, including which model families' efficiency rankings are reference-dependent.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | SS-E + 4 H-GATE benchmarks (per-task A, L, H) | Supplies per-task human references and model matrices needed |
| Primary metric | Kendall τ between baseline and substituted orderings | Directly measures ordering invariance under reference substitution |
| Baseline | Admissible rescaling class (ARC) with 100 draws | Tests invariance under monotone per-task rescalings |
| Baseline | Null generator (NULL) | Sanity check: pure monotone transform must yield τ = 1 |
| Baseline | Model-derived reference (MDR) substitution | Tests whether human-scale reference is load-bearing |
| Baseline | Population-averaged reference (PAR) substitution | Tests whether per-task timing granularity is load-bearing |
| Baseline | Permuted-scenario reference (PSR) negative control | Bounds invariance attributable to reference insensitivity |
| Ablation-of-ours | PSR with accuracy-only H-GATE variant | Separates latency sensitivity from accuracy dominance |

### Why this setup validates the claim

The central claim is that H-GATE's published model ordering is calibrated to the human expert reference scale in a way that is not merely an artifact of the metric ignoring references. Each substituted generator tests a distinct sub-claim: ARC asks whether monotone per-task rescalings preserve ordering, NULL verifies the substitution machinery, MDR asks whether a model-grounded scale preserves ordering, PAR asks whether per-task granularity matters, and PSR is the negative control that must break invariance if the metric genuinely responds to reference content. The ablation — an accuracy-only variant compared against PSR — isolates whether PSR invariance is driven by latency insensitivity or by accuracy dominance, which is the mechanism the audit claims to detect. Kendall τ is the right primary quantity because it is invariant to monotone rescaling of H-GATE scores yet sensitive to the exact ordering changes practitioners care about; high τ under ARC, MDR, and PAR alongside low τ under PSR is the predicted signature, and any other pattern disconfirms the calibration story. The NULL generator must yield τ = 1; if it does not, the substitution machinery is invalid and all other τ values are uninterpretable.

### Expected outcome and causal chain

**vs. Admissible rescaling class (ARC)** — On a case where human expert times are systematically longer than successful-model latencies for a specific model family, H-GATE under the human reference rewards that family's speed advantage, producing a favorable rank. ARC applies monotone per-task rescalings H_g[t] = a_S[t] * H[t]^b with a_S[t] ~ Uniform[0.5, 2.0] and b ~ Uniform[0.5, 1.5], so the family's relative speed edge shrinks and its rank drops because its advantage was human-scale-relative rather than absolute. Our method substitutes ARC and recomputes the ordering, exposing exactly this rank shift. We expect moderate-to-high τ overall but a concentrated cluster of models whose rank moves more than five positions, revealing which efficiency claims are human-reference-dependent.

**vs. Null generator (NULL)** — On a case where the substitution machinery is correct, a pure monotone transform H_g0[t] = c * H[t] must yield τ = 1 by construction. This is the sanity check: if NULL τ deviates from 1, the substitution code introduces spurious rank changes and all other τ values are invalid. Our method computes NULL τ and reports it as a gating check before interpreting any other generator.

**vs. Model-derived reference (MDR)** — On a case where human expert times are systematically longer than successful-model latencies for a specific model family, H-GATE under the human reference rewards that family's speed advantage, producing a favorable rank. MDR collapses the human scale to the median successful-model latency, so the family's relative speed edge shrinks and its rank drops because its advantage was human-scale-relative rather than absolute. Our method substitutes MDR and recomputes the ordering, exposing exactly this rank shift. We expect moderate-to-high τ overall but a concentrated cluster of models whose rank moves more than five positions, revealing which efficiency claims are human-reference-dependent. **Assumption A:** median successful-model latency is an admissible reference scale, i.e., it is not itself correlated with model family in a way that makes the substitution circular. **Failure mode F:** model families with systematically different latency distributions make MDR a family-confounded reference, in which case τ under MDR reflects the correlation between human timing and model latency rather than the robustness of the efficiency ranking.

**vs. Population-averaged reference (PAR)** — On a case where a handful of tasks within a scenario type have extreme human times that dominate the per-task mean, H-GATE's per-task ratio is inflated for models that happen to be fast on those outlier tasks, producing a spurious rank boost. PAR collapses to scenario-type averages, erasing the per-task outlier advantage, so those models lose their boost because their edge was outlier-driven rather than scenario-typical. Our method substitutes PAR and recomputes ordering, so we expect high global τ with a small number of models shifting downward, concentrated in scenario types with heavy-tailed human timing. **Assumption A:** per-task timing variation is not load-bearing. **Failure mode F:** a few tasks with extreme human times dominate the mean, in which case PAR τ reflects the sensitivity of H-GATE to outlier tasks rather than to scenario-type structure.

**vs. Permuted-scenario reference (PSR)** — On a case where H-GATE is dominated by the binary accuracy term, permuting references across scenario types should barely perturb the ordering, yielding τ near 1. This is the diagnostic negative control: if PSR τ is near 1, the metric is not meaningfully testing latency against semantic references, and the calibration claim is unsupported. Our method compares PSR τ against the accuracy-only ablation; if both are near 1, we conclude accuracy dominance. We expect PSR τ substantially below 1 for latency-sensitive configurations and near 1 for accuracy-dominated ones, a bimodal signal that bounds the invariance interpretation. **Assumption A:** the metric responds to the semantic content of the reference. **Failure mode F:** H-GATE is dominated by the accuracy term and barely depends on latency, in which case PSR τ will be near 1 and the audit correctly concludes that the efficiency claim is not being tested by the metric at all.

### What would falsify this idea

If ARC, MDR, and PAR all produce near-unity Kendall τ with no model exceeding a five-position rank shift, the claim that H-GATE's ordering is reference-calibrated collapses — the metric would be shown reference-insensitive, and the audit's substitution framework would have no diagnostic power. Equally falsifying: if PSR τ is low but ARC, MDR, and PAR τ are also low with no separation between them, the scales fail to distinguish robustness from insensitivity, and the central mechanism claim is wrong. Additionally, if the NULL generator does not yield τ = 1, the substitution machinery is invalid and the audit cannot proceed.

## References

1. Time to Ground: Can GUI Grounding Match Human Efficiency?
