# Shift-Monotone Calibration of Omnimodal Bi-Encoder Distillation via Perturbed Interleaved Triplets

## Motivation

Multi-teacher distillation pipelines for omnimodal embedding models, exemplified by WeMM-Embedding-Omni's three-stage alignment/distillation/joint-training recipe, enforce teacher agreement only on in-distribution MMEB-v3/MAEB/MVEB pairs, so the learned cosine kernel has no constraint tying its ranking of anchor-positive versus anchor-negative pairs to be stable under controlled distribution shift. Structurally, distillation transfers teacher scores as pointwise regression targets on clean inputs, and no term in the loss references a perturbed counterpart of the same triplet, so the embedding metric can reorder pairs freely whenever corruption, occlusion, or paraphrase moves an input off the teacher-supervised manifold. This leaves the OOD ranking semantics of the bi-encoder uncalibrated even as in-distribution scores improve.

## Key Insight

A monotonicity constraint on the cosine margin between anchor-positive and anchor-negative pairs across matched clean/perturbed views is a sufficient condition for rank-preserving calibration, and it can be imposed as a pairwise hinge on margin differences without ever needing teacher labels on the perturbed views.

## Method

## SMCD: Shift-Monotone Calibration Distillation

**(A) What it is.** SMCD is an additional loss term plugged into the multi-teacher distillation stage of an omnimodal bi-encoder (the WeMM-Embedding-Omni three-stage pipeline is retained unchanged in architecture and data). Inputs: a batch of interleaved multimodal triplets $(a, p, n)$ — anchor, positive, negative, each possibly containing text, image, audio, or audio-visual video — plus a stochastic shift operator family $\mathcal{T}$ that is *validated per-triplet* to preserve the anchor-positive-vs-anchor-negative ordering (see step 2). Outputs: a scalar calibration loss $\mathcal{L}_{\text{SMCD}}$ summed with the existing distillation and contrastive losses; no new parameters, no new teacher, no change to the encoder or output dimension.

**(B) How it works.**

```pseudocode
Input: triplet (a, p, n); shift family T = {audio_corrupt, visual_occlude, text_paraphrase}; margin temperature tau = 0.07; monotonicity slack delta = 0.05; shift-strength schedule s in [0, 0.6]

1. Encode clean triplet:
     ea, ep, en = Encoder(a), Encoder(p), Encoder(n)
     m_clean = cos(ea, ep)/tau - cos(ea, en)/tau        # clean margin

2. Sample ONE shift operator t ~ T, matched by modality content of the triplet, and VALIDATE that t preserves the triplet ordering:
     - text_paraphrase: accept only if an NLI filter (DeBERTa-v3-large MNLI) assigns P(entailment) >= 0.8 for (a -> p) and P(contradiction) >= 0.8 for (a -> n) on the paraphrased texts; otherwise resample up to 3 times, then skip SMCD for this triplet.
     - visual_occlude: accept only if the occlusion mask (random rectangle covering 10-30% of pixels) does not intersect the grounding box of the discriminative object for a and p, and does intersect the grounding box for n; otherwise resample up to 3 times, then skip.
     - audio_corrupt: accept only if the corruption (additive Gaussian noise at SNR 5-15 dB) leaves the audio event label unchanged as verified by a frozen audio tagger (PANNs) with confidence >= 0.7; otherwise resample up to 3 times, then skip.
     (a', p', n') = t(a, p, n)                            # same operator on all three, preserving pair identity

3. Encode perturbed triplet with the SAME encoder (shared weights, no EMA copy):
     ea', ep', en' = Encoder(a'), Encoder(p'), Encoder(n')
     m_shift = cos(ea', ep')/tau - cos(ea', en')/tau

4. Monotone calibration hinge (two-sided in sign, one-sided in magnitude: penalize only margin INVERSION, i.e. sign flip of m_shift relative to m_clean):
     L_cal = max(0, -sign(m_clean) * m_shift)            # if m_shift has opposite sign to m_clean, penalize

5. Teacher-consistency anchor on the perturbed view (stops the hinge from being satisfied by collapsing both margins):
     L_anchor = || m_shift - sg(m_clean) ||^2             # sg = stop-gradient on clean margin

6. L_SMCD = L_cal + lambda_anchor * L_anchor,  lambda_anchor = 0.5

7. Total distillation-stage loss:
     L = L_distill_teachers + L_contrastive + beta * L_SMCD,  beta = 0.1 (linear warmup over first 5% steps)
```

**(C) Why this design.** We chose a hinge on the *sign of the margin* rather than a symmetric penalty on each cosine because we only need the ranking (sign of margin) to be preserved, and a symmetric penalty would fight the teacher's own in-distribution targets; the cost is that a uniformly degraded but still correctly ordered margin is not penalized, which is acceptable because the downstream retrieval metric is rank-based. We chose to apply the *same* shift operator to anchor, positive, and negative rather than independent per-element shifts because independent shifts change the semantic relation being scored and would make the monotonicity constraint vacuous; the cost is that this restricts the effective shift distribution to correlated corruptions, which we accept as the price of a well-posed constraint. We chose a stop-gradient teacher anchor on the perturbed margin instead of a full symmetric KL to the clean margin because a full KL would force the perturbed embedding to equal the clean embedding and destroy the encoder's ability to represent shift; the cost is that the anchor is weaker and must be paired with the hinge to prevent margin collapse. We chose to add SMCD only to the distillation stage rather than the alignment stage because the distillation stage is where teacher scores define the ranking semantics; the cost is that stage-1 alignment receives no calibration signal. A domain expert would not describe this as the standard 'augmentation + consistency loss' recipe (FixMatch-style or SimCLR-style) because those consistency losses match *representations* or *predictions* on augmented views, whereas SMCD constrains a *relative margin ordering between two distinct pairs* under a *matched* shift, which is a property of the triplet geometry that representation-consistency losses do not touch; nor is it 'distillation + augmentation' (anti-pattern 5) because the perturbed view is never supervised by a teacher — its only role is to define the monotonicity hinge.

**(D) Why it measures what we claim.** The quantity $m_{\text{clean}} - m_{\text{shift}}$ measures *shift-robust ranking calibration* because the assumption is that the matched shift operator $t$ is a nuisance transformation that should not change the semantic ordering of anchor-positive versus anchor-negative; this assumption fails when $t$ is semantically destructive (e.g., paraphrasing a negation, occluding the discriminative object), in which case the hinge penalizes a legitimate margin change and the metric reflects *semantic shift* rather than *nuisance shift*. To mitigate this, we validate each sampled operator with the per-triplet checks in step 2 (NLI filter for paraphrase, grounding-mask intersection for occlusion, audio tagger confidence for corruption) and skip SMCD for triplets where no operator passes; we report the fraction of skipped triplets per dataset. The quantity $\mathcal{L}_{\text{anchor}} = \|m_{\text{shift}} - \text{sg}(m_{\text{clean}})\|^2$ measures *prevention of margin collapse* because the assumption is that the clean margin is a valid target for the perturbed margin up to the slack $\delta$; this assumption fails when the clean margin is itself miscalibrated (e.g., a hard negative that is actually a false negative), in which case the anchor reinforces the teacher's error rather than correcting it. The choice of a *single matched* operator per triplet measures *operator-conditional calibration* because the assumption is that the sampled operator is representative of the test-time shift distribution; this assumption fails when test shifts are compositions of operators (e.g., simultaneous occlusion and paraphrase), in which case the metric reflects *single-operator* robustness only.

## Contribution

["A calibration-constrained distillation loss (SMCD) that adds a monotone-margin hinge over matched clean/perturbed interleaved triplets to an omnimodal bi-encoder's multi-teacher distillation stage, without new parameters, teachers, or architectural changes.", 'The design principle that shift-robust ranking calibration can be enforced as a *relative* margin-ordering constraint between two pairs under a shared shift operator, rather than as a representation-consistency constraint on each view, which decouples calibration from augmentation-invariance.', 'A shift-operator family and matched-triplet sampling protocol spanning audio corruption, visual occlusion, and text paraphrase for omnimodal (interleaved) inputs, applicable to any bi-encoder distillation pipeline.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | MMEB-v3 + MAEB/MVEB shift subsets (fixed 10k-triplet subset for training, full eval sets) | Omnimodal coverage where matched shifts are definable; fixed subset for feasibility |
| Primary metric | Shift-conditional retrieval rank (Recall@1 drop under shift) | Directly reads out margin-ordering preservation |
| Baseline | WeMM-Embedding-Omni (no SMCD) | Isolates the calibration term itself |
| Baseline | Cosine-consistency augmentation loss | Tests whether generic consistency already covers it |
| Baseline | Symmetric KL to clean margin | Tests one-sided hinge vs full matching |
| Ablation-of-ours | SMCD with independent per-element shifts | Tests matched-operator requirement |
| Ablation-of-ours | SMCD without per-triplet operator validation (step 2 checks removed) | Tests whether validation is load-bearing |

### Why this setup validates the claim

The central claim is narrow: adding a hinge on the *matched-shift margin sign* preserves anchor-positive vs anchor-negative ordering under nuisance corruption better than the unmodified three-stage distillation pipeline, and this is not already captured by generic consistency regularization. The dataset choice matters because MMEB-v3 plus the audio (MAEB) and audio-visual (MVEB) shift subsets are exactly the regimes where the same operator can be applied to anchor, positive, and negative while preserving pair identity — text paraphrase, visual occlusion, audio corruption — and where our per-triplet validation checks (NLI filter, grounding-mask intersection, audio tagger confidence) can be applied. The primary metric is the shift-conditional retrieval rank, not raw Recall@1, because the claim is about *ordering stability under shift*, and a model that is uniformly worse but equally ordered would show parity here, correctly not crediting SMCD. The no-SMCD baseline tests the core effect; the cosine-consistency baseline tests whether the FixMatch/SimCLR-style recipe already achieves it, which is the strongest competing explanation; the symmetric-KL baseline tests whether the sign-based hinge is doing real work versus full margin matching; the independent-shift ablation tests whether the matched-operator design is load-bearing or decorative; and the no-validation ablation tests whether the per-triplet operator validation is necessary to avoid penalizing legitimate semantic changes. Together these form a falsifiable grid: if SMCD's gain is real, it should concentrate on the shift subsets and be absent on clean in-distribution retrieval, and it should survive the cosine-consistency comparison but not the ablations.

### Expected outcome and causal chain

**vs. WeMM-Embedding-Omni (no SMCD)** — On a case where an audio-visual video anchor is paired with a correct text positive and a hard negative that differs only in one audio event, the baseline produces a clean margin that is large but silently collapses under audio corruption, because its distillation loss never sees the corrupted view and the teacher scores define ranking only on clean inputs. Our method instead encodes the same triplet under a matched audio-corrupt operator (validated by the audio tagger to preserve the event label) and penalizes margin sign inversion, because the hinge directly constrains ordering preservation. We expect a noticeable Recall@1 gain on the MAEB/MVEB shift subsets with near-parity on clean MMEB-v3, i.e. a gap concentrated exactly where the predicted failure mode lives.

**vs. Cosine-consistency augmentation loss** — On a case where a visual document anchor is occluded, the baseline produces embeddings that are pulled toward the clean embedding by a representation-matching penalty, because consistency losses match representations rather than the *relative* margin between two distinct pairs, so they can shrink both the positive and negative similarity together and leave the ordering fragile. Our method instead constrains only the margin sign, because the hinge is defined on the pair-geometry quantity that the retrieval metric actually reads. We expect SMCD to beat this baseline specifically on triplets with close hard negatives, with the gap shrinking where negatives are easy — a signature that the effect is ordering-specific, not generic robustness.

**vs. Symmetric KL to clean margin** — On a case where a paraphrased text positive legitimately shifts semantic content, the baseline produces a penalty that fights the teacher's in-distribution target and degrades clean retrieval, because full symmetric matching forces the perturbed margin to equal the clean margin even when the shift is semantically real. Our method instead only penalizes margin *sign inversion*, because the sign-based hinge tolerates benign margin movement. We expect SMCD to show comparable shift-subset gains but visibly better clean MMEB-v3 retention than the KL baseline — the diagnostic that the sign-based design is doing the work.

**vs. SMCD with independent per-element shifts** — On a case where anchor, positive, and negative are each shifted independently, the baseline produces a margin that is not comparable to the clean margin because the semantic relation being scored has changed, so the hinge becomes vacuous or harmful. Our method instead applies the same validated operator to all three, preserving pair identity. We expect the independent-shift ablation to show no gain over no-SMCD or even degradation, confirming that the matched-operator design is load-bearing.

**vs. SMCD without per-triplet operator validation** — On a case where a paraphrase flips negation, the baseline (no validation) penalizes a legitimate margin change, because the hinge treats any sign inversion as a failure even when the shift is semantically destructive. Our method instead skips such triplets via the NLI filter. We expect the no-validation ablation to show reduced gains on text-heavy subsets and a higher rate of false penalties, confirming that validation is necessary for the method to measure nuisance shift rather than semantic shift.

### What would falsify this idea

If SMCD's improvement over the no-SMCD baseline were uniform across clean and shift subsets rather than concentrated on the shift subsets, the claim that it measures shift-robust ranking calibration would be wrong. Likewise, if the independent-shift ablation matched the matched-operator version, or if the no-validation ablation matched the validated version, the matched-shift and validation designs would not be load-bearing and the central mechanism claim would fail.

## References

1. WeMM-Embedding-Omni: Pushing the Embedding Frontier Across Modalities, Tasks, and Scales
