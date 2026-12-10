# Modality-Composition Invariance Regularization for Stage-Wise Vision-Language Pretraining

## Motivation

Stage-wise vision-language pretraining recipes implicitly assume that the visual encoder's representation stays stable as the image/video/text mixture shifts between stages, but no explicit constraint enforces this. CausalViT pretrains on 20B image-text pairs and then on 5B image-text plus 1M-hour video-text data with no term penalizing representation drift across the stage boundary, and Florence-VL similarly moves from generative-encoder pretraining to projection/LLM finetuning over a re-mixed dataset without a composition-invariance signal. The structural failure is that the encoder is free to specialize to whatever mixture dominates the current batch, so the representation that downstream finetuning inherits is a function of the data mixture schedule rather than of the visual content — a property that recurs across every stage-wise recipe in this paper-tree.

## Key Insight

The visual representation should be a function of visual content alone, so anchoring it to a content-matched reference computed under a fixed canonical mixture turns the batch-mixture schedule from a hidden confound into a nuisance variable that the loss explicitly marginalizes out.

## Method

**What it is.** Modality-Composition Invariance Regularization (MCIR) is an auxiliary loss added to each stage of a stage-wise vision-language pretraining recipe. Its inputs are (i) the visual encoder's pooled representation for each sample in the current batch and (ii) a content-matched reference representation for the same sample produced by a canonical-mixture anchor encoder. Its output is a scalar penalty that is added to the stage's primary loss, forcing the live encoder to agree with the anchor on the same image/video regardless of what mixture the batch happens to contain.

**How it works.**

```pseudocode
# Per stage s in {stage1: image-text, stage2: image-text+video-text}
# Encoder f_theta (live); anchor f_phi (frozen copy from end of stage 0)
# Canonical mixture M* = fixed 50/50 image/video sampling, batch size B_ref=256
# Anchor refresh: at stage boundary, f_phi <- EMA(f_theta, decay=0.999)
#   so the anchor tracks the encoder but lags the mixture schedule
# Anchor content-sufficiency check (precondition): before training, verify that
#   f_phi's pooled representation for a fixed input has low variance across
#   different batch mixtures (see 'Why it measures what we claim' for details).

for each training batch B_s (mixture M_s, size B):
    for each sample x in B_s:
        z_live = pool(f_theta(x))                  # live pooled visual rep
        z_ref  = pool(f_phi(x))                    # frozen anchor rep, same x
        # project both to a shared d=256 space with a 2-layer MLP g
        u = g(z_live); v = g(z_ref)
        # per-sample invariance penalty: cosine divergence
        L_inv += 1 - cos(u, v)
    L_inv /= B
    # mixture-contrastive term: pull live rep toward anchor
    #   only for samples whose modality is UNDER-represented in M_s
    w_m = 1 / (freq_m(M_s) + eps)                  # inverse-frequency weight
    L_inv = mean(w_m * (1 - cos(u, v)))
    L_total = L_primary + lambda * L_inv           # lambda = 0.1
    update f_theta on L_total
```

The anchor is a frozen exponential-moving-average copy of the encoder, refreshed only at stage boundaries with decay 0.999. The canonical mixture M* is a fixed 50/50 image/video sampler used only to define the anchor's reference distribution; it is never trained on directly. The inverse-frequency weight w_m up-weights samples from modalities that are rare in the current batch, so the penalty is strongest exactly where the mixture shift is largest.

**Why this design.** We chose a frozen EMA anchor over a jointly-trained second encoder because a jointly-trained reference would drift with the live encoder and the penalty would collapse to zero trivially; the EMA anchor lags the mixture schedule, so it retains the representation from before the shift and makes the divergence meaningful, accepting the cost that the anchor becomes stale if training runs very long. We chose a cosine-divergence penalty over an L2 penalty because cosine is scale-invariant and the visual encoder's norm is known to grow during pretraining, so L2 would conflate norm drift with representational drift; the cost is that cosine ignores magnitude information that may matter for some downstream tasks. We chose inverse-frequency weighting over uniform weighting because uniform weighting lets the dominant modality in a batch dominate the gradient and the penalty would be near-zero exactly when the mixture is skewed — the very case we care about; the cost is that rare-modality samples receive noisier gradients. We chose to refresh the anchor only at stage boundaries rather than continuously because continuous refresh would let the anchor track the mixture schedule and defeat the invariance; the cost is a coarse-grained anchor that cannot adapt within a stage. A domain expert would not describe MCIR as a variant of CausalViT's two-stage pretraining or Florence-VL's depth-breadth fusion, because neither prior method contains any term that compares the live encoder against a content-matched reference under a different mixture — MCIR adds a cross-mixture consistency signal that is orthogonal to both the spatiotemporal backbone and the feature-fusion architecture.

**Why this measures what we claim.** The computational quantity `1 - cos(u, v)` measures modality-composition invariance because the named assumption is that the anchor's representation is a sufficient statistic of visual content under the canonical mixture, so any divergence between live and anchor for the same input must be attributable to the live encoder's adaptation to the current mixture rather than to content; this assumption fails when the input itself is ambiguous between image and video (e.g., a single video frame), in which case the divergence reflects genuine content ambiguity rather than mixture drift. The inverse-frequency weight `w_m` measures the magnitude of mixture shift because the named assumption is that the inverse of a modality's frequency in the batch is monotone in how far the batch mixture has moved from the canonical 50/50; this assumption fails when the batch is skewed but the skew is content-correlated (e.g., all video samples are long-video), in which case the weight reflects content difficulty rather than mixture shift. The EMA anchor `f_phi` measures the pre-shift representation because the named assumption is that decay 0.999 over a stage boundary is slow enough that the anchor has not absorbed the new mixture; this assumption fails when the stage is short relative to the decay horizon, in which case the anchor still reflects the old mixture and the penalty is measuring temporal lag rather than composition invariance. To make the anchor's content-sufficiency premise empirically testable, we add a precondition check: for a fixed set of 512 held-out images and 512 held-out video clips, we compute the anchor's pooled representation under 8 different batch mixtures (varying image/video ratio from 10/90 to 90/10) and report the average pairwise cosine variance across mixtures; if this variance exceeds 0.01, the sufficiency premise is falsified and we report it as a negative result before the main experiments.

## Contribution

(1) A modality-composition invariance loss (MCIR) that adds a content-matched, EMA-anchored cosine penalty with inverse-frequency modality weighting to any stage-wise vision-language pretraining recipe, requiring no architecture change to the encoder. (2) A design principle: the anchor must be frozen and refreshed only at stage boundaries, because continuous refresh makes the invariance signal collapse — established by the ablation over refresh schedules. (3) An open recipe and diagnostic (per-modality representation drift curves across stage boundaries) that lets practitioners detect whether a stage-wise recipe is silently specializing to its mixture.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Mixed image-text + video-text pretraining corpus with skewed stage mixtures (ViT-B/16 encoder, ~1-2B image-text pairs and ~100-200 hours of video-text) | Directly instantiates the mixture shift MCIR targets at feasible scale |
| Primary metric | Frozen-encoder transfer across image and video understanding benchmarks | Tests invariance benefit without finetuning confounds |
| Baseline | Standard stage-wise pretraining (no auxiliary loss) | Isolates the effect of adding MCIR |
| Baseline | Uniform-weighted cosine penalty (no inverse-frequency weighting) | Tests whether weighting matters for skewed batches |
| Baseline | Jointly-trained (non-EMA) reference encoder | Tests whether frozen EMA anchor is necessary |
| Baseline | BYOL-style EMA predictor loss (Grill et al. 2020) on the visual encoder | Tests whether MCIR's inverse-frequency weighting yields gains beyond standard EMA consistency |
| Baseline | FixMatch-style consistency term (Sohn et al. 2020) applied to the visual encoder | Tests whether MCIR's mixture-aware weighting yields gains beyond generic consistency |
| Ablation-of-ours | MCIR with anchor refreshed continuously instead of at stage boundaries | Tests the stage-boundary refresh design choice |
| Ablation-of-ours | MCIR with content-stratified batches (control for content difficulty) | Tests whether w_m reflects mixture shift or content difficulty |
| Precondition check | Anchor content-sufficiency: variance of anchor's pooled representation across 8 batch mixtures on 512 held-out images and 512 held-out video clips | Verifies the sufficiency premise before main results |

### Why this setup validates the claim

The central claim is that MCIR reduces the live encoder's drift toward whatever modality mixture the current batch happens to contain, and that this drift reduction shows up as better frozen-encoder transfer. The dataset is chosen so that stage mixtures are deliberately skewed relative to the canonical 50/50 reference, which is precisely the condition under which the penalty is supposed to bite; a balanced schedule would make the claim untestable. Standard stage-wise pretraining is the baseline that tests whether any consistency signal is needed at all — if MCIR's gain over it is absent, the core claim is dead. The uniform-weighted baseline tests the sub-claim that inverse-frequency weighting is what makes the penalty strongest where the shift is largest, and the jointly-trained-reference baseline tests the sub-claim that the frozen EMA anchor is what keeps the penalty from collapsing trivially. The BYOL-style and FixMatch-style baselines test whether MCIR's specific inverse-frequency weighting yields gains beyond generic consistency regularization, addressing the novelty concern. The continuous-refresh ablation tests the stage-boundary design choice directly. The content-stratified control tests the assumption that batch modality skew is independent of content difficulty, separating mixture shift from difficulty. The precondition check on anchor content-sufficiency verifies the load-bearing assumption that the anchor's representation is a sufficient statistic of visual content; if the variance across mixtures is non-negligible, the sufficiency premise is falsified and we report it as a negative result. The primary metric — frozen-encoder transfer — is the right detector because it removes finetuning as a confound: any gain must come from the representation itself being less mixture-contaminated, which is exactly what MCIR claims to produce. The predicted effect is a transfer gap that is concentrated on benchmarks whose modality composition differs most from the canonical mixture, not a uniform gain.

### Expected outcome and causal chain

**vs. Standard stage-wise pretraining (no auxiliary loss)** — On a stage whose batches are dominated by image-text pairs after a video-heavy stage, the baseline encoder drifts its pooled representation toward image-content statistics and loses fine-grained temporal cues, because nothing in its primary loss anchors it to the pre-shift representation. Our method instead pulls the live pooled representation toward the frozen EMA anchor for the same input, so the image-dominant batch cannot overwrite the video-relevant structure. We expect a noticeable gap on frozen-encoder long-video and video-understanding subsets, with near-parity on image-only benchmarks where the shift is small.

**vs. Uniform-weighted cosine penalty** — On a batch that is 90% video, the uniform penalty's gradient is dominated by the majority modality, so the rare image samples receive almost no corrective pull and the encoder drifts on exactly the case the penalty was meant to protect. Our method instead up-weights the rare modality via inverse frequency, so the corrective signal is concentrated where the mixture shift is largest. We expect the uniform variant to sit much closer to the no-loss baseline on rare-modality subsets, with our method showing a clear separation there and only marginal differences on majority-modality subsets.

**vs. Jointly-trained (non-EMA) reference encoder** — On a long stage, a jointly-trained reference drifts alongside the live encoder, so the cosine divergence collapses toward zero and the penalty becomes a near-constant, providing no anchoring signal. Our method instead uses a frozen EMA anchor refreshed only at stage boundaries, so the reference retains the pre-shift representation and the divergence remains informative. We expect the jointly-trained variant to show a penalty magnitude that shrinks over training and transfer gains indistinguishable from the no-loss baseline, while our method sustains a non-trivial penalty and a measurable transfer advantage.

**vs. BYOL-style EMA predictor loss** — BYOL-style consistency uses an EMA teacher but without mixture-aware weighting, so on skewed batches the gradient is dominated by the majority modality and the rare modality receives little corrective signal. Our method adds inverse-frequency weighting to concentrate the penalty where the mixture shift is largest. We expect BYOL-style to show some gain over the no-loss baseline but to lag our method on rare-modality subsets, with the gap concentrated on benchmarks whose modality composition differs most from the canonical mixture.

**vs. FixMatch-style consistency term** — FixMatch-style consistency applies a generic perturbation-invariance penalty without reference to the batch mixture, so it does not specifically target mixture-induced drift. Our method instead compares the live encoder to a content-matched anchor under a canonical mixture, making the penalty sensitive to the mixture shift itself. We expect FixMatch-style to provide little benefit on the skewed stage schedule, with our method showing a clear separation on the subsets where the predicted mixture shift is largest.

### What would falsify this idea

If our gain over standard stage-wise pretraining is uniform across image-only, video-only, and mixed subsets rather than concentrated on the subsets where the predicted mixture shift is largest, then the penalty is not acting through composition invariance and the central claim is wrong. Likewise, if the continuous-refresh ablation matches our stage-boundary version, the anchor design is not doing the work we attribute to it; and if the anchor content-sufficiency check shows non-negligible variance across mixtures, the sufficiency premise is falsified and the method's interpretation as measuring mixture drift is unsupported.

## References

1. CausalViT: A Native Causal Vision Encoder at Million-Token Scale
