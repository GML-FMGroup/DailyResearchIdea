# Concept-Anchor Contrastive Invariance for Shared Code-Space Multimodal Generation

## Motivation

Unified multimodal generators such as Qwen-SVG, Janus, LMFusion, Show-o, and Show-o2 all rely on a shared transformer backbone or shared self-attention to align modality-specific representations, but none enforces an explicit cross-modal semantic alignment invariant: the same concept can decode to non-equivalent outputs across CodeImage, CodeAudio, and CodeLanguage because alignment is only implicit in architecture sharing. Qwen-SVG in particular places vision, language, and audio into one code document without any constraint that a concept expressed in one modality's code space maps to the same meaning in another's, so the shared document can be internally inconsistent. The root cause is structural: modality-specific code spaces are learned independently and only co-trained through a shared sequence, which does not guarantee that a concept anchor decodes to semantically equivalent content across modalities.

## Key Insight

A small set of learnable concept anchors, projected into each modality-specific code space through modality-specific adapters, creates a shared low-dimensional invariant subspace in which cross-modal semantic equivalence is directly enforced by a contrastive invariance loss, so alignment becomes an explicit constraint on the code spaces rather than an emergent byproduct of a shared backbone.

## Method

**What it is.** We introduce CACI (Concept-Anchor Contrastive Invariance), a training framework for Qwen-SVG-style shared code-document generation that adds a set of K=256 learnable concept anchors and modality-specific adapters, and enforces that each anchor decodes to semantically equivalent outputs across CodeLanguage, CodeImage, and CodeAudio via a contrastive invariance loss. Inputs are the standard Qwen-SVG code-document training batches (text, image, audio code sequences); outputs are the same generated code documents plus an auxiliary anchor-invariance objective that shapes the modality code spaces during training.

**Load-bearing assumption (stated explicitly).** CACI assumes that a single frozen evaluator F_m per modality maps decoded outputs into a shared semantic embedding space in which cosine similarity equals cross-modal semantic equivalence, so that minimizing the decoded-anchor contrastive loss installs a genuine cross-modal concept invariant rather than fitting the evaluators' shared biases. This assumption fails when F_m are independently pretrained per modality and are not calibrated to each other (the modality-gap / hubness problem: CLIP-style evaluators are text-dominant and underweight non-lexical audio-visual content), in which case L_inv can be driven to zero by collapsing anchors onto whatever directions the evaluators happen to share, reflecting evaluator bias rather than true equivalence. To make this assumption testable and to guard against its failure, CACI adds a calibration gate (Phase 0) and a per-modality evaluator-bias diagnostic (Phase 3b), specified below.

**How it works.**

```pseudocode
# Hyperparameters: K=256 anchors, d_a=128 anchor dim, tau=0.07 temperature, lambda_inv=0.5, lambda_rec=1.0
# Modalities M = {lang, image, audio}
# Calibration set: 512 held-out anchor concepts with human-annotated cross-modal equivalence labels
# Evaluator-bias threshold: delta_bias = 0.15 (max allowed gap between per-modality retrieval@1 and mean)

# Phase 0: Evaluator calibration gate (run once before training; re-run every 10k steps)
# For each modality m, frozen evaluator F_m maps decoded outputs to d_s=512-dim embeddings.
# Train a small shared projection head H: R^{d_s} -> R^{d_s} (2-layer MLP, hidden=1024, GeLU) on the 512-concept calibration set
# with a symmetric InfoNCE retrieval objective (tau=0.07) over all modality pairs, using only calibration data.
# Verify on a disjoint 128-concept held-out split: per-modality retrieval@1 must be within delta_bias of the mean.
# If any modality's retrieval@1 falls below mean - delta_bias, fall back to a learned shared evaluator F_shared
# (same 2-layer MLP architecture, trained on calibration set with the same InfoNCE objective) for that modality.
# The calibrated evaluator is F'_m = H o F_m (or F_shared if fallback triggered).

# Phase 1: Anchor and adapter initialization
A = LearnableMatrix(K, d_a)                      # concept anchors, shared across modalities
for m in M:
    E_m = Encoder_m                                   # frozen Qwen-SVG modality encoder
    P_m = Adapter_m(A) -> R^{K x d_m}                 # modality-specific projection of anchors into code space
                                                      # Adapter_m: 2-layer MLP, hidden=256, GeLU, output dim d_m

# Phase 2: Per-batch anchor decoding (training step)
# Per step, sample a random subset S of 32 anchors from K=256 (feasibility: reduces decode cost 8x).
# Maintain an EMA anchor bank A_ema (decay=0.999) for stable negatives.
for each training batch B of code documents:
    S = random subset of 32 anchors from {1..K}
    for m in M:
        z_m = E_m(B_m)                                # modality-specific code embeddings, shape (N, d_m)
        a_m = P_m[S]                                  # projected anchors in modality m code space, shape (|S|, d_m)
        # Decode each projected anchor through the modality decoder to a rendered output
        y_m[k] = Decoder_m(a_m[k]) for k in S         # e.g., rendered image/audio/text for anchor k
        # Semantic embedding of decoded output via calibrated evaluator F'_m
        s_m[k] = F'_m(y_m[k])                         # semantic embedding, shape (|S|, d_s)
        # Renderability gate: if Decoder_m(y_m[k]) fails to produce a valid output (e.g., empty audio, blank image),
        # set gate_m[k]=0 and exclude anchor k from L_inv for modality m; else gate_m[k]=1.

    # Phase 3: Contrastive invariance loss across modalities
    # For each anchor k in S with gate_m[k]=1 for all m, its semantic embeddings across modalities should be close;
    # embeddings of different anchors (from S and EMA bank) should be far.
    L_inv = 0
    for anchor k in S with all gates=1:
        positives = {s_m[k] for m in M}
        negatives = {s_m[j] for j in S, j != k, m in M} U {s_m[j] for j in EMA bank, m in M}
        L_inv += -log( exp(sim(s_lang[k], s_image[k])/tau) / sum_{neg} exp(sim(s_lang[k], neg)/tau) )
        # symmetric over modality pairs (lang-image, lang-audio, image-audio)
    L_inv = L_inv / (|S_valid| * 3)

    # Phase 3b: Per-modality evaluator-bias diagnostic (logged every 100 steps)
    # On the 128-concept held-out calibration split, compute retrieval@1 for each modality pair using F'_m.
    # If any modality's retrieval@1 falls below mean - delta_bias, log a warning and trigger Phase 0 fallback for that modality.

    # Phase 4: Reconstruction / generation loss (standard Qwen-SVG objective)
    L_gen = CrossEntropy(GeneratedCode, TargetCode)   # existing Qwen-SVG code-generation loss

    # Phase 5: Combined update
    L_total = L_gen + lambda_inv * L_inv + lambda_rec * ||A||_2^2   # weight decay on anchors
    Update(A, {Adapter_m}, H) with gradient of L_total; Qwen-SVG backbone frozen or fine-tuned per schedule
    # Straight-through estimator: gradient of L_inv w.r.t. a_m flows through Decoder_m via a learned code-to-semantic
    # predictor G_m: R^{d_m} -> R^{d_s} (2-layer MLP, hidden=512, GeLU) trained to match F'_m(Decoder_m(a_m)) on
    # decoded anchors; approximation error ||G_m(a_m) - F'_m(Decoder_m(a_m))||_2 is logged and reported.
```

**Why this design.** We chose a shared low-dimensional anchor bank A with modality-specific adapters P_m over directly aligning full modality code spaces because full code spaces have different dimensionalities and semantics (CodeImage paths/gradients vs. CodeAudio MDCT coefficients vs. CodeLanguage typeset characters), so direct contrastive alignment would be dominated by modality-specific nuisance variation; the cost is that the anchor subspace may not cover all cross-modal concepts, which we mitigate by K=256 anchors and a reconstruction term. We chose to decode anchors through the actual modality decoders and embed with calibrated evaluators F'_m rather than contrast in latent code space because latent code spaces are not semantically calibrated across modalities (the exact gap Qwen-SVG leaves open), accepting the cost of a non-differentiable decode step, which we handle by a straight-through estimator on the anchor-to-code projection. We chose a symmetric contrastive loss over all modality pairs rather than a single language-pivot loss because language is not a privileged semantic hub for audio-visual concepts (e.g., sound effects), accepting higher compute per batch. A domain expert would not describe this as a variant of Qwen-SVG because Qwen-SVG only places modalities in one code document with no anchor-invariance constraint; CACI adds an explicit invariant subspace that Qwen-SVG lacks.

**Why it measures what we claim.** The contrastive invariance loss L_inv measures cross-modal semantic alignment because it assumes that the calibrated evaluator F'_m maps decoded outputs to a shared semantic embedding space where semantic equivalence is cosine similarity; this assumption fails when F'_m is biased toward one modality (e.g., a text-heavy CLIP-like evaluator underweights audio), in which case L_inv reflects evaluator bias rather than true cross-modal equivalence. The anchor projection P_m measures concept coverage because it assumes each anchor corresponds to a concept that can be rendered in every modality; this assumption fails for modality-specific concepts (e.g., a color gradient has no audio equivalent), in which case the anchor decodes to an arbitrary output and L_inv is noisy for that anchor. The reconstruction term ||A||_2^2 measures anchor regularity because it assumes bounded anchors prevent collapse; this assumption fails when the contrastive loss dominates and anchors collapse to a single point, in which case the norm term reflects only scale, not diversity. The renderability gate gate_m[k] measures anchor validity because it assumes a decoded output that passes the gate is semantically meaningful in modality m; this assumption fails when the decoder produces a plausible but semantically empty output (e.g., silence), in which case the gate admits noise into L_inv.

## Contribution

['A novel training framework, CACI, that introduces a shared learnable concept-anchor space with modality-specific adapters and a contrastive invariance loss to explicitly enforce cross-modal semantic alignment in shared code-document multimodal generation.', 'A design principle that cross-modal alignment in unified code-space models should be enforced as an invariant on a low-dimensional anchor subspace rather than left implicit in a shared transformer backbone, with a concrete recipe for decoding anchors through modality decoders and evaluating semantic equivalence with frozen evaluators.', 'An auxiliary anchor-invariance objective that can be added to Qwen-SVG-style training without changing the inference-time code document format, enabling the shared code document to carry an explicit alignment constraint.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Qwen-SVG code-document batches (text/image/audio) | Matches the shared-code training format the method assumes |
| Primary metric | Cross-modal retrieval accuracy on held-out anchor concepts | Directly probes whether anchors align semantics across modalities |
| Baseline | Qwen-SVG (no anchor invariance) | Tests whether explicit invariant subspace is needed |
| Baseline | Latent-space contrastive alignment | Tests whether decoding-then-embedding beats latent alignment |
| Baseline | Language-pivot contrastive loss | Tests whether symmetric all-pairs loss is necessary |
| Baseline | CLIP-style shared-embedding with learnable prototypes | Tests whether decoded-evaluator step beats latent-prototype alignment |
| Ablation-of-ours | CACI without anchor reconstruction/weight-decay term | Tests whether anchor regularity prevents collapse |
| Ablation-of-ours | CACI without Phase 0 calibration gate (frozen F_m only) | Tests whether evaluator calibration is load-bearing |
| Ablation-of-ours | CACI without renderability gate | Tests whether gating modality-specific concepts reduces noise |

### Why this setup validates the claim

The central claim is that an explicit, decoded, symmetric anchor-invariance objective produces a shared semantic subspace that Qwen-SVG's co-document training does not. The dataset is the exact Qwen-SVG code-document format, so any gain cannot be attributed to a different representation, only to the added objective. Qwen-SVG tests the first sub-claim: that co-locating modalities in one document is insufficient for cross-modal concept alignment. The latent-space contrastive baseline tests the second sub-claim: that decoding anchors through real modality decoders and embedding with calibrated evaluators is what supplies semantic calibration, not merely adding a contrastive term. The language-pivot baseline tests the third sub-claim: that language is not a privileged hub for audio-visual concepts, so symmetric all-pairs contrast is required. The CLIP-style shared-embedding with learnable prototypes baseline tests whether CACI's decoded-evaluator step yields gains that a latent-prototype method cannot, establishing the mechanism is not merely a known combination. The ablation without Phase 0 calibration gate tests whether the load-bearing assumption (that frozen evaluators share a calibrated semantic space) is actually necessary, by measuring retrieval degradation when calibration is removed. The ablation without renderability gate tests whether gating modality-specific concepts reduces noise in L_inv. The ablation without anchor reconstruction/weight-decay term isolates whether anchor regularity is doing real work or whether the invariance term alone suffices. Cross-modal retrieval accuracy on held-out anchor concepts is the right metric because it directly measures whether a concept rendered in one modality retrieves the same concept in another — the precise behavior the invariance loss is claimed to install — and it is sensitive to both alignment (positives close) and separation (negatives far), unlike a pure reconstruction metric that would be blind to the invariance structure. Additionally, we report the per-modality evaluator-bias diagnostic (retrieval@1 gap across modality pairs) on the 128-concept held-out calibration split to verify the load-bearing assumption empirically.

### Expected outcome and causal chain

**vs. Qwen-SVG (no anchor invariance)** — On a case where a concept appears as a CodeImage gradient and a CodeAudio timbre but the two code spaces drift apart during co-document training, Qwen-SVG produces code documents whose rendered outputs are individually plausible but whose cross-modal retrieval fails because nothing constrains the two code subspaces to agree semantically. Our method instead pulls the projected anchors for that concept together through the decoded-evaluator contrastive term because the anchor bank forces a shared reference point, so we expect a clear retrieval-accuracy gap concentrated on concepts whose modalities are visually/acoustically dissimilar, with parity on concepts that are trivially co-referenced in text.

**vs. Latent-space contrastive alignment** — On a case where CodeImage paths and CodeAudio MDCT coefficients have different dimensionalities and nuisance variation, the latent-space baseline produces alignment dominated by modality-specific structure because cosine similarity in raw code space is not semantically calibrated, so positives and negatives are separated by nuisance rather than meaning. Our method instead decodes anchors to rendered outputs and embeds them with calibrated evaluators because that step discards code-space nuisance and compares semantics, so we expect our retrieval accuracy to hold up specifically on anchor concepts where latent alignment collapses, with the gap widening as modality dimensionality diverges.

**vs. Language-pivot contrastive loss** — On a case where a sound-effect concept has no crisp lexical label, the language-pivot baseline produces a poorly separated anchor because language cannot anchor audio-visual concepts that lack explicit words, so the audio and image embeddings of that anchor stay entangled with neighbors. Our method instead uses symmetric all-pairs contrast because audio-image pairs are constrained directly without routing through language, so we expect a gain concentrated on non-lexical audio-visual concepts with parity on textually nameable ones.

**vs. CLIP-style shared-embedding with learnable prototypes** — On a case where the shared embedding is trained with a contrastive loss over latent code features and learnable prototypes, the baseline aligns prototypes in a single latent space but cannot discard modality-specific nuisance because it never renders outputs; its retrieval is dominated by code-space statistics. Our method instead decodes anchors through the actual modality decoders and embeds with calibrated evaluators, so we expect CACI to outperform the prototype baseline specifically on anchor concepts where code-space nuisance is high (e.g., audio with strong MDCT band-energy variation), demonstrating that the decoded-evaluator step is not merely a known combination.

**vs. CACI without anchor reconstruction/weight-decay term** — On a case where the contrastive term dominates early training, the ablated variant produces collapsed anchors because nothing penalizes anchors converging to a single point, so many anchors decode to near-identical outputs and retrieval saturates. Our method instead keeps anchors bounded and diverse through the norm term because it prevents scale collapse, so we expect the ablation to show lower anchor diversity and degraded retrieval on the long tail of concepts.

**vs. CACI without Phase 0 calibration gate (frozen F_m only)** — On a case where the frozen evaluators F_m are independently pretrained and text-dominant, the ablated variant produces L_inv that reflects evaluator bias because the audio evaluator underweights non-lexical content, so anchors collapse onto shared text-biased directions and retrieval on audio-visual concepts degrades. Our method instead calibrates F_m with a shared projection head H verified on held-out anchor concepts, so we expect the ablation to show a larger per-modality retrieval@1 gap (exceeding delta_bias=0.15) and lower overall retrieval, confirming the load-bearing assumption is empirically necessary.

**vs. CACI without renderability gate** — On a case where a concept is modality-specific (e.g., a color gradient with no audio equivalent), the ablated variant injects noise into L_inv because the audio decoder produces an arbitrary output that is treated as a valid positive, so the contrastive term is corrupted. Our method instead gates out anchors that fail to render in all modalities, so we expect the ablation to show noisier L_inv trajectories and degraded retrieval on the subset of anchors with low cross-modal renderability.

### What would falsify this idea

If the gain over Qwen-SVG is uniform across all concept subsets rather than concentrated on concepts whose modalities are semantically dissimilar or non-lexical, then the anchor-invariance mechanism is not the cause and the central claim is wrong. Likewise, if the latent-space contrastive baseline or the CLIP-style prototype baseline matches CACI on those same hard subsets, the claim that decoded-evaluator embedding is what supplies cross-modal calibration is falsified. Additionally, if the per-modality evaluator-bias diagnostic shows that the calibrated evaluators F'_m still exhibit a retrieval@1 gap exceeding delta_bias=0.15 on the held-out calibration split, then the load-bearing assumption fails and the invariance loss cannot be trusted to measure cross-modal semantic equivalence.

## References

1. Qwen-SVG: Unified Vision-Language-Audio Generation via Pure Code Representation
