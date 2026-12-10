# Compositional Consistency Training for Omnimodal Bi-Encoder Embeddings

## Motivation

Existing omnimodal bi-encoders such as WeMM-Embedding-Omni encode interleaved sequences of text, images, and audio into a single fixed-dimensional vector, but they never enforce that this vector equals any function of the embeddings of the sequence's segments. As a result, the embedding of an interleaved audio-visual-text sequence is not guaranteed to approximate the joint embedding of its parts, breaking compositionality in downstream tasks that mix modalities. This structural gap is shared across VLM2Vec, DeKR, LCO-Embed, and WeMM-Embedding-Omni, all of which optimize contrastive or alignment losses without a compositional invariant.

## Key Insight

A commutative set-aggregation head trained to match the bi-encoder's direct embedding of a full interleaved sequence forces the encoder to respect a compositionality invariant, because the aggregation head's commutativity and the consistency loss together constrain the encoder's output to lie in the closure of segment embeddings under a learned commutative monoid.

## Method

**What it is** — We introduce Compose-Omni, an auxiliary training objective for WeMM-Embedding-Omni that adds a set-composition head: given segment embeddings from an interleaved sequence, the head predicts a joint embedding via a learned commutative aggregation; a consistency loss aligns this prediction with the bi-encoder's direct encoding of the full sequence.

**Load-bearing assumption (stated explicitly)** — Compose-Omni assumes that the bi-encoder's direct embedding z_full of a full interleaved sequence and the segment embeddings z_i of its parts live in a common effective subspace, so that cosine alignment between z_full and a commutative aggregate of the z_i is achievable without degrading the contrastive retrieval objective. This assumption is not guaranteed by weight sharing alone: transformer bi-encoders produce context-mixed token representations, so a segment encoded in isolation differs from the same tokens encoded within the full sequence. To make the assumption testable rather than assumed, we compute segment embeddings from the same forward pass as z_full (segment-pooled states, see step 2) and we add a pre-training diagnostic (see 'Why it measures what we claim') that measures the principal angles between the segment-embedding subspace and the full-embedding subspace on held-out interleaved sequences.

**How it works** —
```pseudocode
Input: interleaved sequence S = [s_1, ..., s_k] with modality labels m_i ∈ {text, image, audio}
       bi-encoder E (WeMM-Embedding-Omni, 0.9B variant), segment encoder E_seg (shared weights, same model)
       set-composition head H_θ: (R^d)^k → R^d, commutative and permutation-invariant
       d = 1024 (WeMM-Embedding-Omni output dimension)

1. Direct encoding: z_full = E(S)  # fixed-dimensional vector, d=1024
2. Segment encodings (context-residual formulation): z_i = segment-pooled state of s_i from the SAME forward pass as z_full
   (i.e., mean-pool the token states of segment s_i within the full-sequence forward pass, NOT an independent E_seg(s_i) pass)
3. Compositional prediction: z_comp = H_θ({(z_i, m_i)})  # H_θ uses modality-specific projectors then a commutative aggregation:
   - project each z_i to a modality-specific subspace: u_i = W_{m_i} z_i (W_m ∈ R^{1024×1024}, initialized to identity)
   - aggregate via a commutative, associative operation: z_comp = AGG({u_i}) = MLP( Σ_i φ(u_i) ) where φ is a shared 2-layer MLP (hidden=256, GeLU) and Σ is element-wise sum (commutative)
4. Consistency loss (residual form): L_cons = || z_full − z_comp ||^2_{G_ψ} / (|| z_full ||^2 + ε), where G_ψ is a learned modality-conditioned diagonal metric (ψ ∈ R^{1024}, initialized to ones) and ε=1e-6
5. Total loss: L = L_contrastive (original WeMM training, InfoNCE with temperature τ=0.07) + λ * L_cons, with λ = 0.1
6. Training: LoRA (rank=16, α=32) on the 0.9B WeMM variant; batch size 64; AdamW lr=1e-4; 3 epochs; gradient checkpointing on segment-pooled states
```

**Why this design** — We chose a commutative sum-based aggregation over an attention-based set encoder because commutativity is the structural property that makes the composition head's output invariant to segment order, which is necessary for interleaved sequences where order should not change the joint semantics; the cost is that sum-aggregation may lose order-sensitive information, which we accept because the bi-encoder's direct encoding still captures order and the consistency loss only constrains the compositional closure. We chose a shared segment encoder (same weights as the bi-encoder) over a separate lightweight encoder because weight sharing forces the segment embeddings to live in the same space as the full embedding, making the consistency loss meaningful rather than comparing across mismatched spaces; the cost is increased memory during training, which we mitigate by computing segment encodings with gradient checkpointing. We chose an auxiliary consistency loss with λ=0.1 over replacing the contrastive loss entirely because the primary contrastive objective already yields strong retrieval performance (WeMM reports 65.4 on MMEB-v3), and we want to preserve that while adding compositionality; the cost is that λ must be tuned to avoid degrading retrieval, which we handle via a held-out validation set. A domain expert would not describe this as a variant of prior set-encoding methods (e.g., DeepSets, Set Transformer) because those operate on fixed-modality sets and do not couple the set-aggregation output to a bi-encoder's direct encoding via a consistency loss; the coupling is what enforces the invariant on the bi-encoder itself.

**Why it measures what we claim** — The consistency loss L_cons = || z_full − z_comp ||^2_{G_ψ} / (|| z_full ||^2 + ε) measures the compositionality invariant because we assume that if the bi-encoder's direct encoding of an interleaved sequence is close in the learned modality-conditioned metric to the commutative aggregation of its segment embeddings, then the embedding is approximately composable under the learned monoid; this assumption fails when the segment encoder and full encoder produce embeddings in different effective subspaces (e.g., due to length-dependent normalization), in which case L_cons reflects subspace misalignment rather than true compositionality. We test this assumption directly with a pre-training diagnostic: on a held-out set of 512 interleaved sequences, we compute the principal angles between the top-16 principal components of {z_i} and the top-16 principal components of {z_full}; if the largest principal angle exceeds 30°, the subspace-sharing assumption is violated and we report the diagnostic as a boundary condition. The commutativity of AGG measures order-invariance because we assume that the interleaved sequence's joint semantics should not depend on segment order; this assumption fails when order is semantically meaningful (e.g., temporal audio-visual events), in which case the head's output ignores order and the consistency loss penalizes the bi-encoder for capturing it. The modality-specific projectors W_m measure modality-aware composition because we assume that each modality contributes through a distinct linear subspace; this assumption fails when modalities are highly correlated (e.g., audio and visual from the same event), in which case the projectors may collapse to similar subspaces and the aggregation reduces to a modality-agnostic sum; we measure this by the Frobenius norm || W_audio − W_visual ||_F after training and report it as a diagnostic.

## Contribution

['A novel auxiliary training objective (Compose-Omni) that adds a commutative set-composition head with a consistency loss to enforce a compositionality invariant on a fixed-dimensional omnimodal bi-encoder.', "A design principle showing that weight sharing between the segment encoder and the bi-encoder is necessary for the consistency loss to constrain the bi-encoder's embedding space, rather than merely training a post-hoc aggregator.", 'An empirical finding on how the consistency loss weight λ trades off retrieval performance against compositional consistency, with a recommended range derived from validation.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | MMEB-v3 interleaved subsets (pre-registered IDs: the 4 interleaved video-audio-text and visual-document subsets listed in the MMEB-v3 release) | Targets multi-segment composition, the claimed mechanism. |
| Primary metric | Recall@10 on composed queries (multi-segment interleaved queries) | Detects whether compositional closure improves retrieval. |
| Secondary metric | Recall@10 on single-modality queries (degradation guard) | Guards against retrieval degradation from L_cons. |
| Baseline | WeMM-Embedding-Omni 0.9B (unmodified) | Isolates gain from auxiliary objective alone. |
| Baseline | DeepSets/Set-Transformer aggregation head (no consistency coupling) | Tests whether consistency coupling, not set encoding, matters. |
| Baseline | Order-sensitive attention composer (same head capacity, no commutativity) | Tests whether commutativity assumption helps or hurts. |
| Ablation-of-ours | Compose-Omni without L_cons (head present, λ=0) | Isolates the consistency loss from the head itself. |
| Diagnostic | Principal-angle analysis (top-16 PCs) between {z_i} and {z_full} on 512 held-out sequences | Empirically grounds the subspace-sharing assumption. |
| Diagnostic | L2 closure test: fraction of held-out sequences with || z_full − AGG({z_i}) ||_2 < ε (ε=0.1) after training | Direct test of compositional closure. |
| Diagnostic | Segment-count scaling: Recall@10 vs. k ∈ {2,3,4,5} segments | Tests whether closure matters more as k grows. |

### Why this setup validates the claim

The central claim is that coupling a commutative set-composition head to the bi-encoder's direct encoding, via a consistency loss, improves the bi-encoder's handling of interleaved multi-segment sequences without degrading its strong single-modality retrieval. The unmodified WeMM 0.9B baseline tests whether any gain exists at all beyond the current state of the art; if our method cannot beat it on composed queries, the auxiliary objective is inert. The DeepSets/Set-Transformer baseline is the critical control: it has the same aggregation capacity but no consistency coupling to the bi-encoder, so any advantage we show over it is attributable specifically to the coupling, not to set encoding in general. The order-sensitive attention composer tests the commutativity design choice directly: if order-invariance is genuinely the right inductive bias for interleaved semantics, the commutative head should match or exceed it on composed retrieval while the attention composer overfits to segment ordering. The no-L_cons ablation separates the head's presence from the loss's effect, guarding against the possibility that a randomly initialized aggregation head alone shifts performance. Recall@10 on composed queries is the right primary metric because the predicted effect is a retrieval-ranking improvement on multi-segment inputs, and recall is sensitive to exactly the ranking changes the compositionality invariant should produce, while single-modality recall acts as a degradation guard. The principal-angle diagnostic and the L2 closure test make the load-bearing subspace-sharing assumption empirically checkable: if the largest principal angle exceeds 30° before training, the cosine/L2 consistency signal is measuring subspace misalignment rather than compositionality, and we report that as a boundary condition. The segment-count scaling analysis tests whether the invariant's benefit grows with k, which is the signature of a compositional mechanism rather than a generic regularization effect.

### Expected outcome and causal chain

**vs. WeMM-Embedding-Omni 0.9B (unmodified)** — On a case where an interleaved query mixes text, image, and audio segments whose joint meaning depends on all segments jointly, the baseline produces an embedding dominated by the longest or most visually salient segment because its bi-encoder has no pressure to make the joint vector equal any compositional function of parts. Our method instead pulls the direct encoding toward the commutative aggregate of segment embeddings via L_cons, because the consistency loss explicitly enforces that closure. We expect a noticeable Recall@10 gain concentrated on multi-segment composed queries (k ≥ 3) with near-parity on single-modality retrieval, since the contrastive objective is preserved. The segment-count scaling analysis should show the gain increasing monotonically with k if the mechanism is compositional.

**vs. DeepSets/Set-Transformer aggregation head** — On a case where the aggregation head is trained only to predict the joint embedding from segments without being tied back to the bi-encoder, the baseline produces segment embeddings that drift into a subspace convenient for the head but misaligned with the bi-encoder's full-sequence space, because nothing constrains the two spaces to coincide. Our method instead shares weights and adds the consistency term, because the coupling forces segment and full embeddings into a common effective subspace. We expect our method to show a clear margin over this baseline specifically on composed retrieval, with the gap shrinking on inputs where the principal-angle diagnostic shows segment and full encodings already coincide (largest principal angle < 10°).

**vs. Order-sensitive attention composer** — On a case where segment order is semantically irrelevant (e.g., a bag of visual documents and captions describing the same event), the baseline produces embeddings that vary with permutation because its attention mechanism encodes positional order, causing inconsistent retrieval across reorderings of the same query. Our method instead uses commutative sum-aggregation, because the aggregation is permutation-invariant by construction. We expect our method to show stability under query reordering (measured as Recall@10 variance across 5 random permutations of the same query) and comparable or better recall, while the attention composer may win only on genuinely order-sensitive temporal audio-visual subsets, which we would report as a boundary condition rather than a defeat.

### What would falsify this idea

If our gain over the unmodified WeMM baseline is uniform across all subsets rather than concentrated on multi-segment composed queries (k ≥ 3), or if the L2 closure test shows that fewer than 50% of held-out sequences satisfy || z_full − AGG({z_i}) ||_2 < 0.1 after training, the compositionality mechanism is not what is driving improvement, and the central claim is wrong. If the no-L_cons ablation matches full Compose-Omni, the consistency coupling is inert and the head alone explains any effect.

## References

1. WeMM-Embedding-Omni: Pushing the Embedding Frontier Across Modalities, Tasks, and Scales
