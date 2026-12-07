# Semantically Identifiable Streaming Gesture Generation via Retrieval-Anchored Interleaving

## Motivation

Across the co-speech gesture literature, semantics are injected into generation as implicit embeddings whose correspondence to the utterance's actual meaning is never checked: RAG-Gesture retrieves exemplar motions and steers a diffusion sampler via DDIM inversion, yet nothing verifies that the retrieved exemplar matches the utterance's intent; HOP builds an audio-text reprogrammed representation whose semantic content is likewise unverified. InterMo inherits this unverified semantic conditioning inside a streaming interleaved speech-motion sequence, so semantic-gesture attribution remains unidentifiable at the method level — the pipeline can produce fluent motion that is rhythmically aligned but whose semantic content cannot be traced to, or checked against, what was said. The structural root cause is that semantics enters only as a continuous conditioning vector with no observable, invertible link back to utterance meaning.

## Key Insight

If the semantic exemplar is carried as a discrete, addressable slot in the interleaved causal sequence and the generated gesture is required to be re-identifiable to that slot from the utterance alone, then semantic intent becomes a checkable variable whose correctness is enforced by a cycle-consistency invariant rather than assumed by an embedding.

## Method

**What it is.** SIRI (Semantically Identifiable Retrieval-Interleaved streaming gesture generation) extends InterMo's interleaved speech-motion sequence with an explicit semantic slot and a round-trip identifiability check. Inputs: both participants' streaming speech, motion history, and a gesture exemplar database. Outputs: target-participant upper-body motion plus, per emitted window, a semantic slot id and an identifiability score.

**Load-bearing assumption (stated explicitly).** The round-trip identifiability score is meaningful only if the slot decoder is a faithful inverse of the utterance-meaning encoder on the manifold of generated motions, not just on exemplar motions. We therefore freeze both the utterance-meaning encoder and the slot decoder after training them on held-out exemplar pairs only (never co-adapted with the generator), and we validate the score on a labeled probe set where semantic match/mismatch is known. If the frozen decoder cannot separate matched from mismatched exemplars (AUC ≤ 0.6), the invariant is decorative and the contribution is recast as retrieval-with-flagging rather than a verified semantic guarantee.

**How it works.**

```pseudocode
# Offline: build semantic index and train frozen encoders/decoder
for each exemplar e in gesture_db:
    u_e = text_encoder(transcript(e))          # utterance-meaning embedding, dim=768, frozen after training
    g_e = motion_encoder(motion(e))            # gesture-semantic embedding, dim=256, frozen after training
    index.add(u_e, g_e, e)
# Train slot_decoder (2-layer MLP, hidden=512, GeLU) on held-out exemplar pairs (u_e, g_e) only
# with MSE loss; freeze text_encoder, motion_encoder, slot_decoder before streaming.

# Streaming step t (window of W=32 frames, stride S=16)
for t in streaming_steps:
    s_self, s_other = speech_encoder(stream_self[t]), speech_encoder(stream_other[t])
    # 1. Semantic slot selection (retrieval, but conditioned on the joint stream)
    u_t = cross_modal_text_embed(s_self, s_other)   # dim=768
    candidates = index.topk(u_t, k=5)          # k=5 exemplar slots
    slot_t = argmax_e  cos(u_t, u_e) * rho(e)  # rho = prior over exemplar use (empirical frequency)
    # 2. Interleaved causal sequence with explicit slot token
    seq = [motion_hist, s_self, s_other, SLOT(slot_t)]
    h = shared_self_attention(seq)             # InterMo backbone
    motion_t = motion_head(h)
    # 3. Identifiability verifier (round-trip, frozen encoders/decoder)
    g_hat = motion_encoder(motion_t)           # frozen
    u_hat = slot_decoder(g_hat)                # frozen
    id_score = cos(u_hat, u_t)                 # must exceed tau=0.7
    if id_score < tau:
        # 4. Retrieval-guidance correction (DDIM-inversion style, inference only)
        motion_t = ddim_guidance(motion_t, exemplar=slot_t, strength=beta=0.3)
        g_hat = motion_encoder(motion_t)       # frozen
        id_score = cos(slot_decoder(g_hat), u_t)  # frozen decoder
    emit(motion_t, slot_t, id_score)
    motion_hist = append(motion_hist, motion_t)
```

**Why this design.** We chose to carry the semantic exemplar as a discrete slot token in the interleaved sequence rather than as an additional continuous conditioning vector, because a discrete slot is addressable and therefore re-identifiable, accepting the cost that the slot vocabulary bounds the semantic range the model can express. We chose a round-trip verifier (gesture→utterance-meaning) over a forward classifier (utterance→gesture-label), because only the inverse direction can detect a gesture that is fluent but semantically mismatched, accepting the cost of training an additional slot decoder. We chose DDIM-inversion retrieval guidance as the correction mechanism at inference only rather than retraining the backbone with a semantic loss, because it leaves InterMo's streaming-aligned training intact and avoids destabilizing the motion regularizer, accepting the cost that corrections are local and cannot fix a systematically wrong slot index. Relative to RAG-Gesture, which uses retrieval guidance without any check that the retrieved exemplar matches the utterance, SIRI makes the slot an explicit variable and gates correction on a measured identifiability score; a domain expert would not describe this as RAG-Gesture applied to InterMo, because the load-bearing element is the round-trip identifiability invariant, not the retrieval.

**Why it measures what we claim.** The identifiability score `cos(slot_decoder(motion_encoder(motion_t)), u_t)` measures semantic identifiability of the generated gesture because it assumes the slot decoder is a faithful inverse of the utterance-meaning encoder on the exemplar manifold; this assumption fails when the generated motion lies off the exemplar manifold (e.g., novel co-articulated gestures), in which case the score reflects decoder extrapolation error rather than semantic mismatch. The slot selection `argmax cos(u_t, u_e) * rho(e)` measures semantic intent attribution because it assumes the joint-stream text embedding `u_t` is a sufficient statistic of utterance meaning for gesture purposes; this assumption fails under heavy sarcasm or deictic reference, in which case the slot reflects surface lexical overlap rather than intended meaning. The gating threshold `tau=0.7` measures when correction is needed because it assumes identifiability scores are comparable across windows; this assumption fails when motion energy varies sharply (e.g., transition from rest to gesture), in which case the gate fires on motion amplitude rather than semantic error. To quantify the off-manifold confound, we report the fraction of generated motions whose distance to the nearest exemplar in motion-encoder space exceeds the 95th percentile of exemplar-to-exemplar distances, and we add a motion-energy-normalized variant of the score (dividing id_score by the standard deviation of motion energy in the window) to test whether the gate fires on amplitude rather than semantics.

## Contribution

['(1) A streaming gesture-generation framework that carries semantic intent as a discrete, addressable slot in an interleaved speech-motion causal sequence, with a round-trip identifiability verifier and inference-time retrieval-guidance correction.', '(2) A design principle: semantic grounding in gesture generation is enforceable as a cycle-consistency invariant between utterance meaning and generated motion, rather than as an unverified conditioning embedding.', '(3) An identifiability score that provides a per-window, interpretable measure of semantic-gesture attribution, enabling diagnosis of when streaming generators produce fluent but semantically unattributable motion.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | InterMo 1,614 h five-dataset benchmark | Matches InterMo baseline; monologue and conversation coverage |
| Primary metric | Semantic identifiability score (round-trip cosine) | Directly measures the invariant we claim to enforce |
| Secondary metric | Identifiability AUC on labeled probe set | Validates frozen decoder separates matched vs mismatched |
| Secondary metric | Off-manifold fraction (distance to nearest exemplar) | Quantifies extrapolation-error confound |
| Baseline | InterMo (retrained) | Tests gain over the streaming backbone we extend |
| Baseline | RAG-Gesture | Tests whether round-trip gating beats unchecked retrieval |
| Baseline | HOP (trimodal entanglement) | Tests whether explicit slot beats implicit multimodal fusion |
| Ablation-of-ours | SIRI without verifier gate (always emit) | Isolates contribution of the round-trip identifiability check |
| Ablation-of-ours | SIRI with continuous conditioning vector (equal capacity, no addressability) | Isolates addressability from retrieval |
| Ablation-of-ours | SIRI with motion-energy-normalized score | Tests whether gate fires on amplitude rather than semantics |

### Why this setup validates the claim

The central claim is that carrying a discrete semantic slot and gating retrieval-guidance on a round-trip identifiability score produces gestures whose meaning is recoverable from the motion itself, and that this is what distinguishes SIRI from both unchecked retrieval and implicit multimodal fusion. InterMo is the right backbone baseline because it shares our interleaved streaming formulation, so any gap isolates the semantic slot and verifier rather than confounding architecture. RAG-Gesture is the right retrieval baseline because it injects exemplars without checking match, so a gap there tests the load-bearing claim that the round-trip check, not retrieval per se, is what matters. HOP tests whether explicit addressable slots beat implicit trimodal entanglement. The identifiability metric is the correct primary metric because it is computed by an independent inverse decoder, so it cannot be gamed by the generator's own forward pass; a fluent-but-mismatched gesture scores low by construction. The ablation (verifier removed) is the decisive control: if removing the gate does not hurt identifiability, the invariant is decorative rather than load-bearing. The continuous-conditioning ablation isolates addressability: if the round-trip gap persists only for the discrete slot, addressability is the novel ingredient, not retrieval. The labeled probe set (512 held-out exemplar pairs with known match/mismatch) validates the frozen decoder: we report AUC of the round-trip score separating matched from mismatched exemplars; if AUC ≤ 0.6, the invariant is decorative and the contribution is recast as retrieval-with-flagging. The off-manifold fraction quantifies the extrapolation-error confound: we report the fraction of generated motions whose distance to the nearest exemplar in motion-encoder space exceeds the 95th percentile of exemplar-to-exemplar distances. The motion-energy-normalized score tests whether the gate fires on amplitude rather than semantics.

### Expected outcome and causal chain

**vs. InterMo (retrained)** — On a case where the speaker utters a semantically distinctive phrase (e.g., a spatial or size description) amid rhythmic speech, InterMo produces fluent beat gestures whose motion carries no recoverable utterance meaning because its interleaved sequence has no addressable semantic variable. Our method instead selects a matching exemplar slot and emits motion steered toward it, so the inverse decoder recovers the utterance embedding. We expect a noticeable identifiability gap on semantically rich windows with near-parity on purely rhythmic windows.

**vs. RAG-Gesture** — On a case where retrieval returns a plausible but mismatched exemplar (surface lexical overlap, wrong intent), RAG-Gesture injects it unchecked and produces a confident but semantically wrong gesture because it has no post-hoc verification. Our method's round-trip score falls below tau and triggers guidance correction toward the selected slot, or flags the mismatch. We expect RAG-Gesture to show high fluency but low identifiability on these mismatch cases, while SIRI closes most of that gap.

**vs. HOP (trimodal entanglement)** — On a case requiring a specific semantic gesture rather than generic coordination, HOP's implicit topological entanglement blends audio, text, and motion without an addressable slot, so semantics are diffuse. Our method commits to a discrete slot token that the verifier can check, concentrating semantic content. We expect a moderate identifiability advantage concentrated on semantically distinctive utterances, with parity on generic beat-gesture windows.

**vs. SIRI without verifier gate (ablation)** — On the same semantically rich windows, removing the gate leaves the slot selection and retrieval guidance intact but skips the round-trip check and correction. If identifiability drops significantly, the invariant is load-bearing; if not, retrieval alone suffices.

**vs. SIRI with continuous conditioning vector (ablation)** — Replacing the discrete slot token with a continuous vector of equal capacity (same dimensionality as slot embedding) but no addressability tests whether the round-trip gap persists only for the discrete slot. We expect the continuous variant to show lower identifiability, isolating addressability as the novel ingredient.

**vs. SIRI with motion-energy-normalized score (ablation)** — Normalizing the identifiability score by motion energy tests whether the gate fires on amplitude rather than semantics. If the normalized score yields similar gating behavior and identifiability, the gate is semantic; if it changes gating substantially, the original gate was confounded by motion amplitude.

### What would falsify this idea

If the identifiability gain over InterMo and RAG-Gesture is uniform across semantically rich and purely rhythmic windows rather than concentrated where the predicted semantic failure occurs, the round-trip invariant is not doing the claimed work. Equally, if removing the verifier gate (ablation) leaves identifiability unchanged, the load-bearing element is retrieval, not identifiability. Additionally, if the frozen decoder's AUC on the labeled probe set is ≤ 0.6, the round-trip score does not separate matched from mismatched exemplars and the invariant is decorative.

## References

1. InterMo: Streaming Interactive Co-Speech Motion Generation via Speech-Motion Interleaving
