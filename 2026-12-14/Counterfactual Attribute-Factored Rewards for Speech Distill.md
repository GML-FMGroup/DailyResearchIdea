# Counterfactual Attribute-Factored Rewards for Speech Distillation in Large Audio Language Models

## Motivation

WaveRL distills expressive speech from a frozen TTS teacher into large audio language models by decoding student speech and re-encoding it through the teacher, treating the teacher's holistic acoustic judgment as an exhaustive reward signal. This creates a structural identifiability failure: when a student utterance is judged holistically, the reward cannot attribute credit to speaker, emotion, content, or style, so reinforcement learning can improve the scalar score while degrading a desired attribute or exploiting an unintended one. The same gap recurs across the speech-distillation literature: Seed-TTS uses self-distillation for speech factorization and reinforcement learning for controllability without an attribute-level reward, and UltraVoice shows that fine-grained style control can be improved by data fine-tuning but provides no factored reward signal for on-policy distillation.

## Key Insight

A reward is attribute-identifiable when each head is trained to detect the marginal effect of a controlled single-attribute perturbation holding the other attributes fixed, so that the head's output is an interventional contrast rather than a correlation with the attribute.

## Method

**Attribute-Factored Interventional Reward (AFIR).**

**What it is.** AFIR replaces WaveRL's scalar frozen-teacher similarity reward with a vector of four attribute heads trained on controlled single-attribute perturbations, and aggregates the vector into a weighted scalar reward for on-policy RL distillation of speech generation in a large audio language model (LALM). Inputs are student-generated waveforms, the decoded waveform of the frozen TTS teacher as an acoustic reference encoder, and a perturbation corpus of paired speech differing in exactly one attribute. Outputs are per-attribute reward scores, an auditable contribution vector, and the scalar reward used by the RL update.

**Load-bearing assumption (stated explicitly).** The method assumes that a controlled single-attribute perturbation operator exists which changes exactly one of {speaker, emotion, content, style} while leaving the other three acoustically fixed, so that each head's output is a genuine interventional contrast rather than a confounded mixture. This assumption is not taken on faith: Phase 1b measures the leakage matrix L (how much each non-target attribute b moves under perturbation a) using held-out attribute probes, and Phase 2 trains each head on the residualized contrast delta_a - sum_{b != a} L_ab * delta_b. If leakage is not estimable, the contribution is reported as correlation-based attribution, not interventional identifiability.

**How it works.**

```pseudocode
# Phase 1: build the perturbation corpus
for each base utterance u in corpus:
    for each attribute a in {speaker, emotion, content, style}:
        u_a' = apply_controlled_perturbation(u, a)   # exactly one attribute changed
        record pair (u, u_a') with label a

# Phase 1b: measure leakage matrix L (4x4, diagonal fixed to 1)
# held-out attribute probes: frozen linear probes p_b on the shared encoder
# embedding, one per attribute b, trained on the base corpus
for each perturbation a in {speaker, emotion, content, style}:
    for each attribute b in {speaker, emotion, content, style}:
        L_ab = mean over pairs (u, u_a') of [p_b(e(u_a')) - p_b(e(u))] / [p_a(e(u_a')) - p_a(e(u))]
# L_ab is the fraction of perturbation a's measured effect that lands on attribute b
# report L as part of the audit; if any off-diagonal L_ab > 0.25, flag attribute a as confounded

# Phase 2: train four attribute heads
# shared frozen acoustic encoder: the WaveRL frozen TTS teacher encoder
# each head h_a: 2-layer MLP (hidden 256, GeLU) on pooled encoder embedding
for a in {speaker, emotion, content, style}:
    train h_a on pairs (u, u_a') to output delta_a = f_a(u_a') - f_a(u)
    # residualized target: delta_a_res = delta_a - sum_{b != a} L_ab * delta_b
    # loss: margin ranking loss (margin m = 0.1) on delta_a_res relative to non-target pairs
    # non-target pairs (b != a) are included as negatives to suppress leakage

# Phase 3: on-policy RL distillation
for each student rollout y (waveform):
    e = frozen_TTS_encoder(y)
    r_a = h_a(e) for a in {speaker, emotion, content, style}
    # interventional score: head output minus its value on a matched
    # neutral reference waveform r_ref from the same teacher
    s_a = r_a - h_a(frozen_TTS_encoder(r_ref))
    reward = sum_a w_a * s_a          # w_a fixed per task, e.g. 0.25 each
    # optional: clip s_a to [-1, 1] before aggregation
    update student with PPO using reward

# Phase 4: audit
# report per-attribute s_a for each rollout, the leakage matrix L, and
# ablate by setting w_a = 0
```

**Why this design.** We chose a shared frozen TTS encoder with four small heads over four separate encoders because the shared encoder keeps the acoustic representation identical across attributes, so differences in head outputs are attributable to the head rather than to encoder variation; the cost is that a shared representation can leak attribute information across heads, which we counter with non-target negative pairs in Phase 2 and with the measured leakage matrix L in Phase 1b. We chose controlled single-attribute perturbations over naturally occurring attribute co-variation because natural data cannot separate correlated attributes, accepting that the perturbation corpus must be constructed and may not cover all attribute combinations; the leakage matrix makes the residual confounding explicit rather than assumed away. We chose a fixed linear weighting over a learned aggregator because an auditable scalar reward requires that the contribution of each attribute be inspectable and ablatable, accepting that fixed weights may be suboptimal for a specific task. This is not a variant of WaveRL: WaveRL's reward is a holistic frozen-teacher similarity score with no attribute decomposition, and the mechanism here is an interventional head trained on controlled perturbations, not a similarity re-encoding loop.

**Why it measures what we claim.** The per-attribute score s_a measures the marginal contribution of attribute a to the teacher's acoustic judgment because the head is trained on pairs differing in exactly one attribute, which makes the head output an interventional contrast under the assumption that the perturbation operator changes only attribute a and leaves speaker, emotion, content, and style fixed; this assumption fails when the perturbation leaks into a second attribute (for example, an emotion perturbation that also shifts speaking rate), in which case s_a reflects a confounded mixture of the target attribute and the leaked attribute. The leakage matrix L in Phase 1b measures that leakage directly, and the residualized target delta_a - sum_{b != a} L_ab * delta_b removes the measured component of the confound; the residual assumption is that L is stable between the perturbation corpus and rollout time, which fails for out-of-corpus styles, in which case the residualized head output reflects extrapolated leakage rather than measured attribution. The scalar reward sum_a w_a s_a measures the weighted attribute-level fidelity of the student to the teacher's expressive target because the linear aggregation preserves per-attribute credit under the assumption that the heads are conditionally independent given the shared encoder; this assumption fails when two attributes are strongly coupled in the teacher's representation, in which case the scalar double-counts the coupled direction. The audit vector (s_a for all a, plus L) measures attribute-level identifiability because it exposes each head's contribution separately under the assumption that the perturbation corpus covers the attribute range encountered at rollout time; this assumption fails for out-of-corpus styles, in which case the audit vector reflects extrapolation rather than measured attribution.

## Contribution

(1) AFIR, an attribute-factored interventional reward framework for speech distillation in large audio language models that replaces WaveRL's holistic frozen-teacher similarity score with four perturbation-trained attribute heads and an auditable weighted scalar reward. (2) A design principle for attribute-identifiable speech rewards: training each head on controlled single-attribute perturbation pairs with non-target negatives yields per-attribute credit that can be ablated and reweighted, unlike holistic similarity rewards. (3) A perturbation-pair construction protocol and audit procedure that reports per-attribute reward contributions for each student rollout.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | UltraVoice controlled-style dialogues | Provides single-attribute control tasks for attribution |
| Primary metric | Per-attribute control accuracy on held-out perturbations | Directly tests attribute-level fidelity, not holistic similarity |
| Baseline | WaveRL | Tests whether scalar similarity reward suffices |
| Baseline | UltraVoice fine-tuned SLAM-Omni | Tests whether supervised style tuning suffices |
| Baseline | Seed-TTS self-distillation | Tests whether teacher-internal distillation suffices |
| Ablation-of-ours | AFIR with shuffled attribute heads | Tests whether head specialization drives gains |
| Ablation-of-ours | AFIR with L set to identity (no residualization) | Tests whether measured leakage correction drives gains |
| Diagnostic | Leakage matrix L per attribute pair | Grounds the interventional claim empirically |

### Why this setup validates the claim

The central claim is that decomposing the frozen-teacher reward into attribute-specific interventional heads yields more faithful expressive speech than holistic similarity rewards or supervised style tuning. UltraVoice supplies the controlled single-attribute perturbations needed to train and hold out attribute heads, so the evaluation directly probes whether each head responds to its target attribute rather than to correlated cues. WaveRL is the key baseline because it shares our frozen-teacher reward structure but lacks decomposition; if our gains appear only where attributes are confounded, that isolates the mechanism. The UltraVoice-fine-tuned SLAM-Omni baseline tests whether supervised style tuning already captures what our RL reward adds, while Seed-TTS self-distillation tests whether teacher-internal factorization substitutes for interventional heads. Per-attribute control accuracy is the right metric because it detects attribute-specific credit assignment, which a holistic MOS or similarity score would average away. The shuffled-head ablation is the falsification control: if shuffling heads does not degrade per-attribute accuracy, the heads are not carrying attribute-specific information. The identity-L ablation and the reported leakage matrix L test the load-bearing assumption directly: if residualizing by the measured leakage matrix does not change per-attribute accuracy, the perturbation operator is already clean or the leakage estimate is uninformative, and the interventional claim must be downgraded to correlation-based attribution.

### Expected outcome and causal chain

**vs. WaveRL** — On a case where a student utterance matches the teacher's overall timbre but shifts emotion, WaveRL's holistic frozen-teacher similarity score remains high because the shared encoder pools all acoustic variation into one scalar, so the reward cannot tell the student which attribute drifted. Our method instead computes four interventional head scores and penalizes the emotion head specifically, so the RL update targets the drifted attribute. We expect a noticeable gap on emotion-only and style-only perturbation subsets, with near-parity on speaker-only subsets where holistic similarity already aligns.

**vs. UltraVoice fine-tuned SLAM-Omni** — On a case requiring a composite style not densely represented in supervised fine-tuning data, the fine-tuned model reproduces the dominant training style because supervised tuning memorizes attribute combinations rather than learning separable attribute directions. Our method instead rewards each attribute head independently against a matched neutral reference, so out-of-combination styles receive credit for their constituent attributes. We expect a visible advantage on composite-style and low-frequency style subsets, with parity on common single-attribute styles.

**vs. Seed-TTS self-distillation** — On a case where the teacher's own factorization conflates speaker and emotion, Seed-TTS self-distillation inherits that coupling because its supervision comes from the teacher's internal representation rather than controlled contrasts. Our method instead trains heads on pairs differing in exactly one attribute, so the emotion head is supervised by emotion-only contrasts and is not forced to absorb speaker variation. We expect the gap to concentrate on speaker-emotion confounded subsets and to shrink when the perturbation corpus is clean.

### What would falsify this idea

If AFIR's per-attribute accuracy gain over WaveRL is uniform across all attribute subsets rather than concentrated on the confounded and composite-style subsets where the mechanism predicts an advantage, the attribute decomposition is not doing the claimed work. If shuffling the attribute heads produces no degradation in per-attribute accuracy, the heads are not carrying attribute-specific interventional information and the central claim fails. If the measured leakage matrix L shows off-diagonal entries above 0.25 and the identity-L ablation matches the residualized model, the residualization is not correcting a real confound and the interventional identifiability claim must be downgraded to correlation-based attribution.

## References

1. WaveRL: Reinforcement Learning for Expressive Speech Distillation in Large Audio Language Models
2. Seed-TTS: A Family of High-Quality Versatile Speech Generation Models
3. UltraVoice: Scaling Fine-Grained Style-Controlled Speech Conversations for Spoken Dialogue Models
4. SLAM-Omni: Timbre-Controllable Voice Interaction System with Single-Stage Training
5. SpeechCraft: A Fine-Grained Expressive Speech Dataset with Natural Language Description
