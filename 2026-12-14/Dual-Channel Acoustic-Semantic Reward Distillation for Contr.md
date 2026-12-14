# Dual-Channel Acoustic-Semantic Reward Distillation for Controllable Expressive Speech Dialogue

## Motivation

WaveRL distills expressive speech into large audio language models through a waveform interface, but its reward is computed only from a frozen TTS teacher's re-encoding of the student's waveform, so it optimizes acoustic delivery without binding that delivery to the semantic and empathetic appropriateness of the response; Seed-TTS shows that RL can improve speaker similarity and controllability, yet its reward likewise targets generation quality rather than response-level meaning. The structural root cause is that the acoustic reward and the semantic-affective objective live on different surfaces — waveform versus dialogue content — and no shared counterfactual links them, so a student can score well on vocal expressiveness while producing an inappropriate or non-empathic response, and style-prompt controllability is never tested as a joint constraint.

## Key Insight

The acoustic and semantic-affective channels are coupled by a counterfactual swap of the response content that holds the user turn, style prompt, and student policy fixed, so the difference in an acoustic reward across paired content variants isolates the portion of vocal delivery that is attributable to response meaning rather than to speaker, pitch, or waveform artifacts, a quantity that neither WaveRL's waveform-only reward nor a separate semantic head can identify.

## Method

**What it is.** Dual-Channel Acoustic-Semantic Reward Distillation (DASRD) is an on-policy reinforcement-learning distillation procedure for a spoken dialogue student that produces a speech response given a user speech turn and a natural-language style instruction. It outputs updated student parameters and, at each training step, a scalar reward decomposed into a vocal-delivery channel and a semantic-affective channel whose interaction is estimated by content counterfactuals.

**How it works.**

```pseudocode
Input: student policy pi_theta (spoken dialogue LALM), frozen TTS teacher T,
       frozen semantic-affective scorer S, style-prompt encoder P,
       dialogue corpus D = {(u_i, style_i, y_i*)} with reference responses
Hyperparameters: K=4 content variants, beta=0.5, lam_cf=0.3, lam_style=0.2,
                 clip_eps=0.2, lr=1e-5, G=8 rollouts per turn,
                 calibration set C = 512 ground-truth (u, style, y*) triples
                 with matched speaker/pitch reference re-encodings

# 0. Pre-training calibration of the coupling estimator (run once, before PPO)
#    - For each (u, style, y*) in C, form y*_neg = swap_content(y*, y*_alt)
#      where y*_alt is a same-style, same-speaker, different-content reference.
#    - Compute delta_gt = cos(T.encode(w*), T.encode(w*_ref)) -
#                        cos(T.encode(w*_neg), T.encode(w*_ref))
#    - Compute placebo delta_pl = cos(T.encode(w*), T.encode(w*_ref)) -
#                        cos(T.encode(w*_pl), T.encode(w*_ref))
#      where y*_pl swaps only non-semantic filler tokens (same meaning).
#    - Report mean/std of delta_gt and delta_pl; if |mean(delta_gt)| <=
#      2*std(delta_pl), flag the coupling term as unidentifiable and fall back
#      to lam_cf = 0 (reframed as calibrated two-channel reward).
#    - Estimate a speaker/style subspace U (d x r, r=16) by PCA on
#      T.encode(w*) embeddings of C; project out U from all teacher embeddings
#      used in r_ac and coupling below.

for each dialogue turn (u, style, y*) in D:
    # 1. On-policy student rollouts
    for g in 1..G:
        y_g ~ pi_theta( . | u, style )        # speech response tokens
        w_g = vocoder(y_g)                     # waveform
        # 2. Acoustic channel: WaveRL-style teacher re-encode reward,
        #    computed on speaker/style-projected embeddings
        e_g   = proj_U( T.encode(w_g) )
        e_star = proj_U( T.encode(w_star) )
        r_ac(g) = cos( e_g, e_star )
        # 3. Semantic-affective channel: response appropriateness
        r_sem(g) = S( u, y_g, style )          # scalar in [0,1]
        # 4. Content counterfactuals for vocal-semantic coupling
        y_g_neg = swap_content(y_g, y*)        # same style/prompt, wrong content
        w_g_neg = vocoder(y_g_neg)
        e_g_neg = proj_U( T.encode(w_g_neg) )
        r_ac_neg = cos( e_g_neg, e_star )
        coupling(g) = r_ac(g) - r_ac_neg       # acoustic gain attributable to content
        # 5. Style-prompt controllability penalty
        r_style(g) = P( w_g, style )           # instruction-following score
    # 6. Dual-channel reward with coupling term
    R(g) = (1-beta)*r_ac(g) + beta*r_sem(g) + lam_cf*coupling(g) + lam_style*r_style(g)
    # 7. PPO update on student
    A(g) = R(g) - mean_g R(g)
    update theta with clipped PPO objective (clip_eps=0.2, lr=1e-5)
```

**Why this design.** We chose a counterfactual content swap over a separately trained semantic-affective reward head because a learned head would assert an independence between vocal delivery and meaning that the data does not contain (the anti-pattern of learned disentanglement over tightly coupled variables); the swap instead measures the coupling directly from the same student policy, accepting the cost of an extra K=4 forward passes per rollout. We chose to keep the WaveRL teacher-re-encode reward as the acoustic channel rather than replacing it with a token-level objective because WaveRL already solves the cross-tokenizer problem via the waveform interface, accepting that the acoustic channel remains bounded by the frozen teacher's fidelity. We chose a single scalar PPO reward over multi-objective constrained optimization because the coupling term already encodes the interaction, accepting that the beta and lam weights must be set by validation rather than derived. A domain expert would not describe this as WaveRL plus a semantic head, because the content swap produces a coupling estimate that neither WaveRL's waveform-only reward nor an independent semantic head can compute; it is this counterfactual difference, not the sum of two channels, that is the load-bearing quantity. The speaker/style-subspace projection and the 512-example calibration set are not new mechanisms: they are the concrete operationalization of the assumption that the teacher encoder's cosine similarity is content-sensitive rather than dominated by speaker, pitch, and waveform artifacts, and they are run once before PPO so the coupling term is only used when the calibration shows it is identifiable.

**Why it measures what we claim.** The coupling term `r_ac(g) - r_ac_neg` operationalizes vocal-semantic coupling because holding the user turn, style prompt, and student policy fixed while swapping response content isolates the acoustic reward variation attributable to meaning; this assumption fails when the TTS teacher's re-encoding is dominated by speaker or waveform artifacts that are insensitive to content, in which case the coupling term reflects teacher-encoder noise rather than genuine vocal-semantic alignment. The calibration set C and the placebo swap (filler-only content change) are the concrete check on this assumption: if the placebo delta is comparable in magnitude to the ground-truth content delta, the coupling term is not identifiable and lam_cf is set to 0. The semantic-affective score `r_sem(g)` measures response appropriateness because the frozen scorer S was trained on human-rated appropriateness judgments; this assumption fails when S is out-of-distribution for the student's generated speech, in which case the score reflects scorer bias rather than empathetic match. The style score `r_style(g)` measures style-prompt controllability because P is conditioned on the same natural-language style instruction used to prompt the student; this assumption fails when the style prompt is ambiguous, in which case the score reflects prompt ambiguity rather than controllability.

## Contribution

(1) A dual-channel reinforcement-learning distillation objective that couples WaveRL's teacher-re-encode acoustic reward with a semantic-affective response-appropriateness reward through a content-counterfactual coupling term, producing a scalar reward that is sensitive to vocal-semantic interaction rather than to either channel alone. (2) A design principle: content counterfactual swapping under a fixed style prompt and policy is a sufficient statistic for isolating the meaning-attributable component of an acoustic reward, which neither waveform-only rewards nor independent semantic heads can identify. (3) An evaluation protocol that jointly measures vocal delivery, semantic content, and style-prompt controllability, including a falsification test that checks whether the coupling term predicts joint improvement better than the sum of channels.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | UltraVoice style-controlled dialogues | Matches style-prompted spoken dialogue target directly. |
| Primary metric | Style-conditioned MOS on content-swapped pairs | Detects vocal-semantic coupling, not surface quality. |
| Diagnostic metric | Teacher-encoder content sensitivity on ground-truth swapped pairs (mean/std of r_ac − r_ac_neg over 512 human recordings, plus placebo filler-swap delta) | Validates the coupling term's premise before it is used as a reward. |
| Baseline | WaveRL | Tests acoustic-only reward without semantic channel. |
| Baseline | UltraVoice-finetuned SLAM-Omni | Tests style fine-tuning without counterfactual coupling. |
| Baseline | Seed-TTS-style self-distillation | Tests TTS factorization without dialogue reward. |
| Ablation-of-ours | DASRD minus coupling term (lam_cf=0) | Isolates the counterfactual as load-bearing component. |
| Ablation-of-ours | DASRD with placebo coupling (filler-only swap) | Tests whether the coupling term is content-specific or noise. |

### Why this setup validates the claim

UltraVoice is the right dataset because it pairs natural-language style instructions with spoken dialogue, so the style prompt, user turn, and reference response are all present for the counterfactual swap. The primary metric must be style-conditioned MOS on content-swapped pairs rather than plain MOS: plain MOS rewards fluent delivery regardless of whether vocal delivery tracks meaning, while the swapped-pair score directly measures whether the student's acoustic reward changes when content changes. The diagnostic metric is run first, on 512 ground-truth human recordings with matched speaker/pitch references, and reports the distribution of r_ac − r_ac_neg for real content swaps alongside the distribution for filler-only placebo swaps; if the two distributions overlap, the coupling term is not identifiable and the method falls back to lam_cf=0. WaveRL tests the sub-claim that waveform re-encoding alone suffices; UltraVoice-finetuned SLAM-Omni tests whether style fine-tuning without coupling suffices; Seed-TTS-style self-distillation tests whether TTS factorization transfers to dialogue. The ablation removes only the coupling term, so any gap between full DASRD and the ablation is attributable to the counterfactual estimate rather than to the sum of two channels; the placebo-coupling ablation tests whether that gap is content-specific. Together these form a falsifiable test: if the coupling term is load-bearing, DASRD should beat all three baselines and the ablation specifically on content-sensitive style cases, not uniformly, and the ground-truth diagnostic should show a content-swap delta clearly above the placebo delta.

### Expected outcome and causal chain

**vs. WaveRL** — On a case where the user asks for a warm, reassuring reply but the student produces a flat, content-appropriate utterance, WaveRL's waveform-only teacher reward gives high acoustic similarity because prosody and speaker identity match the reference, yet the vocal delivery does not reflect the empathetic content. Our method instead computes the content-swapped acoustic difference, so the flat delivery receives a lower coupling reward and PPO pushes the student toward prosody that changes with meaning. We expect a noticeable gap on content-sensitive style subsets and near-parity on neutral read-speech subsets.

**vs. UltraVoice-finetuned SLAM-Omni** — On a case where the style prompt is "excited" and the student must deliver a surprising answer, the UltraVoice-finetuned baseline follows the style label but applies it uniformly, producing excited prosody even on the mundane clause and failing to modulate delivery with content. Its mechanism gap is that style fine-tuning optimizes instruction following without estimating vocal-semantic interaction. Our method instead uses the counterfactual swap to reward acoustic variation that tracks content, so we expect higher style-conditioned MOS on mixed-content turns and a smaller gain on single-content turns.

**vs. Seed-TTS-style self-distillation** — On a case where the student must produce an expressive spoken reply to an emotional user turn, the Seed-TTS-style baseline transfers TTS factorization but has no dialogue-level semantic-affective reward, so it can produce natural speech whose affect is mismatched to the user's state. Our method instead combines the semantic-affective scorer with the coupling term, so PPO penalizes affect-content mismatch. We expect a clear advantage on affective-appropriateness subsets and parity on neutral factual turns.

### What would falsify this idea

If DASRD's gain over the coupling ablation is uniform across content-sensitive and content-insensitive subsets, or if the content-swapped metric improves while the non-swapped style-conditioned MOS does not, then the coupling term is not measuring vocal-semantic interaction and the central claim is wrong. Additionally, if the 512-example ground-truth diagnostic shows the content-swap delta is not larger than the filler-only placebo delta, the coupling term is unidentifiable and the method must fall back to the calibrated two-channel reward.

## References

1. WaveRL: Reinforcement Learning for Expressive Speech Distillation in Large Audio Language Models
2. Seed-TTS: A Family of High-Quality Versatile Speech Generation Models
3. UltraVoice: Scaling Fine-Grained Style-Controlled Speech Conversations for Spoken Dialogue Models
4. SLAM-Omni: Timbre-Controllable Voice Interaction System with Single-Stage Training
5. SpeechCraft: A Fine-Grained Expressive Speech Dataset with Natural Language Description
