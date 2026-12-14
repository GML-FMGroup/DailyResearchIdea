# Verifier-Gated Waveform Distillation with Tokenizer-Agnostic Distributional Alignment Audits

## Motivation

Speech-language-model distillation currently relies on scalar waveform feedback that can reward acoustic similarity to a teacher while leaving the requested style instruction unverified and the induced token-level distribution uncharacterized. WaveRL shows that decoding student speech and re-encoding it through a frozen TTS teacher removes the need for shared speech vocabularies, but its reward is teacher expressiveness feedback rather than a verifiable instruction-following signal, so a student can satisfy the acoustic reward while ignoring prompts such as 'speak slowly and sadly'. UltraVoice exposes the same residual gap at the evaluation level: instruction-following rate is reported as an aggregate benchmark metric rather than used as an on-policy training signal, and ULD-style logit distillation shows that cross-tokenizer matching is possible but does not establish what distributional alignment a waveform-only reward induces. The root cause is structural: waveform rewards collapse style fidelity and acoustic quality into one scalar, and differing tokenizers make any direct logit comparison ill-defined unless an alignment is constructed explicitly.

## Key Insight

A verifiable instruction-conditioned style classifier applied to decoded student speech supplies a reward component that is independent of the frozen-TTS acoustic reward whenever the style instruction is not fully determined by the teacher's acoustic output, and a per-tokenizer optimal-transport coupling converts the resulting on-policy student distribution and teacher-re-encoded distribution into a well-defined divergence that can be measured without shared vocabularies.

## Method

**What it is.** Verifier-Gated Waveform Distillation (VGWD) is an on-policy distillation procedure for speech language models that augments WaveRL's frozen-TTS acoustic reward with a verifiable style-instruction reward produced by an instruction-conditioned style classifier, and that logs a tokenizer-agnostic distributional alignment audit computed by optimal-transport coupling between student token distributions and teacher-re-encoded distributions. Inputs are a student speech language model, a frozen TTS teacher, a style-instruction-conditioned classifier, and prompt batches each pairing a natural-language style instruction with a text prompt. Outputs are updated student parameters and, per training step, a scalar alignment audit.

**Load-bearing assumption (stated explicitly).** VGWD assumes that the frozen instruction-conditioned style classifier's output probability is a calibrated, instruction-specific posterior over style satisfaction that is independent of the frozen-TTS acoustic reward, so that adding it with coefficient lambda_style supplies a genuinely new, verifiable gradient signal rather than a re-scaled or prior-driven acoustic score. This assumption is not taken on faith: it is operationalized by (i) an explicit out-of-distribution/confidence gate on the classifier output, (ii) residualization of r_style against r_acoustic so only the instruction-conditional component enters the policy gradient, and (iii) a calibration check on held-out instruction/audio pairs. The assumption fails when the instruction lies outside the classifier's training distribution (e.g., composite or accented styles not represented in UltraVoice), in which case the classifier's posterior collapses toward its marginal prior over seen styles and r_style becomes a constant or a proxy for acoustic naturalness rather than instruction satisfaction; the gate is designed to detect this case and zero out the contribution rather than let a prior-driven constant enter the gradient.

**How it works.**

```pseudocode
# Per training step, for each prompt batch {(x_i, s_i)} where s_i is a style instruction
for each prompt i:
    y_i ~ student.pi(. | x_i)                  # on-policy student speech tokens
    w_i = vocoder(y_i)                          # decoded waveform
    r_acoustic_i = frozen_TTS_teacher.score(w_i)  # WaveRL acoustic reward
    r_style_raw_i = style_classifier.p(instruction=s_i | waveform=w_i)  # in [0,1]
    # --- calibration / OOD gate (explicit, inside the existing reward computation) ---
    H_i = style_classifier.entropy(s_i | w_i)   # predictive entropy over style labels
    ood_i = 1[ H_i > tau_H ]                    # tau_H = 0.693 (ln 2), calibrated on held-out pairs
    conf_i = max(0, 1 - H_i / tau_H)            # confidence in [0,1]
    # --- residualize against the acoustic reward so only the instruction-conditional part enters ---
    # fit a per-batch linear probe r_style_raw ~ a + b * r_acoustic on the batch's rollouts
    r_style_resid_i = r_style_raw_i - (a_hat + b_hat * r_acoustic_i)
    r_style_i = (1 - ood_i) * conf_i * r_style_resid_i   # zero when OOD or low-confidence
    lambda_style_i = 0.5 * (1 - ood_i) * conf_i          # adaptive, bounded by the fixed 0.5 cap
    r_i = r_acoustic_i + lambda_style_i * r_style_i
    update student.pi with policy-gradient on r_i   # PPO-style clipped objective, clip=0.2

    # Distributional alignment audit (logged, not backpropagated)
    p_student = student.token_distribution(x_i)          # over student vocabulary V_s
    y_teacher = frozen_TTS_teacher.reencode(w_i)         # teacher tokens over V_t
    p_teacher = frozen_TTS_teacher.token_distribution(y_teacher)  # over V_t
    C = cost_matrix(V_s, V_t)                            # embedding cosine distance
    gamma = sinkhorn(p_student, p_teacher, C, reg=0.05)  # optimal-transport coupling
    audit_i = sum_{a,b} gamma[a,b] * C[a,b]              # Wasserstein-2 proxy
    # --- embedding-collapse diagnostic reported alongside audit_i ---
    collision_i = mean pairwise cosine similarity of distinct speech tokens in the shared encoder
    log audit_i, collision_i, r_style_i, ood_i, conf_i, lambda_style_i per step
```

The style classifier is a frozen instruction-conditioned model trained on UltraVoice-style instruction/audio pairs; it outputs a calibrated probability that the decoded waveform satisfies the instruction. Calibration is checked on a held-out set of 512 instruction/audio pairs via a reliability diagram and Expected Calibration Error (ECE); the entropy threshold tau_H is set to ln 2 and the confidence gate conf_i = max(0, 1 - H_i/tau_H) is applied per rollout. The residualization step fits a per-batch linear probe r_style_raw ~ a + b * r_acoustic on the batch's rollouts and subtracts the fitted acoustic component, so only the instruction-conditional residual enters the policy gradient; the adaptive coefficient lambda_style_i = 0.5 * (1 - ood_i) * conf_i is bounded by the fixed 0.5 cap and is zero for OOD or low-confidence instructions. The optimal-transport coupling uses the student's and teacher's token embeddings mapped into a shared sentence-embedding space via a fixed public encoder, with Sinkhorn regularization fixed at 0.05. The audit is computed on the same on-policy rollouts used for the policy gradient, so it reflects the student distribution actually being optimized rather than a static validation set. The embedding-collapse diagnostic collision_i is reported alongside audit_i so the audit is not silently reporting encoder collapse.

**Why this design.** We chose a frozen instruction-conditioned classifier over a learned reward head because a learned head co-trained with the student can drift toward rewarding whatever the student already produces, whereas a frozen classifier trained on independently collected instruction/audio pairs provides a reward that is anchored outside the student's optimization loop, accepting the cost that the classifier's training distribution bounds which instructions can be verified. We chose to add the style reward to the acoustic reward with a fixed coefficient rather than a learned gate because a learned gate reintroduces the two-module controller problem and would need its own calibration story, accepting the cost that a single coefficient may under-weight style for some instruction types; the explicit OOD/confidence gate and residualization are calibration diagnostics on that fixed coefficient, not a learned gate. We chose Sinkhorn optimal-transport coupling over nearest-neighbor token matching because differing tokenizers make one-to-one matching ill-defined and OT yields a symmetric divergence that is invariant to vocabulary permutation, accepting the cost of an iterative solver per logged step. An expert would not describe this as a variant of WaveRL-plus-a-classifier: WaveRL's reward is a single scalar from the frozen TTS teacher and its method has no notion of instruction-conditioned verification or of measuring the induced token distribution; VGWD introduces a second reward surface that is structurally independent of the acoustic reward and a separate audit quantity that is never optimized, so the method's contribution is the coupling between an optimized verifiable reward and a non-optimized distributional diagnostic rather than the composition of two existing modules.

**Why it measures what we claim.** The style-classifier probability `r_style_i` measures verifiable style-instruction fidelity because the classifier is trained on independently collected instruction/audio pairs and its output is a calibrated posterior over instruction satisfaction; this assumption fails when the instruction lies outside the classifier's training distribution (e.g., composite or accented styles not represented in UltraVoice), in which case `r_style_i` reflects the classifier's prior over seen styles rather than actual instruction satisfaction, which is why the entropy gate sets lambda_style_i to zero for OOD instructions and the residualization removes the acoustic component. The Sinkhorn coupling cost `audit_i` measures on-policy distributional alignment because the coupling is computed between the student's current token distribution and the teacher's re-encoded distribution over the same decoded waveform, so any mismatch is attributable to tokenizer-level distributional shift rather than to waveform quality; this assumption fails when the shared embedding encoder maps distinct speech tokens to nearly identical vectors, in which case `audit_i` reflects embedding-space collapse rather than token-level distributional misalignment, which is why collision_i is reported alongside audit_i. The combination `r_i = r_acoustic_i + lambda_style_i * r_style_i` measures joint acoustic and instruction-following quality because the two rewards are computed from disjoint signals (teacher acoustic score vs. instruction-conditioned classifier) and the residualization makes the independence testable inside the method; this assumption fails when the teacher's acoustic output is itself perfectly correlated with the instruction, in which case the style reward adds no independent signal and the sum reduces to a rescaled acoustic reward, which the residualization step exposes as a near-zero r_style_resid_i.

## Contribution

(1) A verifier-gated waveform distillation procedure that augments WaveRL's frozen-TTS acoustic reward with a frozen instruction-conditioned style-classifier reward, making style-instruction fidelity an explicit on-policy training signal rather than an aggregate benchmark metric. (2) A tokenizer-agnostic distributional alignment audit based on Sinkhorn optimal-transport coupling between student token distributions and teacher-re-encoded distributions, computed on the same on-policy rollouts used for policy updates so that alignment is measured for the distribution actually being optimized. (3) A design principle that separates optimized verifiable rewards from non-optimized distributional diagnostics, preventing the alignment audit from being gamed by the policy gradient.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | UltraVoice style-controlled dialogues | Supplies instruction/audio pairs with fine-grained style labels |
| Dataset (secondary) | A second independent instruction-following speech benchmark | Tests transfer beyond a single dataset |
| Primary metric | Style Instruction Following Rate | Directly measures verifiable instruction satisfaction, not proxy quality |
| Secondary metric | Style-classifier ECE and reliability diagram on 512 held-out pairs | Checks the calibration assumption behind r_style |
| Secondary metric | Embedding-space collision rate (mean pairwise cosine similarity of distinct speech tokens) | Checks the shared-encoder injectivity assumption behind audit_i |
| Secondary metric | Pearson correlation between r_acoustic and r_style across rollouts | Directly tests the claimed reward independence |
| Baseline | WaveRL | Tests whether adding verifiable style reward improves over acoustic-only distillation |
| Baseline | UltraVoice fine-tuning | Tests whether on-policy reward beats supervised style fine-tuning |
| Baseline | Seed-TTS self-distillation | Tests whether explicit verifier gating beats implicit style factorization |
| Ablation-of-ours | VGWD without style reward | Isolates the contribution of the verifiable reward surface |
| Ablation-of-ours | VGWD without the OT audit | Confirms the audit is a diagnostic, not a hidden contributor to the gain |
| Ablation-of-ours | VGWD with fixed lambda_style=0.5 and no OOD gate | Tests whether the calibration gate and residualization matter |

### Why this setup validates the claim

This design tests a single central claim: that coupling an optimized, externally anchored style-verification reward with a non-optimized tokenizer-agnostic alignment audit produces better instruction-following speech than either acoustic-only distillation or supervised style fine-tuning, while the audit reveals tokenizer-level distributional shift that reward curves alone cannot show. WaveRL is the right primary baseline because it shares our on-policy RL loop and frozen-TTS acoustic reward, so any gain isolates the added verifiable style reward rather than a different training paradigm. UltraVoice fine-tuning tests the competing supervised route, which optimizes style but lacks on-policy exploration. Seed-TTS self-distillation tests the implicit route, where style is factored without an explicit verifier. The style-instruction-following metric is the right detector because it is the quantity the classifier reward is claimed to measure; if the method works, this metric must move, and the ablation tells us whether the verifiable reward is the cause rather than the audit or the RL loop itself. The calibration, collision, and reward-correlation diagnostics are included because the load-bearing assumption—that r_style is a calibrated, instruction-specific posterior independent of r_acoustic—is testable directly: ECE on held-out pairs checks calibration, the collision rate checks whether audit_i is reporting encoder collapse, and the r_acoustic/r_style correlation checks whether the two reward surfaces are actually disjoint. The second dataset and the audit-without-ablation test whether the gain and the diagnostic generalize beyond one benchmark and one training configuration.

### Expected outcome and causal chain

**vs. WaveRL** — On a case where the prompt requests a composite style such as "fast, whispered, and accented," WaveRL produces speech that satisfies the acoustic teacher score but drifts from the requested style because its reward is a single scalar with no instruction-conditioned verification signal. Our method instead adds a frozen classifier posterior over the same decoded waveform, so the policy gradient receives a second, structurally independent reward surface that penalizes style drift. We expect a noticeable instruction-following gap on composite and accented subsets, with near-parity on plain neutral prompts where the acoustic reward already aligns with the instruction. We also expect the r_acoustic/r_style correlation to be low on composite prompts and higher on neutral prompts, and the OOD gate to fire more often on accented instructions.

**vs. UltraVoice fine-tuning** — On a case where the student must generalize to an instruction combination not densely represented in supervised pairs, UltraVoice fine-tuning produces memorized style patterns that regress toward the training distribution because it optimizes likelihood on fixed instruction/audio pairs without on-policy exploration. Our method instead samples its own rollouts and receives verifier feedback on those exact waveforms, so it can correct style errors it actually makes. We expect our method to lead on held-out instruction combinations and on prompts where the student's initial output is off-style, while supervised fine-tuning may match or slightly exceed us on in-distribution style prompts.

**vs. Seed-TTS self-distillation** — On a case where the student's tokenizer differs from the teacher's, Seed-TTS self-distillation produces style factorization that is implicit in the teacher's own representation and does not transfer cleanly across tokenizer boundaries because it has no explicit cross-vocabulary alignment signal. Our method instead computes a Sinkhorn coupling between student and teacher-re-encoded distributions and logs it as an audit, so cross-tokenizer shift is visible and the style reward is computed on decoded waveforms rather than shared tokens. We expect a larger instruction-following gain on cross-tokenizer student/teacher pairs, and audit values that track the style-reward gain rather than staying flat, with the collision diagnostic confirming the audit is not merely reflecting encoder collapse.

### What would falsify this idea

If the instruction-following gain over WaveRL is uniform across all instruction subsets rather than concentrated on composite and accented styles where the predicted verifier-anchoring failure occurs, or if the VGWD-without-style-reward ablation matches full VGWD, then the verifiable reward surface is not doing the claimed causal work and the central claim is wrong. Likewise, if the alignment audit fails to distinguish cross-tokenizer from shared-tokenizer runs, or if the calibration/collision diagnostics show the classifier is uncalibrated or the shared encoder collapses distinct tokens, the audit is not measuring tokenizer-level distributional shift as claimed.

## References

1. WaveRL: Reinforcement Learning for Expressive Speech Distillation in Large Audio Language Models
2. Seed-TTS: A Family of High-Quality Versatile Speech Generation Models
3. UltraVoice: Scaling Fine-Grained Style-Controlled Speech Conversations for Spoken Dialogue Models
4. SLAM-Omni: Timbre-Controllable Voice Interaction System with Single-Stage Training
5. SpeechCraft: A Fine-Grained Expressive Speech Dataset with Natural Language Description
