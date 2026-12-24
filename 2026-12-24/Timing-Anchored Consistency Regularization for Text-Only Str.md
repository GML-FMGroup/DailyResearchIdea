# Timing-Anchored Consistency Regularization for Text-Only Streaming Omni-Modal Training

## Motivation

Imagining converts turn-based Qwen3-Omni into a streaming omni-modal interaction model using only text descriptions of multimodal streams, but its training objective never checks whether those imagined descriptions preserve the temporal and semantic content that the real audio/video encoders would produce. The resulting surrogate is assumed to be faithful rather than measured: the model can learn to respond to linguistic cues in the imagined text while receiving no signal that ties its imagined stream to encoder representations or chunk boundaries at inference. This matters structurally because streaming interaction requires deciding when to speak or stay silent, so any mismatch between imagined and real chunk timing or content directly corrupts the silence/reply policy that Imagining is meant to learn.

## Key Insight

Because the real audio/video encoders are fixed and available at training time, the imagined text stream can be forced to be a timing-anchored predictor of the frozen encoder's chunk-level representations, turning Imagining's unverified text surrogate into a measurable cross-modal consistency invariant that exposes and corrects surrogate-to-real shift.

## Method

**What it is.** TACR (Timing-Anchored Consistency Regularization) is an auxiliary training objective for Imagining-style text-only streaming training. Its inputs are the imagined text chunk sequence, the frozen real audio/video encoder representations at matched temporal boundaries, and the target reply/silence markers; its output is a per-chunk fidelity residual, a calibrated silence-boundary alignment loss, and a calibrated inference gate that are added to the language-model fine-tuning loss.

**Load-bearing assumption (stated explicitly).** TACR assumes that the per-chunk residual between the frozen real audio/video encoder embedding and the projected imagined-text embedding is a monotone, decision-relevant measure of surrogate-to-real shift, so that a larger residual reliably indicates that the silence/reply decision should be made more conservative. This assumption is not taken on faith: it is measured on held-out real streams via (i) rank correlation between the residual and silence-boundary error, (ii) a monotonicity curve under controlled modality-drop perturbations, and (iii) a calibration head that maps the residual to the empirical silence-decision error rate. If the residual is not monotone or not decision-relevant, the calibration head and the reported correlation expose that failure rather than hiding it.

**How it works.**

```pseudocode
Inputs:
  D_text = {(c_1..c_T, y_1..y_T)}   # imagined chunk descriptions + reply/silence targets
  E_a, E_v                          # frozen real audio/video encoders from Qwen3-Omni
  P                                 # frozen text encoder for imagined chunks
  LM                                # trainable language component
  tau = 0.5                         # EMA momentum for calibration anchors
  lambda_c = 0.3, lambda_s = 0.2    # loss weights
  K = 4                             # number of temporal boundary offsets
  d = 256                           # shared projection dimension
  g                                 # 2-layer MLP: d_in -> 256 -> 256, GeLU, LayerNorm
  calib_head                        # 2-layer MLP: 1 -> 64 -> 1, sigmoid output
  alpha = 0.1, beta = 0.5           # margin = alpha + beta * calibrated_error_prob
  theta                             # split-conformal threshold on held-out real streams

Phase 1: Boundary-matched representation coupling
  for each dialogue and each chunk t:
    h_text_t = P(c_t)                       # pooled imagined-chunk embedding
    h_real_t = concat(E_a(a_t), E_v(v_t))   # frozen real encoder embedding at same interval
    # project both to a shared d=256 space with a 2-layer MLP g
    z_text_t = g(h_text_t); z_real_t = g(h_real_t)
    # cross-modal consistency: cosine + variance-preserving MSE
    L_cons_t = 1 - cos(z_text_t, z_real_t) + ||z_text_t - z_real_t||^2 / d
    # align at K=4 boundary offsets (+/-1, +/-2 chunks) to penalize drift
    # NOTE: the min-over-offsets term is retained as a diagnostic only; it is
    # NOT used to set the residual that drives the silence margin, because the
    # minimum can be gamed by offset flexibility. The residual used downstream
    # is the exact-boundary L_cons_t.
    L_bound_t = min_{k in offsets} L_cons(z_text_t, z_real_{t+k})
    L_cons += mean_t (L_cons_t + 0.5 * L_bound_t)

Phase 2: Calibrated silence-marker alignment
  # maintain EMA anchor bank of real encoder embeddings at silence boundaries
  for each silence marker at chunk t:
    m_t = LM hidden state at the silence token
    anchor_t = EMA_update(anchor_bank, h_real_t, momentum=tau)
    # calibrated margin: silence logit must exceed reply logit by margin
    # that scales with the calibrated fidelity residual
    residual_t = detach(L_cons_t)
    # calibration head maps residual -> empirical silence-decision error prob
    # trained on held-out real streams (see Phase 2b)
    p_err_t = calib_head(residual_t)
    margin_t = alpha + beta * p_err_t
    L_sil_t = max(0, margin_t - (logit_silence(m_t) - logit_reply(m_t)))
    L_sil += mean_t L_sil_t

Phase 2b: Calibration of residual -> silence-decision error
  # held-out real validation split (never used for LM fine-tuning)
  for each real stream chunk t:
    r_t = L_cons_t (exact-boundary residual)
    e_t = 1[argmax(logit_silence, logit_reply) != y_t]  # empirical decision error
  fit calib_head by isotonic regression (or temperature-scaled logistic
  regression) on {(r_t, e_t)}; report Spearman rho(r_t, e_t) and the
  monotonicity curve before using calib_head in Phase 2.

Phase 3: Fidelity-bound gating at inference
  # at inference, real encoders are active; compute running residual
  # between real encoder embedding and the model's predicted imagined embedding
  # (from a lightweight text-only predictor head trained jointly)
  r_t = ||g_pred(LM hidden_t) - g(h_real_t)||^2 / d
  # gate uses the calibrated error probability, not the raw residual
  p_err_t = calib_head(r_t)
  # theta is a split-conformal threshold on held-out real streams so that
  # the gate carries a coverage guarantee rather than a percentile assumption
  if p_err_t > theta: suppress reply logits by (p_err_t - theta)

Total loss:
  L = L_Imagining + lambda_c * L_cons + lambda_s * L_sil
```

**Why this design.** We chose a frozen real encoder as the consistency target over jointly training the encoders because the encoders already define the inference-time representation space, and moving them would make the consistency invariant drift with the training signal, accepting the cost that the target cannot adapt to text-only data. We chose boundary-offset matching over exact one-to-one chunk alignment because annotation boundaries in text descriptions are noisy relative to real audio/video chunk boundaries, accepting the cost that the loss is less sharp at exact boundaries; we keep the offset term as a diagnostic and use the exact-boundary residual for the silence margin so that the margin cannot be gamed by offset flexibility. We chose an EMA anchor bank with a calibrated residual-scaled margin over a fixed silence threshold because a fixed threshold cannot distinguish a genuinely quiet multimodal stream from a poorly imagined one, accepting the cost of maintaining and calibrating the anchor bank. We chose a calibrated residual-gated inference rule over a learned gate because the residual is a direct distance in the frozen encoder's own representation space rather than a log-probability self-confidence signal, avoiding the known miscalibration of LLM log-probs for task correctness; the calibration head and split-conformal threshold make the residual-to-policy coupling measurable rather than assumed. Unlike standard contrastive or retrieval-style alignment (e.g., CLIP-style matching), TACR couples the imagined text stream to real encoder representations at matched temporal boundaries and propagates the calibrated residual into the silence-marker decision margin, so the objective is not nearest-neighbor retrieval but a timing-anchored consistency constraint on the streaming policy itself.

**Why it measures what we claim.** The per-chunk consistency residual `L_cons_t` measures surrogate-to-real fidelity because it assumes that cosine plus variance-preserving MSE in the frozen encoder's shared projection space is monotone in the semantic and temporal mismatch between imagined text and real multimodal content; this assumption fails when the text description is systematically under-specified (e.g., describing only one modality), in which case the residual reflects description omission rather than true cross-modal shift. The boundary-offset term `L_bound_t` measures temporal alignment because it assumes the minimum over local offsets identifies the correct correspondence between imagined chunk timing and real encoder boundaries; this assumption fails when chunk boundaries are genuinely ambiguous or when a single text chunk spans multiple real events, in which case the minimum reflects offset flexibility rather than alignment quality. The calibrated silence margin `margin_t` measures the policy's sensitivity to surrogate-to-real drift because it assumes the calibrated error probability `p_err_t` is a valid proxy for how much the silence decision should be conservative; this assumption fails when the residual is dominated by modality-specific noise rather than decision-relevant content, in which case the margin reflects encoder noise instead of policy uncertainty. The inference residual gate `p_err_t > theta` measures distribution shift because it assumes the split-conformal threshold on held-out real streams is representative of deployment shift; this assumption fails under severe domain shift, in which case the gate reflects calibration-set mismatch rather than true shift. The precondition for all four claims is the empirical monotonicity and rank correlation of the residual with silence-boundary error, which is reported before the calibration head is used.

## Contribution

(1) TACR, a timing-anchored consistency regularization objective that couples imagined text chunk descriptions to frozen real audio/video encoder representations at matched temporal boundaries and feeds the measured residual into a calibrated silence-marker margin. (2) A design principle showing that text-only streaming training can be made self-checking by treating the frozen real encoder as a timing-anchored reference rather than assuming linguistic descriptions are a sufficient proxy. (3) A residual-gated inference rule that uses encoder-space distance rather than log-probability confidence to detect surrogate-to-real shift at deployment.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Imagining 36K dialogues, real audio/video validation split | Matches text-only training with held-out real streams |
| Primary metric | Silence-boundary F1 on real streaming benchmarks | Directly tests timing-policy correctness under drift |
| Secondary metric | Spearman rho(residual, silence-boundary error) on held-out real streams | Tests the load-bearing monotonicity assumption directly |
| Secondary metric | Monotonicity curve under controlled modality-drop perturbations | Exposes failure mode where residual reflects omission |
| Baseline | Turn-based Qwen3-Omni | Tests whether streaming policy beats non-streaming conversion |
| Baseline | Four open-source SOIMs | Tests whether TACR beats existing streaming omni models |
| Baseline | Imagining without TACR | Tests whether TACR adds value beyond text-only training |
| Ablation-of-ours | TACR without residual-gated silence margin | Isolates the silence-margin mechanism |
| Ablation-of-ours | TACR with raw residual margin (no calibration head) | Isolates the calibration mechanism |
| Ablation-of-ours | TACR with min-over-offsets residual for margin | Tests whether offset flexibility biases the residual |
| Ablation-of-ours | TACR with percentile theta (no split-conformal) | Isolates the conformal threshold mechanism |

### Why this setup validates the claim

The design isolates the central claim that timing-anchored consistency between imagined text chunks and frozen real encoder representations improves streaming silence/reply decisions. The Imagining 36K dialogues with a held-out real audio/video validation split preserve the text-only training regime while providing real streams for calibration and evaluation, so any gain cannot come from seeing real multimodal training data. Turn-based Qwen3-Omni tests whether the streaming policy itself is the source of improvement; the four open-source SOIMs test whether TACR exceeds existing streaming models; and Imagining without TACR tests whether the consistency and silence-margin terms, not the base text-only training, drive the effect. The ablation removing the residual-gated silence margin isolates the specific causal path from fidelity residual to silence decision. The calibration ablation (raw residual vs. calibrated error probability) and the conformal-threshold ablation test whether the load-bearing assumption—that residual magnitude is a monotone, decision-relevant measure of surrogate-to-real shift—is actually doing the work, rather than being an unverified proxy. The Spearman correlation and monotonicity-curve metrics are reported before any F1 comparison, so the contribution is framed as a calibrated residual-to-policy coupling rather than distance-equals-uncertainty. Silence-boundary F1 is the right primary metric because the claim concerns when to stay silent versus reply, not overall response quality; a method that improves only text fluency would not move this metric.

### Expected outcome and causal chain

**vs. Turn-based Qwen3-Omni** — On a case where a user asks a question long before the answer becomes available in the stream, the turn-based baseline produces an immediate reply or misses the silence interval because it has no chunk-level silence policy. Our method instead suppresses the reply logit whenever the calibrated error probability exceeds the conformal threshold, because the calibrated residual-scaled margin forces silence when imagined-to-real fidelity is low. We expect a noticeable gap in silence-boundary F1 on long-delay subsets but parity on short-turn subsets.

**vs. Four open-source SOIMs** — On a case where a single query should trigger multiple replies across chunks, existing SOIMs produce mistimed or collapsed replies because they lack a fidelity-anchored silence margin. Our method instead uses the boundary-offset consistency term to align imagined chunks with real encoder boundaries and scales the silence margin by the calibrated error probability, so it should recover the correct reply cadence. We expect a moderate F1 gain concentrated on multi-reply and long-silence subsets, with smaller gains on single-turn subsets.

**vs. Imagining without TACR** — On a case where the imagined text description under-specifies one modality, the baseline produces a confident reply because its silence decision ignores surrogate-to-real drift. Our method instead computes the per-chunk consistency residual against frozen real encoders, maps it through the calibration head to an empirical error probability, and inflates the silence margin when that probability is high, delaying or suppressing the reply. We expect a clear F1 improvement on under-specified-modality subsets and near-parity on well-specified subsets, confirming the calibrated residual is doing the work.

**vs. TACR with raw residual margin (no calibration head)** — On a case where the residual is dominated by modality-level offset rather than instance-level content, the raw-residual variant over-suppresses replies because it treats distance as uncertainty. Our method instead uses the isotonic-calibrated error probability, which is monotone in empirical silence-decision error rather than raw distance. We expect the calibrated variant to match or exceed the raw variant on F1 and to show higher Spearman rho with silence-boundary error, confirming the calibration step is necessary.

**vs. TACR with min-over-offsets residual for margin** — On a case where a misaligned or under-specified chunk can match a neighbouring chunk, the min-over-offsets variant achieves a low residual and fails to suppress the reply. Our method instead uses the exact-boundary residual for the margin, so the residual cannot be gamed by offset flexibility. We expect the exact-boundary variant to show higher F1 on ambiguous-boundary subsets and a steeper monotonicity curve.

### What would falsify this idea

If the gain in silence-boundary F1 is uniform across subsets rather than concentrated on the predicted failure modes (long delays, multi-reply queries, under-specified descriptions), or if removing the residual-gated silence margin leaves performance unchanged, or if the Spearman correlation between the residual and silence-boundary error is near zero on held-out real streams, then the central claim that calibrated fidelity residuals drive the timing policy is wrong.

## References

1. Imagining: Text-Only Training for Streaming Omni-Modal Interaction
