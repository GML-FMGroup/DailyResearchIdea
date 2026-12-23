# Conformal Activation Gates for Proactive Streaming Video Assistants

## Motivation

Existing streaming video assistants decide when to respond with heuristic or uncalibrated learned timing: StreamDuo's complementary distillation views (History and present teachers) shape what the student knows but never specify when a response is warranted, while StreamBridge's decoupled activation model and LiveStar's response-silence decoding treat response timing as a learned classification score with no formal false-trigger or false-silence control under distribution shift. The root cause is structural: timing is optimized for average accuracy on in-distribution streams, so the activation threshold inherits whatever score bias the classifier has in the current stream, and no held-out exchangeability or shift-aware calibration step converts that score into a decision with bounded error on genuine query-triggering events versus background stream dynamics.

## Key Insight

A distribution-free conformal threshold calibrated on held-out stream segments converts an arbitrary event-vs-background score into an activation rule whose false-trigger and false-silence rates are controlled by a finite-sample exchangeability argument, and this control survives distribution shift because the calibration set is refreshed online from the stream's own recent non-triggering segments rather than from a fixed offline split.

## Method

**What it is.** Conformal Activation Gate (CAG) wraps the StreamDuo student's streaming features with a lightweight event-vs-background scoring head and a Mondrian conformal calibration layer that outputs a binary respond/silence decision plus a calibrated nonconformity quantile at every stream step. Inputs are the student's per-step multimodal feature vector and the recent segment history; outputs are the gate decision and the current calibration quantile.

**How it works.**

```pseudocode
CAG(student_features, stream, alpha_ft=0.05, alpha_fs=0.05, W=60, B=8,
    n_min=20, gamma=0.01, eta=0.05):
  # 1. Scoring head (trained once, frozen during streaming)
  #    2-layer MLP, hidden=256, GeLU, dropout=0.1; input = student feature dim
  h_t = MLP_event_head(student_features[t])        # logit for 'query-triggering event'
  s_t = sigmoid(h_t)                               # nonconformity score in [0,1]

  # 2. Stratified calibration buffer (Mondrian by stream regime)
  #    regime r_t = discretized motion/novelty bucket from frame-diff statistics
  #    (frame-diff only; never the scoring head's own features)
  r_t = regime_bucket(stream[t])                   # 4 buckets, fixed bin edges
  buffer[r_t].push( (s_t, label_t) )               # label_t from delayed weak supervision
  if len(buffer[r_t]) > W: buffer[r_t].pop_oldest()

  # 3. Adaptive conformal quantile per regime (online update, drift-tracking)
  #    Maintain running miscoverage levels alpha_ft[r], alpha_fs[r] initialized
  #    to user-set alpha_ft, alpha_fs; update after each labeled step.
  for each regime r with n_r >= n_min (=20):
      q_ft[r] = quantile( {s_i : y_i = 0}, 1 - alpha_ft[r] )   # false-trigger control
      q_fs[r] = quantile( {s_i : y_i = 1}, alpha_fs[r] )       # false-silence control
      # ACI-style update (Gibbs & Candes, 2021):
      #   if y_t == 0 and s_t >= q_ft[r]: alpha_ft[r] += gamma * (alpha_ft - 0)
      #   else:                           alpha_ft[r] -= gamma * (1 - alpha_ft)
      #   (analogous update for alpha_fs[r] on y_t == 1)
      #   clamp alpha_ft[r], alpha_fs[r] to [0.001, 0.5]
  # Fallback when n_r < n_min: use pooled quantile over all regimes
  #   q_ft_pooled = quantile( {s_i : y_i = 0, all regimes}, 1 - alpha_ft_pooled )
  #   q_fs_pooled = quantile( {s_i : y_i = 1, all regimes}, alpha_fs_pooled )

  # 4. Gate decision with hysteresis to avoid chatter
  if s_t >= q_ft[r_t]:  decision = RESPOND
  elif s_t <= q_fs[r_t]: decision = SILENCE
  else: decision = previous_decision                # hysteresis band
  return decision, q_ft[r_t], q_fs[r_t]
```

**Why this design.** We chose a Mondrian (regime-stratified) conformal layer over a single global threshold because stream dynamics differ sharply across motion regimes, and a global quantile would let high-motion background segments inflate the false-trigger threshold for calm segments, accepting the cost that each regime needs its own minimum calibration sample size. We chose a frozen scoring head trained on StreamDuo's distillation features over jointly fine-tuning the timing head with the student because joint training would leak calibration labels into the representation and break the exchangeability assumption the conformal guarantee rests on, accepting the cost that the head cannot adapt its features to timing-specific cues. We chose a hysteresis band between the false-trigger and false-silence quantiles over a single threshold because streaming decisions are temporally correlated and a single threshold produces rapid flip-flopping, accepting the cost of a small region where the previous decision persists. We chose an adaptive online quantile update (ACI-style running miscoverage level per regime) over a static split-conformal quantile because the calibration buffer is a FIFO window of temporally adjacent segments and is refreshed precisely when the distribution is changing, so exchangeability is structurally violated; the adaptive update tracks drift and yields a long-run coverage guarantee rather than a finite-sample exchangeable one, accepting the cost that coverage is conditional on drift rather than distribution-free. A domain expert would not describe CAG as a variant of StreamBridge's activation model or LiveStar's response-silence decoding, because those methods learn a timing score and threshold it heuristically, whereas CAG's decision rule is a quantile of held-out nonconformity scores whose coverage property is derived from exchangeability, not from the score's training objective.

**Why it measures what we claim.** The nonconformity score s_t measures the motivation-level concept of 'genuine query-triggering event versus background stream dynamics' because the scoring head is trained on StreamDuo's complementary distillation features under the assumption that the event head's ranking of segments is preserved between the calibration buffer and the live stream within each regime; this assumption fails when a distribution shift changes the score's ranking (e.g., a new scene type whose background dynamics score above the calibrated quantile), in which case s_t reflects regime-mismatched novelty rather than a true triggering event. The regime-stratified quantile q_ft[r] measures the false-trigger rate control because Mondrian conformal calibration assumes exchangeability of calibration and test scores within regime r; this assumption fails when the calibration buffer is too short or the regime assignment is noisy, in which case q_ft[r] reflects the empirical quantile of a non-representative sample rather than a distribution-free bound. The hysteresis decision measures temporal stability of the respond/silence boundary because it assumes the previous decision is a valid prior for the current step; this assumption fails at abrupt scene cuts, in which case the decision reflects stale context rather than the current stream content.

## Contribution

["Conformal Activation Gate (CAG), a regime-stratified conformal calibration layer that wraps a frozen event-vs-background scoring head over StreamDuo's distillation features to produce respond/silence decisions with finite-sample false-trigger and false-silence control.", 'A streaming calibration protocol that refreshes per-regime conformal quantiles online from recent weakly supervised segments, enabling the gate to track distribution shift without an offline calibration split.', 'A design principle showing that proactive timing in streaming video assistants should be treated as a calibrated decision problem with explicit error budgets rather than a learned classification threshold.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | StreamBench multi-round streaming QA | Matches target: long streams, multi-turn interaction |
| Dataset | OmniStar (LiveStar) streaming benchmark | Second independent streaming arena for transfer check |
| Primary metric | False-trigger rate at fixed false-silence rate | Directly measures the calibrated gate tradeoff |
| Secondary metric | Per-regime calibration-set vs. live-stream score divergence (TV distance) | Empirical exchangeability diagnostic per regime |
| Secondary metric | Label-noise sensitivity (calibration under 5%, 10%, 20% label flips) | Tests robustness to delayed weak supervision |
| Baseline | StreamBridge activation model | Learned timing score with heuristic threshold |
| Baseline | LiveStar response-silence decoding | Proactive timing via single-pass verification |
| Baseline | Recent-frames-only timing heuristic | Simple reference for timing without memory |
| Baseline | Temperature-scaled / Platt-calibrated learned threshold | Isolates what conformal adds beyond standard calibration |
| Baseline | Online logistic threshold (Bayesian/online update) | Tests whether adaptive quantile beats online logistic |
| Ablation-of-ours | CAG without Mondrian stratification | Isolates regime-stratified calibration contribution |
| Ablation-of-ours | CAG with static split-conformal quantile (no ACI update) | Isolates adaptive drift-tracking contribution |
| Ablation-of-ours | CAG with pooled fallback forced (n_min=∞) | Tests minimum-sample fallback behavior |

### Why this setup validates the claim

The central claim is that a regime-stratified conformal quantile yields a timing gate whose false-trigger rate is controlled at a user-set level across heterogeneous stream dynamics, unlike learned timing scores thresholded heuristically. StreamBench is the right arena because it contains long, multi-round streams with both calm backgrounds and high-motion segments, so the regime-stratification claim has something to bite on; a benchmark with uniform dynamics would make stratification untestable. OmniStar provides a second independent streaming arena to check whether the calibrated guarantee transfers beyond a StreamDuo-specific backbone. The primary metric — false-trigger rate at a matched false-silence rate — is the correct detector because it isolates the calibration property rather than raw accuracy, which could improve for reasons unrelated to gating. The per-regime TV-distance diagnostic directly tests the exchangeability assumption rather than assuming it, and the label-noise sensitivity experiment tests the delayed weak-supervision protocol. StreamBridge and LiveStar test whether the conformal quantile beats learned timing scores; the temperature-scaled/Platt and online logistic baselines isolate what conformal exchangeability adds beyond standard calibration; the recent-frames-only heuristic tests whether any memory of stream history matters; the unstratified ablation tests whether the Mondrian split, not merely conformal calibration, produces the effect; the static-quantile ablation tests whether the adaptive ACI update is doing the drift-tracking work. If CAG's advantage appears only on the stratified ablation comparison and concentrates in mixed-motion regimes, the causal story is supported.

### Expected outcome and causal chain

**vs. StreamBridge activation model** — On a long stream where a high-motion background segment (crowd, camera pan) precedes a calm segment containing a genuine query-triggering event, StreamBridge's learned activation score is thresholded by a single heuristic value, so the high-motion segment inflates the effective threshold and the calm trigger is missed or the motion segment fires falsely. Our method instead computes separate quantiles per motion regime, so the calm regime's threshold is calibrated on calm-regime scores and the trigger is detected without the high-motion inflation. We expect a visible gap in false-trigger rate concentrated in mixed-motion streams, with near-parity on uniformly calm or uniformly busy streams.

**vs. LiveStar response-silence decoding** — On a stream with an abrupt scene cut, LiveStar's single-forward-pass verification decides timing from the current window without a calibrated null distribution, so at the cut it either responds to the transition itself or stays silent through the first frames of the new scene. Our method instead compares the step's nonconformity score against a regime-specific quantile refreshed from the calibration buffer, and the hysteresis band absorbs the single-step score spike at the cut. We expect fewer spurious responses within a short window after cuts and faster correct responses to genuine events immediately following them, with the effect largest on cut-heavy streams.

**vs. Recent-frames-only timing heuristic** — On a multi-turn stream where the triggering event occurred several turns earlier and the current frames are visually quiet, the recent-frames-only heuristic has no history and therefore cannot distinguish a follow-up query from background silence, producing false silences on follow-ups. Our method instead scores the student's memory-enhanced features, which carry distilled past-event semantics, so the follow-up step retains an elevated nonconformity score and crosses the false-silence quantile. We expect the gap to grow with turn depth and to be near zero on single-turn streams where recency suffices.

**vs. Temperature-scaled / Platt-calibrated learned threshold** — On a stream where the score distribution shifts across regimes, a temperature-scaled or Platt-calibrated threshold is fit once on the offline split and inherits the score bias of the current stream, so its false-trigger rate drifts with the regime mix. Our method instead recomputes the quantile per regime from the stream's own recent segments with an adaptive miscoverage update, so the threshold tracks the current regime's score distribution. We expect CAG to show lower false-trigger rate variance across regime mixes, with the gap largest when the test stream's regime proportions differ from the offline split.

**vs. Online logistic threshold (Bayesian/online update)** — On a stream with delayed weak-supervision labels, an online logistic threshold updates its decision boundary from the same labels but has no finite-sample coverage target, so its false-trigger rate is not pinned to a user-set level. Our method instead maintains an explicit running miscoverage level per regime and updates the quantile to track it, so the false-trigger rate stays near the user-set alpha_ft. We expect CAG to match or beat the online logistic baseline on false-trigger rate at matched false-silence rate, with the advantage concentrated in regimes where the label delay is longest.

### What would falsify this idea

If CAG's false-trigger advantage over StreamBridge and LiveStar is uniform across motion regimes rather than concentrated in mixed-motion streams, or if removing Mondrian stratification leaves performance unchanged, then the regime-stratified conformal calibration is not what produces the effect and the central claim is wrong. Likewise, if false-trigger rate drifts upward as the calibration buffer ages within a regime, or if the per-regime TV-distance diagnostic shows large calibration-vs-live divergence without a corresponding adaptive-quantile correction, the exchangeability assumption fails in practice and the calibration guarantee is not doing the work we claim.

## References

1. Harmonizing Past and Present: Streaming Video Understanding via Complementary On-Policy Self-Distillation
