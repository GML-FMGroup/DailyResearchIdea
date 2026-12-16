# Sufficiency-Calibrated Response Timing for Streaming Video-Language Models

## Motivation

Across current video-language work, mechanisms that decide whether a response is warranted are structurally decoupled from the mechanisms that decide when enough evidence has been observed: TileStream lets the language model choose response timing from token context alone with no answerability criterion tied to the causal one-second window scheduler, while VistaDPO and temporal consistency tuning optimize preference or grounding quality after a response is already produced. The consequence is that a streaming model cannot distinguish 'the evidence needed to answer has not yet arrived' from 'the evidence has arrived and the answer is X', and cannot separate that from 'the video will never contain the answer' — three states that require different actions (wait, answer, abstain) but are collapsed into one token-generation decision. This is a field-level bottleneck for calibrated answerability-conditioned response timing, not a local flaw of one system.

## Key Insight

Because the streaming scheduler exposes a monotonically growing, causally ordered window set, answerability is a monotone stopping problem over that evidence stream, so a verifier trained on window-prefix contrastive pairs and calibrated by temperature scaling yields a sufficiency score whose threshold has a direct, checkable decision-theoretic meaning rather than a post-hoc confidence readout.

## Method

## Sufficiency-Calibrated Response Timing (SCaRT)

**(A) What it is.** SCaRT augments a TileStream-style streaming video-language model with a lightweight sufficiency verifier head that reads the interleaved visual-tile, audio, and text stream at each causal one-second window boundary and outputs a scalar sufficiency score `s_t ∈ [0,1]` for the pending question, plus a scope-exhaustion flag. The scheduler uses the calibrated score to choose among three actions at every boundary: `WAIT` (continue ingesting windows), `ANSWER` (release the LM's pending response), or `ABSTAIN` (emit a calibrated refusal because the video scope is exhausted). Inputs: interleaved window stream `w_1..w_T`, pending question `q`. Outputs: a decision sequence over `t=1..T` and, when `ANSWER` is chosen, the response.

**Load-bearing assumption (stated explicitly).** SCaRT assumes that evidence sufficiency for a pending question is a monotone, prefix-local property of the causal window stream: there exists a single answer-relevant window index `t*` such that `s_t` is equivalent to the posterior that `t*` has been observed, so a scalar score trained on prefix-contrastive pairs and calibrated by temperature scaling yields a threshold with a stable decision-theoretic meaning across questions, videos, and deployment distributions. This assumption is what makes the threshold checkable; where it fails (non-contiguous evidence, retraction, phrasing-level unanswerability, calibration shift) the score reflects recency of partial evidence, stale evidence, question-video mismatch, or calibration-split difficulty instead. The evaluation therefore includes a diagnostic subset of non-contiguous and contradictory-evidence cases plus calibration diagnostics to test this assumption directly.

**(B) How it works.**

```pseudocode
# SCaRT: per-window-boundary gating over the causal window stream
# Inputs: windows w_1..w_T (visual tiles + aligned audio + text), question q
# Hyperparameters: tau_hi (answer threshold), tau_lo (abstain/scope threshold),
#                  K (prefix-pair batch), calibration split fraction
# Verifier head: 2-layer MLP, hidden=256, GeLU, dropout=0.1, input = LM_hidden_state dim
# Scope head:    2-layer MLP, hidden=256, GeLU, input = LM_hidden_state dim
# Calibration split: 10% of training prefixes (>=512 prefixes), stratified by question type

for t in 1..T:
    h_t = LM_hidden_state(w_1..w_t, q)          # shared backbone, no extra encoder
    s_t = sigmoid(verifier_head(h_t))            # scalar sufficiency score
    e_t = scope_head(h_t)                        # scope-exhaustion logit

    # Decision rule (monotone in t; once ANSWER fires, stream halts)
    if s_t >= tau_hi:
        action = ANSWER; emit LM_response(h_t); break
    elif (t == T) or (sigmoid(e_t) >= tau_lo and s_t < tau_hi):
        action = ABSTAIN; emit calibrated_refusal(q); break
    else:
        action = WAIT

# --- Training (single post-training stage, joint with TileStream objective) ---
# 1. Build prefix-contrastive pairs from existing QA data:
#    for each (video, q, gold_answer) with answer-relevant window index t*:
#      positive prefix  = windows 1..t*     (sufficient)
#      negative prefixes = windows 1..t for t < t*  (insufficient)
#      out-of-scope negative: full video where q is unanswerable (from answerability data)
#    t* is obtained by temporal-grounding alignment (no manual labeling); for
#    multi-event questions we take t* = last answer-relevant window and flag the
#    instance as a non-contiguous diagnostic case.
# 2. Verifier loss: binary cross-entropy on (positive vs negative) prefix pairs,
#    with K=8 pairs per batch, plus a monotonicity regularizer:
#      L_mono = mean_t relu(s_t - s_{t+1})   # sufficiency must not decrease as evidence grows
# 3. Scope head loss: BCE on scope-exhaustion labels (answerable vs unanswerable videos)
# 4. Calibration: hold out a calibration split (10%, >=512 prefixes); fit temperature T_cal
#    by minimizing negative log-likelihood of the verifier on held-out prefixes; set
#      tau_hi = smallest threshold with empirical precision >= p_target (0.95)
#      tau_lo = largest threshold with empirical abstain-recall >= r_target (0.90)
#    Report reliability diagrams and ECE of s_t on the held-out prefixes, and check
#    that empirical precision at tau_hi matches p_target per question type.
# 5. Joint objective: L = L_TileStream + lambda_v * L_verifier + lambda_s * L_scope
#    + lambda_m * L_mono, with lambda_v=0.5, lambda_s=0.25, lambda_m=0.1.
# 6. Reduced-scale protocol: freeze the backbone and train only verifier + scope heads
#    on a 20% window subset (approx. 1 GPU-day on 8xA100); full joint run approx.
#    4 GPU-days on 8xA100, verifier+scope heads add <1% parameters.
```

**(C) Why this design.** We chose a single shared-backbone verifier head over a separate verifier model because the sufficiency signal must be computed on exactly the same interleaved representation the LM uses to answer, so that a score of `s_t` and the answer it gates cannot drift apart; the cost is that the verifier inherits the backbone's representation errors and cannot be swapped independently. We chose prefix-contrastive training pairs (same question, windows `1..t` vs `1..t*`) over generic answerability classification because the hard negative for a streaming scheduler is not an unanswerable question but an answerable question observed too early, and only prefix pairs put that case in the training distribution; the cost is that constructing `t*` requires answer-relevant window annotations, which we obtain by temporal-grounding alignment rather than manual labeling. We chose temperature scaling on a held-out calibration split over using raw head logits because the decision thresholds `tau_hi`/`tau_lo` are only meaningful if the score's scale is fixed across questions and videos; the cost is a calibration split that reduces training data and can be distribution-sensitive. We chose a monotonicity regularizer over a hard monotone parameterization because sufficiency should be non-decreasing in evidence under the causal-window assumption, and a soft penalty preserves the backbone's ability to revise earlier judgments; the cost is that monotonicity is encouraged, not guaranteed. A domain expert would not describe SCaRT as a variant of TileStream's LM-decided response timing, nor of VistaDPO's post-hoc preference optimization: TileStream's scheduler has no answerability criterion coupled to the window boundary, and VistaDPO re-ranks responses after generation, whereas SCaRT makes the window boundary itself the decision surface and trains the gate against prefix contrastive negatives that neither method constructs.

**(D) Why it measures what we claim.** The verifier score `s_t` measures evidence sufficiency for the pending question because the prefix-contrastive training assumption makes `s_t` equivalent to the posterior that the answer-relevant window has already been observed; this assumption fails when the answer-relevant content is distributed across non-contiguous windows (e.g., a question requiring two separated events), in which case `s_t` reflects recency of partial evidence rather than completeness. The monotonicity penalty measures the causal-window assumption that evidence accumulates and is never retracted because the scheduler only appends windows; this assumption fails when a later window contradicts an earlier one (e.g., an object appears then is removed), in which case the penalty suppresses a legitimate downward revision and the score reflects stale evidence. The scope-exhaustion logit `e_t` measures whether the video's informational scope can ever support an answer because it is trained on unanswerable-video labels from answerability data; this assumption fails when an unanswerable question is unanswerable only relative to the question's phrasing rather than the video content, in which case `e_t` reflects question-video mismatch rather than true scope exhaustion. The calibrated thresholds `tau_hi`/`tau_lo` measure the intended precision/recall operating points because temperature scaling on a held-out split makes the score's scale comparable across questions; this assumption fails under distribution shift between calibration and deployment videos, in which case the thresholds reflect the calibration split's difficulty rather than the deployed operating point. The reliability diagram and ECE on held-out prefixes measure whether the score's scale is fixed as claimed because calibration is fit on a held-out split; this assumption fails when the calibration split's question-type mix differs from deployment, in which case ECE rises and empirical precision at `tau_hi` departs from `p_target`.

## Contribution

(1) SCaRT, a sufficiency-calibrated response-timing mechanism that couples a prefix-contrastive verifier head and scope-exhaustion head to the causal one-second window scheduler of a streaming video-language model, producing a single calibrated decision over WAIT/ANSWER/ABSTAIN at every window boundary. (2) A prefix-contrastive training and temperature-calibration procedure that turns an answerability signal into operating-point-meaningful thresholds, together with a monotonicity regularizer aligned to the causal-window evidence-accumulation property. (3) An analysis protocol that separates the three streaming failure states (premature answer, missed answer, failure to abstain) and attributes them to the sufficiency score, the scope head, or the threshold calibration.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Streaming audio-visual QA with temporal grounding, plus answerability split, plus a diagnostic subset of non-contiguous and contradictory-evidence questions | Provides window-level evidence timing, unanswerable questions, and assumption-failure cases |
| Primary metric | Precision-recall tradeoff of ANSWER vs ABSTAIN at fixed latency budgets (multiple budgets: 2s, 4s, 8s) | Directly measures calibrated decision timing across budgets |
| Secondary metric | Reliability diagram and ECE of `s_t` on held-out prefixes; empirical precision at `tau_hi` per question type | Tests the claimed score-to-posterior equivalence |
| Baseline 1 | TileStream streaming scheduler | Tests LM-decided timing without sufficiency gate |
| Baseline 2 | Answerability-aligned Video-LLM | Tests post-hoc refusal without boundary coupling |
| Baseline 3 | VistaDPO-style preference tuning | Tests response re-ranking without timing control |
| Baseline 4 | Fixed-delay wait-then-answer (delay LM response by d windows, d ∈ {1,2,4}) | Isolates boundary-level gating from simple timing heuristics |
| Baseline 5 | LM next-token entropy stopping signal | Isolates calibrated gate from LM-internal confidence |
| Ablation-of-ours | SCaRT without prefix-contrastive negatives | Isolates the early-prefix hard-negative mechanism |
| Ablation-of-ours | SCaRT without monotonicity regularizer | Isolates the monotonicity assumption's contribution |
| Ablation-of-ours | SCaRT without temperature calibration (raw logits) | Isolates the calibration mechanism |
| Backbones | TileStream and a second streaming VLM | Tests generality across streaming backbones |

### Why this setup validates the claim

The central claim is that making the causal one-second window boundary the decision surface, with a sufficiency score trained against early-prefix negatives, improves when-to-answer and when-to-abstain decisions relative to methods that decide timing inside the LM or refuse after generation. The dataset must therefore contain both answerable questions with identifiable answer-relevant windows and genuinely unanswerable questions, so that ANSWER and ABSTAIN are both testable and the same instance can be scored at multiple prefix lengths; the diagnostic subset of non-contiguous and contradictory-evidence questions is included because the load-bearing assumption predicts exactly where the score should degrade, and a method that only works on single-window evidence would not support the claim. The primary metric is the precision-recall tradeoff of the ANSWER versus ABSTAIN decision at fixed latency budgets, because the method's predicted effect is a shift in the operating curve, not a uniform accuracy gain; a metric that ignores timing or refusal would not detect the claimed mechanism. The reliability diagram and ECE directly test the equivalence between `s_t` and the posterior that the answer-relevant window has been observed, and per-question-type precision at `tau_hi` tests whether the calibrated threshold transfers across question types. TileStream tests the sub-claim that LM-decided timing lacks an answerability criterion coupled to the boundary; the answerability baseline tests whether refusal can be bolted on after the fact; VistaDPO tests whether post-hoc preference re-ranking substitutes for boundary-level gating; the fixed-delay and entropy baselines test whether a simple timing heuristic or LM-internal confidence already captures the gain, which is necessary to isolate the novelty of boundary-level calibrated gating. The ablation removes only the prefix-contrastive negatives, so any gap between it and full SCaRT isolates the early-prefix hard-negative mechanism rather than the verifier head itself; the monotonicity and calibration ablations isolate those components separately. Running on two streaming backbones tests whether the effect is a field-level fix rather than a single-system improvement.

### Expected outcome and causal chain

**vs. TileStream streaming scheduler** — On a case where the question is answerable but the answer-relevant event arrives in window four, TileStream's LM may emit a response at window one or two because its scheduler has no explicit sufficiency criterion tied to the boundary, producing an early, under-informed answer. Our method instead holds at WAIT because the verifier score on the short prefix is low, then fires ANSWER once the relevant window is ingested. We expect a noticeable gain on early-prefix answerable cases and near-parity on questions answerable from the first window, with the gain concentrated in the latency-sensitive subset.

**vs. Answerability-aligned Video-LLM** — On a case where the video is still accumulating evidence and the question is answerable only after a later window, the answerability baseline tends to either answer prematurely or abstain because its refusal criterion was trained on full-video scope rather than per-boundary sufficiency. Our method instead separates the two heads, so the scope head stays low while the sufficiency head rises with evidence, yielding WAIT then ANSWER. We expect fewer false abstentions on answerable streaming cases and comparable refusal recall on truly unanswerable videos.

**vs. VistaDPO-style preference tuning** — On a case where an early response is fluent but misses a later event, VistaDPO can re-rank candidate responses but cannot change when the response is released, so the timing error persists. Our method instead gates release at the boundary, so the same instance is answered only after the sufficient prefix. We expect a gap on timing-sensitive cases and parity on offline full-video QA, where re-ranking has no timing disadvantage.

**vs. Fixed-delay wait-then-answer** — A fixed delay of d windows cannot adapt to when the answer-relevant event actually arrives: it answers too early when the event is late and wastes latency when the event is early. Our method instead fires ANSWER when `s_t` crosses `tau_hi`, which tracks the actual arrival of evidence. We expect SCaRT to dominate the fixed-delay curve at every latency budget, with the gap largest on instances whose answer-relevant window is far from the mean.

**vs. LM next-token entropy stopping signal** — Entropy reflects uncertainty about the next token, not whether the pending question's evidence has arrived, so it can be low on a fluent but under-informed early response. Our method instead uses a score trained against early-prefix negatives, which directly penalizes answering before `t*`. We expect SCaRT to beat entropy stopping on early-prefix answerable cases and to show lower ECE on held-out prefixes.

### What would falsify this idea

If the gain over TileStream is uniform across early-prefix and first-window-answerable subsets rather than concentrated where the predicted early-prefix failure occurs, or if removing prefix-contrastive negatives leaves the ANSWER/ABSTAIN curve unchanged, then the claimed boundary-level sufficiency mechanism is not what produces the effect and the central claim is wrong. Additionally, if SCaRT does not beat the fixed-delay and entropy baselines at matched latency budgets, or if ECE on held-out prefixes is high and empirical precision at `tau_hi` departs from `p_target` per question type, then the claimed score-to-posterior equivalence and calibrated threshold meaning are not supported.

## References

1. TileStream: A Codec-Guided Omni Model for Offline and Streaming Video Understanding
