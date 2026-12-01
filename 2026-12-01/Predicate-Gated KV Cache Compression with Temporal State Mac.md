# Predicate-Gated KV Cache Compression with Temporal State Machines for User-Conditioned Streaming Video Alerting

## Motivation

Across streaming video understanding systems, the identity of a user-specified event is assumed to survive compression rather than being explicitly preserved: InfiniPot-V is explicitly query-agnostic and ranks tokens by Value-Norm, while StreamChat and StreamBridge compress memory with hierarchical or round-decayed strategies that never condition on the user's trigger. DriveStreamBench shows that all evaluated VLMs fail user-conditioned watch-and-notify alerting, revealing that the field's compression-first pipeline structurally erases the very event identity that downstream alerting must detect. The root cause is that compression and condition-tracking are treated as independent stages, so no compression decision is accountable to the predicate the user actually asked about.

## Key Insight

When the user's trigger is compiled into an explicit predicate set before compression, token salience becomes a predicate-membership test rather than a query-agnostic norm, so the compressed cache is a sufficient statistic for predicate satisfaction and alert timing reduces to a monotone state-machine crossing rather than a re-reading of lost evidence.

## Method

**What it is.** PRISM (Predicate-Referenced Incremental Salience Memory) is a query-conditioned streaming compression layer that sits between the video encoder and any frozen Video-LLM. Its inputs are the incoming frame tokens (with their KV entries), a natural-language user trigger, and a calibrated threshold τ; its outputs are a length-capped KV cache whose retained tokens are predicate-relevant, plus a per-predicate state vector and an alert decision per frame.

**Load-bearing assumption (stated explicitly).** PRISM assumes that a frozen linear probe f_proj applied to a Video-LLM's hidden states yields token embeddings whose cosine similarity to a condition-encoder text embedding e_k is a monotone, predicate-specific measure of that token's evidential contribution to the user's trigger, such that thresholding s(x) at a calibrated θ_keep preserves exactly the evidence needed for alerting. This is the cross-modal alignment/transferability claim; it is not assumed silently. PRISM verifies it at stream start (Phase 1b) and falls back to a hybrid retention rule when separation is poor, as specified below.

**How it works.**

```pseudocode
# Phase 1: Condition compilation (once, at stream start)
P = ConditionEncoder(trigger)            # returns K predicates {p_1..p_K},
                                         # each p_k = (text_embed e_k, horizon h_k, weight w_k)
S = zeros(K)                             # predicate state vector, S_k in [0,1]
C = empty KV cache; cap = M tokens       # M set by device memory budget

# Phase 1b: Per-predicate calibration and verification (once, at stream start)
#   Probe set: 256 in-domain frames with token-level predicate-positive/negative labels
#   (held-out split, disjoint from evaluation). For each predicate k:
#     - Compute s_k(x) = cos(f_proj(h_x), e_k) on probe tokens.
#     - Fit a per-predicate logistic head g_k(s_k(x)) on these labels (2-parameter
#       sigmoid: slope a_k, bias b_k; closed-form fit, no gradient steps).
#     - Set theta_keep,k = the score threshold maximizing balanced accuracy on the probe.
#     - Set tau_k = the 90th percentile of g_k on predicate-negative probe tokens
#       (i.e., false-positive rate <= 10% on the probe).
#     - Compute separation AUC_k of g_k on the probe.
#     - If AUC_k < 0.70: mark predicate k as HYBRID; retention for k uses
#       s_k(x) OR VaN(x) (InfiniPot-V Value-Norm), so the gate is not hostage
#       to an uncalibrated score.
#   Report AUC_k and the fraction of HYBRID predicates per domain.

# Phase 2: Per-frame streaming loop
for frame t with tokens X_t = {x_{t,1}..x_{t,n}} and KV entries KV_t:
    # 2a. Predicate salience gate (replaces Value-Norm ranking)
    for each token x in X_t:
        s(x) = max_k  w_k * g_k( cos( f_proj(h_x), e_k ) )   # f_proj: frozen linear probe, 128-d;
                                                              # g_k: per-predicate 2-param logistic head
    keep_t = { x in X_t : s(x) > theta_keep(x) }              # theta_keep(x) = theta_keep,k of argmax k;
                                                              # HYBRID predicates also retain VaN(x) > theta_VaN
    # 2b. Length-independent compression pass
    C = C union KV(keep_t)
    if |C| > M:
        C = TopM_by_salience(C, M)                     # drop lowest s(x); ties broken by recency
    # 2c. Temporal predicate-state machine update
    for each predicate k:
        m_k = max_{x in keep_t} g_k( cos(f_proj(h_x), e_k) ) * w_k   # frame-level match score
        S_k = alpha_k * S_k + (1 - alpha_k) * m_k              # alpha_k = exp(-1/h_k), h_k in frames
        if S_k > tau_k and not fired_k:
            fire alert for predicate k; fired_k = True
        if S_k < tau_k * 0.5:  fired_k = False             # hysteresis reset
    emit (C, S, alerts)

# Phase 3: Alert-time response
on alert for predicate k:
    response = VideoLLM.generate(query=trigger, cache=C, state=S_k)
```

**Why this design.** We chose a *predicate-set gate over a Value-Norm ranker* because InfiniPot-V's VaN score is query-agnostic and therefore cannot distinguish a high-magnitude but irrelevant token (e.g., a bright billboard) from a low-magnitude but predicate-critical token (e.g., a pedestrian entering the frame); the cost is that we must calibrate θ_keep and the projection f_proj once per domain, which we do on a held-out split rather than per-query. We chose a *per-predicate exponential state machine with hysteresis* over a single global satisfaction score because DriveStreamBench-style triggers are conjunctive or disjunctive compositions whose individual satisfaction times differ; a single score would either fire late on the first-satisfied predicate or fire repeatedly on a flickering one, whereas per-predicate decay with a reset band (τ and 0.5τ) gives monotone crossing and debouncing at the cost of K extra scalars. We chose a *length-independent TopM_by_salience compression* over InfiniPot-V's TaR+VaN two-stage pass because the predicate score s(x) is already the quantity we want to preserve, so re-ranking by it makes compression accountable to the condition; the cost is that tokens relevant to *future* unspecified follow-up questions may be dropped, which we accept because the trigger is known at stream start. A domain expert would not describe PRISM as a variant of InfiniPot-V: InfiniPot-V compresses by temporal redundancy and value norm with no knowledge of the query, whereas PRISM's compression decisions are a deterministic function of the compiled predicate set, and its alerting is a state-machine crossing on that same set—not a post-hoc query against a compressed cache.

**Why it measures what we claim.** The quantity `s(x) = max_k w_k g_k(cos(f_proj(h_x), e_k))` measures *predicate relevance of a token* because the assumption is that the frozen projection f_proj maps hidden states into the same semantic space as the condition-encoder text embedding e_k, so cosine similarity is a monotone proxy for the token's evidential contribution to predicate k, and the per-predicate logistic head g_k (fit on 256 labeled probe frames) corrects the modality-gap offset and scale so that s(x) is calibrated to predicate satisfaction rather than generic visual-text alignment; this assumption fails when a token is visually ambiguous (e.g., a partially occluded object) and projects near multiple e_k, in which case s(x) reflects generic visual-text alignment rather than predicate-specific evidence—which is why we report separation AUC_k on the probe and fall back to HYBRID (predicate score OR VaN) retention when AUC_k < 0.70. The quantity `S_k = alpha_k S_k + (1-alpha_k) m_k` measures *temporal predicate satisfaction* because the assumption is that predicate satisfaction is a first-order Markov process whose per-frame evidence m_k is conditionally independent given the true state, making the exponential filter a sufficient statistic; this assumption fails when a predicate requires a *sequence* of frames (e.g., "vehicle drifting") rather than a single-frame match, in which case S_k reflects instantaneous co-occurrence rather than event completion. The hysteresis band (τ_k, 0.5τ_k) measures *alert calibration* because the assumption is that false-positive and false-negative costs are symmetric around τ_k, so a single threshold with a reset gap bounds oscillation; this assumption fails under asymmetric costs (a missed pedestrian is worse than a spurious alert), in which case the alert rate reflects the chosen τ_k rather than the model's true calibration, which is why we report both precision and recall against DriveStreamBench's gated protocol and additionally a cost-weighted alert metric with a 10:1 miss-to-false-alarm ratio.

## Contribution

['PRISM, a query-conditioned streaming compression layer that compiles a natural-language trigger into a predicate set and makes every cache-retention decision a deterministic function of predicate salience, replacing query-agnostic Value-Norm ranking with a per-token salience gate.', 'A per-predicate temporal state machine with exponential decay and hysteresis that converts compressed-cache evidence into calibrated alert decisions, establishing that alert timing can be decoupled from cache size without re-reading dropped tokens.', 'A design principle for streaming video assistants: condition identity should be compiled before compression, not queried after it, so that compression and condition-tracking share a single salience surface.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | DriveStreamBench | User-conditioned watch-and-notify streaming driving video |
| Dataset | StreamBench (user-conditioned trigger subset) | Tests predicate-gating transfer beyond driving |
| Dataset | OmniStar (user-conditioned trigger subset) | Tests predicate-gating transfer beyond driving |
| Primary metric | Alert precision-recall against gated protocol | Detects both missed and spurious alerts |
| Secondary metric | Cost-weighted alert error (10:1 miss-to-false-alarm) | Tests calibration under asymmetric costs |
| Secondary metric | Separation AUC_k on 256-frame probe | Validates frozen-projection assumption per predicate |
| Baseline | InfiniPot-V | Query-agnostic KV compression, no predicate gating |
| Baseline | StreamBridge | Proactive activation without predicate state machine |
| Baseline | DriveStream-SFT | Supervised reference trained on benchmark splits |
| Ablation-of-ours | PRISM without predicate state machine | Isolates salience gate from temporal crossing |
| Ablation-of-ours | PRISM with rule-based condition compilation | Isolates learned vs. rule-based trigger parsing |
| Ablation-of-ours | PRISM with global θ_keep, τ (no per-predicate calibration) | Isolates per-predicate calibration from fixed operating point |

### Why this setup validates the claim

The central claim is that predicate-referenced salience compression plus a per-predicate state machine produces better user-conditioned alerting than query-agnostic compression or generic proactive activation. DriveStreamBench is the right primary test because its triggers are exactly the conjunctive/disjunctive user conditions PRISM compiles, and its gated protocol separates precision from recall so a method that fires constantly cannot win by recall alone. StreamBench and OmniStar user-conditioned trigger subsets test whether the predicate-gating principle transfers beyond the driving domain, and whether the clutter/flicker/composition subset structure predicts gains there too. InfiniPot-V tests the sub-claim that compression must be accountable to the predicate: if query-agnostic VaN ranking is sufficient, PRISM should show no advantage on alert precision. StreamBridge tests the sub-claim that a decoupled activation model without per-predicate decay cannot debounce flickering evidence: if generic activation suffices, PRISM's hysteresis should not reduce false positives. DriveStream-SFT tests whether PRISM's gains come merely from domain supervision rather than from the predicate mechanism. The ablation PRISM without the state machine isolates the temporal crossing from the salience gate, so any gain attributable to debouncing or monotone crossing is visible as a precision-recall shift concentrated on multi-frame predicates. The rule-based-compilation ablation tests whether the learned condition compilation is non-trivial on compositional triggers. The global-threshold ablation tests whether per-predicate calibration (Phase 1b) is doing causal work versus a fixed operating point. The separation-AUC_k metric directly validates the load-bearing frozen-projection assumption: if AUC_k is near chance on a predicate, the gate is not predicate-specific and the HYBRID fallback should be invoked. The cost-weighted alert metric tests the hysteresis calibration claim under asymmetric costs. If the predicted failure modes are real, the metric should show a gap on the subsets where those failure modes live, not a uniform lift.

### Expected outcome and causal chain

**vs. InfiniPot-V** — On a case where a bright billboard dominates value norm while a pedestrian enters the frame under a "pedestrian in path" trigger, InfiniPot-V keeps high-magnitude tokens and drops the low-magnitude pedestrian evidence because its VaN and TaR scores are query-agnostic. Our method instead scores each token against the compiled predicate embedding (with per-predicate logistic calibration), so the pedestrian token survives compression and raises S_k. We expect a noticeable precision gap on predicate-critical subsets with high visual clutter, but parity on subsets where the salient object is also high-magnitude. We also expect the separation AUC_k on the probe to be above 0.70 for most predicates; where it is not, the HYBRID fallback should recover InfiniPot-V-level retention and the gap should vanish, confirming the calibration story.

**vs. StreamBridge** — On a case where a triggering condition flickers on and off across frames, StreamBridge's decoupled activation model fires repeatedly because it has no per-predicate decay or reset band, producing spurious alerts. Our method instead maintains S_k with exponential decay and a hysteresis reset at 0.5τ_k, so a single crossing produces one alert and flicker is suppressed. We expect a marked false-positive reduction on flickering-event subsets, with recall roughly matched on clean single-crossing events. The cost-weighted alert metric (10:1 miss-to-false-alarm) should show a larger gain than unweighted precision-recall, because the hysteresis band trades a small recall loss for a large false-positive reduction.

**vs. DriveStream-SFT** — On a case where the trigger is a composition of two predicates satisfied at different times, DriveStream-SFT produces late or missed alerts because a single supervised score cannot track per-predicate satisfaction timing separately. Our method instead maintains one state per predicate and fires on the first monotone crossing, so we expect earlier and more reliable alerts on compositional triggers, with parity on single-predicate events where the supervised baseline is already well calibrated. The rule-based-compilation ablation should show a smaller but non-zero gain, confirming that learned compilation contributes on compositional triggers.

### What would falsify this idea

If PRISM's precision-recall gain over InfiniPot-V and StreamBridge is uniform across all subsets rather than concentrated on the cluttered, flickering, and compositional subsets where the predicted failure modes occur, then the predicate mechanism is not doing the causal work and the central claim is wrong. Likewise, if removing the state machine leaves alert performance unchanged, the temporal-crossing argument is unsupported; and if separation AUC_k is near chance on most predicates while the HYBRID fallback shows no degradation relative to full PRISM, the frozen-projection assumption is not load-bearing and the calibration story is unsupported.

## References

1. DriveStreamBench: Evaluating User-Conditioned Watch-and-Notify in Streaming Driving Video
