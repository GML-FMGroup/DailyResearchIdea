# Metered Feedback Control for Agent Harness Self-Calibration

## Motivation

Freehand removes all fixed presets (prompts, tool suites, timeouts, compaction thresholds) and delegates control to the model, justified by the Bitter Lesson. But its 'meter' is purely open-loop: it reports cost and latency without feeding those signals back into harness policy, so the harness cannot adapt its own resource-allocation policy across model tiers — the exact property that distinguishes a controller from a gauge. The structural root cause is that Freehand treats preset removal as equivalent to feedback establishment, leaving a gap where weaker models (for which presets are a crutch) and frontier models (for which presets are a cage) receive the same static harness policy despite radically different resource trajectories.

## Key Insight

A harness policy that is a closed-form function of the model's own observed resource trajectory — estimated from per-segment cost/latency residuals against a self-calibrating reference — is identifiable without any learned controller, because the reference is pinned by an invariant the harness enforces on itself: the segment-normalized resource slope must equal the model-tier's calibrated target, so any deviation is a direct, unambiguous signal for the three policy knobs (compaction threshold, timeout budget, tool-set breadth).

## Method

**What it is.** We introduce **MFC (Metered Feedback Control)**, a closed-loop harness controller that sits between Freehand's meter and its three policy surfaces. Inputs: per-segment resource telemetry `(cost_i, latency_i, tokens_i, tool_calls_i)` from the meter, plus the current model-tier identifier. Outputs: updated `(compaction_threshold τ, timeout_budget T, tool_set_breadth B)` for the next segment. MFC is a pure deterministic function — no learned controller, no LLM in the loop.

**Load-bearing assumption (stated explicitly).** MFC assumes that the per-segment residual `r_cost = cost/tokens − R.cost` is attributable to the harness's own policy knobs `(τ, T, B)` rather than to the model's endogenous per-token cost drift, so that a deterministic proportional-integral update on this residual moves the plant in the intended direction. This assumption is not taken on faith: MFC includes an interventional identification step (step 2 below) that periodically perturbs one knob and regresses the observed cost-per-token change on the perturbation, so the policy update uses an identified local sensitivity rather than a raw residual, and the reference-adaptation step is gated on the perturbation experiment showing the slope shift is not knob-attributable.

**How it works.**

```pseudocode
# State maintained across segments: reference R (per model tier), gains (g_τ, g_T, g_B)
# Per model tier m, calibrated once offline: target slope s*_m and target cost-per-token c*_m
# Dither schedule: every K=4 segments, perturb one knob by ±Δ on alternating segments

INIT(m):
    R.cost    <- c*_m                 # reference cost-per-token, calibrated offline
    R.latency <- median_latency(m)    # reference latency, calibrated offline
    g_τ, g_T, g_B <- (0.5, 0.5, 0.5)  # conservative gains; tuned per tier by grid search
    dither_counter <- 0
    sensitivity <- {τ: None, T: None, B: None}  # identified local plant gain per knob

SEGMENT_END(telemetry, m):
    # 1. Residual computation (the closed loop)
    r_cost    <- (telemetry.cost    / telemetry.tokens) - R.cost
    r_latency <- (telemetry.latency / telemetry.tool_calls) - R.latency

    # 2. Interventional identification (dither) — runs every K=4 segments
    dither_counter <- dither_counter + 1
    if dither_counter % K == 0:
        knob <- cycle(τ, T, B)          # alternate knobs deterministically
        Δ    <- 0.1 * (knob_max - knob_min)  # perturbation magnitude
        apply_perturbation(knob, +Δ)    # on this segment only
        # after segment, regress Δ(cost/tokens) on Δ(knob) over the last 8 dither events
        sensitivity[knob] <- OLS_slope(recent_dither_deltas)  # local plant gain
        if |sensitivity[knob]| < 0.01:  # knob has no measurable effect
            sensitivity[knob] <- None   # mark as unidentified; skip update for this knob

    # 3. Policy update — proportional-integral on the residual, gated by identified sensitivity
    if sensitivity[τ] is not None:
        τ <- clip(τ + g_τ * r_cost / max(|sensitivity[τ]|, 0.01), τ_min, τ_max)
    if sensitivity[T] is not None:
        T <- clip(T + g_T * r_latency / max(|sensitivity[T]|, 0.01), T_min, T_max)
    if sensitivity[B] is not None:
        B <- clip(B - g_B * (r_cost + r_latency) / max(|sensitivity[B]|, 0.01), B_min, B_max)

    # 4. Self-calibration invariant enforcement (the key step) — gated on dither evidence
    slope <- (telemetry.cost - prev.cost) / (telemetry.tokens - prev.tokens)
    if |slope - s*_m| > ε_slope:
        # Only adapt R if the slope shift is NOT attributable to a knob perturbation
        # (i.e., the dither experiment shows the knob change did not cause the slope shift)
        if dither_counter % K != 0 or |sensitivity[knob]| < 0.01:
            R.cost <- R.cost + η * (slope - s*_m)    # η = 0.1, reference adaptation rate
        # else: slope shift is knob-attributable; do NOT absorb into R

    # 5. Emit updated policy to harness surfaces
    RETURN (τ, T, B)
```

Hyperparameters: gains `(g_τ, g_T, g_B)` per model tier from a 5-point grid search on 20 held-out tasks; `ε_slope = 0.05`; `η = 0.1`; clip ranges `[τ_min, τ_max] = [0.1, 0.9]`, `[T_min, T_max] = [30s, 600s]`, `[B_min, B_max] = [1, 20]`; dither period `K = 4` segments; perturbation magnitude `Δ = 0.1 * (knob_max - knob_min)`; sensitivity regression window = last 8 dither events; sensitivity threshold `0.01`.

**Why this design.** We chose a proportional-integral controller over a learned policy network because the residual signal is one-dimensional per knob and the plant (the harness's resource consumption) is approximately linear in each knob over the operating range — a learned controller would add variance without adding capacity, at the cost of requiring per-tier training data we do not have. We chose to adapt the *reference* `R` rather than the *gains* when the slope invariant is violated because adapting gains would conflate model-tier mismatch with policy error; the trade-off is slower response to genuine tier shifts, which we accept because tier shifts are rare and policy errors are frequent. We chose a single scalar `B` for tool-set breadth rather than per-tool inclusion because per-tool selection collapses onto retrieval (the Toolformer/Gorilla shape), whereas a breadth knob is a resource-allocation decision the controller can actually observe; the cost is that the model must still choose *which* tools within the allowed breadth, which we delegate to Freehand's existing model-driven selection. We chose `η = 0.1` (slow reference adaptation) over a faster rate because the invariant is meant to be a *slow* calibration, not a fast correction — fast adaptation would chase noise and defeat the purpose of having a reference at all. We added the dither-based identification step because the load-bearing assumption (residual attributable to knobs, not model drift) is not guaranteed by telemetry alone; the dither experiment provides a direct, interventional estimate of the local plant gain, and the gating of the reference-adaptation step on that experiment prevents the controller from nulling its own residual without correcting the policy knobs.

**Why it measures what we claim.** The residual `r_cost = cost/tokens - R.cost` measures *harness policy misalignment* because we assume the model's per-token cost is stationary within a tier and the only source of deviation is the harness's own resource-allocation policy; this assumption fails when the model's behavior shifts mid-task (e.g., a long reasoning chain), in which case `r_cost` reflects model behavior rather than harness policy. The dither-based sensitivity estimate `sensitivity[knob]` measures *the local plant gain of that knob* because we assume the perturbation is small enough to stay in the linear regime and the regression window is long enough to average out model drift; this assumption fails when the model's behavior is non-stationary over the 8-event window, in which case `sensitivity[knob]` reflects noise rather than a causal effect. The slope deviation `|slope - s*_m|` measures *model-tier mismatch* because we assume the tier target `s*_m` was calibrated on a representative task distribution for that tier; this assumption fails when the deployment task distribution is out-of-distribution for the tier, in which case the invariant enforces a slope that is wrong for the actual workload. The updated `τ` measures *compaction aggressiveness* because we assume cost-per-token is monotone in retained context size; this fails when compaction removes cheap-but-critical context, in which case `τ` reflects cost pressure rather than memory utility. The updated `T` measures *timeout generosity* because we assume latency-per-tool-call is a proxy for task complexity; this fails when a single expensive tool call dominates latency, in which case `T` reflects tool cost rather than task needs.

## Contribution

["A closed-loop harness controller (MFC) that replaces Freehand's open-loop meter with a proportional-integral feedback mechanism over three concrete policy knobs (compaction threshold, timeout budget, tool-set breadth), with per-tier gains and a self-calibration invariant on the segment-normalized resource slope.", "A design principle: harness presets should be *adaptively tunable* rather than either fixed (as in Codex/Claude Code/Gemini CLI) or absent (as in Freehand), and the adaptation signal should be the model's own resource trajectory, not a learned controller or an LLM in the loop.", 'A per-tier calibration protocol that pins the reference and gains from a small held-out set, enabling the same harness to serve both weaker models (where presets are a crutch) and frontier models (where presets are a cage) without per-model redesign.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | Five-domain agent task suite (Freehand's) | Matches harness-level evidence; spans cost/latency regimes |
| Primary metric | Cost-normalized task success (score per dollar) | Jointly captures the efficiency the controller targets |
| Baseline | Freehand (fixed meter, no controller) | Isolates the value of closed-loop control |
| Baseline | First-party harnesses (Codex, Claude Code, Gemini CLI) | Tests against the preset-heavy status quo |
| Baseline | Bash-only harness with fixed workflow/timeouts | Tests whether adaptation beats a strong simple preset |
| Ablation-of-ours | MFC with reference adaptation disabled (fixed R) | Tests whether self-calibration is doing the work |
| Ablation-of-ours | MFC with dither identification disabled (raw residual, no sensitivity gating) | Tests whether the interventional identification step is necessary to avoid integral windup on model drift |
| Ablation-of-ours | MFC with reference adaptation gated on dither (full) vs. ungated (original) | Tests whether gating prevents the controller from nulling its own residual without correcting knobs |

### Why this setup validates the claim

The central claim is that a deterministic closed-loop controller over Freehand's meter and three policy surfaces improves resource allocation across model tiers without any learned component. Freehand is the right comparison because it already embodies the "let the model decide" thesis; if MFC beats Freehand, the gain must come from the controller's per-segment feedback, not from removing presets, since both share the same shell-and-meter substrate. The first-party harnesses test the sub-claim that their fixed presets become a cage for frontier models: MFC should widen its gap precisely where those presets are most misaligned. The bash-only harness tests whether adaptation adds anything over a strong, simple fixed policy, guarding against the possibility that any gain is just "we tuned better." The ablation with reference adaptation disabled is the load-bearing test for self-calibration: if disabling reference adaptation leaves performance unchanged, then the self-calibration invariant—the design's distinctive step—is inert. The dither-identification ablation is the load-bearing test for the stated assumption: if raw-residual MFC (no sensitivity gating) matches full MFC, then the interventional step is unnecessary and the residual is indeed attributable to knobs; if raw-residual MFC underperforms or exhibits integral windup on long-reasoning subsets, the identification step is doing real work. Cost-normalized success is the right primary metric because the controller's entire purpose is to reallocate cost toward success; raw score alone would miss the efficiency claim, and raw cost alone would reward doing nothing.

### Expected outcome and causal chain

**vs. Freehand (fixed meter, no controller)** — On a case where the model enters a long reasoning chain mid-task and per-token cost drifts upward, Freehand keeps its preset compaction threshold and tool breadth fixed, so it keeps paying the inflated rate until the segment ends. MFC instead observes `r_cost` rise against the reference, tightens `τ` and narrows `B`, and only re-adapts `R` when the slope invariant says the tier target itself is off and the dither experiment shows the slope shift is not knob-attributable. We expect a clear cost-per-success advantage concentrated on the long-reasoning subset, with near-parity on short, uniform tasks where no residual accumulates.

**vs. First-party harnesses (Codex, Claude Code, Gemini CLI)** — On a case where a frontier model would prefer a broader tool set or a longer timeout than the harness's preset allows, the first-party harness forces its fixed choice, and the model either times out or works around the missing tools. MFC's controller raises `T` when latency-per-call signals complexity and adjusts `B` from observed resource pressure, so the model's own selection operates in a better-sized envelope. We expect the largest gaps on settings where the first-party preset is most mismatched, and near-parity where the preset happens to fit.

**vs. Bash-only harness with fixed workflow/timeouts** — On a case where a single expensive tool call dominates latency, the bash-only harness's fixed timeout either kills the call or lets it run unbounded, because it cannot distinguish tool cost from task complexity. MFC's `r_latency` residual responds to the same signal, but the dither-based sensitivity estimate and the gated reference-adaptation step prevent it from mistaking a genuinely expensive tool for a policy error. We expect MFC to avoid both premature timeouts and runaway waits, showing a modest but consistent edge on tool-heavy subsets rather than a uniform win.

**vs. MFC with reference adaptation disabled (fixed R)** — On a case where the model tier's true target slope differs from the offline-calibrated `s*_m` (e.g., a frontier model with a longer reasoning horizon), fixed-R MFC will keep enforcing the wrong reference and either over-compact or under-compact. Full MFC adapts `R` only when the dither experiment shows the slope shift is not knob-attributable, so it corrects the reference without absorbing policy error. We expect full MFC to outperform fixed-R MFC on cross-tier settings, with the gap concentrated where the offline calibration is most mismatched.

**vs. MFC with dither identification disabled (raw residual)** — On a long-reasoning subset where per-token cost drifts upward independently of any knob, raw-residual MFC will integrate the drift into `τ` and `B` (integral windup), over-compacting and over-narrowing the tool set. Full MFC's dither experiment identifies that the knob perturbation has no measurable effect on cost-per-token, marks the sensitivity as unidentified, and skips the update, avoiding windup. We expect full MFC to outperform raw-residual MFC on long-reasoning and tool-heavy subsets, with near-parity on short, uniform tasks.

### What would falsify this idea

If MFC's gain over Freehand is uniform across subsets rather than concentrated where residual pressure and slope deviation are predicted to occur, the controller is not acting through the claimed mechanism and the central claim is wrong. Likewise, if the reference-adaptation ablation matches full MFC, the self-calibration invariant contributes nothing and the design reduces to plain proportional control; and if the dither-identification ablation matches full MFC, the interventional step is unnecessary and the load-bearing assumption holds without it.

## References

1. Freehand: The Bitter Lesson Comes to Agent Harnesses
