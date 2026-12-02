# Monotone Timestamp-Frame Alignment for Streamed-State Video Generation

## Motivation

The generative-renderer ladder (tier 3b) assumes that streamed external state supplies sufficient temporal structure for conditional video generation, while LongDiff separately handles temporal position ambiguity through training-free positional adjustment; neither formalizes a mapping between external-state timestamps and generated frame indices. This gap recurs across autoregressive world-model frameworks (MAGI's frame-level autoregression, VRAG's global state conditioning): each treats temporal position as an internal latent to be heuristically adjusted, so streamed state updates can silently desynchronize from the frame sequence they are supposed to condition, producing drift and incoherence that no positional heuristic repairs.

## Key Insight

A monotone bijection between streamed-state timestamps and generated frame indices, enforced as an invariant at every update, converts temporal position from a latent to be estimated into a conserved quantity, so disambiguation becomes constraint satisfaction rather than heuristic adjustment.

## Method

**What it is.** MTFA (Monotone Timestamp-Frame Alignment) is a generation-time controller that sits between a streamed external state source (tier 3b: a simulator, game engine, or evolving program state emitting timestamped updates) and a pretrained image-to-video or autoregressive video model. Inputs: a stream of timestamped state updates `{(t_k, s_k)}` with non-decreasing `t_k`, and a requested frame budget `N`. Outputs: a strictly monotone assignment `φ: frame_index → timestamp` and a per-frame conditioning signal derived from `φ`, passed to the video model at each denoising or autoregressive step.

**Load-bearing assumption (stated explicitly).** MTFA assumes that a pretrained video model's temporal dynamics can be *conditioned* on an external timestamp signal without re-parameterizing the model's native positional embedding. Concretely: the model keeps its original index-based positional embedding (frames `0..N-1` on the native grid), and the timestamp `φ[i]` is injected as an *additive conditioning signal* alongside the state conditioning `s_cond[i]`. The monotone assignment acts as an external controller; it does not replace the position variable inside the model. This assumption is verified empirically (see Phase 3b calibration check) rather than asserted: if the additive timestamp encoding does not preserve the model's learned temporal dynamics, the calibration residual in Phase 3b will be large and the method's gain will not concentrate on irregular-cadence subsets.

**How it works.**

```pseudocode
# Phase 1: anchor construction
φ[0] = t_0                       # first frame anchored to first state timestamp
Δ = (t_last - t_0) / (N - 1)     # nominal timestamp step; hyperparameter N fixed by user

# Phase 2: monotone assignment with consistency repair
for i in 1..N-1:
    t_target = t_0 + i*Δ
    k = argmin_k |t_k - t_target|            # nearest streamed update
    φ[i] = max(φ[i-1] + ε, t_k)              # ε = 1e-6; enforces strict monotonicity
    if φ[i] > t_last:                         # budget exhausted before stream ends
        φ[i] = t_last                         # clamp; flagged as saturation

# Phase 3: conditioning injection (native index position preserved)
for i in 0..N-1:
    s_cond[i] = interpolate_state(φ[i])      # linear interp between bracketing updates
    τ[i] = timestamp_encoding(φ[i])          # fixed encoding, see Phase 3a
    x[i] = video_model.step(x[i-1], s_cond[i], pos_embed=i, cond_extra=τ[i])
    # pos_embed stays on the model's native integer grid; τ[i] is additive conditioning

# Phase 3a: timestamp encoding (fixed, no new parameters)
# τ[i] = [sin(φ[i]/f_j), cos(φ[i]/f_j)] for j=1..D/2, f_j = 10000^(2j/D)
# D = 64 (32 sin + 32 cos pairs); φ[i] normalized to [0,1] by (φ[i]-t_0)/(t_last-t_0)
# before encoding, so the encoding range matches the native index range [0, N-1].

# Phase 3b: calibration check (one-time, held-out clip)
# Fit affine map a,b on 512 uniform-cadence frames: minimize ||a*φ[i]+b - i||^2
# Report reconstruction RMSE of the affine-mapped timestamp encoding against
# the native index embedding on those 512 frames; RMSE < 0.05 (normalized) is
# the pre-registered threshold for the additive encoding to be considered
# non-perturbing. If RMSE >= 0.05, report and do not claim preservation.

# Phase 4: invariant check (per frame, before commit)
assert all(φ[j] < φ[j+1] for j in range(i))  # monotone
assert |φ[i] - t_target| <= Δ/2 or saturation_flag  # consistency
```

Hyperparameters: `N` (frame budget, user-set), `ε=1e-6` (strict-monotonicity margin), `Δ` (derived, not tuned), `D=64` (timestamp-encoding dimension, fixed), calibration set size `512` (fixed). The positional embedding fed to the video model remains the integer index `i`; the timestamp enters only through the additive conditioning `τ[i]`. This is the only change to the model interface.

**Why this design.** We chose a closed-form monotone assignment over a learned positional-adjustment module (as in LongDiff's training-free positional adjustment) because the streamed-state timestamps already carry the ground-truth temporal order, so estimating it is unnecessary and invites drift; the cost is that when state timestamps are irregular or sparse, the assignment saturates and the method cannot invent missing temporal structure. We chose strict monotonicity with margin ε over non-strict ordering because ties in `φ` collapse distinct frames onto one conditioning state, which reintroduces exactly the temporal position ambiguity the method targets; the cost is that near-duplicate timestamps force slight timestamp inflation. We chose an additive timestamp conditioning over replacing the model's positional embedding because the pretrained model's temporal attention was fit to a discrete index grid, and feeding off-grid positions risks perturbing learned dynamics; the cost is that the timestamp signal must be encoded in a fixed, bounded form (Phase 3a) and its non-perturbing property must be checked (Phase 3b) rather than assumed. A domain expert would not describe this as a variant of LongDiff: LongDiff adjusts positions post hoc inside a fixed short-to-long pipeline, whereas MTFA replaces the position variable itself with an externally supplied conserved quantity and enforces it as an invariant across streamed updates, while keeping the model's native position interface intact.

**Why it measures what we claim.** The monotonicity assertion `φ[j] < φ[j+1]` measures temporal-position consistency because it is equivalent to the assumption that streamed-state timestamps are a faithful total order over real time; this assumption fails when the external source emits out-of-order or duplicated timestamps (e.g., a simulator flushing a queue), in which case the assertion reflects source-clock integrity rather than generation coherence. The consistency residual `|φ[i] - t_target|` measures alignment fidelity between external state and generated frames because it is equivalent to the assumption that uniform timestamp spacing is the intended frame cadence; this assumption fails when the state source has bursty update rates, in which case the residual reflects cadence mismatch rather than desynchronization. The saturation flag measures the boundary of the method's applicability because it is equivalent to the assumption that the frame budget `N` covers the stream duration; this assumption fails when `N` is undersized, in which case the flag reflects a budget constraint rather than a modeling failure. The calibration RMSE in Phase 3b measures whether the additive timestamp encoding preserves the model's learned temporal dynamics because it is equivalent to the assumption that a linear rescaling of `φ[i]` onto the native index range is sufficient to make the encoding comparable to index embeddings; this assumption fails when the timestamp distribution is strongly non-uniform even on the calibration clip, in which case the RMSE reflects encoding-range mismatch rather than a failure of the monotone assignment.

## Contribution

['A generation-time controller (MTFA) that replaces index-based positional embeddings with a monotone timestamp-to-frame-index mapping enforced as an invariant across streamed tier-3b state updates.', 'A design principle: temporal position disambiguation in long/autoregressive video generation is constraint satisfaction over an externally supplied order, not latent estimation, with saturation and consistency residuals as explicit applicability signals.', 'An interface specification (timestamp embeddings plus per-frame interpolated state conditioning) that is model-agnostic and applies to both diffusion and autoregressive video backbones without retraining.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Streamed simulator/game-engine state with irregular timestamps; fallback synthetic stream generator (see below) | Matches tier-3b streamed-state premise directly |
| Primary metric | Temporal-position consistency under variable frame rate | Detects the ambiguity MTFA targets, not generic quality |
| Baseline | LongDiff (training-free positional adjustment) | Tests whether post-hoc position repair suffices |
| Baseline | MAGI (teacher-forced autoregressive) | Tests whether autoregressive frame-level ordering suffices |
| Baseline | Naive index-based positional embedding I2V (no timestamp conditioning) | Tests whether timestamp conditioning is necessary |
| Ablation-of-ours | MTFA with non-strict monotonicity (ε=0) | Isolates the strict-monotonicity invariant's contribution |
| Ablation-of-ours | MTFA with timestamp conditioning removed (native index only, monotone φ still computed) | Isolates the additive timestamp encoding from the assignment |
| Control | MTFA on a source with deliberately corrupted timestamps (out-of-order and duplicated t_k) | Tests that the metric degrades under the stated failure mode F |

**Dataset construction (pre-registered).** Primary source: a game engine (Unity 2022 LTS) emitting per-frame state updates `(t_k, s_k)` at a nominal 30 Hz, with three pre-registered irregularity regimes: (i) uniform cadence (all `t_k` spaced 33.3 ms ± 1 ms), (ii) bursty (alternating 10 ms and 100 ms gaps, 50% of segments), (iii) rate-transition (30 Hz → 15 Hz → 60 Hz at fixed segment boundaries). Frame budget `N ∈ {16, 32, 64}`. Fallback synthetic stream generator: a 2D bouncing-ball simulator emitting `(t_k, s_k)` with the same three regimes, used if the engine is unavailable; both sources share the same timestamp-irregularity distribution so results are comparable. Calibration clip for Phase 3b: 512 uniform-cadence frames from the same source, held out from evaluation.

### Why this setup validates the claim

The central claim is narrow: injecting an externally supplied, strictly monotone timestamp assignment as additive conditioning (while preserving the model's native index positional embedding) reduces temporal-position ambiguity when conditioning on streamed state. The dataset is chosen so that timestamps are the only conserved temporal signal available, making the claim falsifiable rather than confounded by rich prompt or reference conditioning. Each baseline attacks one sub-claim. LongDiff tests whether post-hoc positional adjustment inside a fixed pipeline is sufficient; if it matches MTFA, the timestamp-as-conditioning substitution is unnecessary. MAGI tests whether autoregressive frame-level ordering alone resolves ambiguity; if it matches, strict monotonicity adds nothing. The index-based I2V baseline tests whether any timestamp interface change matters at all. The ε=0 ablation isolates whether strict monotonicity, rather than timestamp conditioning per se, drives the predicted gain. The timestamp-conditioning-removed ablation isolates whether the additive encoding, rather than the monotone assignment alone, drives the gain. The corrupted-timestamp control tests the stated failure mode F: if the metric does not degrade when timestamps are out-of-order or duplicated, the metric is not measuring source-clock integrity as claimed. The primary metric is temporal-position consistency under variable frame rate because that is precisely the quantity the method asserts it controls; generic FVD would blur the predicted effect into overall quality. Together these form a falsifiable test: a gain must be concentrated where timestamp irregularity is high and vanish where frame rate is uniform.

### Expected outcome and causal chain

**vs. LongDiff** — On a case where the simulator emits bursty, irregularly spaced state updates, LongDiff's post-hoc positional adjustment assumes a roughly uniform short-to-long extension and repairs positions heuristically, so it drifts on segments where the true temporal spacing is non-uniform, producing temporal-position ambiguity and frame-to-state desynchronization. Our method instead assigns each frame a timestamp drawn from the stream, enforces strict monotonicity, and injects that timestamp as additive conditioning while keeping the native index position, so the conditioning tracks real time rather than a repaired index. We expect a noticeable consistency gap on high-irregularity subsets and near-parity on uniform-cadence subsets.

**vs. MAGI** — On a case where state updates arrive at variable rates while the model generates a fixed frame budget, MAGI's frame-level autoregressive ordering treats successive frames as evenly spaced, so when the budget outruns or undershoots the stream it collapses distinct states onto one conditioning context, reintroducing temporal position ambiguity. Our method instead clamps and flags saturation and interposes interpolated states at timestamped positions, keeping each frame tied to a distinct external state. We expect fewer duplicate-conditioning frames and lower ambiguity on undersized-budget cases, with parity when the budget matches stream duration.

**vs. Naive index-based positional embedding I2V** — On a case where the external source changes frame rate mid-stream, the index-based baseline's positional embeddings are calibrated to a fixed cadence, so the same index maps to different real times across segments and the model cannot distinguish a slow segment from a fast one, producing visible temporal distortion at rate transitions. Our method instead feeds the timestamp as additive conditioning alongside the native index, so transitions are directly comparable across segments. We expect a concentrated gain at rate-transition boundaries and parity on constant-rate stretches, which is the signature that timestamp conditioning, not general quality, drives the effect.

**vs. MTFA with ε=0 (ablation)** — On a case with near-duplicate timestamps (bursty regime with 10 ms gaps), the ε=0 variant collapses distinct frames onto one conditioning state, reintroducing the temporal position ambiguity the method targets. We expect the full MTFA to show a measurable consistency advantage specifically on the near-duplicate subset, with parity elsewhere.

**vs. MTFA with timestamp conditioning removed (ablation)** — On the same bursty and rate-transition subsets, removing the additive timestamp encoding leaves only the monotone assignment, so the model cannot distinguish a slow segment from a fast one even though φ is correct. We expect the full MTFA to outperform this ablation on irregular-cadence subsets, isolating the additive encoding's contribution from the assignment's.

**vs. corrupted-timestamp control** — On a source with deliberately out-of-order and duplicated `t_k`, the monotonicity assertion and residual should degrade as predicted under failure mode F (source-clock integrity, not generation coherence). We expect the metric to drop sharply on the corrupted source relative to the clean source, confirming that the metric reflects source-clock integrity as stated.

### What would falsify this idea

If the gain over LongDiff and MAGI were uniform across uniform-cadence and irregular-cadence subsets rather than concentrated where timestamp irregularity is high, the timestamp-conditioning claim would be wrong and the improvement would be attributable to something other than temporal-position consistency. Likewise, if the ε=0 ablation matched full MTFA, strict monotonicity would not be the operative mechanism; if the timestamp-conditioning-removed ablation matched full MTFA, the additive encoding would not be the operative mechanism; and if the Phase 3b calibration RMSE exceeded 0.05 on the held-out clip, the non-perturbing assumption would be unsupported and the method's gain could not be attributed to preserved temporal dynamics.

## References

1. Video Models as Generative Renderers: Foundations, Interfaces, Systems, and Beyond
