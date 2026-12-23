# Baseline-Calibrated Change-Point Primitives for Dyadic Nonverbal Shift Analysis

## Motivation

Existing agentic behavioral perception systems such as SubtleLens and its DyadKit extraction-query engine discover and attribute nonverbal shifts but leave the temporal boundaries of those shifts unverified: DyadKit returns query-retrieved behavior units without an onset/offset estimator or a personal-baseline calibration invariant, so timing is a by-product of extraction rather than a certified property. The same structural gap recurs across the mainline, where LLaMo-style whole-clip instruction tuning likewise assumes nonverbal departures are representable as clip-level units, making temporal identifiability an unmodeled assumption rather than a method-level guarantee.

## Key Insight

A shift's onset and offset are identifiable only relative to a speaker-specific baseline distribution whose noise scale is estimated from the same stream, so exposing boundary-certified intervals with explicit coverage certificates converts temporal identifiability from an extraction by-product into a queryable invariant that downstream harnesses can reason over without re-deriving timing.

## Method

**What it is.** We introduce BCP-Dyad (Baseline-Calibrated Change-Point Primitives for Dyads), an extension to DyadKit that takes per-speaker multimodal feature streams and returns a set of certified shift primitives `{channel, speaker, onset_interval, offset_interval, direction, coverage, baseline_support, drift_stat}` exposed through the same query interface, so SubtleLens harnesses retrieve boundary-certified shifts instead of raw behavior units.

**Load-bearing assumption (stated explicitly).** The method assumes that a speaker's nonverbal baseline (location `mu` and noise scale `sigma`) can be validly estimated from a calibration segment of the same dyadic stream and then held fixed as the reference distribution against which change-point likelihood ratios and bootstrap coverage intervals are certified. This assumption is load-bearing because Phase 1 feeds Phase 2's fixed `sigma_hat` and Phase 3's intervals: if the baseline is mis-estimated, the certificate certifies deviation from a mis-estimated reference rather than a shift. The original quiet-segment selection (lowest 20% `motion_energy`) is therefore replaced by a baseline estimator that is not conditioned on the channel under test and that carries its own uncertainty, and the certificate is made conditional on a baseline-validity check.

**How it works.**

```pseudocode
INPUT: dyadic video V, speaker diarization S, channels C = {face_au, head_pose, gaze, prosody_f0, prosody_energy, motion_energy}
HYPERPARAMETERS: calibration_fraction r_cal = 0.25 (non-overlapping, held-out), min_calibration_support N_min = 300 frames,
                 baseline_window W_b = 30s, min_shift_duration D_min = 0.8s, coverage_target alpha = 0.90,
                 bootstrap_B = 200 (adaptive: stop when interval width changes < 2% over 20 resamples, max B = 400),
                 merge_gap G = 0.4s, drift_test_alpha = 0.05, block_length L_blk = ceil(2 * tau_acf)

PHASE 1 — Personal baseline calibration (per speaker s, per channel c):
  x[s,c] = DyadKit.extract_channel(V, S, c)          # frame-rate time series
  # Baseline is estimated from a held-out, non-overlapping calibration segment, NOT from
  # quiet segments selected on the channel under test (removes order-statistic selection bias).
  cal_seg[s,c] = held_out_segment(x[s,c], fraction=r_cal, exclude_overlap=True)
  mu[s,c], sigma[s,c] = robust_location_scale(cal_seg[s,c])   # median / MAD-based scale
  # Baseline-estimation variance is propagated: sigma_hat carries its own uncertainty.
  sigma_hat[s,c] = sigma[s,c] * sqrt(1 + 1/N_cal)   # N_cal = frames in cal_seg
  z[s,c] = (x[s,c] - mu[s,c]) / max(sigma_hat[s,c], eps)
  # Calibration invariant: z is speaker-relative, so a shift is defined as departure
  # from THIS speaker's baseline, not from a population norm.
  # Baseline-validity check: report support size and a drift test over the test window.
  baseline_support[s,c] = N_cal
  drift_stat[s,c] = drift_test(cal_seg[s,c], test_window, alpha=drift_test_alpha)
  # If baseline_support < N_min or drift_stat rejects stationarity, mark baseline INVALID
  # and emit primitives as UNCERTIFIED soft primitives.

PHASE 2 — Change-point scoring with noise-scale estimation:
  for each candidate boundary t in z[s,c]:
      L = log_likelihood_ratio(z[s,c][t-w:t], z[s,c][t:t+w])   # w = 2s
      b[t] = L / sigma_hat[s,c]        # sigma_hat from Phase 1, NOT from the test window
  # sigma_hat is held fixed from baseline to prevent boundary leakage.

PHASE 3 — Certified onset/offset intervals:
  peaks = local_maxima(b, min_distance=D_min)
  for each peak p:
      # Block bootstrap with block length set from estimated autocorrelation time,
      # because naive i.i.d. resampling under autocorrelation understates interval width.
      onset_lo, onset_hi = block_bootstrap_interval(b, p, B=bootstrap_B, level=alpha, block_length=L_blk)
      offset_lo, offset_hi = block_bootstrap_interval(b, p_offset, B=bootstrap_B, level=alpha, block_length=L_blk)
      if (onset_hi - onset_lo) > max_interval_width or baseline_support < N_min or drift_stat rejects:
          mark UNCERTIFIED, retain as soft primitive
      else:
          emit CERTIFIED primitive {channel, speaker, onset:[lo,hi], offset:[lo,hi], direction=sign(z),
                                    coverage=alpha, baseline_support, drift_stat}
  merge primitives with gap < G across channels into a multimodal shift event with
  per-channel certified intervals preserved

PHASE 4 — Queryable exposure:
  DyadKit.register_primitives(primitives)   # same query surface as behavior units
  query API: get_shifts(speaker, channel, time_range, certified_only=True)
OUTPUT: certified shift primitives + coverage certificates, queryable by SubtleLens harnesses
```

**Why this design.** We chose a fixed baseline-derived noise scale `sigma_hat` over re-estimating scale inside each candidate test window because re-estimation lets a gradual drift inflate its own noise floor and erase the very boundary being tested, accepting the cost that abrupt global regime changes (e.g., a whole conversation turning tense) are under-detected and must be surfaced as UNCERTIFIED soft primitives. We chose bootstrap coverage intervals over a single point estimate because SubtleLens's harness evolution reasons over retrieved units and a point onset would silently reintroduce the timing-as-by-product assumption the method is meant to remove, accepting the cost of B=200 resamples per candidate peak. We chose to keep per-channel intervals and merge only across channels rather than collapsing to one event boundary because nonverbal shifts are channel-asynchronous (a gaze departure can precede a prosodic one), accepting a larger primitive set and higher retrieval cost. Unlike DyadKit's raw behavior-unit retrieval or LLaMo's whole-clip motion instruction tuning, a domain expert would not describe BCP-Dyad as a variant of either: neither exposes a personal-baseline calibration invariant or a coverage certificate on temporal boundaries, and both treat timing as an extraction by-product rather than a queryable, certified primitive.

**Why it measures what we claim.** The bootstrap interval width `onset_hi - onset_lo` measures temporal identifiability of a shift onset because the assumption that the baseline noise scale `sigma_hat` is stationary over the local test window makes the change-point likelihood ratio's sampling distribution the correct reference for interval coverage; this assumption fails when a speaker's baseline drifts slowly (e.g., fatigue over a long dialogue), in which case the interval reflects baseline-drift uncertainty rather than a true shift boundary and the primitive is conservatively marked UNCERTIFIED. The calibration invariant `z = (x - mu)/sigma` measures speaker-relative departure because the assumption that the held-out calibration segment represents the speaker's resting nonverbal baseline makes the standardized score equivalent to a personal-baseline shift; this assumption fails when a speaker has no stable calibration segment (continuous gesturing), in which case `z` reflects deviation from a mis-specified baseline and the coverage certificate is invalid. The `coverage` field measures the reliability of the reported onset/offset interval because the assumption that block-bootstrap resampling of the likelihood-ratio surface approximates its sampling distribution under stationary, weakly autocorrelated noise makes coverage equivalent to interval validity; this assumption fails under strong autocorrelation in the feature stream, in which case coverage overstates true interval reliability and certified primitives should be treated as soft. The `baseline_support` and `drift_stat` fields measure baseline validity because the assumption that the calibration segment is stationary over the test window makes them a sufficient check; this assumption fails under regime change, in which case the primitive is emitted as UNCERTIFIED.

## Contribution

(1) BCP-Dyad, a baseline-calibration and change-point invariant layer for DyadKit that outputs coverage-certified onset/offset intervals for nonverbal shifts as queryable primitives. (2) The design principle that holding the personal-baseline noise scale fixed from calibration windows prevents boundary leakage and yields conservative UNCERTIFIED fallbacks under baseline drift. (3) An extension to the DyadKit query interface exposing certified vs. soft shift primitives for downstream SubtleLens harness reasoning.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | SubtleLens held-out dyadic dialogues | Matches target dyadic nonverbal shift setting |
| Dataset (transfer) | One independent public dyadic multimodal interaction corpus | Tests transfer beyond a single testbed |
| Primary metric | Certified shift attribution F1, decomposed into detection F1, channel-attribution accuracy, and boundary IoU | Separately falsifies detection, attribution, and timing validity |
| Calibration metric | Empirical coverage error of bootstrap onset/offset intervals vs. annotated boundaries across autocorrelation levels | Substantiates the certificate's reliability claim |
| Baseline | Unguided agent | Tests benefit of certified primitives |
| Baseline | All-multimodal unguided exposure | Tests guidance versus raw signal exposure |
| Baseline | Motion-cues-only retrieval | Tests multimodal channel integration |
| Baseline | Population-norm change-point detector | Tests whether personal-baseline calibration is the mechanism |
| Ablation-of-ours | BCP-Dyad without bootstrap certificates | Isolates coverage-certificate contribution |
| Ablation-of-ours | BCP-Dyad with quiet-segment baseline (original selection) | Isolates baseline-estimator contribution |
| Ablation-of-ours | BCP-Dyad with naive i.i.d. bootstrap | Isolates block-bootstrap autocorrelation correction |

### Why this setup validates the claim
This setup directly tests whether certified personal-baseline shift primitives improve nonverbal shift discovery and attribution over the retrieval regimes already used in SubtleLens. The unguided-agent baseline tests whether exposing structured, certified primitives helps an LLM harness find human-relevant shifts rather than agreeing with peer agents; the all-multimodal unguided exposure baseline tests whether guidance through certified primitives matters beyond simply supplying every channel; and the motion-cues-only baseline tests whether the multimodal channel set adds value beyond motion timing. The population-norm change-point detector tests whether the personal-baseline calibration invariant is doing the work rather than standard change-point detection. The ablation removing bootstrap certificates while keeping the same calibration and change-point machinery isolates the certificate's role rather than the baseline or detector; the quiet-segment-baseline ablation isolates the baseline-estimator repair; and the naive-bootstrap ablation isolates the autocorrelation correction. Certified shift attribution F1 is the right primary metric because the central claim is not merely that shifts are detected, but that their speaker, channel, and temporal boundaries are correctly attributed and certified; decomposing it into detection F1, channel-attribution accuracy, and boundary IoU makes each component separately falsifiable, and the empirical coverage-error curve across autocorrelation levels substantiates the certificate's reliability claim rather than asserting it. Runtime per dialogue is profiled to confirm tractability.

### Expected outcome and causal chain
**vs. Unguided agent** — On a case where a speaker briefly departs from their own gaze or prosody baseline during a dyadic exchange, the unguided agent produces a vague or peer-consistent attribution because it reasons over raw behavior units without a personal-baseline reference. Our method instead retrieves certified per-speaker shift primitives with onset and offset intervals, because Phase 1 standardizes each channel to the speaker's held-out calibration baseline and Phase 3 certifies temporal boundaries. We expect a noticeable gain in certified shift attribution F1 on subtle personal-baseline shifts, with smaller differences on obvious large shifts.

**vs. All-multimodal unguided exposure** — On a case where all channels are available but a fleeting vocal shift is buried among face and motion signals, the all-multimodal baseline produces weak attribution because exposure without guidance does not identify which channel and speaker departed from baseline. Our method instead exposes channel-specific certified primitives and merges only across channels while preserving per-channel intervals, because the query surface returns boundary-certified shifts rather than raw streams. We expect higher attribution F1 on channel-asynchronous shifts and near-parity on single-channel, high-salience cases.

**vs. Motion-cues-only retrieval** — On a case where a gaze departure precedes a prosodic change, the motion-only baseline produces correct timing recall but misses the nonverbal channel and direction because it discards face, gaze, and prosody evidence. Our method instead calibrates and certifies each channel separately, so it can retrieve the gaze primitive before the prosodic one and preserve their distinct intervals. We expect a clear gain on multimodal attribution and direction accuracy, while motion-only remains competitive on coarse timing recall.

**vs. Population-norm change-point detector** — On a case where a speaker's personal baseline differs from the population norm, the population-norm detector produces false positives or misses the shift because it standardizes against a global reference. Our method instead standardizes against the speaker's held-out calibration baseline, so we expect higher detection F1 and boundary IoU on speaker-specific shifts, with near-parity on shifts that are also large relative to the population.

### What would falsify this idea
If BCP-Dyad's gain over unguided and all-multimodal baselines is uniform across obvious and subtle shifts rather than concentrated on subtle personal-baseline shifts and channel-asynchronous cases, or if removing bootstrap certificates leaves attribution F1 unchanged, or if the population-norm detector matches BCP-Dyad on speaker-specific shifts, or if empirical coverage error does not track autocorrelation level, then the claimed mechanism—personal-baseline calibration plus boundary certification—is not what drives performance and the idea is falsified.

## References

1. Agentic Behavioral Perception with SubtleLens: Evolving Harnesses for Nonverbal Shifts in Dyadic Interaction
