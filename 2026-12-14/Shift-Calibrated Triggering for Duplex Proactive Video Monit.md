# Shift-Calibrated Triggering for Duplex Proactive Video Monitoring

## Motivation

Across proactive video-understanding systems, trigger timing is learned from request-level supervision or a single forward-pass verification—StreamJIT's temporal notification module treats valid notification times as alternatives, Dispider's lightweight processing module identifies interaction moments, and LiveStar's response-silence decoder decides when to speak—but none establishes that the learned schedule remains calibrated when stream length, frame rate, or event dynamics shift, so a policy trained on fixed valid-time windows can over- or under-notify and deliver candidates whose correctness was never tied to the trigger decision. The structural root cause is that the trigger score and the downstream answer-correctness signal live on different surfaces: the trigger is a request-level sequence schedule, while correctness is only observed after delivery, so no invariant couples the two under distribution shift.

## Key Insight

Because StreamJIT's duplex architecture already produces candidate answers before notification, the correctness of each candidate can be scored at trigger time and converted into a monotone, shift-robust threshold via adaptive conformal risk control, making the notification schedule a calibrated scheduling policy rather than a per-step learned trigger.

## Method

**What it is.** We introduce STARC (Shift-Tolerant Adaptive Risk-Calibrated triggering), a calibration layer that sits on top of StreamJIT's duplex inference: it consumes (i) the duplex candidate answers and their pre-trigger correctness scores, (ii) the temporal notification module's trigger scores, and (iii) a request-level risk budget, and outputs a binary notification decision at each frame plus an updated calibration state. Its guarantee is an explicit invariant: a notification is emitted only when the calibrated confidence that the pre-prepared candidate is both correct and timely exceeds the request-specific risk threshold.

**Load-bearing assumption (stated explicitly).** STARC assumes that the held-out probe head's score `q_t` is a valid, exchangeable nonconformity score for the event `y_t = 1` (candidate correct AND notification within `tau_r` of event onset), and that the online ACI threshold `lambda_t` tracks the realized error rate of notifications under event-rate and stream-length shift, so that `calibrated_conf > 1 - lambda_t` is a genuine probability that the candidate is correct and timely. This assumption is conditional on the probe head's own calibration on the pre-shift distribution; it fails when the probe is miscalibrated or when semantic event-rate shift occurs with stable frame rate (in which case the score-distribution drift test below is the detector that must fire).

**How it works.**
```pseudocode
# Inputs per request r: stream frames x_1..x_T; risk budget alpha_r (default 0.1);
#   notification-count cap K_r; timeliness tolerance tau_r (default 2.0 s)
# StreamJIT duplex outputs per frame t:
#   c_t = candidate answer (prepared before trigger)
#   s_t = trigger score from temporal notification module
#   q_t = correctness score of c_t from a held-out probe head
#     (2-layer MLP, hidden=256, GeLU, trained on 512 held-out OmniStar
#      request-candidate pairs, frozen at inference)
# Calibration state: running quantile threshold lambda_t, window W=200 frames
#   lambda_prior = 0.5; gamma = 0.05; delta = 0.1
# Nonconformity score (bounded in [0,1]): score_t = 1 - q_t
# y_t = 1 iff c_t matches ground-truth event answer AND notification time
#       within tau_r of event onset; y_t observed post-delivery / at stream end
#   (fallback: human-verified subset of 200 requests when ground truth
#    unavailable at stream end)

for t in 1..T:
    # 1. Nonconformity score for EVERY frame (not only emitted notifications)
    score_t = 1 - q_t

    # 2. Adaptive conformal threshold update (ACI-style, online, over all frames)
    #    err_t = 1 if (score_t > lambda_t and y_t == 0) else 0
    #    Update uses ALL frames so the recursion implements the Gibbs-Candes
    #    ACI guarantee; emitted-only counting is NOT used.
    lambda_{t+1} = lambda_t + gamma * (err_t - alpha_r)
    lambda_{t+1} = clip(lambda_{t+1}, 0, 1)

    # 3. Trigger decision: calibrated confidence exceeds risk threshold
    #    AND frequency constraint AND trigger score gate
    calibrated_conf = 1 - score_t
    if calibrated_conf > (1 - lambda_t) \
       and s_t > s_min \
       and count_notified < K_r:
        emit notification with c_t
        count_notified += 1

    # 4. Shift detector: monitors score-distribution drift (not frame rate alone)
    #    D_t = two-sample KS statistic between q_t over last W frames and
    #          reference q distribution from calibration set
    if D_t > delta:  # delta=0.1
        lambda_t = lambda_prior   # 0.5

# Outputs: notification decisions, calibrated lambda trajectory,
#          per-request coverage/risk report
```

**Why this design.** We chose adaptive conformal risk control over a learned trigger head because the trigger head (StreamJIT's temporal notification module) is trained on fixed valid-time windows and has no mechanism to re-calibrate when the event rate shifts; conformal calibration gives a distribution-free correction that tracks the empirical error rate online, accepting the cost that calibration lags by roughly one window W after an abrupt shift. We chose to score candidate correctness with a held-out probe head evaluated on the duplex candidates rather than using the LLM's own log-probabilities because log-prob calibration for task correctness is known to be unreliable (Kadavath/Tian/Mielke), accepting the cost of an extra lightweight probe. We chose a single coupled decision rule (calibrated confidence AND trigger score AND count cap) over a two-module router because the notification decision and the correctness guarantee must live on the same surface; a router would reintroduce the very decoupling between trigger and correctness that motivates the work. A domain expert would not describe STARC as a variant of StreamJIT's temporal notification module: StreamJIT learns when to notify from request-level sequence supervision, whereas STARC imposes an online-calibrated invariant between pre-trigger candidate correctness and the notification decision, which is a property StreamJIT's learned schedule does not produce.

**Why it measures what we claim.** `calibrated_conf = 1 - score_t` measures the probability that the pre-prepared candidate answer is correct and timely because the conformal threshold `lambda_t` is updated over all frames so that the empirical rate of `score_t > lambda_t` with `y_t = 0` tracks `alpha_r`; this assumption fails when the stream's event distribution shifts faster than the window W can absorb, in which case `calibrated_conf` reflects the pre-shift calibration and over-notifies. `err_t` measures the realized calibration error because it counts exactly the frames whose candidate was wrong; this assumption fails when `y_t` is delayed beyond the stream end for long events, in which case `err_t` reflects only the observed prefix. `D_t` measures distribution shift because it tracks deviation of the score distribution from the calibration reference; this assumption fails when shift occurs in event semantics without a score-distribution change, in which case `D_t` stays low and the reset does not fire. `count_notified < K_r` measures notification-frequency compliance because it is a hard counter against the request-level cap; this assumption fails when the cap is itself misspecified by the requester, in which case compliance is enforced against the wrong target.

## Contribution

["STARC, a shift-tolerant adaptive risk-calibrated triggering layer that couples StreamJIT's pre-trigger candidate correctness scores with an online conformal threshold and a notification-frequency constraint into a single notification decision rule.", 'A design principle: because duplex inference already materializes candidate answers before triggering, correctness can be scored pre-trigger and used as the calibration signal for notification timing, converting a learned schedule into a calibrated scheduling policy.', 'A drift-triggered recalibration mechanism that resets the conformal threshold when stream frame-rate or event-rate statistics deviate from a reference, with an explicit characterization of the lag-versus-stability trade-off.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | OmniStar | Diverse real-world scenarios, online evaluation tasks |
| Primary metric | Request fulfillment rate (RFR) | Captures coverage, timing, and notification count jointly |
| Baseline | StreamJIT | Tests calibration on top of learned trigger scheduling |
| Baseline | LiveStar | Tests adaptive timing against response-silence decoding |
| Baseline | Dispider | Tests coupled calibration against disentangled modules |
| Baseline | Learned trigger head (logistic/MLP on q_t, s_t) | Isolates conformal calibration from learned gating |
| Ablation-of-ours | STARC without ACI | Isolates online calibration from fixed-threshold gating |
| Ablation-of-ours | STARC with frame-rate-only drift detector | Isolates score-distribution drift test |

### Why this setup validates the claim

OmniStar supplies single-occurrence, recurring-event, and no-event monitoring requests, which is exactly where a calibration layer's invariant can be tested: a notification must be both correct and timely under a request risk budget. RFR is the right primary metric because it jointly penalizes missed events, wrong candidates, late notifications, and over-notification, so a method that merely fires more often cannot win. StreamJIT isolates whether online calibration improves on its learned temporal notification module; LiveStar tests whether adaptive thresholds beat response-silence decoding when event rates drift; Dispider tests whether coupling correctness and timing on one decision surface beats its disentangled perception-decision-reaction pipeline. The learned-trigger baseline (logistic/MLP on q_t and s_t trained with the same correctness labels and risk budget) isolates whether the conformal update provides a distribution-free guarantee the learned head cannot, and the no-ACI ablation isolates the conformal update itself, showing whether any gain comes from calibration rather than from the trigger-score gate or count cap. The frame-rate-only drift ablation isolates the score-distribution drift test from the frame-rate heuristic.

### Expected outcome and causal chain

**vs. StreamJIT** — On a recurring-event request where the event rate doubles mid-stream, StreamJIT's temporal notification module produces either clustered notifications or a missed burst because its request-level sequence supervision was fit to fixed valid-time windows and has no online error feedback. Our method instead raises the calibrated threshold when `err_t` accumulates after the shift and lowers it when the pre-trigger candidate is verified correct, so we expect a clear RFR gap on the recurring-event and no-event subsets with near parity on stable single-occurrence streams.

**vs. LiveStar** — On a long stream where an event first appears late and then repeats, LiveStar's response-silence decoding commits to proactive timing through a single forward-pass verification that does not track realized candidate correctness, so it over-notifies early and exhausts the count cap before the true event. Our method instead gates on calibrated pre-trigger candidate confidence plus the trigger score and hard count cap, so we expect fewer premature notifications and higher RFR on late-onset recurring requests, with the largest gap where the cap is tight.

**vs. Dispider** — On a stream with a semantic event-rate shift but stable frame rate, Dispider's lightweight processing module triggers on visual change while its asynchronous interaction module answers afterward, so trigger timing and answer correctness are decided on separate surfaces and wrong candidates still get delivered. Our method instead requires the calibrated correctness of the already-prepared candidate to exceed the risk threshold before notifying, so we expect a gap concentrated on requests where Dispider's trigger fires but its answer is wrong, and parity where its answers are already correct.

**vs. Learned trigger head** — On synthetic event-rate shifts, the learned head is fit to the pre-shift distribution and cannot re-calibrate online, so we expect its RFR to degrade with shift magnitude while STARC's ACI update tracks the realized error rate; the empirical coverage gap between the two should widen as shift magnitude increases.

### What would falsify this idea

If STARC's RFR gain over StreamJIT is uniform across stable and shifted streams rather than concentrated on recurring-event and no-event requests where calibration error accumulates, or if the no-ACI ablation matches full STARC, then the central claim that online calibration is what produces the improvement is wrong. If the learned trigger head matches STARC under synthetic event-rate shifts, the distribution-free calibration claim is unsupported.

## References

1. StreamJIT: Duplex inference for Timely Proactive Video Interaction
