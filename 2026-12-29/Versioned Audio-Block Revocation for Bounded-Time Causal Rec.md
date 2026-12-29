# Versioned Audio-Block Revocation for Bounded-Time Causal Reconciliation in Full-Duplex Speech Dialogue

## Motivation

Full-duplex speech dialogue systems increasingly align listening, speaking, and delegation on a shared causal timeline (LLaDA3.0-Live) or learn discrete speak/listen transitions (SALMONN-omni), yet neither structurally guarantees that audio already scheduled by the Talker cannot be emitted after an overlapping user event has invalidated the Thinker state that generated it. The root cause is architectural: the Talker is a streaming decoder that commits audio blocks incrementally while the Thinker's state advances asynchronously, so interruption correctness is only measured post hoc by benchmark latency scores (e.g., LLaDA3.0-Live's 600 ms interruption latency on the Conversational Dynamics benchmark) rather than enforced as an invariant at the emission boundary. This gap recurs across both the learned-transition branch and the unified-timeline branch, making revocation-aware commitment the shared missing structural property.

## Key Insight

If every in-flight Talker audio block carries the causal dependency version of the Thinker state that produced it and emission is gated by a monotone revocation ledger updated synchronously with the unified timeline, then any block whose generating state is superseded by a higher-priority overlapping speech event is structurally incapable of being emitted, independent of what the model learned about turn-taking.

## Method

**(A) What it is.** We introduce **CABRA** (Causal Audio-Block Revocation and Admission), a bounded-time reconciliation layer that sits between LLaDA3.0-Live's Thinker and Talker. Its inputs are (i) the unified causal timeline event stream (user speech onsets, backchannels, barge-in, delegation completions) with monotonically increasing timestamps, (ii) Thinker state snapshots tagged with a causal dependency version, and (iii) Talker audio blocks tagged with the version of the Thinker state that generated them. Its outputs are admitted audio frames to the playback sink and a revocation ledger recording which versions were superseded and when. **Load-bearing assumption (stated explicitly):** CABRA assumes that the causal supersession time of a Thinker state is observable at the emission boundary as a ledger timestamp within a fixed bounded window (`W_revoke <= H_hold`), i.e., that user speech events are detected and version-incremented by the streaming encoder before the affected Talker block clears the hold-back horizon. Because the invariant is defined over *detection* time rather than true acoustic event time, this assumption fails for soft backchannels below the onset threshold and under encoder frame drops; the calibration and conservative-timestamp procedure in Phase 1 below is the concrete operationalization of this assumption, and the violation log is reported separately from an externally annotated causal violation rate so that detection lag cannot be silently absorbed into the metric.

**(B) How it works.**

```pseudocode
# State maintained by CABRA
ledger: dict[version -> {created_t, revoked_t, priority, uncertainty_lo}]
current_version: int = 0
W_revoke = 120 ms      # bounded revocation window (max time from event to ledger update)
B_block   = 40 ms      # Talker audio block granularity
H_hold    = 80 ms      # admission hold-back horizon (>= 2 * B_block)
# Detection-lag bound: calibrated per encoder, recorded as a conservative upper bound
# delta_detect = quantile_q(observed detection lag) over a 512-event calibration set
# drawn from Full-Duplex-Bench v3 (q = 0.95 by default); delta_detect is a constant
# for a given encoder and is reported alongside the empirical lag distribution.
delta_detect = 240 ms  # example calibrated value; must satisfy delta_detect <= H_hold - W_revoke

# Phase 1: Timeline ingestion (runs on every encoder frame, ~10 ms cadence)
on_event(e):
    # e.t is detection time; conservative causal lower bound on true event time:
    e.t_causal_lo = e.t - delta_detect
    new_v = current_version + 1
    ledger[current_version].revoked_t = e.t_causal_lo
    ledger[new_v] = {created_t: e.t, revoked_t: None, priority: e.priority,
                     uncertainty_lo: e.t_causal_lo}
    current_version = new_v
    # synchronous: ledger update completes within W_revoke of e.t

# Phase 2: Thinker emits state snapshots
on_thinker_state(s):
    s.version = current_version          # bound at snapshot time, not at emission
    emit_to_talker(s)

# Phase 3: Talker emits blocks tagged with generating version
on_talker_block(b):
    b.version = b.source_state.version
    b.emit_t  = now()
    admission_queue.push(b)

# Phase 4: Admission gate (runs every B_block)
on_admission_tick():
    t = now()
    for b in admission_queue where t - b.emit_t >= H_hold:
        v = ledger[b.version]
        if v.revoked_t is None:
            playback_sink.emit(b.frames)        # admitted
        else:
            # Conservative check: compare against the causal lower bound, not t_detect
            if v.revoked_t <= b.emit_t - H_hold + W_revoke:
                playback_sink.drop(b.frames)   # revoked before emission
                ledger.record_drop(b.version, b.emit_t)
            else:
                # No admit-and-log branch: a block whose generating version was
                # revoked after the conservative bound is a hard bounded-time
                # guarantee violation and is dropped, not emitted.
                playback_sink.drop(b.frames)
                ledger.record_violation(b.version, b.emit_t, v.revoked_t)
```

The invariant enforced is: **no audio frame is emitted whose generating state version has a `revoked_t` (conservative causal lower bound) strictly earlier than `emit_t - H_hold + W_revoke`**. The hold-back horizon `H_hold` is the structural slack that makes the invariant checkable: because Talker blocks are buffered for `H_hold` before the admission gate, any timeline event whose ledger update lands within `W_revoke` of the event timestamp will be visible to the gate before the affected block reaches emission. `W_revoke` and `H_hold` are the two tunable constants; `B_block` is inherited from the Talker. `delta_detect` is a calibrated constant per encoder, estimated as the 0.95 quantile of detection lag on a 512-event calibration set from Full-Duplex-Bench v3, and the constraint `delta_detect <= H_hold - W_revoke` is checked at configuration time; if it is violated, the configuration is rejected rather than run with an unenforceable invariant.

**(C) Why this design.** We chose a synchronous ledger updated on the encoder cadence over a learned speak/listen classifier (as in SALMONN-omni's dynamic thinking mechanism) because the property we need is a hard emission constraint, not a probabilistic turn-taking preference, accepting the cost that the layer cannot improve conversational naturalness and may over-suppress audio during rapid backchanneling. We chose a hold-back admission horizon `H_hold` over immediate streaming emission because revocation can only be checked if the block has not yet left the process, accepting the cost of added first-frame latency (bounded by `H_hold`, not by Talker's ~10 ms synthesis latency). We chose a monotone version counter over timestamp comparison alone because the unified timeline can receive events out of order from the encoder and delegation channels, accepting the cost that every Thinker snapshot must carry a version tag and every Talker block must propagate it. We chose a conservative causal lower bound `t_detect - delta_detect` over the raw detection timestamp because the invariant is defined over detection time and would otherwise admit blocks whose generating state was causally invalidated before detection; this accepts the cost of a calibrated per-encoder lag bound and of dropping blocks in the violation branch rather than emitting-and-logging them. A domain expert would not describe CABRA as a variant of Moshi-style codec injection or of Freeze-Omni's multitask duplex training, because those methods shape *what* the model generates while CABRA constrains *whether* already-generated audio is allowed to leave the system, and the constraint is enforced outside the learned parameters.

**(D) Why it measures what we claim.** The quantity `ledger[v].revoked_t` measures the causal supersession of a generating state because the assumption that every higher-priority overlapping speech event increments the version synchronously on the encoder cadence makes revocation timestamp equal to causal invalidation time; this assumption fails when an event is detected late by the streaming encoder (e.g., soft backchannel below the onset threshold), in which case `revoked_t` reflects detection time rather than true event time and the gate may admit a block that was causally invalid. The quantity `t - b.emit_t >= H_hold` measures emission-readiness because the assumption that Talker block latency is bounded by `H_hold` makes the hold-back a sufficient waiting period for ledger visibility; this assumption fails when the Talker stalls beyond `H_hold` under load, in which case the gate checks a block whose revocation status is still in flight. The violation log count measures structural barge-in correctness because the assumption that the encoder cadence is faster than `W_revoke` makes every ledger update visible within the window; this assumption fails under encoder frame drops, in which case the count reflects encoder reliability rather than the invariant's design. The conservative bound `t_detect - delta_detect` measures true causal invalidation time because the assumption that encoder detection lag is bounded by the calibrated `delta_detect` (0.95 quantile on the 512-event calibration set) makes the lower bound a valid causal upper bound on supersession; this assumption fails for events whose detection lag exceeds the calibrated quantile, in which case the bound is too late and the externally annotated ground-truth barge-in timestamp from Full-Duplex-Bench v3 is used to compute a true causal violation rate alongside the internal violation log.

## Contribution

['CABRA, a revocation-aware audio-block commitment layer that tags every in-flight Talker block with a causal dependency version and enforces a no-emission-after-supersession invariant at the playback boundary of a unified-timeline full-duplex stack.', 'A design principle showing that bounded-time causal reconciliation in full-duplex dialogue is achievable through a hold-back admission horizon plus a synchronous revocation ledger rather than through learned discrete speak/listen transitions, with the horizon and revocation window as the two structural knobs.', 'An instrumented violation ledger and admission-gate trace format for auditing barge-in correctness of full-duplex speech systems beyond aggregate benchmark latency scores.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | Full-Duplex-Bench v3 | Standard barge-in, turn-taking, interruption scenarios |
| Calibration set | 512 events from Full-Duplex-Bench v3 | Estimates `delta_detect` as 0.95 quantile of detection lag |
| Primary metric | Invariant violation rate per dialogue (internal ledger) | Directly measures the claimed hard emission constraint |
| Secondary metric | True causal violation rate vs. annotated barge-in timestamps | Externally grounded; cannot absorb detection lag |
| Baseline | LLaDA3.0-Live (unmodified) | Tests whether CABRA adds correctness over raw streaming |
| Baseline | SALMONN-omni dynamic thinking | Tests learned speak/listen gating against hard constraint |
| Baseline | Freeze-Omni multitask duplex | Tests training-side duplex shaping against output gating |
| Baseline | Version-tag-only (no ledger, no hold-back) | Isolates the ledger plus hold-back contribution |
| Ablation | CABRA with H_hold = 0 | Isolates the hold-back horizon's contribution |
| Ablation | CABRA with delta_detect = 0 (raw detection time) | Isolates the conservative causal bound's contribution |
| Ablation | CABRA with admit-and-log branch restored | Tests whether the hard-drop branch is load-bearing |

### Why this setup validates the claim

The central claim is that a bounded-time reconciliation layer enforces a hard emission constraint that learned turn-taking mechanisms cannot guarantee. Full-Duplex-Bench v3 is the right dataset because it contains the exact event classes CABRA gates on—barge-in, backchannel, interruption, resumption—so the invariant has something to fire on. The primary metric, invariant violation rate per dialogue, is chosen because it is the only observable that directly indexes the claimed property: an admitted audio block whose generating state version was already revoked. Because the invariant is defined over detection time, we supplement it with a true causal violation rate computed against the benchmark's externally annotated barge-in timestamps, so that encoder detection lag cannot be silently absorbed into the metric. The 512-event calibration set yields the 0.95-quantile detection lag `delta_detect`, which is reported alongside the empirical lag distribution and checked against the constraint `delta_detect <= H_hold - W_revoke` at configuration time. LLaDA3.0-Live unmodified tests whether CABRA adds correctness beyond the raw streaming pipeline; SALMONN-omni's dynamic thinking mechanism tests whether a learned speak/listen classifier can match a hard constraint; Freeze-Omni tests whether training-side duplex shaping substitutes for output-side gating; the version-tag-only baseline isolates what the ledger and hold-back add beyond tagging alone. The H_hold = 0 ablation is the falsification lever: if removing the hold-back horizon does not increase violations, the structural slack is not doing the work we claim, and the mechanism is not what we think it is. The delta_detect = 0 ablation tests whether the conservative causal bound, rather than raw detection time, is what makes the invariant hold on soft-backchannel and late-detection subsets.

### Expected outcome and causal chain

**vs. LLaDA3.0-Live (unmodified)** — On a case where a user barge-in arrives while the Talker is mid-utterance, the unmodified pipeline produces continuing audio because Thinker and Talker share a causal timeline but no gate checks whether an already-synthesized block's generating state was superseded before playback. Our method instead drops those blocks because the version-tagged ledger marks the generating state revoked before the block clears the hold-back horizon. We expect a noticeable drop in invariant violation rate on barge-in-heavy dialogues, with near-parity on clean turn-taking where no revocation occurs.

**vs. SALMONN-omni dynamic thinking** — On a case where a soft backchannel or context-dependent barge-in sits near the onset threshold, the learned speak/listen classifier produces a probabilistic transition that occasionally admits speech over the user because its decision is a preference, not a constraint. Our method instead enforces the invariant deterministically once the event is detected, so we expect fewer violations concentrated on the ambiguous-onset subset, while SALMONN-omni may still look more natural on rapid backchanneling where CABRA over-suppresses.

**vs. Freeze-Omni multitask duplex** — On a case where a delegation completion or late-arriving encoder event supersedes a Thinker state, Freeze-Omni's multitask training shapes what the model tends to generate but provides no mechanism to retract audio already emitted. Our method instead revokes the version and drops buffered blocks, so we expect a violation gap on delegation-preempt and out-of-order event subsets, with parity on single-turn exchanges where no supersession occurs.

**vs. Version-tag-only (no ledger, no hold-back)** — On a case where a barge-in arrives after the Talker has already tagged and emitted a block, the version-tag-only baseline can detect the supersession but has no mechanism to retract the block because it was never buffered. Our method instead holds blocks for `H_hold` and checks the ledger before emission, so we expect the violation gap to be concentrated on barge-in and interruption subsets and to vanish on clean turn-taking.

### What would falsify this idea

If the H_hold = 0 ablation shows the same violation rate as full CABRA, the hold-back horizon is not the mechanism enforcing the invariant and the central structural claim is wrong. Likewise, if CABRA's gain is uniform across all subsets rather than concentrated where revocation events actually occur, or if the true causal violation rate against annotated barge-in timestamps does not track the internal violation log, the improvement is not attributable to causal supersession handling.

## References

1. LLaDA3.0-Live: Listening, Speaking, and Delegating in Real-Time Full Duplex
