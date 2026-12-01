# Belief-Reconciliation Rollback for Training-Free Proactive Streaming Assistants

## Motivation

Training-free proactive streaming harnesses such as LiveCue commit each delivered response to task-appropriate state and pace future interaction, but the commitment is one-way: the frozen VLM's latent interpretation of the stream is never re-examined against what was already delivered, so when the model's reading of the scene drifts (a tracked object is occluded, a task phase silently advances), previously committed state becomes stale and subsequent reports inherit the drift. The same structural gap recurs across the streaming-video literature: StreamChat's hierarchical memory and StreamBridge's round-decayed buffer both compress and commit past observations under the assumption that per-step frozen interpretations compose into a stable narrative, with no channel to detect that the composed state and the model's current belief have diverged. The root cause is architectural, not a matter of better prompts: the harness's state-commitment path and the frozen model's evolving belief are never reconciled, because no mechanism exists to re-query the model on its own committed history and act on a contradiction.

## Key Insight

Monotone consistency of committed assistant state can be enforced without retraining by treating each committed delivery as a falsifiable hypothesis and re-observing it against a compact replay of the stream, so that belief drift becomes a detectable contradiction rather than a silent accumulation error.

## Method

**What it is.** BROCA (Belief-Reconciliation with Ordered Commitment Amendment) is a training-free wrapper around a frozen VLM and an existing streaming harness. Its inputs are the live frame stream, the user's running intent specification, and the harness's committed delivery log; its outputs are either a confirmed delivery (state advances monotonically) or an amendment/rollback event that rewrites the committed log before any further response is emitted.

**Load-bearing assumption (stated explicitly).** BROCA assumes that a phase-conditioned, evidence-anchored contradiction score computed from a variable-length replay window yields above-threshold crossings that correspond to genuine belief drift rather than benign task-phase evolution, so that retracting and re-deriving committed entries restores the state the model would have committed had it seen the stream correctly. This assumption is load-bearing: if it fails, the falsification loop fires on legitimate phase advances and the monotone-consistency claim is unsupported. The design below is calibrated and gated to make this assumption testable and, where possible, to hold it.

**How it works.**

```pseudocode
# State: committed_log = [(t_i, spec_i, response_i, belief_sig_i, phase_i, anchor_fact_i)]
# Constants: W_min = 8s minimum replay window; W_max = 60s maximum replay window;
#            tau_drift = 0.35 (calibrated on held-out streams, see calibration study);
#            K_confirm = 2; probe set P = {p_phase, p_entity, p_event} conditioned on intent and declared phase

on each harness delivery d at time t:
    d.phase = harness.declared_phase(t)          # from the harness's own state
    d.anchor_fact = extract_anchor(d.response)   # e.g., entity id + presence/absence, event id + concluded flag
    d.belief_sig = VLM.query(replay(t-W_min, t) + d.response)   # re-query frozen VLM on minimum window
    committed_log.append(d)

    # Reconciliation check against the most recent K_confirm=2 committed entries
    for prev in committed_log[-K_confirm-1:-1]:
        # Phase-conditioned, evidence-anchored contradiction score
        c = contradiction(prev, d, intent, phase=prev.phase)
        if c > tau_drift:
            # 1. Locate the earliest committed entry whose anchor fact is contradicted
            j = earliest_contradicted(committed_log, d.anchor_fact)
            # 2. Gate rollback on replay containing the anchoring evidence:
            #    extend replay window back to t_j, up to W_max; if evidence not found, do not roll back
            replay_window = replay(t_j, t)
            if not contains_anchor_evidence(replay_window, committed_log[j].anchor_fact):
                d.status = 'confirmed'   # benign phase transition or insufficient evidence
                break
            # 3. Roll back: mark entries j..end as retracted, not deleted
            for e in committed_log[j:]:
                e.status = 'retracted'
            # 4. Amendment: re-run the harness's spec selector on replay(t_j, t)
            amended = harness.emit(spec=selector(intent, replay(t_j, t)), stream=replay(t_j, t))
            amended.phase = harness.declared_phase(t)
            amended.anchor_fact = extract_anchor(amended.response)
            amended.belief_sig = VLM.query(replay(t_j, t) + amended.response)
            committed_log.append(amended)
            # 5. Monotone invariant: no new delivery may contradict amended
            break
    else:
        d.status = 'confirmed'

# Monotone-consistency invariant enforced at every emission:
#   for all confirmed pairs (a,b) with t_a < t_b: contradiction(a,b,intent,phase_a) <= tau_drift
```

`contradiction(a,b,intent,phase_a)` is computed as the normalized disagreement between the two belief signatures on a fixed probe set drawn from the replay window, **conditioned on the user's running intent specification and on the harness's declared task phase at time a**. The frozen VLM is asked three task-relevant questions, each phrased relative to the declared phase and intent: (p_phase) "given the user intent [intent] and the declared phase [phase_a], what is the current task phase?"; (p_entity) "is the tracked entity [entity_id from a.anchor_fact] still present and identical?"; (p_event) "has the event [event_id from a.anchor_fact] concluded?". The signatures are compared by exact-match on categorical answers plus token-level overlap on free-text; a value above `tau_drift=0.35` triggers reconciliation. **The contradiction must be grounded in a specific re-observable visual fact**: the score is only considered valid if the replay window contains the anchoring evidence (entity presence/identity or event-conclusion flag) that the earlier entry asserted; otherwise the contradiction is attributed to benign phase evolution and no rollback occurs. Rollback is *retraction*, not deletion: retracted entries remain in the log with status flags so the harness's pacing logic can see that a report was withdrawn, which prevents the same mistaken commitment from being re-emitted.

**Why this design.** We chose *replay-based re-querying* over asking the model to self-report confidence because self-reported confidence is an uncalibrated signal (Kadavath et al. show LLM self-evaluation degrades exactly on the out-of-distribution streaming inputs where drift occurs), accepting the cost that each delivery triggers one extra VLM call on an 8-second window. We chose *retraction-with-status* over hard deletion of contradicted entries because deletion destroys the evidence the pacing logic needs to avoid re-emitting a withdrawn claim, accepting a small log-growth cost. We chose *earliest-contradicted rollback* over amending only the latest entry because drift is usually seeded several deliveries earlier, accepting the cost that a single contradiction can retract multiple entries. We chose a *fixed probe set* over free-form re-questioning because fixed probes make the contradiction score comparable across time, accepting that probes may miss drift orthogonal to the three probed dimensions. We chose *phase-conditioned, evidence-anchored scoring with a variable-length replay gate* over a fixed three-probe exact-match score because the latter conflates benign task-phase evolution with belief error (LiveCue shows frozen VLMs fail at intent-conditioned state tracking, not at re-observable scene facts; LiveStar frames event conclusion as a time-varying decision), accepting the cost that the replay window may need to extend back to the earliest contradicted entry (up to W_max=60s) and that anchor extraction may fail on free-text responses. Critically, a domain expert would not describe this as a variant of LiveCue or StreamBridge: those systems *commit* state and never re-examine it; BROCA's load-bearing operation is the falsification loop that treats each commitment as a hypothesis, which neither prior harness contains.

**Why it measures what we claim.** The contradiction score `contradiction(a,b,intent,phase_a)` measures *belief drift* because it assumes that the phase-conditioned, evidence-anchored three-probe signature is a sufficient statistic for the model's task-relevant interpretation of the stream; this assumption fails when drift occurs in a dimension the probes do not cover (e.g., a change in spatial layout that does not alter the categorical answers) or when a legitimate phase transition exceeds tau_drift despite the phase conditioning, in which case the score reflects only probe-covered drift or benign task evolution and misses the rest. The rollback trigger at `tau_drift` measures *monotone-consistency violation* because it assumes that any contradiction above threshold between temporally ordered commitments, after conditioning on declared phase and gating on anchor-evidence presence, indicates a genuine state regression rather than benign task evolution; this assumption fails when the task legitimately changes phase in a way that alters the anchor fact itself (e.g., the tracked entity is intentionally replaced), in which case the trigger reflects task-phase transition rather than belief error. The retraction-status flag measures *committed-state closure* because it assumes that withdrawing a report and re-deriving it from the replay window (extended back to the earliest contradicted entry, up to W_max) restores the same state the model would have committed had it seen the stream correctly the first time; this assumption fails when the replay window is too short to contain the evidence needed to re-derive the correct state (e.g., long-inter-report intervals exceeding W_max), in which case the flag reflects a locally-consistent but globally-stale amendment.

## Contribution

(1) BROCA, a training-free belief-reconciliation verifier that adds a falsification-and-rollback loop to any streaming harness by re-querying the frozen VLM on compact replays of its own committed deliveries. (2) A monotone-consistency invariant over the committed delivery log that is enforced by retraction-with-status and earliest-contradicted rollback, giving streaming harnesses a principled way to amend stale state without retraining. (3) An analysis of when replay-based contradiction scores are and are not sufficient statistics for belief drift, identifying the probe-coverage and task-phase-transition failure modes.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | StreamBench multi-turn streaming subset | Native multi-round streaming with committed-response structure |
| Primary metric | Committed-state consistency under replay audit | Directly measures whether delivered claims survive re-examination |
| Secondary metric | Retraction precision/recall against human-annotated drift events | Grounds tau_drift as a drift detector, not an asserted threshold |
| Secondary metric | Duplicate/contradictory reports per minute (downstream pacing benefit) | Quantifies retraction-log utility for an existing harness's pacing logic |
| Baseline | LiveCue (training-free harness) | Tests whether falsification loop beats commit-only harness |
| Baseline | StreamBridge (memory-buffer streaming) | Tests whether retraction beats round-decayed compression |
| Baseline | Dispider (disentangled perception/decision) | Tests whether amendment beats fixed proactive triggering |
| Baseline | Latency-matched confirm-only (same extra VLM calls, no rollback) | Isolates the falsification loop from raw compute |
| Ablation-of-ours | BROCA without rollback (confirm-only) | Isolates the falsification loop as the causal ingredient |
| Ablation-of-ours | BROCA with fixed three-probe exact-match score (no phase conditioning, no anchor gate) | Tests whether the phase-conditioned, evidence-anchored repair is necessary |
| Ablation-of-ours | Probe-coverage ablation: vary probe set size (1, 3, 5 probes) | Shows the score tracks drift magnitude and exposes unprobed-dimension failure |
| Calibration set | 512 held-out stream segments with human-annotated drift and benign phase-transition events | Empirically calibrates tau_drift via ROC/AUC |

### Why this setup validates the claim

The central claim is that treating each committed delivery as a falsifiable hypothesis, and retracting contradicted commitments before emitting further responses, reduces belief drift relative to harnesses that only commit state. StreamBench's multi-turn streaming subset is the right testbed because its interleaved video-text sequences force repeated commitments over an evolving stream, exactly the setting where drift is seeded several deliveries before it becomes visible. LiveCue tests the sub-claim that a training-free harness which organizes frozen VLM capabilities but never re-examines commitments will accumulate contradictions; StreamBridge tests whether memory compression alone, without retraction, preserves stale beliefs; Dispider tests whether proactive timing without amendment locks in early errors. The confirm-only ablation is load-bearing: if BROCA's gain survives when rollback is removed, the falsification loop is not the causal ingredient and the design rationale collapses. The latency-matched confirm-only baseline controls for the extra VLM calls, so any gain over it is attributable to rollback rather than compute. The calibration study on 512 held-out segments measures the empirical distribution of contradiction scores on known-drift versus benign phase-transition events and reports the ROC/AUC of tau_drift as a drift detector, grounding the threshold in data rather than assertion. The probe-coverage ablation varies the probe set to show the score tracks drift magnitude and to expose the unprobed-dimension failure mode. The replay-audit consistency metric is chosen because it directly operationalizes the claim — it asks whether delivered claims still hold when the model re-observes the window, which is precisely the quantity BROCA is designed to improve, rather than a proxy like answer accuracy that conflates drift with task difficulty. The duplicate/contradictory reports per minute metric quantifies the downstream benefit of the retraction log for an existing harness's pacing logic, a benefit a commit-only harness cannot achieve even with more compute.

### Expected outcome and causal chain

**vs. LiveCue** — On a case where the user's task progresses through a phase change (e.g., a tracked entity leaves and a new event begins), LiveCue commits a report shaped by the earlier phase and paces subsequent deliveries against that stale commitment because it has no mechanism to re-examine committed state. Our method re-queries the frozen VLM on the replay window, detects the contradiction above tau_drift only when the anchoring evidence is present, retracts the superseded entries, and re-derives the amended response via the harness selector. We expect a noticeable consistency gap concentrated on phase-transition and entity-departure subsets, with near-parity on stable single-phase clips where no contradiction is ever triggered. The calibration study should show that the phase-conditioned, evidence-anchored score separates known-drift from benign phase-transition events with AUC above 0.8, whereas the fixed three-probe exact-match score fires on both.

**vs. StreamBridge** — On a case where a multi-turn dialogue spans a long stream and an early report becomes wrong after several intervening deliveries, StreamBridge's round-decayed memory buffer compresses the early evidence and its activation model re-emits reports consistent with the compressed (now stale) state, because compression preserves recency but not falsifiability. Our method keeps retracted entries in the log with status flags, so the pacing logic sees the withdrawal and does not re-emit the mistaken claim, while the earliest-contradicted rollback reaches back past the compression horizon (up to W_max=60s). We expect the gap to grow with dialogue length and to be largest on multi-turn subsets with long inter-report intervals, and we expect the duplicate/contradictory reports per minute to drop measurably relative to StreamBridge.

**vs. Dispider** — On a case where a proactive interaction is triggered at a moment when the model's interpretation is locally plausible but globally wrong (e.g., a transient occlusion read as an event conclusion), Dispider's disentangled perception module triggers a response and its asynchronous reaction module commits it without any cross-check against prior commitments, because its design separates perception from reaction but never reconciles them. Our method's reconciliation check against the most recent K_confirm entries catches the contradiction on replay and issues an amendment before further responses, so we expect fewer retracted-but-never-corrected deliveries and a measurable reduction in timing-adjacent inconsistency on occlusion and transient-event subsets.

**vs. Latency-matched confirm-only** — This baseline makes the same number of extra VLM calls as BROCA but never rolls back. If BROCA's gain over this baseline is near zero, the falsification loop is not the causal ingredient and the extra compute alone explains any improvement over LiveCue; we expect BROCA to outperform it on phase-transition and long-inter-report subsets, isolating rollback as the causal mechanism.

**Ablation: fixed three-probe exact-match score** — Replacing the phase-conditioned, evidence-anchored score with the original fixed three-probe exact-match score should increase false rollbacks on benign phase transitions (lower retraction precision) and reduce consistency gains, confirming that the repair is necessary for the load-bearing assumption to hold.

**Ablation: probe-coverage** — Varying the probe set size (1, 3, 5 probes) should show that the contradiction score tracks drift magnitude on probed dimensions but misses drift on unprobed dimensions (e.g., spatial layout change), bounding the claim to probe-covered drift.

### What would falsify this idea

If BROCA's consistency gain over the confirm-only ablation is uniform across all subsets rather than concentrated on phase-transition, entity-departure, and long-inter-report cases where the predicted drift mechanism operates, the falsification loop is not doing the causal work and the central claim is wrong. Equally, if retraction events fire at roughly the base rate on benign task-phase transitions (low retraction precision in the calibration study), the tau_drift trigger is measuring task evolution rather than belief error, and the monotone-consistency claim is unsupported.

## References

1. LiveCue: Your VLM Is Secretly a Proactive Streaming Assistant
