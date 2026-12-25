# Gate-Grounded Trace Identifiability for Reflection in Recursive Self-Improvement

## Motivation

Recursive self-improvement systems increasingly mediate improvement through heterogeneous execution environments, but the evidence that reaches a reflection step is not required to be traceable to any specific device-level event. Multivac-RSI generalizes the Unified Gate across image, video, audio, and KVM-desktop channels, yet the abstract does not specify how gate records become reflection input; similarly, AlphaEvolve and AgentEvolve feed evaluator or trajectory signals into rewriting without an explicit provenance contract. This creates a structural bottleneck: a rewrite can be attributed to a plausible narrative rather than to an identifiable, modality-specific execution trace, so reflection cannot distinguish grounded diagnosis from confabulated justification.

## Key Insight

A reflection input is trustworthy exactly when every diagnostic claim it makes is backed by a gate-issued trace whose modality-specific observables are sufficient to identify the claimed event, and this identifiability condition can be enforced as a gate-side invariant before any rewrite is allowed to consume the trace.

## Method

## Gate-Grounded Trace Identifiability (GTI)

**(A) What it is.** GTI is a schema plus gate-side audit that converts raw Unified Gate execution records into reflection-ready diagnostic traces with provenance and salience tags, and admits a trace to the Unified Loop's rewriting step only if it passes an identifiability check. Inputs are heterogeneous device records (image frames, video clips, audio segments, KVM-desktop action logs) plus the improvement algorithm's current objective; outputs are either an admitted diagnostic trace bundle or a rejection with a named missing-observable reason. **Load-bearing assumption (stated explicitly):** the schema-defined `required_observables` set is assumed to be a sufficient statistic for event identity in each modality, and `replay_without` is assumed to be a valid do-intervention with deterministic device state, so that observable-set membership plus a noise-calibrated counterfactual distance identifies the claimed event and its causal necessity. GTI does not take this assumption on faith: it is checked per (modality, event_type) by a schema-coverage calibration pass and per device by a null-intervention replay-determinism audit, and traces that fail the check are admitted as `non-identifying` and excluded from causal claims rather than silently passing.

**(B) How it works.**

```pseudocode
# Phase 0: Gate-side calibration (run once per device, before any audit)
#   - schema coverage: for each (modality, event_type) pair, the gate emits
#     confusable_event_set = {e' : observable_signature(e') == observable_signature(e)}
#     and discriminating_observable = argmax_o KL(p(o|e) || p(o|e')) over e' in set
#   - replay determinism: run N_null = 20 no-op replays per device; record
#     null_distances = [observable_distance(obs, replay_without(obs, no_event))]
#     tau_necessity(device) = quantile(null_distances, 0.95) + 0.05
#     (floor 0.15; if null_distances variance > 0.05 the device is flagged
#      non-deterministic and its traces are admitted as non-identifying)

# Phase 1: Modality-specific trace extraction (gate side, per record r)
for each device record r in gate_log:
    m = r.modality                       # image | video | audio | kvm_desktop
    obs = extract_observables(r, m)      # schema-defined, see table below
    prov = Provenance(
        device_id=r.device_id, session_id=r.session_id,
        event_ids=r.event_ids, snapshot_hash=r.hash,
        timestamp_window=[r.t_start, r.t_end])
    sal = Salience(                      # computed, not learned
        objective_delta=delta(r, current_objective),
        rarity=1 - freq(obs.signature, gate_log_window),
        recurrence=count(obs.signature, gate_log_window))
    trace = DiagnosticTrace(m, obs, prov, sal,
                            confusable_event_set=schema.confusable(m, r.event_type),
                            discriminating_observable=schema.discriminating(m, r.event_type))

# Phase 2: Identifiability check (the gate invariant)
def identifiable(trace, claim):
    # claim = (event_type, expected_observable_set, claimed_time)
    required = schema.required_observables(trace.m, claim.event_type)
    present  = trace.obs.keys()
    if not required.issubset(present):
        return Reject(missing=required - present)
    if not provenance_covers(trace.prov, claim.claimed_time):
        return Reject(reason="provenance_gap")
    # schema-coverage check: if the claimed event has a non-empty confusable set
    # and no discriminating observable is present, the trace cannot identify it
    if trace.confusable_event_set and trace.discriminating_observable not in present:
        return Admit(trace, status="non_identifying")   # excluded from causal claims
    # counterfactual necessity: does removing the claimed event change obs?
    alt = replay_without(trace, claim.event_type)
    tau = tau_necessity(trace.prov.device_id)            # calibrated in Phase 0
    if observable_distance(trace.obs, alt.obs) < tau:
        return Reject(reason="event_not_necessary_for_observable")
    return Admit(trace, status="identifying")

# Phase 3: Reflection input assembly + rewrite gate
def reflection_input(loop_state, candidate_traces):
    admitted = []
    for t in candidate_traces:
        claims = loop_state.pending_claims(t)
        if all(identifiable(t, c) for c in claims):
            admitted.append(t)
    if not admitted:
        return RewriteBlocked(reason="no_identifiable_trace")
    return TraceBundle(admitted, salience_order=sort_by(sal.score))

# Phase 4: Rewrite audit (post hoc, gate-side)
def audit_rewrite(rewrite, bundle):
    cited = rewrite.cited_trace_ids
    return AuditReport(
        trace_grounded = set(cited).issubset({t.id for t in bundle}),
        claim_coverage = fraction(rewrite.claims, lambda c: c.trace_id in cited),
        provenance_complete = all(t.prov.complete for t in bundle if t.id in cited),
        causal_claim_grounded = all(t.status == "identifying" for t in bundle
                                    if t.id in cited and t.used_for_causal_claim))
```

Schema table for `required_observables` (one row per modality, committed):

| modality | required observables for an event claim | confusable_event_set (calibrated) | discriminating_observable |
|---|---|---|---|
| image | frame_hash, bounding_region, pixel_delta_signature | events with identical pixel_delta_signature | bounding_region + frame_hash |
| video | frame_span, motion_vector_summary, temporal_delta_signature | events with identical motion_vector_summary | frame_span + temporal_delta_signature |
| audio | segment_hash, spectral_envelope, onset_timestamp | events with identical spectral_envelope | onset_timestamp + segment_hash |
| kvm_desktop | action_sequence, window_state_hash, screen_delta_signature | events with identical screen_delta_signature | action_sequence + window_state_hash |

Calibration hyperparameters: `N_null = 20` no-op replays per device; `tau_necessity(device) = quantile(null_distances, 0.95) + 0.05` with floor `0.15`; device flagged non-deterministic if `var(null_distances) > 0.05`. Schema-coverage calibration uses `N_cal = 200` injected events per (modality, event_type) pair with controlled observable collisions to estimate the false-admit rate as a function of schema coverage.

**(C) Why this design.** We chose a schema-defined `required_observables` table over a learned trace encoder because identifiability must be checkable before any model sees the trace, accepting the cost that the schema must be extended by hand for each new modality. We chose a counterfactual-necessity replay (`replay_without`) over a salience-threshold filter because salience alone cannot distinguish a salient-but-incidental frame from an event that actually produced the observable change, accepting the cost of one extra replay per claim. We chose to block the rewrite entirely when no trace is admitted over allowing an ungrounded rewrite with a warning flag, because a warning flag is not consumed by the Unified Loop's rewriting step and would reproduce the exact gap this work targets; the cost is reduced rewrite throughput on sparse logs. We chose to calibrate `tau_necessity` per device from repeated no-op replays rather than fixing it at 0.15, because a fixed scalar has no noise model and would make the necessity check reflect replay noise on non-deterministic devices; the cost is 20 extra replays per device at setup. We chose to admit traces with a non-empty confusable set and no discriminating observable as `non_identifying` rather than rejecting them outright, because rejection would discard real execution evidence that is simply not sufficient for a causal claim; the cost is that such traces cannot support causal claims in the rewrite audit. This is not a variant of AlphaEvolve's evaluator-feedback loop or AgentEvolve's trajectory-reward attribution: those systems pass evaluator scalars or trajectory rewards into improvement, whereas GTI enforces a modality-specific observable-sufficiency and counterfactual-necessity invariant at the gate boundary before reflection, so a domain expert would not describe it as evaluator feedback with extra metadata.

**(D) Why it measures what we claim.** `required_observables.issubset(present)` measures claim identifiability because the schema's observable set is assumed to be a sufficient statistic for the claimed event type in that modality; this assumption fails when two distinct events produce identical observable signatures (e.g., two UI clicks with identical screen deltas), in which case the check reflects schema coverage rather than event identity — which is why the `confusable_event_set` and `discriminating_observable` fields are checked and why traces lacking a discriminating observable are admitted only as `non_identifying`. `observable_distance(trace.obs, alt.obs) >= tau_necessity(device)` measures causal necessity of the claimed event because the replay intervention removes only that event while holding device state fixed; this assumption fails when the replay is non-deterministic across devices, in which case the distance reflects replay noise rather than necessity — which is why `tau_necessity` is calibrated from 20 no-op replays per device and devices with `var(null_distances) > 0.05` are flagged non-deterministic. `provenance_complete` measures trace grounding because provenance fields are written by the gate at execution time and are assumed immutable to the loop; this assumption fails if a rewriting algorithm can edit gate logs, in which case provenance reflects post-hoc fabrication rather than execution history. `claim_coverage` measures reflection groundedness because each rewrite claim is assumed to name the trace it used; this assumption fails when a rewrite makes implicit claims, in which case coverage reflects explicit citation only. `causal_claim_grounded` measures whether causal attributions in a rewrite rest on identifying traces because `status == "identifying"` is set only when the schema-coverage and calibrated-necessity checks both pass; this assumption fails when a trace is mislabeled, in which case the audit reflects the label rather than the underlying evidence.

## Contribution

(1) A gate-side trace-identifiability schema (GTI) that defines modality-specific required observables and converts heterogeneous device records into provenance- and salience-tagged diagnostic traces. (2) A counterfactual-necessity identifiability invariant and rewrite-audit procedure that blocks ungrounded reflection inputs before the Unified Loop's rewriting step. (3) A design principle that reflection groundedness should be enforced as a pre-consumption gate invariant rather than a post-hoc evaluation metric.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | Multivac-RSI gate logs, four modalities (image, video, audio, kvm_desktop) | Matches GTI's heterogeneous device records |
| Primary metric | Rewrite groundedness rate | Directly tests gate-grounded reflection claim |
| Secondary metric | Causal-claim groundedness rate (fraction of causal claims citing `identifying` traces) | Tests calibrated necessity and schema coverage |
| Secondary metric | False-admit rate on injected collision events (N_cal = 200 per modality/event_type) | Measures schema sufficiency directly |
| Secondary metric | Replay-distance variance on null interventions (N_null = 20 per device) | Measures replay determinism assumption |
| Baseline | Unified Loop without gate audit | Tests value of pre-reflection identifiability |
| Baseline | Salience-threshold filtering | Tests necessity replay over salience alone |
| Baseline | AgentEvolver trajectory-reward attribution | Tests modality-specific invariants vs scalar feedback |
| Ablation-of-ours | GTI minus counterfactual replay | Isolates necessity check contribution |
| Ablation-of-ours | GTI with fixed tau_necessity = 0.15 (no per-device calibration) | Isolates calibration contribution |
| Ablation-of-ours | GTI without `confusable_event_set` check (subset test only) | Isolates schema-coverage check contribution |

### Why this setup validates the claim

The central claim is that enforcing modality-specific observable sufficiency and counterfactual necessity at the gate boundary—before reflection—produces rewrites that are actually grounded in execution evidence. The Unified Loop without gate audit baseline tests whether the audit itself matters: if ungrounded rewrites are frequent without it, the gate invariant has causal value. Salience-threshold filtering tests whether salience alone is insufficient, isolating the necessity replay's role. AgentEvolver-style trajectory-reward attribution tests whether scalar feedback cannot substitute for modality-specific observable sets. The ablation (GTI minus replay) tests whether the counterfactual check, not just schema coverage, drives groundedness. The calibration ablation (fixed tau vs per-device calibrated tau) and the schema-coverage ablation (with vs without `confusable_event_set`) test the two load-bearing assumptions directly: the false-admit rate on injected collision events measures whether the schema's observable set is a sufficient statistic, and the null-intervention replay-distance variance measures whether `replay_without` is a valid do-intervention. Rewrite groundedness rate—the fraction of rewrite claims citing admitted, provenance-complete traces—is the right primary metric because it directly measures the mechanism's target rather than downstream task performance, which could improve through confounds; the secondary metrics measure the assumptions the primary metric depends on.

### Expected outcome and causal chain

**vs. Unified Loop without gate audit** — On a case where a salient but incidental image frame coincides with an objective change, the baseline admits the frame into reflection because it has no identifiability check, producing a rewrite that cites an event that did not cause the observable delta. Our method instead replays without the claimed event and rejects the trace when observable distance falls below the per-device calibrated threshold, so we expect a noticeable groundedness gap concentrated on incidental-event subsets, with parity on clean causal-event subsets.

**vs. Salience-threshold filtering** — On a case where a high-salience frame is merely correlated with a change while a low-salience event actually produced it, the baseline passes the salient frame because salience cannot distinguish correlation from causation. Our method rejects the salient trace via counterfactual necessity and admits the causal one, so we expect higher groundedness specifically on cases with salient distractors, and little difference on cases where salience and causation coincide.

**vs. AgentEvolver trajectory-reward attribution** — On a KVM-desktop case where a scalar trajectory reward masks which action sequence produced the screen delta, the baseline attributes improvement to the wrong action because its reward signal lacks modality-specific observable structure. Our method requires action_sequence, window_state_hash, and screen_delta_signature before admission, so we expect groundedness gains concentrated on multi-action desktop trajectories and parity on single-action logs.

**vs. GTI minus counterfactual replay** — On a case where a trace passes the observable-subset check but the claimed event is not necessary for the observable delta, the ablation admits the trace because it has no replay check. Our method rejects it via the calibrated distance threshold, so we expect the ablation to match full GTI on clean causal-event subsets and fall behind on incidental-event subsets, isolating the necessity check's contribution.

**vs. GTI with fixed tau_necessity = 0.15** — On a non-deterministic device where null-intervention replay distance has variance above 0.05, the fixed-threshold ablation admits or rejects traces based on replay noise rather than necessity. Our method calibrates tau per device from 20 no-op replays and flags non-deterministic devices, so we expect the ablation's causal-claim groundedness to degrade specifically on flagged devices while matching full GTI on deterministic devices.

**vs. GTI without confusable_event_set check** — On a case where two distinct events produce identical observable signatures (e.g., two UI clicks with identical screen deltas), the subset-only ablation admits the trace as identifying and the rewrite makes a causal claim that the schema cannot support. Our method admits it only as `non_identifying` and excludes it from causal claims, so we expect the ablation's causal-claim groundedness to fall specifically on injected-collision subsets while matching full GTI on non-colliding subsets.

### What would falsify this idea

If GTI's groundedness gain is uniform across incidental-event and clean-causal-event subsets rather than concentrated where the predicted failure mode occurs, the gate invariant is not doing the claimed causal work. If the ablation (minus replay) matches full GTI, the counterfactual-necessity mechanism is not the driver and the central claim is wrong. If the false-admit rate on injected collision events is high even with the `confusable_event_set` check, the schema-sufficiency assumption is false and the identifiability claim does not hold; if null-intervention replay-distance variance exceeds 0.05 on most devices, the replay-as-intervention assumption is false and the necessity check reflects noise rather than causation.

## References

1. Multivac-RSI: Enabling General Recursive Self-Improvement with a Unified Loop and Gate
2. AgentEvolver: Towards Efficient Self-Evolving Agent System
3. AlphaEvolve: A coding agent for scientific and algorithmic discovery
