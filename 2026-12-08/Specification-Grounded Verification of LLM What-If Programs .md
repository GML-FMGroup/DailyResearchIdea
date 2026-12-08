# Specification-Grounded Verification of LLM What-If Programs for Traffic Simulation

## Motivation

Across traffic-simulation world models (Seoul Drive Model, SceneDiffuser++, Scenario Dreamer), the LLM agent that turns a natural-language what-if request into an executable program is trusted solely because its simulated outcome 'looks plausible' — Seoul Drive Model corrects the program by observing the simulation result and iterating, with no artifact tying the corrected program's semantics to the intended real-world intervention. This is a forest-level gap: every generative traffic simulator that routes user intent through an LLM or learned controller (E1's LLM server agent, E3's scene generation, E4's data-driven agent behavior) lacks a structural guarantee that the executed intervention equals the requested one, so any what-if answer inherits an unquantified specification gap.

## Key Insight

A natural-language what-if request can be compiled into a formal intervention specification (signal phase/timing deltas, per-edge flow targets, agent-count and spawn-rate constraints) that is an executable, simulation-checkable predicate, so program fidelity becomes a measurable distance between the simulator's realized intervention trace and the specification rather than an LLM's subjective acceptance of a plausible outcome.

## Method

```pseudocode
INPUT: natural-language what-if request r, city sim S (lane graph, signals, measurements), street-view images
OUTPUT: accepted executable program P* with fidelity certificate (score, per-field residuals, spec-validity flag)

# LOAD-BEARING ASSUMPTION (stated explicitly):
# The compiled spec record is a faithful formalization of r, so realized-vs-target
# distance on spec fields equals intent deviation. This holds ONLY IF the spec is
# independently re-derivable from r and passes a schema-coverage gate (Phase 1b).
# If the gate fails, the request is marked UNCERTIFIABLE (not silently rejected).

PHASE 1 — Spec compilation (LLM_A, once):
  spec = LLM_A.compile(r)  # structured record, NOT free text
  spec = {intervention_type, target_edges, target_signals,
          signal_phase_deltas, flow_targets (veh/hr per edge),
          agent_count_bounds, horizon_T, tolerance_table tau}
  # tau defaults: signal timing ±2s, flow ±10%, agent count ±5%

PHASE 1b — Spec-validity gate (breaks spec/program co-dependence):
  # (i) Held-out re-derivation: LLM_B (different model family, e.g. GPT-4o vs Claude-3.5)
  #     parses r independently; spec must match LLM_B's parse on all checkable fields
  #     (exact match on target_edges/target_signals; within tau on numeric fields).
  # (ii) Schema-coverage classifier: a 3-way logistic probe (frozen sentence-embedding
  #     features, trained on 512 human-labeled requests) labels r as {expressible,
  #     partially_expressible, unexpressible}. If unexpressible → return UNCERTIFIABLE
  #     with the classifier's confidence; do NOT proceed to Phase 2.
  # (iii) If partially_expressible, record which fields are missing; certificate will
  #     report coverage_gap = fraction of intent fields not in schema.
  if not spec_valid(spec, r): return UNCERTIFIABLE(spec, coverage_gap)

PHASE 2 — Program synthesis + simulation (LLM_A):
  P = LLM_A.synthesize(spec)          # executable simulator script
  trace = S.run(P, horizon=spec.T)    # realized intervention trace

PHASE 3 — Spec-grounded fidelity check (replaces outcome-only correction):
  for each field f in spec:
     residual[f] = normalized_distance(trace[f], spec[f])  # e.g. |realized_phase - target_phase|/tau
  fidelity = 1 - max_f residual[f]   # worst-field rule, not mean
  if fidelity >= accept_threshold (0.9):
     return P, certificate(fidelity, residuals, spec_validity=pass)

PHASE 4 — Interaction-aware counterfactual residual attribution (only if rejected):
  # Assumption A (stated): forcing field f and re-simulating isolates f's contribution
  # ONLY IF no cross-field interaction in S's intervention semantics. To test A and
  # avoid reporting confounded deltas as clean per-line causes:
  violated = {f : residual[f] > 0}
  # (a) Single-field forcing (original):
  for f in violated:
     P_f = P with f forced to spec[f]
     delta_single[f] = divergence(trace(P_f), trace(P))
  # (b) Factorial forcing over all 2^|violated| subsets (|violated| ≤ 4 in practice;
  #     if |violated| > 4, use a random 16-subset sample):
  for each subset U ⊆ violated:
     P_U = P with all f in U forced to spec[f]
     delta_U = divergence(trace(P_U), trace(P))
  # (c) Shapley-style interaction term for each f:
  #     phi[f] = average over subsets U not containing f of
  #              [delta_{U∪{f}} - delta_U] / C(|violated|-1, |U|)
  #     interaction[f] = delta_single[f] - phi[f]   # nonzero ⇒ confounded
  feedback = (spec, residual vector, phi vector, interaction vector)
  P = LLM_A.repair(feedback); goto PHASE 2  (max 3 iterations)
```

**Why this design.** We chose a *worst-field* fidelity rule over a mean/aggregate score because a single violated signal-phase delta silently invalidates the whole what-if answer, accepting the cost that benign small errors in many fields can trigger rejection where an average would pass. We chose *interaction-aware counterfactual attribution* (Shapley-style forcing over field subsets, with single-field forcing as a special case) over feeding the raw residual vector back to the LLM because the Seoul Drive Model's outcome-based loop (E1) cannot localize which program line caused a specification gap, and because single-field forcing alone is confounded when signal timing and spawn rate interact; accepting the cost of O(2^|violated|) extra simulations per repair round (capped at 16 subsets when |violated| > 4). We chose a *structured spec record with a fixed tolerance table* over a second free-text LLM judgment because the latter reintroduces the subjective acceptance we are trying to remove, accepting the cost that requests whose intent cannot be expressed in the schema must be marked UNCERTIFIABLE rather than handled. We added the *spec-validity gate* (Phase 1b) because the spec is produced by the same LLM whose program synthesis is audited, so without an independent re-derivation and a schema-coverage classifier the certificate could faithfully verify a misread request; accepting the cost of a second LLM call and a 512-example labeled probe. A domain expert would not describe this as a variant of Seoul Drive Model's LLM correction loop: that loop gates on *simulated outcome plausibility*, whereas our gate is a *specification-distance certificate* computed against a compiled predicate that exists independently of the simulation and is itself checked against the raw request — the closest named prior, outcome-based iterative repair, has no such external predicate to compare against.

**Why it measures what we claim.** `residual[f] = normalized_distance(trace[f], spec[f])` measures *intervention fidelity* because the named assumption is that the compiled spec field is a faithful formalization of the user's request, so realized-vs-target distance on that field equals intent deviation; this assumption fails when the request contains an intervention the schema cannot express (e.g., 'make it feel calmer'), in which case the metric reflects schema-coverage error rather than intent fidelity — which is why Phase 1b flags such requests as UNCERTIFIABLE and reports coverage_gap rather than a fidelity score. `phi[f]` (Shapley-style) measures *causal attribution of the gap to a program line* because the assumption is that forcing field f and re-simulating isolates f's contribution (no cross-field interaction in the simulator's intervention semantics); this assumption fails when signal timing and spawn rate interact (heavier flow changes effective green utilization), in which case `interaction[f] = delta_single[f] - phi[f]` is nonzero and we report the confounded term rather than a clean per-line cause. `fidelity = 1 - max_f residual[f]` measures *certifiable grounding* because the worst-field rule assumes the binding constraint is the single most-violated field; it fails when two moderate violations jointly invalidate the answer, in which case fidelity over-reports acceptance — a failure we detect by also reporting the second-worst residual in the certificate.

## Contribution

['A specification-grounded verification layer for LLM-generated traffic-intervention programs: a compiled formal spec schema, a worst-field fidelity metric with tolerance table, and a counterfactual residual-attribution repair loop that replaces outcome-plausibility acceptance.', 'The design principle that what-if program acceptance should be gated on an external executable specification predicate rather than on simulated-outcome plausibility, with a per-field fidelity certificate emitted alongside every accepted program.', 'A falsifiable evaluation protocol pairing each natural-language request with a held-out ground-truth intervention trace, enabling measurement of specification gap independently of downstream video realism.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Seoul-style lane-level map + signal + flow logs, augmented WOMD-style city subset (public) | Matches E1's grounded city-scale what-if setting; reproducible |
| Primary metric | Worst-field specification fidelity (1 − max residual) | Directly tests certifiable grounding claim |
| Secondary metric | Spec-compilation accuracy (schema coverage + field correctness vs. human labels) | Grounds the 'spec faithfully formalizes intent' assumption |
| Secondary metric | Downstream what-if answer error (predicted congestion delta on target edges vs. ground-truth sim) | Quantifies real-world cost of specification gap |
| Baseline | Seoul Drive Model outcome-based LLM repair loop (E1) | Closest named prior; gates on outcome plausibility |
| Baseline | Single-shot LLM synthesis, no repair | Tests whether iteration/certificate is needed at all |
| Baseline | Mean-residual acceptance (aggregate score) | Tests worst-field rule against averaging |
| Baseline | Grammar-constrained LLM synthesis with same spec record (no certificate/attribution) | Isolates certificate+attribution from 'adding a spec' |
| Ablation-of-ours | Raw residual feedback, no counterfactual attribution | Isolates attribution's contribution to repair |
| Ablation-of-ours | Single-field forcing only (no Shapley interaction term) | Tests whether interaction-aware attribution is needed |
| Ablation-of-ours | No spec-validity gate (Phase 1b removed) | Tests whether independent re-derivation matters |

### Why this setup validates the claim

The central claim is that gating acceptance on a *specification-distance certificate* against a compiled predicate — rather than on simulated outcome plausibility — yields programs whose realized interventions actually match the user's request, and that interaction-aware counterfactual attribution localizes repair better than feeding raw residuals back. The dataset must therefore contain what-if requests with checkable intervention fields (signal phases, edge flows, agent counts), which the Seoul-style map/signal/flow logs and augmented WOMD-style subset provide. The primary metric is worst-field fidelity because the claim is specifically about *certifiable* grounding: a mean-acceptance baseline is the direct counterfactual to our worst-field rule, so if worst-field does not beat mean-acceptance on the binding-field criterion, the design choice is unjustified. The E1 outcome-loop baseline tests whether an external predicate is necessary at all — if outcome-gating matches our certificate, the predicate adds nothing. The grammar-constrained baseline tests whether the certificate and attribution add anything beyond a spec record. The no-repair baseline tests whether repair is needed. The attribution ablations (raw-residual, single-field-only, no-gate) isolate whether localization, interaction-awareness, and spec-validity checking drive gains. The spec-compilation accuracy study (human-labeled ground-truth fields on a 200-request sample) empirically grounds the load-bearing assumption that the spec faithfully formalizes intent. The downstream what-if answer error quantifies the real-world cost of the specification gap. Together these form a falsifiable lattice: each baseline removes exactly one mechanism, so a gain concentrated on the predicted failure mode is required.

### Expected outcome and causal chain

**vs. Seoul Drive Model outcome-based LLM repair loop (E1)** — On a request whose intent is a precise signal-phase delta at one intersection, the E1 loop accepts a program whose simulated traffic looks plausible but whose realized phase shift drifts several seconds off target, because its gate is outcome plausibility with no external predicate. Our method instead measures realized-vs-target phase distance against the compiled tolerance table and rejects, repairing the offending line. We expect a visible gap on the precise-intervention subset (large residual under E1, near-zero under ours) but rough parity on loose qualitative requests where plausibility and fidelity coincide. On the downstream what-if answer, we expect E1-accepted programs to yield materially wrong congestion-delta predictions on the precise-intervention subset.

**vs. Single-shot LLM synthesis, no repair** — On a multi-field request (phase delta plus flow target plus agent bound), single-shot synthesis produces a script with at least one field mis-set because the LLM must satisfy several constraints blind. Our method's certificate exposes the worst field and the interaction-aware attribution names the line to fix. We expect single-shot to show a heavy tail of worst-field residuals and ours to compress that tail over iterations, with the largest gap on requests carrying three or more constrained fields.

**vs. Mean-residual acceptance (aggregate score)** — On a case where one signal-phase delta is badly violated but many fields are near-perfect, mean acceptance passes the program because the average is dominated by benign fields. Our worst-field rule rejects it. We expect the two to agree on most requests but diverge sharply on the subset with a single binding violation, where mean acceptance admits programs our rule rejects — and those admitted programs should show the largest realized-intent deviations downstream.

**vs. Grammar-constrained LLM synthesis with same spec record (no certificate/attribution)** — Constrained decoding guarantees syntactic validity of the program but not semantic fidelity to the spec fields; on a request where the LLM misreads the sign of a phase delta, constrained synthesis still emits a syntactically valid program with the wrong sign. Our certificate catches the sign error via residual, and attribution localizes it. We expect constrained synthesis to match ours on syntactic validity but to show a heavy tail of worst-field residuals on semantic-fidelity cases, with the largest gap on requests where the spec field is numerically precise.

**vs. Raw residual feedback, no counterfactual attribution** — On a request where the gap stems from one specific program line (e.g., a spawn-rate assignment), raw residual feedback tells the LLM *what* is off but not *where*, so repair edits the wrong lines and converges slowly. Our interaction-aware attribution isolates the responsible line via phi. We expect our ablation to need more repair rounds and to plateau at higher worst-field residual on single-cause failures, while converging similarly on cases where all fields are jointly off.

**vs. Single-field forcing only (no Shapley interaction term)** — On a request where signal timing and spawn rate interact (heavier flow changes effective green utilization), single-field forcing reports a confounded delta that misattributes the gap to the wrong line, so repair edits the wrong field and stalls. Our Shapley-style attribution reports the interaction term and routes repair to the jointly responsible fields. We expect single-field-only to plateau at higher worst-field residual on interacting-field requests, with parity on non-interacting requests.

**vs. No spec-validity gate (Phase 1b removed)** — On a request where the LLM misreads the target edge set (e.g., 'reduce congestion on Main St' mapped to the wrong edge), the no-gate variant compiles the wrong spec and then faithfully verifies it, yielding a high certificate for a wrong intervention. Our gate flags the mismatch via held-out re-derivation and schema-coverage classifier, marking the request UNCERTIFIABLE or correcting the spec. We expect the no-gate variant to show high certificate scores but large downstream what-if answer error on misread requests, while ours shows lower certificate scores (honest) and lower downstream error.

### What would falsify this idea

If the worst-field certificate yields gains that are uniform across request subsets rather than concentrated on precise-intervention and single-binding-violation cases — and if the interaction-aware attribution ablation matches raw-residual and single-field-only repair on interacting-field failures, and if the spec-validity gate does not reduce downstream what-if answer error on misread requests — then the specification-distance predicate, localization, and independent spec checking are not doing the claimed work, and the central claim is wrong.

## References

1. Seoul Drive Model: Turning Real-World Streets into Programmable Driving Worlds
