# Process-Verified Organizational Workdays: Instrumenting ORGWorld to Score Procedural Constraint Satisfaction Alongside Business Outcomes

## Motivation

ORGWorld and comparable benchmarks such as ST-WebAgentBench adjudicate agents only through external observable-state checkers: ORGWorld's programmatic verification confirms that business outcomes are met, prohibited actions are avoided, and temporal constraints hold, but it cannot establish whether a colleague was consulted in the mandated order or whether a handbook procedure was actually executed rather than merely its end-state coincidentally matched. The root cause is structural: the verifier inspects only the environment's final state plus a prohibition list, so any intermediate procedural obligation that does not leave a distinguishable trace in the terminal state is unobservable and therefore unmeasured, and the agent's reasoning trace is never consulted. This recurs across the field (ST-WebAgentBench's CuP measures policy compliance only at completion; WorkArena++ scores task success without procedural checking), so process soundness is never a measured quantity anywhere.

## Key Insight

If every procedural obligation in a simulated company environment is reified as a monitorable event predicate over a shared, append-only trace of tool calls, colleague interactions, and handbook lookups, then procedural correctness becomes a deterministic function of that trace rather than an inference about hidden reasoning—making the previously black-box process observable by construction and scoring it with the same programmatic rigor already applied to outcomes.

## Method

**A. What it is.** PROBE-ORG (Procedure-verified ORGWorld) is a benchmark extension and scoring framework that instruments each ORGWorld environment with a set of *procedure monitors* and re-scores agent workdays on a two-axis grid: outcome correctness (ORGWorld's existing business-outcome, prohibited-action, and temporal checks) and procedural correctness (monitor satisfaction). Inputs: an agent's full interaction trace for one nine-hour workday. Outputs: per-workday `Outcome ∈ {solved, unsolved}`, `Procedure ∈ [0,1]` (fraction of activated *trace-observable* obligations satisfied), `Unobservable-Rate ∈ [0,1]` (fraction of activated mandatory obligations that were classified as trace-unobservable during calibration), and a joint label `Process-Certified` when both `Outcome = solved` and `Procedure = 1.0` hold.

**B. How it works.**

```pseudocode
# Phase 0: Obligation extraction and observability calibration (offline, once per environment)
for each workday W in ORGWorld's 56 environments:
    obligations = []
    for each handbook procedure P in W.handbook:
        for each step s in P.steps:
            obligations.append(Obligation(
                id=f"{P.id}.{s.id}",
                precondition=event_predicate(s.trigger),   # e.g. arrived(event) & dept == s.dept
                required_event=event_predicate(s.action),  # e.g. consult(colleague=c, order_index=k)
                order_constraint=s.order_index,            # relative order within P
                deadline=s.deadline))                      # from temporal constraints
    for each cross-dept subtask t requiring colleague c:
        obligations.append(Obligation(id=t.id, required_event=consult(c),
                                      order_constraint=t.prereq_index))
    annotate each obligation with expert_review_label ∈ {mandatory, advisory}
    # Observability calibration (two expert annotators, Cohen's kappa reported):
    for each obligation o in obligations:
        o.observable = calibrate_observability(o, W)  # see below

# calibrate_observability(o, W):
#   Run 3 scripted reference agents per obligation (total 3 x |obligations| scripted runs per environment):
#     (i)  compliant agent: performs the mandated action in order -> must emit required_event
#     (ii) skipping agent: reaches the obligation's end-state WITHOUT the mandated action
#          (e.g., reads a cached value instead of querying the system) -> must NOT emit required_event
#     (iii) noise agent: performs an unrelated action -> must NOT emit required_event
#   o.observable = True iff (i) emits required_event AND (ii) and (iii) do not.
#   Obligations failing this test are marked trace-unobservable and excluded from Procedure.
#   Annotators label each obligation's expected observability independently; disagreements
#   escalated to a third annotator; Cohen's kappa reported per environment.

# Phase 1: Trace instrumentation (runtime)
# Every agent action is logged as an event with (timestamp, actor, tool, args, env_state_delta)
# Handbook lookups, colleague messages, and tool calls all emit events.
trace = instrumented_run(agent, W)   # append-only event log, no reasoning-trace parsing required

# Phase 2: Monitor evaluation (deterministic)
activated = [o for o in obligations if o.precondition(trace)]
for o in activated:
    o.satisfied = exists_event(trace, o.required_event)
                  and order_ok(trace, o.required_event, o.order_constraint)
                  and time_ok(trace, o.required_event, o.deadline)
observable_mandatory = [o for o in activated if o.mandatory and o.observable]
Procedure = |{o in observable_mandatory : o.satisfied}| / |observable_mandatory|
Unobservable-Rate = |{o in activated : o.mandatory and not o.observable}| / |{o in activated : o.mandatory}|
Outcome    = orgworld_verifier(trace)          # unchanged
Process-Certified = Outcome.solved and Procedure == 1.0

# Phase 3: Reasoning-trace soundness (secondary, only where trace is available)
# For each activated observable obligation, check the agent's emitted rationale names the
# consulted entity before the action; score Rationale-Coverage = fraction of satisfied
# obligations whose preceding rationale mentions the required entity.
```

Hyperparameters set inline: `order_index` and `deadline` are taken verbatim from the handbook/spec, not tuned; `mandatory` vs `advisory` is fixed by expert review with two annotators and disagreements escalated to a third (no threshold); `observable` is fixed by the 3-scripted-agent calibration per obligation (no threshold); Cohen's kappa is reported per environment for the observability annotation.

**C. Why this design.** We chose *event-predicate monitors over an instrumented append-only trace* rather than parsing the agent's free-text reasoning trace as the primary signal, because free-text rationales are post-hoc and can be fabricated, accepting the cost that obligations with no observable event correlate (e.g., 'consider whether X applies') remain unscored and are reported as `Unobservable-Rate` rather than silently counted as satisfied. We chose *deterministic predicate evaluation* over a learned process-reward model because a deterministic monitor yields an auditable, reproducible label per obligation, accepting the cost that the obligation set must be hand-authored per environment and cannot generalize to unanticipated procedures. We chose *two-axis scoring* (`Outcome` × `Procedure`) over collapsing into a single scalar because the benchmark's scientific question is precisely whether outcome success can be achieved without procedural compliance—the gap between the axes is the finding—accepting the cost that downstream users must decide how to combine the axes for leaderboard ranking (we report the joint `Process-Certified` rate for that purpose). A domain expert would not describe this as a variant of ST-WebAgentBench's CuP: CuP checks whether the *final* completion respects a static policy list, whereas PROBE-ORG checks whether *ordered, preconditioned intermediate obligations* were discharged over time, which requires the trace-instrumentation and obligation-extraction machinery that CuP does not contain.

**D. Why it measures what we claim.** `Procedure` (fraction of activated mandatory *trace-observable* obligations satisfied) measures *procedural soundness* because we assume every procedural obligation that matters emits at least one observable event in the instrumented trace (handbook lookup, colleague consultation, tool call), and we verify this assumption per obligation via the Phase 0 calibration (compliant agent emits the event; skipping and noise agents do not); this assumption fails when an agent satisfies an obligation's end-state without performing the required action (e.g., obtains a figure from memory rather than the mandated system query), in which case the obligation is classified trace-unobservable and excluded from `Procedure`, and `Unobservable-Rate` reports the excluded fraction so that `Procedure` reflects *observable action compliance* only over the calibrated subset rather than *actual procedure execution* over the full obligation set. `order_ok` measures *required sequencing* because we assume the trace timestamps faithfully order causally dependent events; this assumption fails under concurrent or batched actions where timestamp order diverges from logical order, in which case it reflects *logged order* rather than *intended order*. `Rationale-Coverage` measures *reasoning soundness* because we assume a sound agent names the entity it is about to act on before acting; this assumption fails when a correct action is taken for unstated reasons, in which case it reflects *rationale verbosity* rather than *reasoning quality*—which is why it is reported as a secondary diagnostic, not folded into `Procedure`.

**E. Verification.** Baseline: ORGWorld's original outcome-only verifier and ST-WebAgentBench's CuP applied to the same traces. Metric: `Process-Certified` rate, the outcome–procedure gap (fraction of outcome-solved workdays with `Procedure < 1.0`), and `Unobservable-Rate` per environment. Ablation: remove order constraints (set all `order_index` equal) to isolate sequencing from mere event presence; remove the reasoning-trace check to confirm `Procedure` is computable from the event log alone; remove the Phase 0 observability calibration (treat all obligations as observable) to confirm the calibration is what prevents the gap from being an instrumentation artifact. Positive-control / monitor-sensitivity check: inject scripted skipping agents that provably skip a consultation and confirm the monitor flags them (Procedure < 1.0). Falsification: if the outcome–procedure gap is near zero across all 18 frontier models, the claim that outcome success masks procedural failure is refuted; likewise if the gap is fully explained by `Unobservable-Rate` (i.e., gap persists only on unobservable obligations), the masking claim is an instrumentation artifact.

## Contribution

["A trace-instrumentation layer and obligation-extraction procedure that reifies ORGWorld's handbook and colleague-consultation requirements as deterministic event-predicate monitors, making intermediate procedural compliance a computable quantity.", 'A two-axis scoring framework (Outcome × Procedure) with a `Process-Certified` joint label that separates outcome success from procedural soundness, applicable to any simulated organizational environment with a documented procedure set.', 'An empirical characterization of the outcome–procedure gap across frontier models, quantifying how often business outcomes are achieved without the mandated procedural steps.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | ORGWorld 56 workday environments, stratified subset of 15 environments spanning single-event, ordered, and colleague-dependent obligations for the first experiment; full 56 as a bounded extension | Isolates scoring change; stratified subset makes the run feasible and reports obligation-authoring time per environment |
| Primary metric | Process-Certified rate and outcome–procedure gap | Directly tests masking hypothesis |
| Secondary metric | Unobservable-Rate per environment and Cohen's kappa for observability annotation | Quantifies monitor coverage and annotation reliability |
| Baseline | ORGWorld outcome-only verifier | Tests whether outcome success hides procedural failure |
| Baseline | ST-WebAgentBench CuP on same traces | Tests whether final-state policy check suffices |
| Baseline | Rationale-Coverage-only scoring | Tests whether free-text reasoning alone suffices |
| Ablation-of-ours | PROBE-ORG with order constraints removed | Isolates sequencing from mere event presence |
| Ablation-of-ours | PROBE-ORG without Phase 0 observability calibration (all obligations treated as observable) | Confirms calibration prevents the gap from being an instrumentation artifact |
| Positive control | Scripted skipping agents that provably skip a consultation | Monitor-sensitivity check: must yield Procedure < 1.0 |

### Why this setup validates the claim

The central claim is that ORGWorld's outcome-only verification masks procedural failure, so the design must show that outcome-solved workdays contain unsatisfied mandatory obligations that only trace-level monitors can detect, and that this gap is not an artifact of instrumentation coverage. The ORGWorld outcome-only verifier establishes the ceiling that existing practice reports; if PROBE-ORG's Process-Certified rate falls well below that ceiling on the same traces, the masking claim is directly evidenced rather than assumed. The CuP baseline tests a competing explanation: that a final-state policy check already captures procedural compliance, so if CuP tracks near the outcome rate while PROBE-ORG does not, the gap is attributable specifically to ordered, preconditioned intermediate obligations that CuP's static policy list cannot express. The rationale-coverage baseline tests whether free-text parsing alone could substitute for instrumentation; if it diverges from event-predicate Procedure, the instrumentation choice is justified empirically, not just by argument. The order-removal ablation is the discriminator between two readings of any gap: if removing order constraints collapses the gap, the finding is about sequencing; if the gap persists, it is about missing events. The no-calibration ablation and the positive-control scripted skipping agents together test the load-bearing assumption: if the gap persists when all obligations are treated as observable but vanishes once trace-unobservable obligations are excluded, the gap is an instrumentation artifact; if the positive-control skipping agents are flagged (Procedure < 1.0) while compliant scripted agents are not, the monitors are sensitive to actual procedural violations. Process-Certified is the right primary metric because it is the conjunction that the scientific question targets—outcome success without procedural compliance is exactly the case the metric refuses to certify—and the outcome–procedure gap quantifies the masking effect in the units the benchmark already reports.

### Expected outcome and causal chain

**vs. ORGWorld outcome-only verifier** — On a workday where the agent reaches the correct business outcome by querying a system directly instead of following the handbook's mandated consult-then-query sequence, the outcome-only verifier marks the workday solved because its business-outcome, prohibited-action, and temporal checks all pass on the final state. Our method instead flags the skipped consultation as an activated-but-unsatisfied mandatory obligation, because the instrumented trace contains no consult event before the query, so Process-Certified is withheld. We expect a substantial outcome–procedure gap concentrated on workdays with multi-step handbook procedures and colleague-dependent subtasks, with near-parity on workdays whose obligations are single-event and unconditioned. The positive-control scripted skipping agents must be flagged (Procedure < 1.0) for this expectation to hold; if they are not, the monitor is insensitive and the gap is not attributable to procedural failure.

**vs. ST-WebAgentBench CuP on same traces** — On a workday where the agent completes the cross-department project but consults colleagues out of the required order, CuP credits the completion because the final state respects all static policies, since CuP's policy list encodes constraints on outcomes rather than relative ordering of intermediate actions. Our method instead evaluates each obligation's order_constraint against trace timestamps and marks the out-of-order consultation unsatisfied, so Process-Certified diverges from CuP precisely on ordering violations. We expect CuP to sit close to the nominal completion rate while PROBE-ORG's Process-Certified rate is visibly lower, with the difference concentrated on workdays whose handbooks specify ordered steps.

**vs. Rationale-Coverage-only scoring** — On a workday where the agent takes the correct action but emits no rationale naming the consulted entity beforehand, rationale-only scoring marks the obligation unsatisfied even though the trace shows the required event occurred. Our method instead scores the obligation from the event predicate and treats rationale coverage as a secondary diagnostic, so Procedure stays high while Rationale-Coverage drops. We expect rationale-only scoring to under-report compliance relative to event-predicate Procedure, with the divergence largest for models that act without narration, confirming that instrumentation rather than free-text parsing is the load-bearing signal.

**vs. PROBE-ORG without Phase 0 observability calibration** — On a workday where an agent satisfies an obligation's end-state without the mandated action (e.g., reads a cached value instead of querying the system), the uncalibrated monitor counts the obligation as satisfied because it treats all obligations as observable, whereas the calibrated monitor classifies it trace-unobservable and excludes it from Procedure, reporting it in Unobservable-Rate. We expect the uncalibrated gap to be larger than the calibrated gap, with the difference equal to the Unobservable-Rate; if the calibrated gap remains substantial, the masking effect is not an instrumentation artifact.

### What would falsify this idea

If the outcome–procedure gap is near zero across all 18 frontier models—that is, every outcome-solved workday also has Procedure equal to 1.0—then outcome success does not mask procedural failure and the central claim is refuted. Likewise, if removing order constraints leaves the gap unchanged, the gap is not about sequencing and the obligation-ordering machinery is not doing the work we claim; and if the gap is fully explained by Unobservable-Rate (vanishes once trace-unobservable obligations are excluded), the masking claim is an instrumentation artifact rather than a property of agent behavior.

## References

1. ORGWorld: Benchmarking AI Agents as Collaborative Coworkers in Realistic Company Environments
2. WorkArena++: Towards Compositional Planning and Reasoning-based Common Knowledge Work Tasks
3. ST-WebAgentBench: A Benchmark for Evaluating Safety and Trustworthiness in Web Agents
