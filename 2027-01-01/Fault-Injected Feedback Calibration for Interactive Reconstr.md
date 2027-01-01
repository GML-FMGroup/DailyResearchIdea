# Fault-Injected Feedback Calibration for Interactive Reconstruction Benchmarks

## Motivation

Interactive code-generation benchmarks treat observations and feedback from a live reference application as a faithful oracle for correctness, yet they never verify that this oracle can distinguish correct behavior from incorrect behavior. In webProgramBench, agents reconstruct applications through black-box interaction and are scored by a cross-layer protocol over interface, service, and persistence behavior, but if a feedback channel or observation surface is insensitive to faults in one of those layers, an agent can satisfy the observed signal while violating the reference behavior. The same structural gap appears in Commit0, where interactive static-analysis and execution feedback is assumed useful without auditing whether each feedback signal actually discriminates failing from passing implementations, and in ConvCodeWorld, where feedback quality is varied but never calibrated against injected faults in the reference environment. The root cause is that these benchmarks define correctness through an oracle whose discriminative power is assumed rather than measured, so any shortcut that exploits an uncalibrated signal is indistinguishable from genuine reconstruction.

## Key Insight

A feedback or observation signal can be trusted as a reconstruction oracle only if controlled faults injected into the reference at each cross-layer boundary are detected by that signal, so calibration is a per-signal sensitivity invariant rather than a global assumption about the environment.

## Method

## What it is
**FIC** (Fault-Injected Calibration) is a benchmark-audit procedure that takes a live reference application and its cross-layer observation/feedback channels (interface responses, service outputs, persistence-state queries) and returns a calibrated signal set: each channel is labeled *calibrated* only if it detects a pre-specified fraction of injected faults at its own layer, and uncalibrated channels are excluded from agent scoring.

## How it works

```pseudocode
INPUT: reference app R with layers L = {interface, service, persistence}
       observation channels C = {c_1, ..., c_m}, each mapped to a layer
       fault operators F_l per layer l in L
       detection threshold tau (default 0.80), repeat count k (default 5)

# Phase 1: baseline fingerprint
for each task t in benchmark:
    B_t = observe(R, t)                  # vector of channel outputs
    assert stability(B_t, k)             # k repeats; discard nondeterministic channels

# Phase 2: mutation-and-sensitivity audit
for each layer l in L:
    for each fault operator f in F_l:
        for each injection site s in R.layer(l):
            R' = inject(R, f, s)         # e.g. swap response field, corrupt DB row,
                                         # drop auth check, return stale cache
            for each channel c in C_l:
                delta_c = distance(observe(R', t), B_t)[c]
                record sensitivity[c, f, s] = (delta_c > eps_c)

# Phase 3: per-channel calibration score
for each channel c in C:
    sens(c) = mean over (f, s) in layer(c) of sensitivity[c, f, s]
    calibrated[c] = (sens(c) >= tau)

# Phase 4: calibrated scoring
OUTPUT: calibrated signal set C* = {c in C : calibrated[c]}
        for any agent reconstruction A:
            score(A) = cross_layer_verify(A, R, channels=C*)
        report per-task sensitivity matrix S[t, c] and excluded channels
```

Fault operators are layer-specific and drawn from a fixed catalog: interface faults (field omission, status-code swap, pagination off-by-one), service faults (authorization bypass, business-rule inversion, error-path suppression), and persistence faults (row deletion, type coercion, transaction rollback omission). Each fault is injected at a single site, the reference is re-observed through every channel mapped to that layer, and a channel counts a detection when its observed output changes by more than a channel-specific epsilon calibrated from the k-repeat baseline noise. A channel whose sensitivity falls below tau is flagged uncalibrated and removed from the scoring protocol; the benchmark reports both the raw and calibrated agent scores so that the gap quantifies how much performance depended on uncalibrated signals.

## Why this design
We chose single-site fault injection over multi-fault or adversarial fault search because single-site injection gives an attributable sensitivity matrix (channel × fault × site) that identifies which specific signal is blind to which specific failure mode, accepting the cost that interaction effects between simultaneous faults are not measured. We chose a fixed, layer-indexed fault catalog over LLM-generated faults because the catalog is reproducible and auditable across the 40 applications in webProgramBench, accepting the cost that the catalog may miss domain-specific failure modes not anticipated by its authors. We chose a per-channel threshold tau=0.80 over a single global calibration verdict because channels differ in granularity (a persistence query can detect row deletion while an interface response cannot), accepting the cost that threshold choice becomes a reported hyperparameter rather than a fixed property. We chose to exclude uncalibrated channels from scoring rather than to down-weight them because exclusion preserves the benchmark's binary pass/fail cross-layer semantics, accepting the cost that a task whose only informative channel is uncalibrated becomes unscorable and must be reported as such. Unlike mutation testing for test-suite adequacy (which mutates the implementation under test to grade tests) or the cross-layer verification protocol of webProgramBench (which checks an agent's reconstruction against the reference without auditing the reference's own observability), FIC mutates the reference itself to grade the benchmark's feedback channels before any agent is scored; a domain expert would not describe this as a variant of mutation testing because the object being graded is the oracle, not the agent or its tests.

## Why it measures what we claim
`channel sensitivity sens(c)` measures the calibration of a feedback signal because it assumes that a fault injected at a single site in layer l produces a behaviorally relevant deviation that a faithful observation channel must reflect; this assumption fails when the injected fault is masked by the reference's own error handling or caching, in which case sens(c) reflects the fault's observability rather than the channel's discriminative power. `calibrated[c] = (sens(c) >= tau)` measures whether a channel is trustworthy as a correctness oracle because it assumes that detection of a representative fault catalog is a sufficient proxy for detection of agent-introduced errors; this assumption fails when agents produce errors outside the fault catalog's support, in which case the flag reflects catalog coverage rather than oracle faithfulness. The `score(A)` computed only over calibrated channels measures agent reconstruction quality because it assumes that excluding uncalibrated channels removes shortcut surfaces without removing the channels needed to distinguish correct from incorrect reconstructions; this assumption fails when a task's discriminating channel is itself uncalibrated, in which case the score reflects the residual calibrated subset rather than full cross-layer correctness.

## Contribution
(1) FIC, a mutation-and-sensitivity audit procedure that instruments a live reference application with layer-indexed fault injection and produces a per-channel calibration label and sensitivity matrix for interactive reconstruction benchmarks. (2) The design principle that interactive reconstruction benchmarks should report agent performance only against feedback and observation signals that have been verified to detect injected faults at their own layer, with the raw-vs-calibrated score gap as a diagnostic of oracle dependence. (3) A calibrated scoring protocol and public sensitivity-matrix artifact for webProgramBench-style cross-layer evaluation, extensible to Commit0 and ConvCodeWorld feedback channels.

## Limitation
FIC assumes the reference application can be instrumented to accept single-site fault injections and that its observation channels are deterministic enough to establish a baseline fingerprint; it is designed for execution-based interactive reconstruction benchmarks and is binding when the reference is a closed third-party service that cannot be mutated or when channel noise exceeds the fault-induced signal. The calibration verdict is bounded by the coverage of the fault catalog, so domains whose failure modes are not represented will be over-credited.

## Inheritance
paper_ids: ["arxiv:2612.44359", "venue:iclr:2025:8321e285c5b0", "75be77cb0ab60deab65bd725664245ff88512ba0"]
what_is_retained: The cross-layer verification protocol (interface, service, persistence) from webProgramBench is retained as the scoring surface; Commit0's interactive static-analysis and execution feedback and ConvCodeWorld's feedback-type decomposition are retained as the channel taxonomy that FIC calibrates. The abstract-only evidence does not support detailed method inheritance from these papers beyond the described protocol and feedback types.

## Mechanism change
Existing benchmarks assume feedback and observed reference behavior are faithful proxies for correctness and score agents directly against them. FIC changes the object of evaluation: before any agent is scored, the reference is mutated at each cross-layer boundary and each feedback/observation channel is labeled calibrated or uncalibrated based on its measured fault sensitivity, with uncalibrated channels excluded from scoring and the raw-vs-calibrated gap reported.

## Mechanism spec
inputs: A live reference application R with layers {interface, service, persistence}; a set of observation/feedback channels C mapped to layers; a fixed layer-indexed fault operator catalog F; detection threshold tau=0.80; baseline repeat count k=5; benchmark tasks t.
operations: Phase 1 baseline fingerprinting with k-repeat stability check; Phase 2 single-site fault injection per layer and per-channel sensitivity measurement via output distance against baseline; Phase 3 per-channel sensitivity aggregation and thresholding; Phase 4 calibrated cross-layer verification of agent reconstructions over calibrated channels only.
outputs: Per-channel calibration labels, a channel × fault × site sensitivity matrix, per-task sensitivity S[t,c], excluded-channel list, and raw and calibrated agent scores with their gap.

## Verification
baseline: Raw webProgramBench cross-layer protocol scoring all channels without calibration; comparison against mutation-testing-style test-suite adequacy as a non-oracle-mutating control.
metric: Per-channel fault sensitivity sens(c); fraction of channels flagged uncalibrated; raw-vs-calibrated agent score gap; rank correlation between raw and calibrated agent rankings.
ablation: Remove fault injection and assume all channels calibrated (recovers raw benchmark); vary tau in {0.6, 0.8, 0.95}; restrict fault catalog to a single layer to measure cross-layer necessity; replace single-site with multi-site injection.
falsification: If injecting faults yields no channel with sens(c) < tau across all 40 applications, the calibration invariant is vacuous for this benchmark; if calibrated and raw rankings are identical with zero score gap, uncalibrated signals are not being exploited and the audit adds no discriminative information.

## Evidence links
[{"evidence_id": "E6", "supports_assertion": "webProgramBench is an execution-based benchmark requiring black-box interaction with a live reference application and a cross-layer protocol verifying interface, service, and persistence behavior."}, {"evidence_id": "E13", "supports_assertion": "The cross-layer protocol jointly verifies interface, service, and persistence behavior to prevent frontend-only mocks from passing, across 40 real-world applications spanning six domains."}, {"evidence_id": "E9", "supports_assertion": "Commit0 provides interactive static-analysis and execution feedback and validates implementations through unit tests, assuming feedback usefulness without calibrating it against injected faults."}, {"evidence_id": "E3", "supports_assertion": "ConvCodeWorld models three feedback types (compilation, execution with varying coverage, verbal) in a reproducible interactive environment, but does not audit whether those feedback signals detect reference faults."}, {"evidence_id": "E2", "supports_assertion": "Commit0 results show interactive feedback helps models pass more unit tests, motivating calibration of which feedback signals actually discriminate failures."}]

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
|---|---|---|
| Dataset | webProgramBench, 40 live apps | Execution-based, cross-layer, reference is mutable |
| Primary metric | Raw-vs-calibrated score gap | Directly quantifies oracle dependence |
| Baseline | Raw webProgramBench protocol | Uncalibrated scoring, the status quo |
| Baseline | Mutation-testing adequacy control | Non-oracle-mutating contrast |
| Baseline | All-channels-calibrated ablation | Removes audit, recovers raw behavior |
| Ablation-of-ours | Single-layer fault catalog | Tests cross-layer necessity |

### Why this setup validates the claim

The claim is that some cross-layer observation channels in webProgramBench are weak oracles, so scoring agents against all channels inflates or distorts apparent reconstruction quality. The raw protocol baseline tests exactly this: if channels are already faithful, calibration should change nothing. The mutation-testing adequacy control tests the specificity of the mechanism—it mutates the implementation to grade tests, not the reference to grade oracles—so a gain that also appears there would indicate a generic testing effect rather than oracle auditing. The all-channels-calibrated ablation isolates the audit itself: removing fault injection must reproduce the raw benchmark, confirming that any gap comes from calibration and not from scoring-code changes. The raw-vs-calibrated gap is the right primary metric because it is the direct observable of the central mechanism; per-channel sensitivity and excluded-channel counts are supporting diagnostics, and rank correlation checks whether the audit reorders agents rather than merely shifting scores. Single-layer catalog restriction tests whether cross-layer fault coverage is necessary for the calibration verdict to be non-vacuous.

### Expected outcome and causal chain

**vs. Raw webProgramBench protocol** — On a case where an agent returns a frontend-only mock that satisfies interface responses but leaves persistence state wrong, the raw protocol produces a passing or near-passing score because it trusts every channel equally, including interface channels that cannot see row deletion or transaction rollback omission. Our method instead injects persistence-layer faults, measures that the interface channel's sensitivity falls below tau, excludes it, and re-scores over calibrated channels only. We expect a noticeable raw-vs-calibrated gap concentrated on tasks whose discriminating signal is persistence or service state, with parity on tasks where interface channels are genuinely calibrated.

**vs. Mutation-testing adequacy control** — On a case where a channel is blind to a service-layer business-rule inversion, a test-suite adequacy procedure mutates the implementation and grades the agent's tests, so it never asks whether the observation channel would have detected the inversion at all. Our method instead mutates the reference itself and records that the channel's sensitivity is low, flagging it uncalibrated before any agent is scored. We expect our audit to expose uncalibrated channels that the adequacy control leaves untouched, producing a gap that the control cannot reproduce, while both agree on channels that are already sensitive.

**vs. All-channels-calibrated ablation** — On the same persistence-fault case, the ablation skips fault injection and assumes every channel is calibrated, so it reproduces the raw protocol's inflated score and its ranking. Our method instead derives calibration labels from measured sensitivity and excludes the blind channel, so the ablation should match raw scores exactly while our method diverges on the affected subset. We expect the ablation to show zero gap by construction and our method to show a gap on the predicted subset, confirming that the effect is produced by the audit rather than by scoring changes.

### What would falsify this idea

If injecting faults yields no channel with sensitivity below tau across all 40 applications, the calibration invariant is vacuous and the audit adds nothing. If calibrated and raw rankings are identical with zero score gap, uncalibrated signals are not being exploited and the central claim is wrong.

## References

1. webProgramBench: Can Coding Agents Reconstruct Live Applications from Scratch via Black-Box Interaction?
