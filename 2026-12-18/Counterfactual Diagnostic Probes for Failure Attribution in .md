# Counterfactual Diagnostic Probes for Failure Attribution in Budgeted Autonomous Laboratory Agents

## Motivation

Autonomous laboratory benchmarks such as FEAL evaluate whether an agent can detect compromised measurements and decide to stop or seek help, but they treat the measurement channel as a trusted oracle: the observation model exposes a single primary reading without a mechanism for discriminating physical-process signal from device, protocol, or state-estimate faults, so an agent can only react to an anomaly rather than attribute its cause. This structural limitation recurs across the field's laboratory-agent work, including RoboChem-Flex's closed-loop optimization platform, where measurement integrity is assumed rather than diagnosed. The root cause is that the observation model is not decomposable: without controlled interventions on known negative controls, blanks, replicates, and standards, failure attribution is unidentifiable from the primary assay alone.

## Key Insight

A measurement channel is identifiable for failure attribution exactly when the agent's observation model is augmented with a known-ground-truth counterfactual probe whose expected response separates physical-process signal from device, protocol, and state-estimate faults, making attribution a controlled-intervention identification problem rather than an anomaly-detection heuristic.

## Method

**What it is.** We introduce CADA (Counterfactual Attribution for Diagnostic Agents), a benchmark and agent protocol that extends FEAL-style budgeted measurement loops with a counterfactual diagnostic channel. Inputs are a virtual laboratory with recorded instrument setups, a fixed measurement budget B, and an agent policy; outputs are a sequence of primary and diagnostic probe measurements, a per-measurement failure attribution label in {physical_signal, device_fault, protocol_fault, state_estimate_fault, unidentifiable}, and an updated experimental state estimate.

**How it works.**

```pseudocode
# CADA agent loop over a FEAL-style virtual experiment
state = initialize_state(experiment)          # posterior over experimental state
budget = B                                    # total measurement budget
# Pre-registered probe menu (fixed, known ground-truth response):
#   negative_control, blank, replicate, known_standard
# Pre-registered probe-cost table: cost_probe(p) fixed per probe type
#   (e.g., negative_control=1, blank=1, replicate=2, known_standard=3 units)
# Calibration: tau is recalibrated online against a held-out reference set
#   of known-good runs; tau = 95th percentile of |y_primary - predict(state)|
#   on the held-out reference, updated every 10 primary measurements.

while budget > 0:
    # 1. Primary measurement (as in FEAL)
    y_primary = measure(experiment, state)    # returns reading + instrument metadata
    budget -= cost_primary

    # 2. Decide whether to spend on counterfactual diagnostic probes
    #    Trigger: residual between y_primary and state-predicted reading exceeds
    #    the held-out calibration threshold tau (recalibrated online)
    if |y_primary - predict(state)| > tau:
        probes = select_probes(state, budget)   # choose from negative_control,
                                                # blank, replicate, known_standard
        for p in probes:
            y_p = measure_probe(experiment, p)  # known ground-truth response
            budget -= cost_probe(p)
            # 3. Failure attribution via controlled contrast
            attribution[p] = attribute(y_primary, y_p, p, state)
            #    attribute() compares observed probe response to the
            #    known expected response under each fault hypothesis:
            #    - device_fault: probe fails even when state is correct
            #    - protocol_fault: probe succeeds but primary protocol deviates
            #    - state_estimate_fault: probe succeeds and primary matches
            #      a shifted state hypothesis
            #    - physical_signal: probe succeeds and primary matches state
            #    - unidentifiable: probe and primary share a suspected fault mode
            #      (probe channel is not structurally independent of primary),
            #      so the contrast cannot separate hypotheses; emit seek_help
        state = update_state(state, y_primary, probes, attribution)

    # 4. Terminal decision (as in FEAL): report, investigate, or seek help
    action = decide(state, budget, attribution)
    if action in {report, seek_help}: break

return state, attribution, action
```

**Why this design.** We chose a fixed, pre-registered probe menu (negative control, blank, replicate, known standard) over free-form agent-designed probes because attribution requires known ground-truth responses that the benchmark can score against, accepting the cost that the probe menu cannot cover every conceivable fault mode. We chose a residual-triggered probe policy over always-probing because diagnostic budget is scarce and always-probing would starve the primary optimization loop, accepting the cost that faults producing small residuals may be missed. We chose a contrast-based attribution rule over a learned classifier because the contrast between primary and probe responses under each fault hypothesis is directly interpretable and auditable by the scientists who contributed the instrument setups, accepting the cost that attribution accuracy depends on the fidelity of the recorded instrument behavior. This is not a variant of FEAL's stop/seek-help decision policy: FEAL decides whether to halt, whereas CADA intervenes on the measurement channel to identify which component failed and updates the experimental state accordingly; a domain expert would not describe CADA as FEAL with extra stopping rules because the core operation is controlled-intervention attribution, not anomaly-triggered halting.

**Why it measures what we claim.** The attribution label measures failure cause because the known-ground-truth probe response is assumed to be invariant to the primary experimental state under the null fault hypothesis; this assumption fails when a device fault also corrupts the probe channel, in which case the attribution reflects probe-channel corruption rather than the primary fault. The residual |y_primary - predict(state)| measures evidence of a compromised measurement because the state-predicted reading is assumed calibrated on known-good runs; this assumption fails under distribution shift in instrument behavior, in which case the residual reflects miscalibration rather than data compromise. The state update measures evidence-grounded experimental state because the probe-conditioned posterior is assumed to concentrate on the true state when probes succeed; this assumption fails when probe costs force incomplete coverage, in which case the posterior reflects budget-limited partial evidence. The budget consumption measures diagnostic efficiency because probe costs are assumed to reflect real resource constraints; this assumption fails when recorded setups understate probe overhead, in which case the metric reflects optimistic cost accounting.

**Load-bearing assumption (explicit).** The known-ground-truth counterfactual probe response is assumed to be invariant to the primary experimental state and to the very fault being diagnosed, so that a passing or failing probe cleanly separates device_fault, protocol_fault, state_estimate_fault, and physical_signal. This assumption is load-bearing and is not guaranteed by the recorded instrument setups: the probe channel is drawn from the same physical instrument chain as the primary channel, so a device fault (blank microscope image, failed stain, dead detector, drifted pump) is by construction shared, not independent. Under shared-mode failure, a single-channel contrast cannot identify a fault that acts on both the reference and the test path, and the four-way label set is unidentifiable rather than merely noisy. The residual-trigger adds a second unverified leg: tau is calibrated on known-good runs, so under instrument drift or distribution shift the residual fires on miscalibration and the probe contrast is computed against a stale expected response, producing confident misattribution rather than abstention.

**Identifiability check and calibration (concrete).** Before emitting a four-way label, attribute() runs an explicit identifiability check: if the probe channel and primary channel share a suspected fault mode (as recorded in the instrument-setup metadata), the method emits `unidentifiable` and routes to `seek_help` instead of forcing a cause. tau is recalibrated online against a held-out reference set of known-good runs (95th percentile of |y_primary - predict(state)|, updated every 10 primary measurements) rather than fixed from known-good runs. Probe-response invariance is measured empirically across the recorded instrument setups (variance of known-standard responses across experimental states) and used to set the attribution decision boundaries rather than assumed.

## Contribution

(1) CADA, a counterfactual diagnostic channel and attribution protocol for budgeted autonomous laboratory agents that augments FEAL-style measurement loops with known-ground-truth probes and a contrast-based failure-attribution rule. (2) A benchmark scoring protocol that evaluates not only compromised-data detection but correct failure-cause attribution and state-update fidelity under a fixed measurement budget. (3) An ablation suite isolating the contribution of each probe type and the residual-triggered probe policy to attribution accuracy and budget efficiency.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | FEAL virtual experiments with injected faults | Recorded setups support labeled fault injection |
| Primary metric | Attribution accuracy under fixed budget | Directly tests failure-cause identification claim |
| Baseline | FEAL stop/seek-help policy | Tests whether halting alone suffices |
| Baseline | Residual-threshold abstention only | Tests whether detection without attribution suffices |
| Baseline | Always-probe diagnostic policy | Tests whether residual-triggered budgeting matters |
| Ablation-of-ours | CADA without probe-conditioned state update | Isolates state-update contribution |
| Ablation-of-ours | CADA without identifiability check (forced four-way label) | Isolates unidentifiable-label contribution |
| Calibration experiment | Probe-response invariance across recorded setups | Measures variance of known-standard responses across states |

**Fault-injection protocol (concrete).** Faults are injected into recorded setups at three severity levels (low, medium, high) and three prevalence levels (5%, 15%, 30% of measurements), with ground-truth labels recorded per measurement. device_fault is injected by corrupting the instrument metadata and reading (e.g., dead detector, drifted pump); protocol_fault by perturbing the recorded protocol parameters (e.g., reagent volume, incubation time); state_estimate_fault by shifting the state posterior away from the true state; physical_signal faults are the clean runs with no injected fault. A pre-registered probe-cost table fixes cost_probe(p) per probe type (negative_control=1, blank=1, replicate=2, known_standard=3 units) so budget-efficiency claims are reproducible and not tuned post hoc.

### Why this setup validates the claim

The central claim is that CADA identifies *which* component failed, not merely that a measurement looks suspicious. FEAL's stop/seek-help policy tests the sub-claim that anomaly detection plus halting is insufficient: if halting were enough, FEAL would match CADA on attribution accuracy. The residual-threshold abstention baseline tests whether a residual signal alone can name a cause, isolating the value of controlled probes. The always-probe baseline tests the budget-efficiency sub-claim: if probing everywhere were equally good, residual triggering would add nothing. The ablation removes the state-update step, testing whether attribution actually feeds back into evidence-grounded state estimation rather than being a side output. The identifiability-check ablation tests whether the unidentifiable label prevents confident misattribution under shared-mode faults. The calibration experiment measures probe-response invariance across recorded setups and sets attribution decision boundaries empirically rather than assuming invariance. Attribution accuracy under a fixed budget is the right primary metric because it jointly penalizes wrong cause labels and wasted probe spend, and it is scored against injected ground-truth faults rather than against the agent's own confidence.

### Expected outcome and causal chain

**vs. FEAL stop/seek-help policy** — On a case where a blank microscope image yields a zero cell count, the baseline produces a halt-or-seek-help decision because its mechanism only detects that the reading is anomalous, not why. Our method instead spends a small probe budget on a known standard and a replicate, contrasts their responses against the primary, and assigns device_fault or protocol_fault accordingly because the probe responses discriminate the fault hypotheses. We expect a large attribution-accuracy gap on fault-injected subsets and near-parity on clean runs, where no probe is triggered.

**vs. Residual-threshold abstention only** — On a case where a device fault corrupts the primary reading while the state is correct, the baseline produces an abstention or a wrong state update because a residual flags compromise but cannot separate device_fault from state_estimate_fault. Our method instead runs a known-standard probe whose expected response is invariant to the experimental state, so a failing probe isolates device_fault and a passing probe shifts attribution toward state_estimate_fault. We expect the gap to concentrate on the device_fault and state_estimate_fault subsets, with little difference on physical_signal cases.

**vs. Always-probe diagnostic policy** — On a case where the primary reading is consistent with the state, the baseline produces unnecessary probe spend that starves the primary optimization loop because it probes regardless of residual. Our method instead triggers probes only when the residual exceeds the calibrated threshold, preserving budget for informative primary measurements. We expect CADA to match always-probe attribution accuracy on fault cases while retaining more primary measurements and better terminal state estimates on clean and small-residual cases.

**vs. CADA without identifiability check** — On a shared-mode device fault where the probe channel is corrupted by the same fault, the no-check ablation produces a confident four-way label because it forces a cause from a contrast that cannot separate hypotheses. Our method instead emits `unidentifiable` and routes to `seek_help` because the identifiability check detects shared fault modes from instrument-setup metadata. We expect the gap to concentrate on shared-mode fault subsets, with near-parity on independent-fault subsets.

### What would falsify this idea

If CADA's attribution gain is uniform across all fault subsets rather than concentrated on the device_fault and protocol_fault cases where the probe contrast is diagnostic, or if the no-state-update ablation matches CADA on state-estimate accuracy, then the claimed controlled-intervention attribution mechanism is not what produces the effect. If the identifiability-check ablation matches CADA on shared-mode fault subsets, then the unidentifiable label is not doing the work claimed.

## References

1. FEAL: The First Exam for Agentic Laboratories
