# Shift-Gated Modular Search and Harness Evolution via Certified Interface Contracts

## Motivation

Recent LLM agent frameworks optimize module recombination or harness evolution against observed task performance alone: AgentSquare searches over Planning/Reasoning/Tool/Memory modules using in-distribution benchmarks (E4, E10), MetaAgent designs finite-state-machine multi-agent systems from task descriptions (E3), and RSI-Galaxy evolves Prompt/Plan/Tool/Memory/Compact harnesses per task on large verifiable task galaxies (E6). Structurally, these loops treat performance on the optimization distribution as a sufficient acceptance signal, so a configuration that passes observed tasks can silently violate interface contracts (e.g., a planner emitting tool calls whose argument schema the selected tool module cannot ground, or a memory module returning stale state after a context compaction) once the input distribution shifts. The root cause is that no shared, certified interface contract is checked against held-out distribution-shift probes before a candidate configuration is admitted, leaving optimization unbounded with respect to shift-robust correctness.

## Key Insight

A candidate modular agent configuration is shift-sound exactly when every module boundary satisfies a certified input-output contract on a held-out shift-probe suite, so the contract is an invariant of the interface rather than a property of observed task accuracy and can gate acceptance independently of the optimization objective.

## Method

**What it is.** ShiftGate is an acceptance layer for modular agent search and harness evolution. Its inputs are a candidate configuration (a tuple of Planning, Reasoning, Tool, and Memory modules, or an evolved harness with Prompt/Plan/Tool/Memory/Compact settings), a held-out distribution-shift probe suite, and a per-boundary interface contract; its output is a binary acceptance decision plus a certificate recording which contract obligations passed on which probe families.

**Load-bearing assumption (stated explicitly).** ShiftGate's signal is only as good as the contract's coverage of the failure modes that matter, and the paper's own motivation names failures that are semantic rather than syntactic: a planner emitting tool calls the tool module cannot ground, or a memory module returning stale state after compaction. AgentOccam (E5/E8) shows that the dominant lever on agent reliability is the alignment between observation/action representation and the LLM's pretraining distribution — a property no schema or precondition checker can decide — and AgentPrune (E2/E7) shows that the harmful messages in multi-agent pipelines are redundant or adversarial content whose harm is not detectable by type/schema conformance at a boundary. Structurally, the method's own stated falsifier (compositional shifts outside the probe taxonomy) is the norm rather than the exception: a conjunction over an enumerated family set is sound only relative to that enumeration, so the certificate certifies conformance to the written contract, not to intended interface semantics, and the 'unsound-acceptance rate on held-out compositional shifts' metric is measured against a taxonomy the gate was built on. The 0.95 threshold over 200 probes per family also assumes exchangeability within a family, which templated probes violate, so the gate can reject sound candidates on template artifacts while admitting semantically broken ones. We therefore make contract adequacy an explicit, auditable object rather than an assumption: obligations are derived from observed boundary-trace failure modes, contract coverage is reported as a measured quantity, the probe taxonomy is extended by a held-out compositional generator, a semantic residual check is run on a stratified subsample, and tau is calibrated per family against measured probe correlation.

**How it works.**

```pseudocode
# Inputs:
#   C = candidate config (module tuple / harness settings)
#   P = held-out shift-probe suite, stratified by shift family f in F
#       (schema drift, tool-argument perturbation, context-length shift,
#        stale-memory injection, adversarial message)
#   P_comp = held-out compositional probe generator (held out from contract
#       derivation; generates probes by composing >=2 families in F)
#   K = interface contract: for each boundary b in {Plan->Tool, Plan->Memory,
#       Tool->Memory, Memory->Plan, Reason->Plan}, a set of obligations
#       (type/schema conformance, precondition satisfaction, postcondition
#        preservation, bounded-state invariant)
#   tau = per-family pass threshold (default 0.95), n_probe = 200 per family
#   tau_cal = per-family calibrated threshold (see Step 6)
#
# Step 0: derive obligations from observed boundary-trace failure modes
#   (mined from rejected candidates' witnesses and from adversarial/perturbation
#    traces) instead of hand-writing them; report contract coverage as a
#    measured quantity: coverage = (# failure modes in trace corpus covered by
#    at least one obligation) / (# failure modes in trace corpus)
K = derive_obligations(trace_corpus, K_seed)
coverage = measure_contract_coverage(K, trace_corpus)

# Step 1: compile contract into executable checks
checks = compile_contract(K)          # one checker per (boundary, obligation)

# Step 2: run candidate on probes, capturing boundary traces
for f in F:
    traces[f] = run_with_tracing(C, P[f], n_probe)   # records every boundary I/O
for f_comp in P_comp:
    traces[f_comp] = run_with_tracing(C, f_comp, n_probe)

# Step 3: evaluate obligations per family
for (b, obl) in checks:
    for f in F union P_comp:
        pass_rate[b, obl, f] = mean(check(traces[f][b], obl))

# Step 4: acceptance rule (conjunctive over families, no averaging)
accepted = all(pass_rate[b, obl, f] >= tau for all b, obl, f)
certificate = {accepted, pass_rate table, failing (b, obl, f) witnesses,
               coverage, probe_taxonomy_distance, semantic_residual_rate}

# Step 5: integrate into search / evolution loop
#   AgentSquare: reject recombined module C if not accepted; else score on
#                observed tasks and continue search.
#   RSI-Galaxy:  reject evolved harness C if not accepted; else run the
#                bounded Generate-Analyze-Evolve step and keep traces.

# Step 6: calibrate tau per family against measured probe correlation
#   (replace fixed 0.95/200 with per-family calibrated threshold)
for f in F:
    rho[f] = measured_probe_correlation(P[f])   # e.g. pairwise trace similarity
    tau_cal[f] = calibrate_threshold(rho[f], n_probe, target_false_accept=0.05)

# Step 7: semantic residual check on a small stratified subsample
#   (LLM-judge or execution-based oracle on a stratified subsample, so
#    obligations that are under-specified are caught rather than silently
#    certified)
subsample = stratified_sample(traces, n=50 per family)
semantic_residual_rate = mean(oracle_check(subsample, K))

# Step 8: report gate soundness as a function of probe-taxonomy distance
#   (certificate states its own scope)
for d in taxonomy_distance_bins:
    soundness[d] = unsound_acceptance_rate(traces, d)
```

**Why this design.** We chose a conjunctive per-family acceptance rule over a single averaged shift score because averaging lets a configuration that is sound on three shift families mask a catastrophic contract violation on a fourth, accepting the cost that a single flaky obligation can block an otherwise high-performing candidate; we mitigate this with a 200-probe-per-family sample and a 0.95 threshold rather than a learned score. We chose executable contract checkers over an LLM judge because interface obligations (schema conformance, precondition satisfaction, bounded-state preservation) are decidable properties of boundary traces, accepting the cost that obligations must be written per boundary and cannot capture semantic quality. We chose to gate acceptance rather than to add the shift loss into the search objective because AgentSquare's module evolution and RSI-Galaxy's Generate-Analyze-Evolve loop both optimize observed task performance (E4, E6), and folding a shift term into that objective would let the optimizer trade contract violations against task gains; gating keeps the invariant non-negotiable. This is not a variant of AgentSquare's performance-predictor skip mechanism or of RSI-Galaxy's trace distillation: those rank or internalize candidates by observed success, whereas ShiftGate admits a candidate only if its interface traces satisfy obligations the optimizer never sees. We also chose to record failing witnesses in the certificate rather than only a boolean, accepting extra storage so that rejected candidates can be diagnosed and the probe suite audited. We chose to derive obligations from observed boundary-trace failure modes and to report contract coverage as a measured quantity because the gate's signal is only as good as the contract's coverage of the failure modes that actually matter; we chose to extend the probe taxonomy with a held-out compositional generator and to report soundness as a function of probe-taxonomy distance so that the certificate states its own scope; we chose to add a semantic residual check on a stratified subsample so that obligations that are under-specified are caught rather than silently certified; and we chose to calibrate tau per family against measured probe correlation rather than fixing 0.95/200 because templated probes violate the exchangeability assumption.

**Why it measures what we claim.** The per-family pass rate `pass_rate[b, obl, f]` measures shift-robust interface soundness because, under the assumption that the shift families in P are representative of the deployment distribution shifts the agent will face, a contract obligation holding on probes of family f implies it holds on deployment inputs from that family; this assumption fails when deployment shifts are compositional or outside the probe taxonomy (e.g., a tool schema change combined with a context-length shift), in which case the pass rate reflects soundness only on the enumerated families and can overstate robustness. The conjunctive acceptance rule measures the motivation-level invariant that no boundary is unsound under any covered shift because, under the assumption that each obligation checker is a faithful encoding of the contract, a conjunction over families is true exactly when every boundary satisfies every obligation on every family; this assumption fails when an obligation is under-specified (e.g., a postcondition that omits a state field), in which case acceptance reflects conformance to the written contract rather than to the intended interface semantics. The failing-witness record measures diagnosability of rejection because, under the assumption that traces are captured faithfully at each boundary, the witness localizes the violation to a specific (boundary, obligation, family); this assumption fails when a violation originates in an upstream module and only manifests downstream, in which case the witness reflects the manifestation site rather than the root cause. The threshold `tau` measures the tolerated probe-level violation rate because, under the assumption that probe outcomes are exchangeable within a family, the empirical pass rate estimates the deployment pass probability; this assumption fails when probes are correlated (e.g., templated probes sharing a prefix), in which case the pass rate reflects performance on the probe template rather than on the shift family. Contract coverage measures the fraction of observed boundary-trace failure modes covered by at least one obligation because, under the assumption that the trace corpus is representative of the failure modes the deployment will face, coverage estimates the contract's adequacy; this assumption fails when the trace corpus is drawn only from in-distribution candidates, in which case coverage reflects conformance to the observed failure-mode distribution rather than to deployment failure modes. The semantic residual rate measures the fraction of stratified-subsample traces that satisfy the written checkers but fail the oracle because, under the assumption that the oracle is a faithful judge of intended interface semantics, the residual rate estimates the checker's false-acceptance rate; this assumption fails when the oracle itself is noisy, in which case the residual rate reflects oracle error rather than checker under-specification. The probe-taxonomy distance soundness curve measures how the gate's soundness degrades as probes move away from the enumerated families because, under the assumption that the distance metric orders probes by their divergence from the contract's derivation distribution, the curve estimates the gate's scope; this assumption fails when the distance metric is mis-specified, in which case the curve reflects the metric rather than the gate's true scope.

## Contribution

(1) ShiftGate, an acceptance mechanism that compiles per-boundary interface contracts into executable checkers and gates modular agent search and harness evolution on a conjunctive per-shift-family pass rule over a held-out probe suite. (2) A design principle that shift-robustness must be enforced as a non-negotiable interface invariant checked outside the optimization objective, rather than as a term in the search or evolution reward, because observed-performance optimizers can otherwise trade contract violations against task gains. (3) A stratified distribution-shift probe suite with per-boundary contract obligations and failing-witness certificates for Planning/Reasoning/Tool/Memory and harness-module boundaries.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | Shift-probe suite stratified by five shift families | Tests per-family contract soundness, not averaged robustness |
| Dataset | Held-out compositional probe generator (>=2 families composed) | Tests soundness as a function of probe-taxonomy distance |
| Dataset | Real shift data (WebArena/WebVoyager-style held-out tasks) | Calibrates probe pass rate against deployment pass probability |
| Primary metric | Unsound-acceptance rate on held-out compositional shifts | Directly detects the predicted masking failure |
| Secondary metric | Contract coverage (fraction of trace failure modes covered) | Makes contract adequacy a measured quantity |
| Secondary metric | Semantic residual rate on stratified subsample (n=50/family) | Estimates checker false-acceptance rate |
| Secondary metric | Probe-taxonomy distance soundness curve | Reports gate soundness as a function of taxonomy distance |
| Baseline | AgentSquare search without ShiftGate | Tests whether gating removes unsound acceptances |
| Baseline | RSI-Galaxy harness evolution without ShiftGate | Tests whether gating survives harness evolution |
| Baseline | Averaged shift-score gate | Tests whether conjunction beats averaging |
| Ablation-of-ours | ShiftGate with single averaged score | Isolates the value of per-family conjunction |
| Ablation-of-ours | ShiftGate with hand-written obligations (no derivation) | Isolates the value of obligation derivation |
| Ablation-of-ours | ShiftGate with fixed tau=0.95/200 (no calibration) | Isolates the value of per-family tau calibration |
| Ablation-of-ours | ShiftGate without semantic residual check | Isolates the value of the semantic residual check |

### Why this setup validates the claim

The central claim is that a conjunctive, per-family interface gate removes candidates that optimize observed task performance while violating boundary contracts under distribution shift, and that averaging lets such candidates through. The unsound-acceptance rate on held-out compositional shifts is the right primary metric because it is exactly the quantity the method claims to reduce: a candidate accepted while violating an obligation on a shift family it will face. AgentSquare-without-gate and RSI-Galaxy-without-gate test whether search and evolution loops, left ungated, systematically admit such candidates; the averaged-score baseline tests whether the failure is caused by averaging rather than by the absence of any gate; the ablation isolates conjunction as the operative mechanism. The contract-coverage, semantic-residual, and taxonomy-distance metrics make the load-bearing assumption auditable rather than assumed: coverage measures whether the written obligations cover the failure modes that matter, the semantic residual rate measures whether the decidable checkers are faithful to intended interface semantics, and the distance curve measures whether the gate's soundness holds outside the enumerated families. The real-shift calibration experiment estimates deployment pass probability from probe pass rates and reports the gap as a function of probe count and family coverage, directly testing the probe-representativeness assumption. If the method's causal story is right, the reduction must appear specifically on compositional and single-family-worst-case probes, not uniformly across all probes, and the calibration gap must shrink as probe count and family coverage increase.

### Expected outcome and causal chain

**vs. AgentSquare search without ShiftGate** — On a case where module recombination yields a Memory module whose schema drifts under stale-memory injection, the baseline accepts the candidate because its performance predictor ranks by observed task success and never inspects boundary traces, so the violation surfaces only in deployment. Our method instead rejects at the Memory->Plan boundary because the compiled postcondition checker fails on the stale-memory family, and the certificate records the failing witness. We expect a marked drop in unsound acceptances concentrated on the stale-memory and schema-drift families, with near-parity on the observed-task distribution.

**vs. RSI-Galaxy harness evolution without ShiftGate** — On a case where the Generate-Analyze-Evolve loop evolves a Compact setting that truncates context, the baseline keeps the harness because AutomationBench gains dominate and the context-length shift is never probed, so the boundary invariant silently breaks. Our method instead gates the evolved harness on the context-length family and rejects it before the loop retains its traces, preserving the invariant. We expect the gap to appear on context-length and compositional probes while both methods remain close on AutomationBench and MCPMark Verified.

**vs. Averaged shift-score gate** — On a case where a candidate is sound on three shift families and catastrophically violates a Tool->Memory precondition on the fourth, the averaged gate admits it because the three high pass rates mask the single failure. Our method instead applies the conjunction over families and rejects, so the catastrophic violation is never accepted. We expect unsound acceptances to concentrate on the worst-family and compositional subsets, with the averaged gate showing a visible residual rate that conjunction eliminates.

**vs. ShiftGate with hand-written obligations (no derivation)** — On a case where a failure mode (e.g., a planner emitting a tool call whose argument schema the selected tool module cannot ground) was not anticipated by hand-written obligations, the hand-written variant's coverage is lower and the candidate is accepted. Our method derives obligations from observed boundary-trace failure modes and reports coverage as a measured quantity, so the unanticipated failure mode is covered and the candidate is rejected. We expect the derived-obligation variant to show higher coverage and lower unsound-acceptance rate on the failure modes mined from the trace corpus.

**vs. ShiftGate with fixed tau=0.95/200 (no calibration)** — On a case where templated probes share a prefix and are correlated within a family, the fixed-threshold variant rejects sound candidates on template artifacts while admitting semantically broken ones. Our method calibrates tau per family against measured probe correlation, so the threshold reflects the effective sample size rather than the nominal probe count. We expect the calibrated variant to reduce both false rejections of sound candidates and false acceptances of unsound candidates on correlated probe families.

**vs. ShiftGate without semantic residual check** — On a case where an obligation is under-specified (e.g., a postcondition that omits a state field), the decidable checkers pass while the intended interface semantics are violated. Our method runs an LLM-judge or execution-based oracle on a stratified subsample (n=50 per family) and reports the semantic residual rate, so the under-specified obligation is caught rather than silently certified. We expect the semantic-residual variant to show a lower unsound-acceptance rate on the under-specified-obligation subset, with the residual rate reported as a measured quantity.

### What would falsify this idea

If the reduction in unsound acceptances were uniform across all probe families rather than concentrated on the compositional and worst-family subsets where the predicted masking failure occurs, or if the averaged-score ablation matched the conjunctive gate, then the central claim that per-family conjunction is the operative mechanism would be wrong. Additionally, if the contract-coverage, semantic-residual, and taxonomy-distance measurements showed that the gate's soundness does not degrade with probe-taxonomy distance or that the calibration gap does not shrink with probe count and family coverage, then the load-bearing assumption that probe pass rates are predictive of deployment-time shift soundness would be false.

## References

1. RSI-Galaxy: Evolve, Scale and Internalize Harness for General Agents
