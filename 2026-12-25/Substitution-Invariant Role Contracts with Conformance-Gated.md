# Substitution-Invariant Role Contracts with Conformance-Gated Organizational Scheduling

## Motivation

Across the multi-agent literature, organizational structure is either fixed at design time or mutated without any check that coordination semantics survive the mutation: Agent-Oriented Planning and MetaAgent commit role boundaries and sub-task allocation before deployment, while AgentNet's decentralized graph and Organizational AGI's self-evolving organization change who holds a role without establishing that the role's input-output semantics persist across agent replacement. The root cause is structural rather than incidental — roles are represented as free-text prompts or static role labels attached to a specific agent instance, so there is no artifact that is independent of the holder and therefore nothing that a substitution or self-evolution step could be checked against before the scheduler commits the new mapping.

## Key Insight

A role's semantic boundary is invariant under agent substitution iff it is represented as a declarative input-output contract with an executable conformance suite, so that substitution or self-evolution becomes a schedulable event gated by a behavioral equivalence check on the contract rather than an unchecked rebinding of a role label to a new agent instance.

## Method

## (A) What it is

**RIC-Sched** (Role-Identity Contract with Conformance-Gated Scheduling) is a layer that sits between an organization's role table and its scheduler. Its inputs are (i) a set of organizational roles, each paired with a declarative input-output contract and a conformance suite, (ii) a proposed mapping from roles to agent instances, and (iii) shared-memory records produced by prior role executions. Its outputs are a commit-or-reject decision on the proposed mapping, plus a signed conformance receipt stored in shared memory that the scheduler uses as the precondition for activating the new mapping.

**Load-bearing assumption (stated explicitly).** The gate certifies conformance to the *written* contract, not full behavioral equivalence. We assume that the designer-written obligations and prohibitions in `contract[r]`, exercised by the 64-probe frozen suite, are a complete and representative specification of the role's coordination-relevant semantics, so that passing the predicate suite is equivalent to preserving the role's behavior under substitution. This assumption is known to be falsifiable: an implicit ordering dependency on a shared-memory key is by definition absent from `contract[r].obligations`, so the per-obligation minimum cannot fire on it, and a frozen probe reservoir is a stale-distribution sample against a self-evolving organization. We therefore make the assumption measurable rather than silent, via the held-out calibration set and the undeclared-obligation ledger described in Phase 3 and Phase 5.

## (B) How it works

```pseudocode
# ---------- Phase 1: contract authoring (once per role, at org design time) ----------
for each role r in organization.roles:
    contract[r] = {
        input_schema:  typed schema over shared-memory keys + task fields,
        output_schema: typed schema over shared-memory keys + task fields,
        obligations:   list of (precondition, postcondition) pairs over the schemas,
        prohibitions:  list of shared-memory keys the role must NOT write,
        side_effect_budget: max writes to shared memory per episode
    }
    suite[r] = conformance_suite(contract[r])   # see Phase 2 construction

# ---------- Phase 2: conformance suite construction ----------
# Each test is a (probe_input, expected_output_predicate) pair.
# Probes are drawn from a frozen reservoir of past shared-memory states that
# satisfied contract[r].input_schema (N_probe = 64 per role, stratified by
# obligation so every (pre,post) pair is exercised by >= 4 probes).
# expected_output_predicate is a *predicate*, not a reference string:
#   - schema conformance on output_schema
#   - every obligation postcondition holds on the produced shared-memory delta
#   - no prohibited key is written
#   - side_effect_budget not exceeded
# Predicates are written by the org designer; no LLM judge is used.
# Reservoir refresh: the reservoir is re-drawn from the most recent 64 live
# shared-memory states satisfying input_schema whenever the live input
# distribution drifts (measured as the fraction of live inputs failing
# input_schema > 0.10 over a 100-episode window); the previous reservoir is
# retained as a held-out calibration set (see Phase 5).

# ---------- Phase 3: substitution / self-evolution gate ----------
def evaluate_substitution(role r, candidate_agent a, incumbent_agent a0):
    results = []
    for probe, predicate in suite[r]:
        # run candidate in an ISOLATED shared-memory fork so a failing
        # candidate cannot corrupt the live organization
        delta = a.run_isolated(probe, contract[r].input_schema)
        results.append(predicate(delta))
    pass_rate = mean(results)
    # per-obligation breakdown, not just aggregate
    obligation_rates = {o: mean(results_for(o)) for o in contract[r].obligations}
    verdict = (
        pass_rate >= tau_agg            # tau_agg = 0.95
        and min(obligation_rates) >= tau_obl   # tau_obl = 0.90
    )
    # Undeclared-obligation ledger: run the incumbent on the same probes in a
    # second isolated fork and record any shared-memory key written by the
    # incumbent but not named in contract[r] (keys, write counts, and write
    # ordering). These are logged as candidate undeclared obligations; they do
    # NOT change the verdict, but they are reported as the measured
    # specification-completeness gap.
    incumbent_delta = a0.run_isolated(probe, contract[r].input_schema)
    undeclared = keys(incumbent_delta) - keys(contract[r].output_schema) - contract[r].prohibitions
    return verdict, pass_rate, obligation_rates, undeclared

# ---------- Phase 4: scheduler commit rule ----------
def schedule(mapping_proposal):
    for (r, a) in mapping_proposal.changes:
        verdict, p, per_o, undeclared = evaluate_substitution(r, a, organization.holder(r))
        if not verdict:
            # REJECT: keep previous holder, emit receipt with failing probes
            shared_memory.write_receipt(r, a, verdict=False, pass_rate=p,
                                        failing=[o for o in per_o if per_o[o] < tau_obl],
                                        undeclared=undeclared)
            continue
        # COMMIT: bind role to agent, record contract hash + suite hash
        shared_memory.write_receipt(r, a, verdict=True, pass_rate=p,
                                    contract_hash=hash(contract[r]),
                                    suite_hash=hash(suite[r]),
                                    undeclared=undeclared)
        organization.bind(r, a)
    # receipts are preconditions in the org's shared memory; a role whose
    # latest receipt is verdict=False is marked DORMANT and not scheduled

# ---------- Phase 5: calibration of the gate against held-out labels ----------
# A held-out set of 200 substitution events (100 obligation-violating, 100
# clean) is labeled by two human annotators (Cohen's kappa >= 0.80) as
# "semantic regression" or "no regression". The gate's verdict is compared
# against these labels to report false-acceptance rate (gate admits a
# labeled regression) and false-rejection rate (gate rejects a labeled clean
# swap). The undeclared-obligation ledger from Phase 3 is reported alongside
# as the measured gap between written obligations and observed behavior.
```

The critical structural move is that the contract and suite are keyed by **role identity**, not by agent instance: `contract[r]` and `suite[r]` are immutable once authored, so an agent swap, a self-evolution proposal, or a decentralized re-routing event all reduce to the same gate in Phase 3. The scheduler in Phase 4 never inspects the agent's prompt or weights — it inspects the receipt — so the organizational work levels, shared memory, and safety controls of Organizational AGI are preserved unchanged; RIC-Sched only adds a precondition to the bind operation.

## (C) Why this design

We chose an **immutable, role-keyed contract with an executable predicate suite** over the alternative of letting each agent carry its own self-description and matching descriptions at schedule time (the pattern used by Agent-Oriented Planning's meta-agent and by retrieval-style role assignment): a self-description is a claim by the candidate, whereas a predicate suite is an obligation the candidate must discharge, and only the latter can detect a substitution that preserves vocabulary but breaks semantics. We chose **isolated shared-memory forks for conformance probes** over running candidates against the live organization because a failing candidate that writes to shared memory before rejection would violate the safety-controls assumption the organization depends on, accepting the cost that each substitution consumes `N_probe` extra episodes of compute. We chose **per-obligation minimum pass rate in addition to aggregate pass rate** over an aggregate-only threshold because an agent can score 0.95 overall while systematically failing one obligation, and the organizational invariant we care about is conjunction over obligations, not average behavior; the cost is that the gate is stricter and will reject some agents that a softer gate would admit. We chose **deterministic predicates over LLM-judge scoring** because the claim being made is behavioral equivalence on a declared surface, and a judge reintroduces the very semantic drift the contract is meant to eliminate. We chose to **log undeclared incumbent writes rather than silently ignore them** because the gate's own stated failure mode is an unwritten convention, and a ledger makes that failure mode observable without changing the commit rule. None of this is a variant of AgentNet's decentralized routing or of MetaAgent's finite-state-machine construction: those methods decide *who* holds a role or *how* agents connect, whereas RIC-Sched leaves the routing topology and the FSM untouched and adds a checkable equivalence relation on the role boundary itself, which is a property neither method represents or tests.

## (D) Why it measures what we claim

`pass_rate` and `min(obligation_rates)` are the computational quantities that operationalize the motivation-level concept of **role-identity invariance under substitution**. `pass_rate` measures substitution-invariant role semantics because we assume that the frozen probe reservoir is a representative sample of the input distribution the role actually faces in deployment, so a candidate's behavior on probes is exchangeable with its behavior on live inputs; this assumption fails when the organization encounters a task distribution shift not represented in the reservoir, in which case `pass_rate` reflects performance on a stale distribution rather than current substitution invariance. `min(obligation_rates)` measures **conjunctive preservation of every declared role boundary** because we assume the obligations enumerated in `contract[r]` are a complete specification of the role's coordination-relevant behavior, so satisfying all of them is equivalent to preserving the role; this assumption fails when a candidate satisfies every written obligation but breaks an unwritten coordination convention (for example, an implicit ordering dependency on a shared-memory key), in which case the metric reflects conformance to the written contract only and not full semantic invariance. The receipt's `contract_hash` and `suite_hash` measure **auditability of the commitment** because we assume hashes are collision-resistant and receipts are append-only in shared memory, so a later mismatch proves the mapping was committed against a different contract; this assumption fails under a shared-memory write that is not integrity-protected, in which case the receipt reflects a recordable but not tamper-evident commitment. The `undeclared` ledger and the held-out calibration set measure **the size of the specification-completeness gap** because we assume the 200 human-labeled substitution events are representative of the substitution events the organization will face, so the false-acceptance rate on the held-out set estimates the rate at which the gate admits a semantic regression; this assumption fails when the held-out events are drawn from a different role or task mix than deployment, in which case the reported false-acceptance rate reflects the calibration sample rather than the deployed gate.

## Contribution

['RIC-Sched, a substitution-invariant role contract layer that represents each organizational role as an immutable declarative input-output contract plus an executable conformance predicate suite, and gates organizational scheduler commits on a per-obligation conformance verdict rather than on agent self-description.', 'A design principle for self-evolving organizations: role boundaries should be keyed by role identity and verified by behavioral predicates on isolated shared-memory forks, so that agent substitution and self-evolution become auditable, rejectable events rather than silent rebindings.', 'An open conformance-suite construction procedure (stratified probe reservoir, obligation-covering probe assignment, deterministic output predicates) and a receipt schema for shared memory that records contract and suite hashes alongside per-obligation pass rates.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
|---|---|---|
| Dataset | Role-substitution traces from Organizational AGI, plus a reproducible synthetic organizational simulator (10 roles, 50+ scripted substitution events, 3 candidate types: clean, obligation-violating, budget-violating) | Persistent orgs with shared memory and role swaps; the simulator makes the substrate reproducible |
| Primary metric | Post-substitution role-invariant task success | Directly measures the claimed invariance |
| Secondary metrics | False-acceptance rate and false-rejection rate on a held-out set of 200 human-labeled substitution events (2 annotators, Cohen's kappa >= 0.80); undeclared-obligation count from the Phase 3 ledger | Measures the specification-completeness gap and deployability of the gate |
| Baseline | Agent-Oriented Planning meta-agent matching | Tests self-description-based assignment |
| Baseline | AgentNet decentralized dynamic routing | Tests topology-level coordination without contracts |
| Baseline | MetaAgent FSM construction | Tests structural control without boundary checks |
| Ablation-of-ours | Aggregate-only gate, no per-obligation minimum | Isolates the conjunctive-obligation claim |
| Ablation-of-ours | Frozen probe reservoir, no drift-triggered refresh | Isolates the stationarity assumption |
| Mediation analysis | Decompose post-substitution success into (i) candidate raw capability (measured on a capability-only probe set), (ii) gate admission decision, (iii) obligation-violation type | Shows the treatment effect is concentrated in the gate-admission channel |
| Compute budget | N_probe = 64 isolated forks per substitution; 50 substitutions x 64 probes x 2 (candidate + incumbent) = 6,400 isolated episodes per run; 5 seeds | Makes the 3-6 month timeline and compute cost explicit |

### Why this setup validates the claim

The central claim is that a role-keyed, predicate-based conformance gate preserves role semantics across substitution events where description-matching and topology-level methods do not. The Organizational AGI trace setting is the right substrate because it is the only one that supplies an explicit role table, append-only shared memory, and repeated agent swaps over long horizons — exactly the conditions under which role-identity invariance is at stake. The synthetic simulator supplies the same structure with scripted, reproducible substitution events so the result does not depend on one trace. Each baseline isolates one sub-claim: AOP's meta-agent tests whether matching a candidate's self-description is sufficient, AgentNet tests whether decentralized re-routing substitutes for a boundary check, and MetaAgent tests whether a controlling FSM substitutes for one. The aggregate-only ablation is the decisive one: if aggregate-only gating matches our per-obligation gate, then the conjunctive-preservation argument is doing no work and the design's extra strictness is unjustified. The frozen-reservoir ablation tests the stationarity assumption directly. The held-out calibration set and the undeclared-obligation ledger make the specification-completeness gap measurable rather than assumed: false-acceptance rate on human-labeled events is the direct estimate of how often the gate admits a semantic regression, and the mediation analysis shows whether the gain is attributable to the gate-admission channel rather than to candidate capability selection. Post-substitution success is the right primary metric because it is the only quantity that reflects the role boundary holding after a swap rather than the candidate's raw capability.

### Expected outcome and causal chain

**vs. Agent-Oriented Planning meta-agent matching** — On a case where a substitute agent describes its capabilities in the same vocabulary as the incumbent but silently drops one obligation — for example, it writes the shared-memory key the role must not touch — the meta-agent matches descriptions and admits it, because a self-description is a claim rather than a discharged obligation. Our method instead runs the frozen probe suite in an isolated fork and rejects on the per-obligation minimum, because the prohibition is a predicate the candidate must satisfy, not a sentence it must utter. We expect a clear success gap concentrated on substitution events that violate a single obligation, with near-parity on clean swaps.

**vs. AgentNet decentralized dynamic routing** — On a case where agents re-route a task to a peer that is locally competent but has never held this role, AgentNet's dynamically evolving graph admits the transfer because connectivity adaptation is its only admission criterion and no role boundary is represented. Our method instead leaves the routing topology untouched and gates the bind on a receipt, because the role's contract and suite are keyed by role identity rather than by agent instance. We expect AgentNet to degrade specifically on cross-role handoffs where an implicit ordering dependency on a shared-memory key is broken, while our method holds those handoffs at parity with no-swap episodes. We also expect the undeclared-obligation ledger to show that such implicit dependencies are absent from `contract[r].obligations`, which is the measured specification-completeness gap.

**vs. MetaAgent FSM construction** — On a case where the finite state machine's transitions are satisfied but the substituted agent exceeds the role's side-effect budget by writing extra shared-memory keys, the FSM admits the transition because it controls actions and state transitions, not the size or target of the shared-memory delta. Our method instead evaluates the delta against the contract's prohibitions and budget in an isolated fork before committing, because the conformance suite is defined over the produced shared-memory delta rather than over the action sequence. We expect the gap to appear only on budget- and prohibition-violating substitutions, with the two methods agreeing on structurally clean ones.

**Mediation and calibration expectations** — We expect the mediation analysis to show that the treatment effect on post-substitution success is concentrated in the gate-admission channel (ii), with little effect through candidate raw capability (i), and that the effect is largest for obligation-violation type (iii) = prohibition or budget. We expect the held-out calibration set to report a false-acceptance rate attributable to unwritten conventions that is non-zero and is reported alongside the undeclared-obligation count, and a false-rejection rate that is small on clean swaps.

### What would falsify this idea

If the gain over the meta-agent and routing baselines is uniform across all substitution subsets rather than concentrated on obligation-violating and budget-violating swaps, the mechanism is not the conformance gate and the central claim is wrong. Equally, if the aggregate-only ablation matches the per-obligation gate on post-substitution success, then conjunctive obligation preservation is not the operative property; and if the held-out false-acceptance rate is high while the undeclared-obligation ledger is empty, the specification-completeness gap is not being measured as claimed.

## References

1. Organizational AGI: From Autonomous Agents to Self-Evolving Organizations
