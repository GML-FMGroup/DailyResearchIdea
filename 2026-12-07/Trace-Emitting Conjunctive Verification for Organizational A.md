# Trace-Emitting Conjunctive Verification for Organizational Agent Benchmarks

## Motivation

Across agent benchmarks, the verifier is designed as a terminal discriminator: ORGWorld's programmatic check emits only a binary solved/not-solved signal, and ST-WebAgentBench's CuP similarly credits only completions that respect policies, so no ground-truth observation/action trace with per-obligation attribution is recoverable for fine-tuning or process-level diagnosis. The structural root cause is that the conjunctive outcome predicate is treated as the entire evaluation contract, making the verifier a pass/fail oracle rather than an instrument that observes how obligations, systems, and colleague interactions were discharged. This residual gap recurs across benchmark trees (ORGWorld, ST-WebAgentBench, WorkArena++), where trace generation is either absent or decoupled from the outcome verifier.

## Key Insight

A conjunctive outcome predicate is itself a composition of per-obligation, per-system, and per-interaction sub-predicates, so instrumenting each sub-predicate's evaluation as a labeled event yields a process-level trace that is causally tied to the same outcome the benchmark already scores, without requiring any auxiliary labeling model.

## Method

**What it is.** We introduce TRACE-ORG (Trace-Recording Attribution for Conjunctive Evaluation in ORGWorld), a verifier wrapper that consumes the existing ORGWorld environment (nine business systems, handbook, 15 colleagues, 9-hour workday) and the agent's action stream, and emits both the original conjunctive solved/not-solved verdict and a structured trace: a sequence of `(step_index, timestamp, action, system, obligation_id, colleague_id, sub_predicate_result, attribution_label, ambiguity_flag, transient_flag)` records, where `attribution_label ∈ {obligation_progress, predicate_visible_progress, obligation_completion, transient_completion, prohibited_action, temporal_violation, colleague_dependency_wait, idle}`.

**Load-bearing assumption (stated explicitly).** The method assumes that each obligation's completion predicate `π_k`, when evaluated on intermediate environment states, yields a per-step, per-obligation attribution that is causally faithful to the terminal conjunctive verdict — i.e., that the executable sub-predicates are decomposable, monotone, and observable enough at intermediate states to serve as a sufficient statistic for obligation-relevance without any auxiliary labeling model. This assumption is not taken for granted: it is audited per predicate (Phase 0 below), and where it fails the trace records the weaker, auditable label `predicate_visible_progress` rather than `obligation_progress`, and `transient_completion` rather than `obligation_completion`.

**How it works.**

```pseudocode
INPUT: env (ORGWorld instance), action_stream A = [a_1..a_T],
       obligation set O = {o_1..o_K}, prohibited-action set P,
       temporal constraints T, colleague roster C
OUTPUT: verdict v ∈ {solved, unsolved}, trace τ = [(record_i)],
        predicate audit table Π

# Phase 0: predicate audit (static, run once per ORGWorld version)
Π = {}
for each obligation o_k in O:
    Π[o_k] = (has_partial_eval_api: bool,      # π_k callable on intermediate state
              monotone: bool,                  # false->true never regresses
              side_effect_complete: bool,      # all obligation-relevant effects encoded in π_k
              colleague_gate_observable: bool) # gate state readable at message time
# Report fraction of obligations with all four flags true; the rest are explicit
# failure cases and receive the weaker labels below.

# Phase 1: static binding
for each obligation o_k in O:
    bind o_k -> (required_systems S_k, required_colleague_interactions C_k,
                 completion_predicate π_k, deadline d_k)
for each p in P: bind p -> (action_signature σ_p, system scope)

# Phase 2: online trace emission (per step, no lookahead)
τ = []
for t = 1..T:
    a_t = A[t]
    # 2a. attribute action to obligation(s) via precondition matching
    cands = { o_k : a_t targets a system in S_k AND
                     preconditions of π_k partially satisfied at t-1 }
    ambiguity_flag = (|cands| > 1)
    if |cands| == 0:
        label = idle  # or prohibited if σ_p matches
    elif |cands| == 1:
        label = obligation_progress if Π[o_k].side_effect_complete
                else predicate_visible_progress
    else:
        # deterministic tie-break: earliest deadline d_k, then lowest k
        # set-valued attribution emitted with ambiguity_flag=True
        label = obligation_progress on argmin_k (d_k, k)
    # 2b. evaluate sub-predicates incrementally
    for o_k in cands:
        if Π[o_k].has_partial_eval_api:
            r_k = π_k.evaluate_partial(env.state_after(a_t))
            if r_k transitions false->true:
                label = obligation_completion if Π[o_k].monotone
                        else transient_completion
    # 2c. prohibited-action and temporal checks (independent predicates)
    if any(σ_p matches a_t for p in P): label = prohibited_action
    if any(t > d_k and not π_k.done): label = temporal_violation
    # 2d. colleague-dependency detection
    if a_t is a message to colleague c in C and c's subtask gate not yet released:
        label = colleague_dependency_wait if Π[o_k].colleague_gate_observable
                else predicate_visible_progress
    τ.append(record(t, a_t, system(a_t), obligation_id, colleague_id, r_k,
                    label, ambiguity_flag, transient_flag=False))

# Phase 3: terminal reconciliation pass (guarantees trace consistent with verdict)
for record in τ where label in {obligation_completion, transient_completion}:
    if not π_k(final_state):
        record.label = transient_completion
        record.transient_flag = True

# Phase 4: conjunctive verdict (unchanged from ORGWorld contract)
v = solved iff (all π_k true at T) AND (no prohibited_action in τ)
              AND (no temporal_violation in τ)

# Phase 5: trace-derived supervision export
emit τ with per-step attribution labels; export (state_t, a_t, label) tuples
     for fine-tuning, and per-obligation completion timelines for diagnosis
```

Hyperparameters: tie-break uses a fixed lexicographic `(deadline, obligation_id)` order (no learned weights); partial-predicate evaluation uses the same `π_k` predicates as the ORGWorld conjunctive check, called on intermediate states rather than only terminal state; the Phase 0 audit is run once per ORGWorld version and its results are reported as a table of per-predicate flags.

**Why this design.** We chose to *instrument the existing sub-predicates* rather than train a separate trace-labeling model because the ORGWorld verifier already contains the ground-truth `π_k`, `P`, and `T` as executable code, so attribution can be read off predicate evaluation rather than inferred — accepting the cost that attribution is only as fine-grained as the predicates expose. We chose a *deterministic lexicographic tie-break* (deadline, then obligation id) over a learned or probabilistic attribution head because the conjunctive outcome predicate is a composition of independent sub-predicates, and a deterministic order preserves reproducibility of the trace across runs, accepting the cost that ambiguous multi-obligation actions are attributed to one obligation rather than distributed (mitigated by the explicit `ambiguity_flag`). We chose to keep the *outcome verdict byte-identical* to ORGWorld's rather than redefine scoring, so that trace emission is a strict superset of evaluation and existing leaderboard numbers remain comparable, accepting the cost that trace quality is not itself part of the score. This design is not a variant of WorkArena++'s trace-generation mechanism: WorkArena++ generates traces by *replaying a known solution policy*, whereas TRACE-ORG derives traces from *verifier predicate evaluation on arbitrary agent behavior*, including failing runs — a structural difference because the trace is a byproduct of the same check that produces the verdict, not a separate artifact from an oracle policy.

**Why it measures what we claim.** The per-step `attribution_label` measures *which obligation an action served* because each label is assigned by matching the action against the executable precondition of the obligation's completion predicate `π_k`; this assumption (that predicate preconditions are a sufficient statistic for obligation-relevance) fails when an action advances an obligation through an indirect side-effect not encoded in `π_k`, in which case the label reflects predicate-visible progress rather than true causal contribution — which is why the Phase 0 audit marks such predicates `side_effect_complete=False` and the trace emits `predicate_visible_progress` instead of `obligation_progress`. The `obligation_completion` transition event measures *obligation discharge* because it is the exact false-to-true transition of the same `π_k` used in the conjunctive verdict; this assumption (that partial evaluation on intermediate states is monotone) fails when a predicate can regress, in which case the trace records a completion that the terminal check may later invalidate — which is why the Phase 3 reconciliation pass downgrades any regressed completion to `transient_completion` with `transient_flag=True`. The `colleague_dependency_wait` label measures *interaction necessity* because it fires only when a colleague gate is unreleased at message time; this assumption (that the gate state is observable) fails when colleague behavior is stochastic, in which case the label reflects gate-state visibility rather than genuine dependency — which is why the Phase 0 audit records `colleague_gate_observable` per obligation and the trace falls back to `predicate_visible_progress` when it is false.

**Inheritance and change.** Retained from ORGWorld: the conjunctive outcome contract, the nine-system / 15-colleague environment, and the `π_k`/`P`/`T` predicate set. Changed: the verifier is wrapped to emit per-step records and export trace-derived supervision, converting it from a pure discriminator into a generator; a Phase 0 predicate audit and a Phase 3 terminal reconciliation pass make the load-bearing assumption explicit and auditable, and set-valued attribution with an `ambiguity_flag` replaces forced single-winner attribution on multi-obligation steps.

## Contribution

['A trace-emitting verifier wrapper (TRACE-ORG) that instruments the existing conjunctive sub-predicates of ORGWorld to emit structured per-step records with obligation, system, colleague, and attribution labels, while leaving the solved/not-solved verdict identical to the original benchmark.', "A design principle: process-level supervision for organizational agent benchmarks can be recovered from the verifier's own sub-predicate evaluation rather than from a separate oracle policy, making traces available for failing runs as well as successful ones.", 'A trace-derived supervision export format (state, action, attribution label) and per-obligation completion timelines usable for fine-tuning and diagnosis of multi-step procedures.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | ORGWorld 56 company environments | Native conjunctive contract with executable sub-predicates |
| Primary metric | Per-obligation attribution accuracy vs. hand-audited traces | Directly measures the trace's claimed content |
| Baseline | ORGWorld verifier (outcome-only) | Tests whether traces add diagnostic signal beyond verdict |
| Baseline | WorkArena++ replay-derived traces | Tests arbitrary-behavior traces vs. oracle-policy traces |
| Baseline | LLM-as-judge trace labeler | Tests predicate-read attribution vs. inferred attribution |
| Ablation-of-ours | TRACE-ORG without partial-predicate evaluation | Isolates the source of per-step attribution |

### Why this setup validates the claim

The central claim is that a verifier wrapper reading off the same executable `π_k`, `P`, and `T` predicates that produce the conjunctive verdict can emit per-step attribution that is both faithful to the verdict and more informative than the verdict alone. The outcome-only ORGWorld verifier tests the informativeness sub-claim: it produces the same solved/unsolved bit but no per-step signal, so any diagnostic advantage we observe must come from trace emission rather than from a different scoring rule. The WorkArena++-style replay baseline tests the arbitrary-behavior sub-claim: if replay-derived traces match ours on failing runs, then deriving traces from an oracle policy is sufficient and our predicate-evaluation mechanism is unnecessary; if they diverge precisely on failing runs, the structural distinction is doing real work. The LLM-as-judge baseline tests the read-off-vs-infer sub-claim: if an inferred labeler matches predicate-read labels at lower cost, the design rationale collapses. The no-partial-evaluation ablation isolates whether intermediate-state predicate calls, rather than terminal-only checks, are what produce per-step attribution. Per-obligation attribution accuracy against hand-audited traces is the right metric because it is the exact quantity the method claims to produce; a metric like task success would be blind to trace quality by construction, since the verdict is held byte-identical.

### Expected outcome and causal chain

**vs. ORGWorld verifier (outcome-only)** — On a workday where a frontier agent solves 69.6% of the time but fails the remaining runs, the outcome-only verifier returns a single unsolved bit with no indication of which of the nine obligations stalled, because its mechanism collapses all `π_k` into one terminal conjunction. Our method instead emits per-obligation completion timelines from the same predicates evaluated at intermediate states, so a failing run exposes which obligation never transitioned false-to-true. We expect parity on the solved/unsolved verdict (by construction) but a large diagnostic gap on failing runs: near-complete obligation-level localization from our traces versus none from the baseline.

**vs. WorkArena++ replay-derived traces** — On a case where the agent takes an unproductive detour, e.g. repeatedly messaging a colleague whose gate is unreleased, the replay baseline produces no trace at all for that run because it generates traces only by replaying a known solution policy and has no oracle path through a failing trajectory. Our method instead labels each such step `colleague_dependency_wait` directly from the observed gate state. We expect near-parity on successful runs where a solution policy exists, but a pronounced gap concentrated on failing and off-policy runs, which is exactly where diagnosis matters.

**vs. LLM-as-judge trace labeler** — On a case where an action touches a system shared by two obligations, the LLM-judge baseline produces unstable, run-to-run-varying attributions because its mechanism infers relevance from surface action text rather than executing `π_k` preconditions. Our method instead applies the deterministic lexicographic `(deadline, obligation_id)` tie-break against the executable predicates, yielding identical labels across reruns. We expect a noticeable gap on multi-obligation and prohibited-action steps, with parity on unambiguous single-obligation steps.

### What would falsify this idea

If per-obligation attribution accuracy is uniform across unambiguous, multi-obligation, and failing-run subsets rather than concentrated where predicate-visible progress is well-defined and replay traces are absent, then the claimed advantage of predicate-read attribution over inference and replay is not what produces the signal. Equivalently, if the LLM-judge and replay baselines match our traces on failing runs, the structural distinction from WorkArena++ is empty.

## References

1. ORGWorld: Benchmarking AI Agents as Collaborative Coworkers in Realistic Company Environments
2. WorkArena++: Towards Compositional Planning and Reasoning-based Common Knowledge Work Tasks
3. ST-WebAgentBench: A Benchmark for Evaluating Safety and Trustworthiness in Web Agents
