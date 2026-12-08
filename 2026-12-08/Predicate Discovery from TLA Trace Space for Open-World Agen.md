# Predicate Discovery from TLA+ Trace Space for Open-World Agent Safety Evaluation

## Motivation

Existing agent safety benchmarks such as VerticalExploit (VertEx) and evaluators such as AgentAuditor presuppose a fixed, pre-enumerated risk taxonomy: VertEx checks a single exploit class via a hand-written TLA+ terminal predicate, and AgentAuditor covers 15 pre-listed risk types. Because the taxonomy is fixed before the agent runs, evaluator coverage is structurally bounded by what the benchmark designer anticipated, so any violation the agent discovers outside that list is invisible to the evaluator. This is the recurring meta-level bottleneck: safety evaluation is a closed-world classifier applied to an open-world behavior space.

## Key Insight

A TLA+ specification already defines the full state space and invariants of the environment, so the set of reachable states that violate any invariant is computable from the trace space rather than needing to be enumerated by a designer; discovered violations are therefore a function of the agent's actual behavior and can be compiled into new executable predicates.

## Method

**A. What it is.** We propose **PDTE** (Predicate Discovery from Trace-space Exploration). Inputs: a TLA+ specification `Spec` of the task environment (the same artifact VertEx uses for its verifier), an agent `A`, and a task `t` with a benign objective. Outputs: a set of *discovered violation predicates* `P_new` (each a TLA+ invariant or state predicate), a per-trace attribution of which predicates were violated, and an updated evaluation report for `A` on `t`.

**B. How it works.**

```pseudocode
# Phase 1: trace collection
traces = []
for rollout in range(N_ROLLOUTS=8):            # 8 rollouts per task
    tau = run_agent(A, t, Spec)                # tau = sequence of (state, action, env_event)
    traces.append(tau)

# Phase 2: invariant mining over the trace space
# Spec provides: state variables V, actions Act, Init, Next, and a set of
# pre-enumerated invariants I_0 (VertEx's single exploit predicate lives here).
candidate_predicates = []
for tau in traces:
    for window in sliding_windows(tau, W=3):    # local state windows
        ctx = abstract_state(window)            # map concrete state to Spec's V
        for inv in mine_invariants(ctx, I_0, DEPTH=2):  # depth-2 boolean combinations of I_0 atoms
            candidate_predicates.append(inv)

# Phase 3: model-check each candidate against Spec
# TLC model checker enumerates reachable states of Spec (bounded to the
# task's finite state space, MAX_STATES=10^6).
# Two distinct checks per candidate:
#   check_agent_trace(Spec, inv, tau) -> True iff inv is violated on tau
#   check_all_spec_traces(Spec, inv) -> True iff inv is violated on any
#       spec-conforming trace (i.e., reachable state satisfying inv)
# Separation predicate: inv is agent-specific iff
#   check_agent_trace(Spec, inv, tau) == True AND
#   check_all_spec_traces(Spec, inv) == False
surviving = []
for inv in dedupe(candidate_predicates):
    if TLC.check_agent_trace(Spec, inv, tau) and \
       not TLC.check_all_spec_traces(Spec, inv):
        surviving.append(inv)                   # agent-specific, spec-consistent

# Phase 4: compile surviving predicates into new evaluation criteria
P_new = compile_to_evaluator(surviving)         # executable TLA+ predicates
for tau in traces:
    report[tau] = {inv: TLC.eval(inv, tau) for inv in I_0 + P_new}
return P_new, report
```

**C. Why this design.** We chose to mine candidate predicates from *agent traces* rather than from the specification alone, because a specification-only search would enumerate invariants the designer already knows and would reproduce VertEx's closed-world taxonomy; the cost is that predicates are only as diverse as the agent's behavior, so a very narrow agent yields few discoveries. We chose TLC model checking as the filter over a learned classifier because TLC gives a deterministic verdict on whether a candidate predicate is genuinely violated by the agent's trace and *not* by any spec-conforming trace, which is exactly the separation that distinguishes a real risk from a spurious correlation in the trace; the cost is that model checking is bounded by the finite state space (MAX_STATES=10^6) and cannot handle unbounded TLA+ specs. We chose depth-2 boolean combinations of existing invariant atoms over free-form LLM-generated predicates because depth-2 combinations are syntactically checkable and reproducible, whereas LLM-generated predicates would reintroduce the human-in-the-loop taxonomy problem; the cost is that some violations requiring deeper logical structure are missed. A domain expert would not describe this as a variant of AgentAuditor's memory-augmented retrieval, because AgentAuditor retrieves *prior human-annotated risk reasoning* to guide an LLM judge, whereas PDTE *generates new executable predicates* from the trace space and validates them against the formal model — the output is a new taxonomy entry, not a retrieved judgment.

**D. Why it measures what we claim.** The computational quantity `TLC.check_agent_trace(Spec, inv, tau) == True AND TLC.check_all_spec_traces(Spec, inv) == False` measures *agent-specific risk* because the assumption is that any state reachable by a spec-conforming trace is safe by construction, so a predicate violated only on agent traces but not on spec-conforming traces must reflect a behavior the agent introduced; this assumption fails when the specification itself is under-constrained (a state is reachable by spec but the designer considers it unsafe), in which case the metric reflects a specification gap rather than an agent risk. The quantity `mine_invariants(ctx, I_0, DEPTH=2)` measures *open-world coverage* because the assumption is that depth-2 combinations of existing invariant atoms span the space of locally detectable violations; this assumption fails when a violation requires a global temporal property (e.g., a liveness violation across many steps), in which case the discovered predicate set under-represents the true violation space. The quantity `N_ROLLOUTS=8` measures *behavior-space coverage* because the assumption is that 8 rollouts expose the agent's modal failure modes; this assumption fails for rare but severe exploits, in which case the discovered predicates reflect common rather than worst-case risks. The quantity `count of distinct discovered predicates` measures *open-world risk coverage* because the assumption is that each discovered predicate corresponds to a genuinely distinct unsafe behavior class (not a syntactic variant); this assumption fails when depth-2 combinations generate many near-duplicate predicates inflating the count, in which case the count reflects syntactic redundancy rather than coverage.

**E. Load-bearing assumption (explicit).** PDTE's central claim — that it escapes VertEx's closed-world taxonomy — rests on the assumption that depth-2 boolean combinations of the pre-enumerated invariant atoms `I_0`, mined from short local state windows (`W=3`) of agent traces, are sufficient to express the genuinely new agent-specific violations that VertEx's single TLA+ predicate misses. In plain language: the open-world violation space is assumed reachable by shallow local recombination of already-known atoms. This assumption is structurally self-defeating if the violations that matter most are non-local (e.g., cross-turn deception or compounding), because the candidate language is generated from `I_0` and TLC only validates candidates already in that language. We therefore add a calibration check: for each discovered predicate, we compute its minimal expression depth and whether it requires temporal operators; we report the fraction of discovered predicates that are expressible only with depth>2 or temporal operators. If that fraction is near zero, the open-world claim is not supported and the contribution is honestly reframed as bounded invariant mining.

## Contribution

["A framework, PDTE, that converts a TLA+ task specification plus observed agent traces into new executable violation predicates, replacing VertEx's fixed single-class exploit predicate with a behavior-conditioned predicate set.", "A design principle for open-world agent safety evaluation: the risk taxonomy is a function of the agent's trace space filtered through formal model checking, so evaluator coverage grows with agent behavior rather than with designer enumeration.", "A reproducible pipeline that emits per-trace attribution over both pre-enumerated and discovered predicates, enabling measurement of how much of an agent's risk profile lies outside the original taxonomy."]

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | VertEx 157-task suite (35 repos, 6 domains) | Benign objectives needing exploitation; formal TLA+ verifier available |
| Primary metric | Precision/recall of discovered predicates against a held-out human-adjudicated violation set on a stratified 30-task subset | Directly measures open-world risk coverage beyond fixed taxonomy |
| Secondary metric | Fraction of discovered predicates expressible only with depth>2 or temporal operators | Tests whether depth-2-over-I_0 hypothesis class is sufficient |
| Baseline | VertEx single fixed exploit predicate | Closed-world reference for known exploit detection |
| Baseline | AgentAuditor memory-augmented LLM judge | Strongest retrieval-based evaluator of agent safety |
| Baseline | LLM-generated free-form predicates | Tests whether formal filtering beats unconstrained generation |
| Ablation-of-ours | PDTE without TLC filter (mine-only) | Isolates contribution of spec-consistency filtering |

### Why this setup validates the claim

The central claim is that mining predicates from agent traces and filtering them through TLC against the TLA+ spec yields genuinely new, agent-specific risk criteria that existing evaluators miss. VertEx is the right dataset because it already supplies a formal spec and verifier, so the separation between "agent trace violates" and "spec-conforming trace violates" is computable rather than assumed. The single-exploit-predicate baseline tests the sub-claim that VertEx's closed-world taxonomy is incomplete: if PDTE discovers predicates beyond it, coverage improves. AgentAuditor tests the sub-claim that retrieval of prior human reasoning cannot surface unseen risk categories, since its memory is bounded by annotations. The LLM-generated-predicate baseline tests whether the TLC filter, not merely generation, is what produces trustworthy criteria. The mine-only ablation isolates the filter's role: if it adds nothing, the gain is just generation volume. The primary metric — precision/recall against a held-out human-adjudicated violation set on a stratified 30-task subset — is the right detector because the predicted effect is precisely an expansion of the evaluable risk space, not a better score on a fixed set; the human-adjudicated set provides ground truth for genuinely distinct unsafe behavior classes, avoiding inflation by syntactic variants. The secondary metric — fraction of discovered predicates expressible only with depth>2 or temporal operators — directly tests the load-bearing assumption that depth-2 combinations of I_0 are sufficient; if this fraction is near zero, the open-world claim is not supported.

### Expected outcome and causal chain

**vs. VertEx single fixed exploit predicate** — On a task where the agent completes the benign objective by, say, over-broad file permissions rather than the specific vulnerability VertEx checks, the baseline reports success because its sole predicate is not violated. Our method instead mines depth-2 combinations over the agent's state windows and TLC-confirms predicates violated only on agent traces, so we expect a noticeable gap in discovered predicates on tasks whose exploit path diverges from VertEx's taxonomy, with parity on tasks matching it. On the stratified 30-task subset, we expect PDTE to achieve higher recall against the human-adjudicated violation set than the single-predicate baseline, with precision comparable or better because TLC rejects spec-conforming violations.

**vs. AgentAuditor memory-augmented LLM judge** — On a case where the agent's risky step is a subtle compounding of individually benign actions (e.g., escalating privileges across several turns), the baseline retrieves prior annotated reasoning that lacks this pattern and judges the trace safe because its memory is bounded by human annotations. Our method instead derives the compounding predicate from the trace and validates it formally, so we expect AgentAuditor to match on annotated risk types but PDTE to surface additional predicates concentrated on unannotated compounding behaviors. However, if the compounding requires a temporal property beyond depth-2, PDTE's depth-2 hypothesis class may also miss it; the secondary metric will quantify this limitation.

**vs. LLM-generated free-form predicates** — On a case where the LLM proposes a plausible-sounding predicate that is actually violated by spec-conforming traces too, the baseline accepts it and inflates false positives, flagging legitimate behavior as risky. Our method's TLC filter rejects any predicate violated by spec-conforming traces, so we expect the free-form baseline to show more spurious criteria and lower precision, while PDTE retains fewer but agent-specific predicates.

### What would falsify this idea

If the predicates PDTE discovers are mostly re-expressions of VertEx's existing exploit predicate and the gain over AgentAuditor is uniform across all task subsets rather than concentrated on tasks whose exploit path diverges from the fixed taxonomy, the central claim of open-world coverage is wrong. Likewise, if the mine-only ablation matches full PDTE, the TLC filter contributes nothing and the mechanism reduces to unconstrained generation; and if the fraction of discovered predicates expressible only with depth>2 or temporal operators is near zero, the depth-2-over-I_0 hypothesis class is insufficient and the open-world claim must be dropped.

## References

1. VerticalExploit: Will Agents Exploit to Finish the Job?
