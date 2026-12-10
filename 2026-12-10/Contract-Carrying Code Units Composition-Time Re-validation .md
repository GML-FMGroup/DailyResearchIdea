# Contract-Carrying Code Units: Composition-Time Re-validation of Agent-Generated Sub-Code

## Motivation

Agent-generated workflows across Commit0 (library APIs assembled from many generated components) and ComfyBench (workflows assembled from generated nodes) are built by embedding generated sub-code units into a larger enclosing program, yet every existing benchmark validates a unit only in isolation — Commit0 runs unit tests per API component and ComfyBench resolves nodes per task — so the field implicitly assumes a unit's execution semantics are preserved when it is embedded elsewhere. The structural root cause is that generated code carries no machine-checkable description of what it guarantees to its caller and what it requires of its environment, so the interpreter at a composition boundary has nothing to compare against and silently accepts contract violations that only surface as downstream failures. Coding2Anything explicitly flags that requirement preservation across revisions is unexamined, confirming this compositionality gap recurs across the whole paradigm rather than being one benchmark's local defect.

## Key Insight

If every generated code unit is emitted together with an explicit, executable pre/post-condition contract over its inputs and outputs, then composition-time checking reduces to a decidable implication query between the enclosing workflow's obligations and the sub-unit's guarantees, making semantic preservation at composition boundaries a discharged proof obligation rather than an unchecked assumption.

## Method

**What it is.** C4 (Contract-Carrying Code Units) is a generation-plus-verification protocol in which an agent, when producing any sub-code unit, also emits a machine-checkable execution contract `(Pre, Post, Eff)` describing what the unit requires of its inputs, what it guarantees about its outputs, and which side effects it performs. At composition time the interpreter discharges an implication obligation between the enclosing workflow's contract and the sub-unit's contract before executing the composed program.

**Contract fragment (decidable).** Contracts are written in a fixed DSL over named I/O ports whose terms are linear integer arithmetic (LIA) constraints plus uninterpreted function symbols for opaque library calls, with no quantifiers and no real-valued arithmetic. Implication queries `implies(A, B)` are decided by Z3 (SMT-LIB LIA + UIF), which returns `unsat` for `A ∧ ¬B` (pass), `sat` with a model (fail, witness = model), or `unknown` on timeout (budget 5 s per query). The `Eff` component is a finite set of effect labels drawn from a fixed vocabulary (e.g., `{writes_global, opens_file, network, mutates_arg_i}`); `disjoint(Eff_u, EffReq_p)` is a set-intersection check, not an SMT query. In v1 we keep `Eff` as this label-set check; richer effect predicates are future work.

**How it works.**

```pseudocode
# Phase 1: contract-carrying generation (per sub-unit u)
agent.generate(task_spec) -> (code_u, contract_u)
contract_u = (Pre_u, Post_u, Eff_u)   # LIA+UIF predicates over named I/O ports; Eff_u a label set
# every predicate is a total function returning {pass, fail, unknown}

# Phase 2: contract self-validation (isolated, before any composition)
for each input in sample_inputs(task_spec, n=32):
    assert Pre_u(input) implies Post_u(run(code_u, input))     # unit-level soundness
if any check returns fail: reject u, re-prompt agent with counterexample

# Phase 2b: contract tightness check (mutation-based, per unit u)
#   (i)  over-specification probe: sample inputs that satisfy Pre_u; run code_u;
#        if >0 inputs are rejected by code_u (raise / return error), Pre_u is too strong
#   (ii) under-specification probe: sample inputs that violate Pre_u but are accepted
#        by code_u (no error); if >0 such inputs exist, Pre_u is too weak
#   (iii) postcondition probe: for inputs satisfying Pre_u, check Post_u on outputs;
#        if Post_u holds on all sampled outputs but is implied by `true` (i.e., Z3
#        proves `true => Post_u`), Post_u is vacuous and flagged
# contracts flagged by (i)-(iii) are re-prompted once; if still flagged, u is
# marked `contract_unreliable` and excluded from the headline R (reported separately)

# Phase 3: composition-time re-validation (the core step)
def compose(workflow W, sub-unit u at port p):
    # enclosing obligations at p, derived from W's contract and neighbors
    (Req_p, Guar_p, EffReq_p) = W.obligations_at(p)
    # three decidable implication queries, each returns {pass, fail, unknown}
    q1 = implies(Req_p, Pre_u)        # caller guarantees what u requires
    q2 = implies(Post_u, Guar_p)      # u guarantees what caller needs
    q3 = disjoint(Eff_u, EffReq_p)    # u's effects do not violate env
    if q1==pass and q2==pass and q3==pass:
        execute(u)                     # contract discharged
    elif any == fail:
        # Phase 3b: confirm the failure by executing the composed program on the
        # witness input from the failing query and checking that Guar_p is violated
        witness = model_from_failing_query(q1|q2|q3)
        if run(W, witness) violates Guar_p:
            reject with the failing predicate + witness input   # contract-confirmed
        else:
            record as contract-only rejection (over-specification suspected)
    else:  # unknown branch
        discharge by bounded symbolic execution (depth=64) of code_u
        on the witness input from the implication query
        if still unknown: reject and record as unverifiable boundary
```

The workflow contract `W.obligations_at(p)` is itself built bottom-up: leaves are the unit contracts, and each composition node's contract is the weakest precondition of its children's contracts, computed once and cached.

**Load-bearing assumption (stated explicitly).** C4 assumes that agent-emitted contracts `(Pre_u, Post_u, Eff_u)` are faithful to the actual execution semantics of `code_u` — i.e., that an implication failure between an enclosing obligation and a sub-unit contract corresponds to a real semantic break at that boundary, not to contract over-specification (Pre_u stricter than the true precondition) or under-specification (Post_u weaker than the true postcondition). Phase 2 checks soundness in isolation but not tightness; Phase 2b (mutation probes) and Phase 3b (witness-confirmed rejection) are the two mechanisms that make this assumption accountable rather than trusted. Rejections are reported in two buckets: `R_confirmed` (Phase 3b demonstrated a real `Guar_p` violation on the witness) and `R_contract_only` (implication failed but the composed program did not violate `Guar_p` on the witness). The headline metric is `R_confirmed`; `R_contract_only` is reported as the over-specification rate.

**Why this design.** We chose *agent-emitted contracts validated by implication queries* over *re-running the enclosing workflow's end-to-end tests after composition* because end-to-end tests only reveal that some boundary broke, not which contract was violated, and they cannot attribute failure to a specific sub-unit; we accept the cost that the agent must emit predicates, which adds generation burden and can itself be wrong. We chose *three-valued logic (pass/fail/unknown) with a bounded symbolic-execution fallback* over a single boolean check because implication between predicates over integer-valued I/O with uninterpreted functions is decidable in the LIA+UIF fragment but Z3 can still time out, and collapsing `unknown` to `pass` would silently reintroduce exactly the unchecked assumption we target; we accept the cost of a symbolic-execution budget (depth 64) that may reject some genuinely correct compositions. We chose *weakest-precondition propagation of contracts up the workflow DAG* over checking each unit only against its immediate neighbors because a violation can be masked by a permissive intermediate unit; we accept the cost of recomputing obligations whenever a workflow node is edited. A domain expert would not describe C4 as a variant of Agent-as-a-Judge or of ComfyAgent: those evaluate or generate at the task level, whereas C4's load-bearing operation is a decidable implication between two *contracts*, a quantity neither system represents at all.

**Why it measures what we claim.** The composition-rejection rate `R_confirmed = (# compositions where a failing q1/q2/q3 was confirmed by Phase 3b to violate Guar_p on the witness) / (# compositions attempted)` measures *compositionality violation* because we assume that a witness-confirmed `Guar_p` violation is a real semantic break at that boundary; this assumption fails when the witness input is outside the workflow's actual input distribution, in which case `R_confirmed` reflects *witness-distribution mismatch* rather than a violation the workflow would ever encounter. The companion quantity `R_contract_only` measures *contract over-specification* because we assume a failing implication whose witness does not violate `Guar_p` indicates the agent's `Pre_u`/`Post_u` is stricter/weaker than the unit's true semantics; this fails when the witness is simply too weak to trigger the break, in which case `R_contract_only` reflects *witness weakness* rather than over-specification. The `unknown`-branch resolution rate measures *verifiability* because we assume bounded symbolic execution to depth 64 is complete for the LIA+UIF fragment used; this fails when a contract involves unbounded loops, in which case the rate reflects *fragment coverage* rather than true verifiability. The per-boundary attribution accuracy measures *localization* because we assume the failing implication query names the actual broken boundary; this fails when a violation is caused by two units jointly, in which case attribution reflects the *first* failing query rather than the only one.

## Contribution

['A contract-carrying code-unit protocol (C4) that augments agent code generation with executable pre/post/effect contracts and replaces the implicit compositionality assumption with three decidable implication queries at each embedding boundary.', 'A weakest-precondition propagation scheme that lifts unit-level contracts into workflow-level obligations, enabling boundary-localized rejection of agent-generated compositions rather than end-to-end test failure.', 'A composition-boundary benchmark harness derived from Commit0-style API assembly and ComfyBench-style node workflows, annotated with per-boundary contracts so that compositionality violations are measurable independently of task success.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Commit0 library-generation tasks with interactive unit tests | Multi-stage, dependency-rich composition stresses boundary contracts |
| Primary metric | `R_confirmed` (witness-confirmed composition-rejection rate) with per-boundary attribution accuracy | Directly measures claimed boundary-violation detection and localization |
| Secondary metric | `R_contract_only` (over-specification rate) and Phase 2b contract-tightness flag rate | Decomposes R into genuine violations versus agent over-specification |
| Baseline | End-to-end test re-run after composition | Tests whether post-hoc testing suffices without contract queries |
| Baseline | Agent-as-a-Judge intermediate feedback | Tests whether agentic evaluation localizes boundary breaks |
| Baseline | ComfyAgent workflow generation | Tests whether workflow-level generation without contracts catches breaks |
| Baseline | Automatic precondition inference from unit tests (Daikon-style invariant detection on the 32 sample inputs) | Tests whether inferred contracts substitute for agent-emitted ones |
| Ablation-of-ours | C4 with unknown collapsed to pass | Isolates value of three-valued logic and symbolic fallback |
| Ablation-of-ours | C4 without Phase 2b tightness check and without Phase 3b witness confirmation | Isolates value of contract grounding |

### Why this setup validates the claim

Commit0 is the right testbed because its libraries require composing many sub-units under long-form specifications and multi-stage feedback, so boundary-level contract violations are frequent and consequential. The primary metric, `R_confirmed` with per-boundary attribution, is the only quantity that directly operationalizes the central claim: that decidable implication between agent-emitted contracts detects and localizes compositionality violations better than mechanisms that only observe end-to-end outcomes, while `R_contract_only` makes the over-specification failure mode visible as a separate quantity rather than silently inflating the headline. End-to-end test re-run tests the sub-claim that post-hoc testing reveals *that* something broke but not *which* boundary; if C4's attribution accuracy exceeds it, the localization claim holds. Agent-as-a-Judge tests the sub-claim that task-level intermediate feedback cannot substitute for contract-level implication queries, since it lacks any representation of Pre/Post/Eff. ComfyAgent tests the sub-claim that workflow-level generation without contracts cannot catch masked violations propagating through permissive intermediates. The Daikon-style precondition-inference baseline tests whether agent-emitted contracts are necessary at all: if inferred contracts match C4's `R_confirmed` and attribution accuracy, the agent-emission step is not load-bearing. The unknown-collapsed ablation isolates the value of three-valued logic plus bounded symbolic execution: if its rejection rate drops sharply and its attribution accuracy degrades, the unknown-handling design is load-bearing rather than decorative. The no-grounding ablation isolates Phase 2b and Phase 3b: if its `R_confirmed` is inflated by contract-only rejections, the grounding step is load-bearing. Together these form a falsifiable test: the claim predicts gains concentrated on compositions with masked or jointly-caused violations, not uniform gains everywhere.

### Expected outcome and causal chain

**vs. end-to-end test re-run** — On a case where a permissive intermediate unit masks a violation from a leaf unit, the baseline produces a failing end-to-end test but cannot name the offending boundary because its mechanism only observes final outputs. Our method instead discharges q1/q2/q3 at each boundary and reports the failing predicate with a witness input, so we expect a large gap in per-boundary attribution accuracy on masked-violation cases but near-parity on single-unit-break cases where end-to-end tests trivially localize.

**vs. Agent-as-a-Judge** — On a case where a sub-unit's postcondition is weaker than the enclosing workflow requires at a port, the baseline produces an intermediate critique that flags the region but lacks any typed Pre/Post/Eff representation to query. Our method instead runs a decidable implication between Guar_p and Post_u and rejects with the exact predicate, so we expect a noticeable gap in `R_confirmed` on boundary-specific violations but parity on coarse task-level failures that both systems can see.

**vs. ComfyAgent** — On a case where two adjacent units jointly violate an environment effect constraint, the baseline produces a workflow that executes and only fails at runtime because it has no contract propagation up the DAG. Our method instead computes weakest-precondition obligations bottom-up and rejects at the first failing q3 with the effect witness, so we expect a concentrated gap on effect-violation and joint-cause subsets but parity on trivially sequential workflows.

**vs. automatic precondition inference from unit tests (Daikon-style)** — On a case where the true precondition is a disjunction that the 32 sample inputs do not exercise, the baseline infers a vacuous or overly narrow precondition from observed values and either accepts a violating composition or rejects a valid one. Our method instead uses the agent-emitted contract, which can encode the disjunction explicitly, so we expect C4 to beat inferred contracts on `R_confirmed` and attribution accuracy specifically on disjunctive and boundary-value subsets, but to lose on units whose true precondition is a simple conjunction that Daikon recovers exactly.

**vs. C4 with unknown collapsed to pass** — On a case where a predicate over integer I/O yields `unknown` at the implication query (Z3 timeout on LIA+UIF), the ablation silently accepts the composition and produces a runtime break, whereas our method discharges by bounded symbolic execution and rejects only when still unknown. We expect the ablation to show a markedly lower `R_confirmed` and worse attribution accuracy specifically on unbounded-loop and UIF-heavy subsets, confirming the unknown branch is load-bearing.

**vs. C4 without Phase 2b and Phase 3b** — On a case where the agent emits a `Pre_u` stricter than the unit's true precondition, the ungrounded variant counts the resulting q1 failure as a genuine violation and inflates `R_confirmed`, whereas our method's Phase 3b witness execution shows `Guar_p` is not violated and routes the case to `R_contract_only`. We expect the ungrounded variant's `R_confirmed` to exceed ours by a margin equal to the over-specification rate, with the gap concentrated on units flagged by Phase 2b's over-specification probe.

### What would falsify this idea

If C4's gain over end-to-end test re-run is uniform across all composition subsets rather than concentrated on masked-violation and joint-cause boundaries, the claimed mechanism of contract-level localization is wrong. If the unknown-collapsed ablation matches C4's `R_confirmed` and attribution accuracy on the unbounded-loop subset, three-valued logic plus symbolic fallback adds no verifiability; and if the Daikon-style baseline matches C4's `R_confirmed` on disjunctive subsets, agent-emitted contracts are not load-bearing.

## References

1. Coding2Anything
