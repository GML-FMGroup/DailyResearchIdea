# Contract-Checked Harness Recombination for Agent Evolution

## Motivation

RSI-Galaxy optimizes five harness modules per task via a Generate-Analyze-Evolve loop and scales them into a combinatorial harness galaxy, but it inherits AgentSquare's uniform module IO interface as a proxy for behavioral correctness; interface uniformity only guarantees that modules can be wired together, not that a recombined harness preserves the semantic pre/post-conditions each module's edit assumed. The structural root cause is that the galaxy admits recombinations without any composition-level predicate checking whether a Prompt edit's output contract is satisfiable by the Plan consumer's assumptions, whether a Tool's post-condition matches the Memory/Compact representation, and whether a Compact module preserves the fields downstream Plan/Tool steps read. This gap makes the galaxy's scale a liability: RSI-Galaxy's reported plug-and-play gains (+6.33 pp AutomationBench, +5.51 pp MCPMark Verified, +4.79 pp SkillsBench) are measured only on harnesses evolved per task, leaving cross-task recombination soundness unverified, while AgentSquare's modular search (E4/E10) similarly recombines Planning, Reasoning, Tool Use, and Memory modules with uniform IO but reports no cross-module semantic contract check.

## Key Insight

A harness recombination is sound exactly when the finite-state trace of every module-boundary predicate—typed from the module's declared pre/post-condition schema and checked against the Fixed Main Loop's observable state—is satisfiable, so composition-level verification reduces to checking a conjunction of boundary contracts rather than re-running full tasks.

## Method

**What it is.** Harness Contract Checker (HCC) is a static-plus-trace composition verifier inserted between RSI-Galaxy's Generate and Analyze stages. Its inputs are a candidate recombined harness H = (Prompt, Plan, Tool, Memory, Compact) with each module's declared boundary contract (pre-condition, post-condition, produced/consumed fields, and side-effect class), plus the Fixed Main Loop's state schema; its output is a verdict {admit, reject, repair} together with a minimal witness trace identifying the violated boundary and the fields that failed to unify.

**Load-bearing assumption (stated explicitly).** HCC assumes that a one-time LLM-extracted, frozen pre/post-condition contract per harness module is a faithful and complete abstraction of that module's actual input/output behavior, so that boundary unification plus a bounded symbolic trace over the Fixed Main Loop's state schema is equivalent to behavioral composition soundness. This assumption is load-bearing because the primary metric (admitted-harness task success rate) is supposed to detect behavioral compatibility, while unification and trace satisfiability only measure declared-interface compatibility. The assumption is known to fail when (i) a module's behavior depends on context not captured in its contract (e.g., a Plan module whose tool-selection logic reads a Memory field it never declared), (ii) a Tool's side effect mutates external state invisible to `loop_schema`, or (iii) an obligation requires more than `max_steps=8` loop iterations to manifest. HCC therefore treats each declared contract as a hypothesis that must be validated against observed execution traces before it is admitted to the checker, and reports contract-fidelity calibration as a first-class result so that unification success is not silently equated with behavioral compatibility.

**How it works.**
```pseudocode
HCC(H, contracts, loop_schema, budget=8):
  # Phase 0: contract validation against observed traces (calibration gate)
  # contracts are LLM-extracted once from module interface docs, then frozen/versioned;
  # before admission to the checker, each contract is validated on a held-out trace sample
  for m in [Prompt, Plan, Tool, Memory, Compact]:
      obs = observed_boundary_traces(m, sample_size=64)   # from RSI-Task Galaxy runs
      fidelity[m] = compare_declared_vs_observed(contracts[m], obs)
      if fidelity[m].false_admit_rate > 0.05:
          return reject(witness=contract_fidelity_failure(m, fidelity[m]))
  # Phase 1: boundary unification (static)
  boundaries = []
  for (upstream, downstream) in [(Prompt,Plan),(Plan,Tool),
                                 (Tool,Memory),(Memory,Compact),(Compact,Plan)]:
      C_u = contracts[upstream]; C_d = contracts[downstream]
      # unify produced fields of upstream with consumed fields of downstream
      sigma = unify(C_u.post_fields, C_d.pre_fields, types=loop_schema.types)
      if sigma is FAIL: return reject(witness=unify_failure(upstream,downstream))
      boundaries.append((upstream, downstream, sigma))
  # Phase 2: symbolic trace check on the Fixed Main Loop
  # each boundary predicate is a conjunction of typed atoms over loop state
  predicates = [compile_atom(p, sigma) for b in boundaries for p in b.predicates]
  trace = symbolic_execute(loop_schema, predicates, max_steps=budget)
  if trace is UNSAT: return reject(witness=trace.unsat_core)
  # Phase 3: repair proposal (bounded, one module edit per rejection)
  if trace is SAT and trace.has_unbound_obligation:
      edit = propose_contract_repair(trace.unsat_core, allowed_modules=5)
      return repair(edit, witness=trace.minimal_trace)
  return admit(witness=trace.minimal_satisfying_assignment)
```
The checker is invoked inside RSI-Galaxy's bounded Generate-Analyze-Evolve loop: any candidate H proposed by Generate is run through HCC before Analyze; reject verdicts are fed back as structured witnesses to Generate (at most `budget=8` loop iterations), and only admitted harnesses enter the RSI-Harness Galaxy. Contract declarations are produced by a one-time LLM extraction pass over each module's interface documentation, then frozen and versioned alongside the module so downstream recombinations cannot silently mutate their own contracts; Phase 0 validates each frozen contract against a held-out trace sample (64 observed boundary events per module) before the checker uses it, and reports the declared-vs-observed fidelity as a calibration result.

**Concrete loop_schema specification.** The Fixed Main Loop state is a typed record with the following fields and transition rules, released as a standalone artifact so symbolic execution is reproducible:
- `task_id: str`, `step: int` (0..max_steps), `goal: str`
- `plan: list[Step]` where `Step = {action: str, args: dict[str, TypedValue], pre: list[Atom]}`
- `tool_result: Option[TypedValue]`, `tool_error: Option[str]`
- `memory: dict[str, TypedValue]` (declared field set per Memory module contract)
- `compact_summary: Option[dict[str, TypedValue]]` (declared field set per Compact module contract)
- `effects: list[Effect]` where `Effect = {handler: str, target: str, payload: TypedValue}` — external side effects are modeled explicitly via an effect-handler declaration rather than assumed away
- Transition rules: `Prompt` reads `goal, memory` and writes `plan`; `Plan` reads `plan, compact_summary` and writes `plan`; `Tool` reads `plan` and writes `tool_result, tool_error, effects`; `Memory` reads `tool_result, tool_error` and writes `memory`; `Compact` reads `memory` and writes `compact_summary`; the loop advances `step` by 1 and terminates when `plan` is empty or `step == max_steps`.

**Why this design.** We chose boundary unification over end-to-end task re-execution because re-running every recombination on the 10,000+ RSI-Task Galaxy is combinatorially infeasible, accepting the cost that unification can admit harnesses whose contracts are locally consistent but globally unsatisfiable, which Phase 2's symbolic trace check catches at the price of a bounded-step search. We chose a bounded symbolic trace check (`max_steps=8`) over unbounded model checking because the Fixed Main Loop is finite-state by construction, accepting that deep multi-step obligations beyond the bound are reported as unbound rather than rejected, which surfaces as a conservative `repair` verdict instead of a false admit. We chose frozen, versioned contracts extracted once per module over per-recombination LLM re-extraction because contract drift would make the predicate non-compositional, accepting the cost that a genuinely improved module whose behavior changed requires an explicit contract re-version; Phase 0's trace-based validation is what keeps a frozen contract from silently diverging from observed behavior. We chose a single-module repair proposal over free-form regeneration because it keeps the witness-to-edit mapping auditable, accepting the cost that some rejections require multiple loop iterations. This is not a variant of AgentPrune's message-graph pruning (E2/E7), which prunes redundant inter-agent messages at inference time; HCC verifies static semantic contracts at harness-composition time, and it is not AgentSquare's modular search (E4/E10), which treats uniform IO as sufficient for recombination without any boundary predicate.

**Why it measures what we claim.** The boundary-unification success rate measures cross-module semantic compatibility because each declared pre/post-condition is assumed to be a faithful abstraction of the module's actual input/output behavior; this assumption fails when a module's behavior depends on context not captured in its contract (e.g., a Plan module whose tool-selection logic reads a Memory field it never declared), in which case unification reflects declared-interface compatibility rather than behavioral compatibility. The symbolic trace satisfiability measures composition soundness because the Fixed Main Loop's state schema is assumed to be a complete observable abstraction of what any module can read or write; this assumption fails when a Tool's side effect mutates external state invisible to `loop_schema`, in which case trace satisfiability reflects internal-state consistency rather than end-to-end task correctness. The minimal witness trace measures the locality of a violation because the unsat core is assumed to be minimal over the compiled predicate set; this assumption fails when two predicates are coupled through an unmodeled shared variable, in which case the witness reflects a superset of the true cause and the repair proposal may target the wrong module. Phase 0's contract-fidelity calibration directly measures the first assumption: for each module, declared pre/post-conditions are compared against observed runtime input/output traces on RSI-Task Galaxy tasks, and the false-admit rate attributable to contract abstraction error is reported alongside unification success so that declared-interface compatibility is not silently equated with behavioral compatibility.

**Contribution.** (1) HCC, a composition-level contract checker that compiles module boundary pre/post-conditions into typed predicates over the Fixed Main Loop's state schema and admits recombined harnesses only when the resulting predicate conjunction is satisfiable within a bounded symbolic trace. (2) A design principle: frozen, versioned module contracts make cross-task harness recombination auditable, and rejection witnesses localize semantic incompatibilities to specific module boundaries rather than to whole-harness failures. (3) A contract-annotated harness galaxy artifact enabling downstream analysis of which module boundaries are most frequently violated under recombination.

## Contribution

(1) Harness Contract Checker (HCC), a composition-level verification predicate that compiles module boundary pre/post-conditions into typed predicates over the Fixed Main Loop state schema and gates recombined harness admission on bounded symbolic trace satisfiability. (2) A frozen-contract design principle for modular agent harnesses: versioned per-module boundary contracts make cross-task recombination auditable and localize semantic incompatibilities to specific boundaries via minimal witnesses. (3) A contract-annotated harness galaxy artifact recording boundary-violation frequencies and repair histories across recombinations.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | RSI-Task Galaxy harness recombinations (tractable subset: 50–100 modules, 500 tasks) | Matches the composition setting HCC targets |
| Primary metric | Admitted-harness task success rate | Measures whether admitted harnesses actually work |
| Secondary metric | Contract-fidelity calibration (declared vs. observed boundary behavior; false-admit rate) | Directly measures the load-bearing assumption |
| Secondary metric | Boundary-violation failure rate among admitted harnesses | Localizes failures to module boundaries |
| Baseline | RSI-Galaxy evolution, no checker | Tests value of composition-time verification |
| Baseline | AgentSquare-style uniform-IO recombination | Tests whether IO typing alone suffices |
| Baseline | AgentPrune-style post-hoc filtering | Tests static check against inference-time pruning |
| Ablation-of-ours | HCC without Phase 2 trace check | Isolates symbolic trace contribution |
| Ablation-of-ours | HCC without Phase 0 contract validation | Isolates trace-based contract calibration contribution |
| Sensitivity sweep | max_steps ∈ {4, 8, 16, unbounded} | Quantifies false-admit rate as a function of the bound |

### Why this setup validates the claim

The central claim is that composition-time contract verification admits recombined harnesses that actually satisfy cross-module obligations, and that this beats both unverified recombination and cheaper proxies. RSI-Task Galaxy recombinations are the right dataset because they are exactly the distribution HCC is inserted into: candidates proposed by Generate over the five modules, evaluated on tasks the modules were not jointly designed for. The primary metric, task success rate among admitted harnesses, is the only metric that can detect the predicted effect; a checker that admits more harnesses but at lower success rate has failed its purpose, whereas contract-coverage or unification-rate metrics could improve while end-task behavior stays flat. The contract-fidelity calibration is the direct test of the load-bearing assumption: for a sample of modules, declared pre/post-conditions are compared against actual runtime input/output traces on RSI-Task Galaxy tasks, and the false-admit rate attributable to contract abstraction error is reported, so that unification success is not silently equated with behavioral compatibility. The RSI-Galaxy baseline without a checker isolates the value of any composition-time gate; the AgentSquare-style uniform-IO baseline isolates whether boundary predicates add anything beyond shared IO signatures; the AgentPrune-style baseline isolates whether static verification is doing work that inference-time message pruning cannot. The ablation, HCC with Phase 2 disabled, is the key diagnostic: if Phase 2's symbolic trace check is what catches globally unsatisfiable-but-locally-consistent harnesses, then removing it should admit a specific subset of harnesses that fail at execution. The Phase 0 ablation isolates whether trace-based contract validation is what keeps frozen contracts faithful. The max_steps sweep quantifies how the false-admit rate changes with the bound, testing the assumption that all obligations manifest within 8 loop steps.

### Expected outcome and causal chain

**vs. RSI-Galaxy evolution, no checker** — On a case where a Memory module's post-condition emits a summary field that a Compact module consumes under a different type or arity, the unchecked baseline admits the recombined harness because Generate only sees module-level descriptions, and the mismatch surfaces only at execution as a malformed context or silent truncation. Our method instead unifies the Memory-to-Compact boundary statically and rejects with a witness naming the failing field, so the candidate never enters the harness galaxy. We expect a noticeable gap in admitted-harness success rate concentrated on recombinations that cross module pairs never co-evolved, with near-parity on recombinations that reuse the original module set.

**vs. AgentSquare-style uniform-IO recombination** — On a case where Plan and Tool share a uniform IO signature but the Plan module's pre-condition requires a field that Tool only produces conditionally, the uniform-IO baseline admits the harness because signatures match, and the failure appears as a runtime missing-field error on the conditional branch. Our method instead compiles the boundary predicate and finds the conjunction unsatisfiable within the bounded trace, returning a repair that adds the missing obligation to the Tool contract. We expect the gain to concentrate on conditional-branch tasks and to be small on tasks where all fields are produced unconditionally.

**vs. AgentPrune-style post-hoc filtering** — On a case where a malicious or redundant message is pruned at inference time but the underlying harness still violates a boundary contract, the pruning baseline reduces token cost yet leaves the structural incompatibility intact, so the harness passes filtering and fails on tasks that exercise the violated boundary. Our method instead rejects the harness before it is admitted, so the violation never reaches inference. We expect the gap to appear as fewer boundary-violation failures among admitted harnesses, with token-cost parity rather than a token-cost advantage.

**vs. HCC without Phase 2 trace check** — On a case where each adjacent boundary unifies locally but the composed predicate conjunction is globally unsatisfiable across a multi-step loop, the ablation admits the harness because unification succeeds pairwise, and the failure appears only after several loop iterations. Our method's symbolic trace check detects the unsatisfiability and returns a repair or rejection. We expect the ablation to admit a small but distinct subset of harnesses that fail specifically on multi-step tasks, so the gap should be visible as a success-rate difference on long-horizon tasks and near-zero on single-step tasks.

**vs. HCC without Phase 0 contract validation** — On a case where a frozen, documentation-extracted contract declares a field that the module never actually produces (or omits a field it conditionally reads), the unvalidated ablation unifies and admits the harness because the declared contract is internally consistent, and the mismatch surfaces only at execution. Our method's Phase 0 trace comparison flags the contract as unfaithful (false-admit rate above 0.05 on the 64-event held-out sample) and rejects with a contract-fidelity witness. We expect the ablation to admit a distinct subset of harnesses whose failures are attributable to contract abstraction error, and the contract-fidelity calibration to report a non-zero false-admit rate for the unvalidated contracts.

**max_steps sensitivity** — We expect the false-admit rate to decrease monotonically as max_steps increases from 4 to 8 to 16 to unbounded, with the largest drop between 4 and 8 and diminishing returns beyond 16; if the false-admit rate is flat across bounds, the bounded trace check is not the source of the admitted-harness success rate.

### What would falsify this idea

If HCC's gain over the unchecked RSI-Galaxy baseline is uniform across all recombinations rather than concentrated on cross-module pairs and conditional-branch tasks where the predicted boundary failures occur, the composition-verification mechanism is not the cause. If disabling Phase 2 produces no change in admitted-harness success rate, the symbolic trace check is not doing the work claimed for it; if the contract-fidelity calibration shows a high false-admit rate that Phase 0 does not reduce, the load-bearing assumption is false and the checker measures declared-interface compatibility rather than behavioral soundness.

## References

1. RSI-Galaxy: Evolve, Scale and Internalize Harness for General Agents
