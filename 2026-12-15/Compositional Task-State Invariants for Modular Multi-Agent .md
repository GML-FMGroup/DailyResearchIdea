# Compositional Task-State Invariants for Modular Multi-Agent Orchestration

## Motivation

Modular multi-agent frameworks such as CAMEL expose plug-and-play agent, environment, and orchestration interfaces, but those interfaces carry no compositional relation between per-agent local state and the global task specification, so adding agents or environments is validated only empirically. The same structural gap recurs in planning and construction frameworks: Agent-Oriented Planning (6d8ce667) and MetaAgent (8c3cb97f) assume decomposed sub-tasks remain independently solvable and schedulable, without a composition rule that ties local progress to the global objective. Consequently, scaling behavior is observed on benchmarks rather than checked at the interface where inconsistency is introduced.

## Key Insight

A global task invariant can be maintained under agent and environment scaling only if each agent's local state is quotiented by a certified equivalence relation and the composition operator is a homomorphism from local summaries into the global task-state lattice, which makes consistency a checkable interface condition rather than an empirical outcome.

## Method

## CTI: Compositional Task-State Invariants

**What it is.** CTI is an invariant layer for CAMEL-style modular orchestration. It takes a decomposed task specification (a finite set of sub-task contracts with pre/postconditions and a global acceptance predicate), each agent's emitted local state summary, and each environment transition, and outputs a global task-state element plus an invariant-monitor verdict (consistent / violating, with the offending edge and violated clause).

**Load-bearing assumption (stated explicitly).** CTI assumes that each agent's local state can be faithfully quotiented by an agent-supplied, schema-checked summary function into a finite product lattice of clause truth values, so that a monotone associative composition of those summaries is a sound homomorphic image of the true joint task state. This assumption is not taken on faith: it is checked by the quotient-fidelity audit in PHASE 2b and by the witness check in PHASE 2a, and any summary that is not derivable from independently observable state is treated as an automatic violation rather than a schema error.

**How it works.**

```pseudocode
INPUT: specs = {s_i = (pre_i, post_i, effect_i, witness_i)}  # sub-task contracts
       agents = {a_1..a_n}, envs = {e_1..e_m}
       summary_fn_i : LocalState_i -> S_i   # agent-supplied, schema-checked
       witness_i : ObservableTrace -> {0,1} # monitor-side, env-observable check
       compose  : S_1 x ... x S_n -> G      # certified operator
       inv      : G x Spec -> {ok, violated(clause)}

PHASE 1  Contract compilation (once per task)
  for each s_i: compile post_i into a finite lattice element g_i in G
  build G as product lattice of clause truth values (bounded, |G| finite)
  check compose is monotone and associative on declared S_i (finite enumeration)
  emit certificate C = (S_i, compose table, monotonicity/associativity witnesses)
  # certificate quantifies over the declared S_i; deployed soundness is checked in PHASE 2b

PHASE 2  Per-step monitoring (every agent action / env transition)
  for each acting agent a_i:
      s_i <- summary_fn_i(local_state_i)      # schema-validated summary
      g   <- compose(s_1, ..., s_n)           # O(n) fold over product lattice
      v   <- inv(g, specs)
      if v == violated(clause):
          halt_or_repair(edge=(a_i, action), clause)
      log (g, v, edge)

PHASE 2a  Witness check (monitor-side, independent of self-report)
  for each clause c in g:
      w <- witness_c(observable_trace)       # env predicate / artifact check
      if w == 0 and c == true: flag summary_not_derivable_from_observable_state
      # any summary not derivable from observable state is an automatic violation

PHASE 2b  Quotient-fidelity audit (on a replay trace of >= 200 steps)
  for each agent a_i:
      log (local_state_i, s_i) pairs on replay
      fidelity_i = 1 - |{pairs (x,y) with summary_fn_i(x)=summary_fn_i(y)
                          but downstream clause outcome differs}| / |distinct summaries|
      report fidelity_i alongside violation detection

PHASE 3  Scaling check (on agent/env addition)
  add agent a_{n+1} with summary space S_{n+1}
  re-check associativity of extended compose on boundary elements
  re-run PHASE 2 on a replay trace; flag any newly violated clause
```

**Why this design.** We chose a finite product lattice over a learned global state embedding because clause truth values are directly comparable and make the invariant monitor decidable, accepting the cost that the global state is coarse and cannot represent graded progress. We chose an agent-supplied, schema-checked summary function over a centrally computed state projection because CAMEL's modularity requires agents to remain plug-and-play and environments to stay opaque, accepting the cost that a malformed summary can hide local state; the witness check in PHASE 2a and the fidelity audit in PHASE 2b are how we bound that cost without removing agent-supplied summaries. We chose to certify associativity and monotonicity of `compose` by finite enumeration at contract-compilation time over runtime sampling because the summary spaces are bounded, accepting the cost of a one-time compilation step and a hard cap on summary dimensionality. We chose to halt or repair on violation rather than continue with a warning because the invariant is the interface contract, accepting the cost of reduced autonomy under partial observability. A domain expert would not describe CTI as a variant of MetaAgent's finite-state-machine construction (8c3cb97f) or Agent-Oriented Planning's reward-model scheduling (6d8ce667): those methods control agent actions and allocate sub-tasks, whereas CTI certifies a composition operator between local summaries and the global specification and monitors it at every edge, which neither FSM control nor reward-model evaluation provides.

**Why it measures what we claim.** The monitor's global lattice element `g` measures consistency with the decomposed sub-task specification because the compilation assumption is that each sub-task postcondition is exactly representable as a clause in the product lattice; this assumption fails when a sub-task postcondition is a continuous or relational property that the finite lattice cannot encode, in which case `g` reflects only the encodable clause subset and can report `ok` while the true postcondition is unmet. The associativity/monotonicity certificate measures compositional soundness because the assumption is that the finite enumeration covers all boundary summary elements; this assumption fails when an agent emits a summary outside the declared schema, in which case the certificate reflects the declared space rather than the deployed behavior. The per-edge violation log measures interface-level inconsistency because the assumption is that each edge's local summary is a faithful quotient of local state; this assumption fails when an agent's summary function is lossy, in which case the log reflects summary-level rather than state-level inconsistency. The quotient-fidelity statistic `fidelity_i` measures how far the deployed summary function is from a faithful quotient because the assumption is that distinct local states collapsed to the same summary do not lead to different downstream clause outcomes; this assumption fails when the summary is lossy, in which case `fidelity_i` drops and the detection rate is reported alongside it so the two are read together.

## Contribution

(1) CTI, a compositional task-state invariant layer for CAMEL-style modular multi-agent orchestration, comprising per-agent summary schemas, a certified finite-lattice composition operator, and an edge-level invariant monitor. (2) A design principle: scaling agents or environments in a modular framework can be gated by re-checking associativity and monotonicity of the composition operator on boundary elements rather than by re-running full benchmarks. (3) An open-source monitor integration for CAMEL orchestration interfaces with replay-based scaling checks.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | CAMEL benchmark suite (30+ tasks) | Same modular orchestration substrate as target framework |
| Primary metric | Clause-level violation detection rate | Directly measures whether invariants catch real inconsistency |
| Secondary metric | Quotient-fidelity statistic `fidelity_i` per agent | Measures whether summaries are faithful quotients of local state |
| Secondary metric | Fraction of CAMEL task specs compilable into the lattice | Shows how far the interface condition generalizes |
| Baseline | MetaAgent (FSM construction) | Tests whether FSM control already yields invariant guarantees |
| Baseline | Agent-Oriented Planning (AOP) | Tests whether reward-model scheduling already catches violations |
| Baseline | AgentPrune (communication pruning) | Tests whether pruning edges suffices without invariant layer |
| Baseline | Off-the-shelf assume-guarantee checker | Tests whether existing contract checkers express the summary quotient |
| Ablation-of-ours | CTI without Phase-3 scaling recheck | Isolates contribution of compositional re-certification |
| Ablation-of-ours | CTI with deliberately lossy summary function injected | Negative control: detection rate should degrade predictably |

**Labeling protocol (reproducible, no human annotation).** Ground-truth violating edges are known by construction: inject a controlled set of known contract violations into CAMEL tasks — (i) drop a required precondition field from a summary, (ii) swap two agents' postconditions, (iii) corrupt a summary field — and report detection rate on injected violations separately from detection rate on naturally occurring ones. Task subsets are defined by an explicit, pre-registered tagging rule: relational-contract tasks (postcondition references two agents' outputs), cross-agent-precondition tasks (downstream precondition depends on an upstream summary field), and adversarial-message tasks (message flagged by an adversarial-injection script).

### Why this setup validates the claim

The central claim is that a certified composition operator over agent-supplied local summaries can detect specification-level inconsistency at each edge, which neither FSM-based control, reward-model scheduling, nor communication pruning provides. Using the CAMEL benchmark suite is the right substrate because CTI is explicitly designed as an invariant layer for CAMEL-style modular orchestration, so the setup matches the claimed deployment context rather than an unrelated domain. The three baselines each probe a different competing mechanism: MetaAgent controls actions via finite state machines but does not certify composition between local summaries; AOP allocates and schedules sub-tasks via a reward model but evaluates outputs rather than interface consistency; AgentPrune prunes redundant messages but does not check whether surviving messages satisfy task contracts. The assume-guarantee baseline tests whether an off-the-shelf checker can express the agent-supplied summary quotient without the proposed certificate; if it can, the contribution is reframed as the first instantiation of these techniques in LLM multi-agent orchestration, with the new elements being schema-checked agent-supplied summaries and per-edge online monitoring. Clause-level violation detection rate is the right primary metric because the method's output is a verdict with an offending edge and violated clause, so correctness is measured by whether the monitor fires on genuinely inconsistent edges and stays silent on consistent ones. The quotient-fidelity statistic and the injected-violation protocol close the gap between the metric and true interface inconsistency: fidelity is reported alongside detection so a high detection rate on a lossy summary function is visible as such, and injected violations give ground truth without expensive annotation. The ablation removes the scaling re-certification step, testing whether the compositional soundness claim depends on that step or is incidental; the lossy-summary negative control tests whether detection degrades in the predicted way.

### Expected outcome and causal chain

**vs. MetaAgent** — On a case where a sub-task postcondition is relational across two agents and the finite state machine transitions to the next state without checking the joint contract, MetaAgent produces a completed-looking run with an unmet global acceptance predicate because its FSM controls action sequencing but has no clause-level composition check. Our method instead compiles each postcondition into a product-lattice clause and evaluates `inv(compose(s_1,...,s_n))` at the offending edge, so we expect a noticeable gap in violation detection on relational-contract tasks but near-parity on purely sequential tasks where FSM state already implies the postcondition.

**vs. Agent-Oriented Planning (AOP)** — On a case where the reward model scores a sub-task response as satisfactory while the emitted local summary omits a precondition needed downstream, AOP produces a scheduled plan that proceeds because reward-model evaluation scores output quality rather than interface consistency between summaries. Our method instead schema-validates each summary and composes it into the global lattice element before the next edge, so we expect higher detection on tasks with cross-agent precondition dependencies and parity on single-agent-decomposable tasks where reward scores already correlate with contract satisfaction.

**vs. AgentPrune** — On a case where a malicious or malformed message is retained because pruning judged it non-redundant, AgentPrune produces a cheaper topology that still propagates the inconsistent message because pruning optimizes token economy and redundancy, not clause satisfaction. Our method instead halts or repairs at the offending edge when `inv` reports a violated clause, so we expect detection gains concentrated on adversarial-message subsets while communication-cost reductions remain comparable on benign subsets.

**vs. Off-the-shelf assume-guarantee checker** — On a CAMEL task where the agent emits a schema-checked summary that is not derivable from observable state, a standard assume-guarantee checker has no interface to express the agent-supplied quotient and must be given a hand-written abstraction, whereas CTI's witness check in PHASE 2a flags the summary as an automatic violation. We expect the checker to match CTI on tasks with fully observable, hand-abstractable state and to fall short on tasks where the summary is agent-supplied, which is the concrete demonstration that the certificate is not redundant with existing contract checkers.

**Ablation: CTI without Phase-3 scaling recheck** — On scaling tasks where a new agent is added with a summary space that breaks associativity on boundary elements, the ablated variant re-runs PHASE 2 without re-certifying `compose`, so it misses newly violated clauses that full CTI flags; we expect the gap to concentrate on scaling tasks and to vanish on fixed-agent tasks.

**Negative control: deliberately lossy summary function** — When a summary function is injected that collapses distinct local states leading to different downstream clause outcomes, `fidelity_i` drops and detection rate degrades in the predicted direction; if detection rate stays flat while `fidelity_i` drops, the monitor is not tracking true interface inconsistency.

### What would falsify this idea

If CTI's detection gain over MetaAgent, AOP, and AgentPrune is uniform across task subsets rather than concentrated on relational-contract, cross-agent-precondition, and adversarial-message cases, then the monitor is not detecting clause-level inconsistency but some generic artifact. Equally, if the Phase-3 ablation matches full CTI on scaling tasks, the compositional re-certification claim is unsupported; and if detection rate stays high while `fidelity_i` drops under the lossy-summary control, the detection metric is not tracking true interface inconsistency.

## References

1. CAMEL Framework: A Comprehensive Framework for Scaling Agent Systems and Applications
