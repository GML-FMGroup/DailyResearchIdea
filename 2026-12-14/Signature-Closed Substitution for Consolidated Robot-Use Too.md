# Signature-Closed Substitution for Consolidated Robot-Use Tool Libraries

## Motivation

Across the robot-manipulation-agent lineage, executable actions are still treated as learned or feedback-revised mappings rather than as members of a structured, substitutable library: Robota-RSI consolidates tool compositions, checks, and recovery into native tools and improves success from 9.1% to 49.4% on RoboDojo, but the abstract gives no account of when one consolidated skill may legitimately replace another after a failure, so recovery remains empirical and feedback-driven. The root cause is structural rather than a lack of feedback: without a declared pre/postcondition signature and an equivalence class per tool, a recovery step cannot distinguish a substitution that preserves the task's goal semantics from one that merely restores execution, and Magma's action grounding (SoM/ToM labels for action planning) likewise supplies no closure property over the action set. The field's trajectory toward consolidated, cross-model-transferable skill libraries (Robota-Harness transferring unchanged to PEAR and GPT-6.2 Astra) makes this gap binding, because a shared library is only as reusable as the substitution relation it supports.

## Key Insight

If every consolidated tool carries a typed pre/postcondition signature and a declared equivalence class, then failure recovery is a substitution-closure check over a finite lattice of goal-semantics-preserving replacements, so a recovery step is admissible exactly when the replacement's postcondition entails the failed tool's postcondition under the current world state — a property that execution-feedback revision cannot establish because it is a relation over the library, not over trajectories.

## Method

## SCAT: Signature-Closed Action Algebra for Tool Libraries

**What it is.** SCAT takes a consolidated executable tool library (as produced by Robota-RSI's consolidation stage) and a task goal predicate, and returns a typed action algebra in which every tool has a pre/postcondition signature and a declared equivalence class of substitutable alternatives, plus a recovery operator that emits only substitutions whose signatures preserve the goal semantics. Inputs: tool implementations, their consolidated compositions/checks/recovery wrappers, and a task goal predicate. Outputs: a signature-annotated library, a substitution-closure table, and a recovery policy that is admissible-by-construction.

**Soundness contract (stated explicitly).** SCAT's closure guarantee is relative to the *observed state-diff signature*, not to an assumed-complete declared signature. Concretely: (i) Pre/Eff/Frame are derived by differential execution of each tool against the simulator's ground-truth state — the full typed state schema is snapshotted before and after each tool invocation and diffed — rather than by AST inspection of assert/check calls; (ii) any state variable in the schema that is not covered by the diff is marked Frame-unknown, and closure edges are added only when the diff is total over the schema for both tools; (iii) the recovery operator emits a post-execution verification obligation (re-check the goal predicate after the substitute runs), so an unsound signature degrades to a detected failure rather than a silent corruption. The claim is therefore preservation relative to the observed state-diff signature; the assumption that this equals true goal-semantics preservation fails when a tool has undeclared side effects (e.g., a composition that mutates a container's contents without an effect assertion), in which case the metric reflects declared-effect overlap rather than true goal preservation.

**How it works.**

```pseudocode
# State schema (minimal typed literal set, finite-domain, decidable entailment):
#   object_pose(obj, cell) | gripper(state) | contact(a,b) | container_contents(c, item)
#   | agent_state(loc)   -- 5 predicate families, finite domains, Horn-clause entailment

# Phase 1: Signature extraction (once per library, offline)
for tool t in library:
    # Differential execution: run t from N=8 sampled initial states drawn from the
    #   task's initial-state distribution; snapshot full schema before/after each run.
    diff[t] = union over runs of (state_after \ state_before)
    sig[t] = (Pre[t], Eff[t], Frame[t], GoalClass[t])
    # Pre[t]: literals true in every sampled pre-state (intersection)
    # Eff[t]: literals in diff[t] (observed writes, not AST-collected asserts)
    # Frame[t]: schema literals never appearing in diff[t] across all N runs;
    #   any schema literal whose coverage is not total over the N runs is
    #   Frame-unknown and blocks closure (see C).
    # GoalClass: the goal-semantics label the tool is declared to serve
    # Entailment is decided in the finite-domain Horn-clause fragment (decidable,
    #   no general FOL): entails(A, B) iff every model of A satisfies B.

# Phase 2: Equivalence-class construction (offline, per GoalClass)
for each GoalClass g:
    members = {t : GoalClass[t] == g}
    for (a, b) in members x members:
        # a is a declared substitute for b iff a's postcondition entails b's
        # postcondition under every state satisfying b's precondition, and a's
        # precondition is no stronger than b's.
        if entails(Eff[a], Eff[b]) and entails(Pre[b], Pre[a]) and Frame[a] >= Frame[b]:
            add edge a -> b to SubstitutionClosure[g]
    SubstitutionClosure[g] = transitive_closure(SubstitutionClosure[g])

# Phase 3: Recovery as substitution-closure check (online, per failure)
def recover(failed_tool f, world_state s, goal_predicate G):
    candidates = SubstitutionClosure[GoalClass[f]]  # only declared substitutes
    admissible = []
    for c in candidates:
        if holds(Pre[c], s) and entails(Eff[c], Eff[f]) and preserves(G, Eff[c], Eff[f]):
            admissible.append(c)
    if admissible is empty:
        return ABSTAIN  # no closure-preserving substitute exists; escalate
    # Deterministic selection: fewest frame-unknown literals, then shortest
    # declared composition depth; ties broken by lexicographic tool id.
    chosen = argmin(admissible, key=lambda c: (n_unknown_frame[c], depth[c], c.id))
    # Post-execution verification obligation: re-check G after chosen runs;
    #   if G fails, the episode is recorded as a detected signature failure
    #   (not a silent corruption) and recovery re-enters with the new state.
    return chosen

# Phase 4: Library revision (offline, when a new tool is added)
def add_tool(t, library):
    sig[t] = extract_signature(t)   # same differential-execution procedure as Phase 1
    for b in library with GoalClass[b] == GoalClass[t]:
        if entails(Eff[t], Eff[b]) and entails(Pre[b], Pre[t]): add edge t -> b
        if entails(Eff[b], Eff[t]) and entails(Pre[t], Pre[b]): add edge b -> t
    recompute_transitive_closure()
    # Closure is checked incrementally; a tool whose Frame is unknown cannot be
    # admitted as a substitute for any tool with a narrower Frame.
```

**Why this design.** We chose symbolic entailment over the declared state schema rather than a learned substitution scorer because the property we need is a relation over the library that must hold before execution, and a scorer fitted to execution feedback reproduces exactly the empirical recovery that Robota-RSI's feedback-driven coding-agent revision already performs — a domain expert would not describe SCAT as a variant of Robota-RSI, because Robota-RSI revises tools from observed failures while SCAT constrains which revisions are admissible at all. We chose to make Frame-unknown literals block substitution rather than assume they are untouched, because an unsound frame assumption silently admits substitutions that corrupt world state, accepting the cost that some genuinely safe substitutions are rejected and recovery must abstain more often. We chose a deterministic selection rule (fewest frame-unknowns, then composition depth, then id) over letting the agent choose among admissible substitutes, because the agent's choice would reintroduce the empirical-recovery failure mode and make the closure property unverifiable, accepting the cost that the chosen substitute may be suboptimal in execution time. We chose incremental transitive-closure maintenance over recomputing from scratch, because the library grows during consolidation and transfer, accepting the cost of extra bookkeeping to keep closure queryable online. We chose differential execution over AST inspection for signature extraction because the consolidated tool body is a wrapper around a coding-agent-authored composition whose state writes live inside nested tool calls and simulator-side physics, so an AST walk over assert/check calls cannot recover them; accepting the cost of N=8 simulator rollouts per tool at library-build time.

**Why it measures what we claim.** The quantity `entails(Eff[c], Eff[f])` measures goal-semantics preservation because the assumption that a tool's observed state-diff literals are a complete and faithful summary of its world-state change makes effect entailment equivalent to semantic preservation; this assumption fails when a tool has undeclared side effects (e.g., a composition that mutates a container's contents without an effect assertion), in which case the metric reflects declared-effect overlap rather than true goal preservation. The quantity `Frame[a] >= Frame[b]` measures substitution safety because the assumption that frame literals are correctly derived from the state diff makes frame coverage equivalent to non-interference; this assumption fails when a tool's check predicates omit a state variable it actually reads, in which case frame coverage reflects check completeness rather than true non-interference. The quantity `admissible` set size measures the verifiable substitution-closure property because the assumption that the equivalence class is closed under transitive entailment makes membership equivalent to substitutability; this assumption fails when two tools are declared in the same GoalClass but serve different goal predicates under the same label, in which case the set reflects label co-membership rather than goal-semantic substitutability. The `ABSTAIN` outcome measures the honest boundary of closure because the assumption that the declared library is finite and fully signature-annotated makes an empty admissible set equivalent to no closure-preserving substitute; this assumption fails when a valid substitute exists but was never signature-annotated, in which case abstention reflects library annotation coverage rather than true non-substitutability. The post-execution verification obligation measures detected signature failure because the assumption that re-checking G after substitution catches every unsound signature makes verification equivalent to soundness detection; this assumption fails when an unsound side effect is not visible in G, in which case verification reflects goal-predicate coverage rather than full state soundness.

## Contribution

(1) A typed, semantics-indexed executable action algebra (SCAT) for consolidated robot-use tool libraries, in which every tool carries a pre/postcondition signature, a frame annotation, and a declared equivalence class of substitutable alternatives, with an incrementally maintained substitution-closure table. (2) A recovery operator that selects only substitutions whose signatures preserve the task's goal semantics, turning failure recovery from empirical feedback-driven revision into an admissible-by-construction substitution-closure check with an explicit abstain boundary. (3) A signature-extraction procedure that derives pre/postconditions and frame annotations from consolidated tool check/effect code via symbolic execution over a declared state schema, together with a closure-admission rule that blocks substitution when frame annotations are unknown.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | RoboDojo 34 configurations | Matches consolidated-library origin and failure feedback |
| Dataset (transfer) | LIBERO-Long harness + one additional consolidated library | Tests whether closure generalizes beyond RoboDojo |
| Primary metric | Closure-admissible recovery success rate | Directly measures substitution-guaranteed recovery |
| Decomposed metrics | Admissibility rate; conditional success given admissibility; success given abstention | Separates closure from candidate-set size and annotation coverage |
| Grounding metric | Signature-fidelity audit: fraction of tools with undeclared side effects or missing frame literals | Quantifies the soundness-contract assumption |
| Baseline | Robota-RSI feedback revision | Empirical recovery without pre-execution admissibility |
| Baseline | Untyped tool retrieval | Retrieval without signature or frame guarantees |
| Baseline | No-recovery harness | Isolates contribution of substitution closure |
| Ablation-of-ours | SCAT without frame-unknown blocking | Tests whether conservative frame handling drives safety |
| Ablation-of-ours | SCAT with AST-extracted signatures (no differential execution) | Tests whether the soundness contract's extraction procedure matters |

### Why this setup validates the claim

The central claim is that pre-execution signature closure yields recoveries that preserve goal semantics relative to the observed state-diff signature, not merely recoveries that happen to succeed empirically. RoboDojo is the right arena because Robota-RSI already reports failure-driven revision there, so the same tool library and failure events can be replayed under SCAT's admissibility filter. The primary metric, closure-admissible recovery success rate, counts only recoveries that both succeed and were admitted by the closure check; this separates guaranteed substitution from lucky substitution. The decomposed metrics are load-bearing: admissibility rate measures how often the closure admits any substitute, conditional success given admissibility measures whether admitted substitutes actually work, and success given abstention measures what the library loses when SCAT declines to act — together these separate the causal role of closure from candidate-set size and annotation coverage. The signature-fidelity audit is the grounding check for the soundness contract: for a sample of 20 consolidated tools we instrument the tool body, diff observed state transitions against declared effects, and report the fraction with undeclared side effects or missing frame literals; if that fraction is high, the closure guarantee is relative to an incomplete signature and the audit makes that visible rather than hidden. The Robota-RSI feedback-revision baseline tests whether SCAT adds anything beyond the empirical recovery loop already present in the source system. Untyped retrieval tests whether signatures and frame constraints, rather than candidate availability, produce the gain. The no-recovery baseline fixes the floor, and the frame-unknown ablation tests the specific design choice that blocking unknown frames is what converts overlap into safety. The AST-extraction ablation tests whether the differential-execution soundness contract, rather than signature annotation per se, is what makes closure sound. The LIBERO-Long transfer run tests whether closure-admissible recovery is a library-level property rather than a RoboDojo artifact. Together these form a falsifiable test: if SCAT's advantage appears only where the ablation also succeeds, the closure mechanism is not doing the work.

### Expected outcome and causal chain

**vs. Robota-RSI feedback revision** — On a case where a failed tool is revised from execution feedback but the revision silently mutates a container's contents, the baseline produces a locally successful recovery that corrupts downstream goal state because its revision loop has no pre-execution signature check. Our method instead admits only substitutes whose effects entail the failed tool's effects and whose frame covers the failed frame, so it either selects a closure-preserving substitute or abstains. We expect a noticeable gap on failures involving undeclared side effects, with near-parity on simple pose-only failures where empirical revision is already safe. The post-execution verification obligation is expected to convert any residual unsound substitution into a detected signature failure rather than a silent corruption, and we report the detected-failure count separately.

**vs. Untyped tool retrieval** — On a case where two tools share a goal label but one has a stronger precondition or narrower frame, the baseline produces a retrieved substitute that is unavailable or that clobbers unrelated state because retrieval matches labels rather than signatures. Our method instead checks entailment of preconditions and effects plus frame coverage before admitting the candidate, so it rejects the mismatched retrieval and selects a signature-compatible alternative or abstains. We expect the gap to concentrate on tasks with container contents, contact state, or agent-state predicates, and to shrink on stateless pick-and-place cases.

**vs. No-recovery harness** — On a case where the primary tool fails mid-task, the baseline produces a stalled or failed episode because it has no substitution path at all. Our method instead consults the substitution closure and emits an admissible substitute when one exists, so recovery proceeds without returning to the planner. We expect a broad success improvement on failure-heavy configurations, but the key signal is that the improvement is bounded by the admissible set size: configurations with many closure-preserving substitutes should improve most, while configurations where SCAT abstains should match the baseline.

**vs. SCAT with AST-extracted signatures (ablation)** — On a case where a consolidated tool's state write lives inside a nested tool call or simulator-side physics, the AST-extracted signature omits that effect and the ablation admits a substitute that corrupts state. Our method's differential-execution signature includes the observed write, so the closure edge is either blocked or the substitute is rejected. We expect the gap to concentrate on tools whose bodies are compositions rather than primitives, and the signature-fidelity audit to predict which tools drive the gap.

### What would falsify this idea

If SCAT's gain over Robota-RSI feedback revision is uniform across subsets rather than concentrated on failures involving undeclared side effects, frame violations, or shared-label mismatches, then signature closure is not the causal mechanism. Likewise, if the frame-unknown ablation matches full SCAT on safety-critical failures, the conservative frame-blocking design choice is not doing the work the claim requires, and if the AST-extraction ablation matches full SCAT, the differential-execution soundness contract is not load-bearing.

## References

1. Robota-RSI: Toward Unified Harness Pre-Training, Consolidation, and Post-Training for Robot-Use Agents
