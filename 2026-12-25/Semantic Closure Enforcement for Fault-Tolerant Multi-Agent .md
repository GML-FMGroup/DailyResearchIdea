# Semantic Closure Enforcement for Fault-Tolerant Multi-Agent Topology Evolution and Message Pruning

## Motivation

Existing multi-agent systems optimize topology and communication cost without guaranteeing that task-critical semantic dependencies survive structural changes: AgentNet evolves decentralized DAG connectivity and AgentPrune prunes spatial-temporal message-passing graphs, but neither enforces preservation of the semantic dependencies needed to solve the task when an agent or edge is removed. Organizational AGI highlights persistent organizational semantics and safety-controlled adaptation, yet provides no operational closure rule that constrains dynamic topology evolution or pruning. The root cause is structural: connectivity and token-efficiency objectives are optimized over the graph without a graph-level invariant tying task-critical semantic dependencies to fault-tolerant paths, so learned coordination can silently lose essential information under node or edge failure.

## Key Insight

A task-critical semantic dependency is preserved under any single agent or edge removal exactly when the communication graph contains a semantically equivalent, dependency-labeled bypass path, making fault tolerance an explicit graph closure property rather than an emergent property of learned coordination.

## Method

**What it is.** Semantic Closure Enforcement (SCE) is a graph-level rule that takes a task dependency specification, an evolving multi-agent communication graph, and candidate topology/pruning edits, and returns an edited graph that satisfies single-node and single-edge semantic closure or is rejected with a minimal repair set. It integrates with AgentNet-style topology evolution and AgentPrune-style message pruning by treating closure as a hard feasibility constraint on every accepted edit.

**Load-bearing assumption (stated explicitly).** SCE assumes that a task-critical semantic dependency can be represented as a static, pre-specified (producer, consumer, payload) triple whose label is attached to a minimal producer-to-consumer path, and that the existence of any surviving label-carrying path in G\{f} is equivalent to the consumer actually receiving and correctly interpreting that payload after the fault. This equivalence is not guaranteed: a bypass path may carry the label while the receiving agent cannot interpret the payload, and the dependency set D(T) may drift as agents specialize. SCE therefore adds a receiver-side reconstruction check (step 3b) and re-validates labels after every accepted edit (step 6); if no such check is available, the method's claim is limited to structural single-fault path redundancy, not semantic preservation.

**How it works.**
```pseudocode
Input: task T, dependency set D(T) = {(d_i, producer_i, consumer_i, payload_i)},
       graph G = (V, E), candidate edit e (edge add/remove, node remove, message prune),
       fault budget B = 1 node or 1 edge, repair budget R = 2 edits,
       reconstruction oracle O (held-out verifier or consumer retrieval-memory state),
       entailment threshold tau = 0.5
Output: G' satisfying closure, or REJECT with repair set

1. Build dependency labels:
   For each d_i in D(T), attach label d_i to the minimal producer-to-consumer
   message path P_i in G; if no path exists, mark d_i as UNCOVERED.
   Labels are (producer_i, consumer_i, payload_i) triples, not edge-only tags.

2. Define semantic closure predicate C(G):
   C(G) = true iff for every d_i in D(T) and every fault f in B:
     G \ {f} still contains at least one path from producer_i to consumer_i
     whose edge labels carry d_i (or a declared semantic equivalent), AND
     the consumer can reconstruct payload_i from the surviving path's messages
     as judged by oracle O with score >= tau.

3. Fault-injection verification of candidate edit e:
   G_cand = apply(G, e)
   For each fault f in B:
     G_f = remove(G_cand, f)
     For each d_i in D(T):
       if no d_i-labeled path exists in G_f:
         record violation (d_i, f, structural)
       else:
         run reconstruction oracle O on the surviving path's messages;
         if O(consumer_i, payload_i, path) < tau:
           record violation (d_i, f, reconstruction-failed)

4. If no violations: accept G' = G_cand.
   Else: attempt repair up to R = 2 edits by adding the cheapest d_i-labeled bypass
   edge (cost = token cost of the bypass message, estimated from payload length)
   that restores C(G_cand); if repair exceeds R or violates token budget, REJECT e.

5. Return G' and the closure certificate listing, for each d_i and fault f,
   the surviving d_i-labeled path and the reconstruction-oracle score.

6. Re-validate labels after every accepted edit: re-run step 1 on G' and mark
   any d_i whose producer/consumer/payload no longer matches the current agent
   state as UNCOVERED; drifted labels are re-derived before the next edit.
```

**Why this design.** We chose explicit dependency-labeled bypass paths over a learned resilience score because a learned score cannot certify that a specific semantic dependency survives a specific fault; the cost is that SCE requires a task dependency specification and may reject edits that a learned system would accept heuristically. We chose single-fault closure (one node or one edge) over all-fault closure because full fault tolerance is combinatorially intractable for dynamic DAGs, accepting the limitation that simultaneous multi-fault scenarios are outside scope. We chose token-cost-weighted bypass repair over unconstrained edge addition because AgentPrune's economic objective must remain meaningful, accepting that some closure repairs may be rejected when the token budget is tight. We added the receiver-side reconstruction oracle and label re-validation because path existence alone does not imply semantic delivery; the cost is an extra oracle call per (dependency, fault) pair, which we bound by checking only the minimal surviving path and caching oracle scores per (payload, path) pair. Unlike AgentNet, which evolves connectivity by task demand, and AgentPrune, which prunes redundant messages by spatial-temporal graph pruning, SCE does not optimize connectivity or token cost directly; it imposes a semantic closure invariant that those mechanisms must satisfy, so a domain expert would not describe SCE as a variant of either.

**Why it measures what we claim.** The closure predicate C(G) measures semantic preservation under fault because it checks, for every task-critical dependency d_i and every single fault f, the existence of a surviving d_i-labeled path and a reconstruction-oracle score above tau; this assumes that the dependency labeling is complete and that the oracle's reconstruction score reflects actual consumer interpretation, an assumption that fails when a bypass path carries a label but the receiving agent cannot interpret the payload, in which case C(G) reflects structural reachability plus an imperfect oracle rather than actual semantic preservation. The fault-injection violation count measures fault intolerance because each violation is a concrete (dependency, fault, violation-type) triple with no surviving path or a failed reconstruction; this assumes the fault set B captures the relevant failure modes, an assumption that fails when failures are correlated or partial, in which case the count reflects only the modeled single-fault regime. The token-cost-weighted repair cost measures economic feasibility of closure because it estimates the message cost of the cheapest bypass; this assumes payload length is a valid proxy for token cost, an assumption that fails when message content compresses or expands unpredictably, in which case the cost reflects estimated rather than actual token overhead.

## Contribution

['A graph-level semantic closure invariant and fault-injection verification procedure (SCE) that constrains AgentNet-style topology evolution and AgentPrune-style message pruning to preserve task-critical semantic dependencies under single-agent and single-edge removal.', 'A design principle that fault tolerance in multi-agent communication can be enforced as an explicit dependency-labeled bypass-path condition rather than left to emergent learned coordination, with a token-cost-aware repair mechanism that keeps closure compatible with economic pruning objectives.', 'A closure certificate artifact that records, for each task-critical dependency and modeled fault, the surviving semantic path, enabling auditability of decentralized topology changes.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Dependency-annotated multi-agent task suites (synthetic generator + one real LLM pipeline) | Provides ground-truth semantic dependencies for closure checks |
| Primary metric | Certified closure rate under injected single faults, reported as (dependency, fault, reconstruction-check) triples | Directly measures the claimed invariant, not proxy performance |
| Secondary metric | Label-present-but-delivery-failed rate (structural path exists, oracle score < tau) | Diagnoses the load-bearing assumption |
| Secondary metric | Accepted-edit token cost and payload-length proxy correlation (Pearson r vs real tokenizer counts) | Calibrates the economic-feasibility proxy |
| Baseline | AgentNet-style decentralized evolution | Tests whether unconstrained topology evolution preserves dependencies |
| Baseline | AgentPrune-style message pruning | Tests whether economic pruning breaks semantic dependency paths |
| Baseline | Unconstrained greedy edge addition | Tests whether naive repair satisfies closure within budget |
| Ablation-of-ours | SCE without token-cost-weighted repair | Isolates the role of economic feasibility in repair acceptance |
| Ablation-of-ours | SCE without receiver-side reconstruction oracle (structural-only closure) | Isolates the role of the load-bearing assumption |

### Why this setup validates the claim

The central claim is that semantic closure can be enforced as a hard feasibility constraint on topology evolution and pruning edits without destroying their utility. The dataset supplies explicit dependency specifications, which is the only way to check closure against ground truth rather than against a learned proxy. The primary metric—certified closure rate under injected single faults, reported as (dependency, fault, reconstruction-check) triples—is the right detector because it counts exactly the (dependency, fault) pairs the predicate is designed to protect and cannot be satisfied by structural reachability alone; a method that merely improves task accuracy could pass without ever certifying a surviving path. The secondary label-present-but-delivery-failed rate directly tests the load-bearing assumption: if structural closure is high but reconstruction fails, the semantic claim is unsupported. The token-cost proxy correlation calibrates whether payload length is a valid cost estimate. The two mechanism-matched baselines test the two sub-claims: AgentNet-style evolution tests whether unconstrained connectivity growth silently drops dependency paths, and AgentPrune-style pruning tests whether token-driven message removal severs them. The greedy-addition baseline tests whether closure can be bought cheaply without the cost-weighted repair logic. The two ablations isolate the economic-feasibility component and the receiver-side oracle, respectively. Together these form a falsifiable test: if SCE does not outperform the baselines specifically on dependency-critical faults while matching them elsewhere, or if the structural-only ablation matches full SCE, the invariant adds nothing.

### Expected outcome and causal chain

**vs. AgentNet-style decentralized evolution** — On a case where agents dynamically rewire connectivity and a task-critical dependency's only path runs through a node that later drops out of the active subgraph, the baseline produces an uncovered dependency because it optimizes task demand and specialization without any representation of which paths carry which payloads. Our method instead labels each dependency onto its minimal producer-to-consumer path and rejects or repairs any edit that leaves a dependency with no surviving path under single-node removal, because closure is checked before acceptance. We expect a noticeable closure-rate gap concentrated on dependency-critical fault instances, with near-parity on faults that hit non-critical nodes.

**vs. AgentPrune-style message pruning** — On a case where a redundant-looking message sits on the only path carrying a dependency payload, the baseline prunes it because spatial-temporal redundancy is judged by message overlap and token cost, not by semantic necessity. Our method instead treats the prune as a candidate edit and runs fault-injection verification, so the edge is retained or a cheaper labeled bypass is added within the repair budget. We expect the baseline to show a sharp closure drop on pruned-pipeline instances while SCE holds closure at modest token overhead, with the gap widening as pruning aggressiveness increases.

**vs. Unconstrained greedy edge addition** — On a case where restoring closure requires a bypass whose payload is long, the baseline adds the structurally shortest bypass regardless of message cost, producing closure but blowing the token budget. Our method instead selects the cheapest labeled bypass and rejects the edit when repair exceeds budget, because repair cost is weighted by estimated payload length. We expect parity in closure rate but a clear separation in accepted-edit token cost, with SCE rejecting a small fraction of expensive repairs that the greedy baseline accepts.

**vs. SCE without receiver-side reconstruction oracle (structural-only ablation)** — On a case where a bypass path carries the dependency label but the consumer cannot interpret the payload, the structural-only ablation certifies closure while the reconstruction oracle records a delivery failure. We expect the structural-only ablation to overstate closure by the label-present-but-delivery-failed rate, and full SCE to match the oracle-verified closure rate; if the two rates are equal, the load-bearing assumption holds on this suite.

### What would falsify this idea

If SCE's closure-rate advantage over AgentNet-style and AgentPrune-style baselines is uniform across all fault instances rather than concentrated on dependency-critical single faults, then the gain is not coming from the closure invariant and the central claim is wrong. Likewise, if the ablation without token-cost weighting achieves the same closure rate at the same token cost, the economic-feasibility component is doing no work; and if the structural-only ablation matches full SCE on the reconstruction-checked metric, the receiver-side semantic claim is unsupported.

## References

1. Organizational AGI: From Autonomous Agents to Self-Evolving Organizations
