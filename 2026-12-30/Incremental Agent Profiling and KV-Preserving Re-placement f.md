# Incremental Agent Profiling and KV-Preserving Re-placement for Dynamic Multi-Agent LLM Serving

## Motivation

Cast's cost model and placement controller assume a fixed, identifiable set of agent roles with stable invocation signatures, so closure of the placement policy under newly added or modified worker agents is never established. This is the same structural gap that recurs across the serving literature: Loquetier and Compress-then-Serve likewise assume a static adapter set, and ServeGen characterizes workloads without modeling agent-set evolution. When a new agent appears, Cast must either re-profile the entire population and risk discarding reusable KV, or place the agent without profile evidence, breaking the locality-aware cost model that makes co-location beneficial.

## Key Insight

Because prefix-KV reuse is determined by which agents share a serving instance, an incremental placement update can preserve all unaffected agents' KV only if the re-solve is constrained to move a bounded set of agents whose profile deltas are already measured, making placement-policy closure a matter of maintaining a consistent profile store rather than re-optimizing the whole agent set.

## Method

**What it is.** Incremental Cast (ICast) takes an existing Cast agent-profile store, a current agent-to-instance placement, and a stream of agent-registration events (new worker agents or modified invocation signatures), and emits an updated placement plus a merged profile store. It performs sandboxed shadow profiling of the new or modified agent, merges its invocation signature into the profile store, and re-solves co-location only over a bounded neighborhood of agents while pinning all other agents to their instances so their reusable KV survives.

**Load-bearing assumption (stated explicitly).** ICast assumes that a newly registered or modified agent's placement impact is confined to a bounded candidate set C of size K — its own instance-mates plus agents whose prefix signatures overlap by >= tau = 0.1 — so that re-solving only over C yields a placement equivalent to a full re-solve on the affected subgraph while all pinned agents' KV caches remain valid. This assumption is load-bearing because the pinning constraint is what makes the incremental re-solve cheap and KV-preserving; if it fails, the incremental update is not equivalent to a full re-solve on the affected subgraph and pinned agents' KV may be invalidated. It fails when a hub agent invoked by many workflows has prefix overlap with a large fraction of the population (so a K = 16 neighborhood truncates the true affected subgraph), and it fails when shared-prefix paging across instances means a pinned agent's prefix is shared with a migrating agent (so 'pinned agents retain KV untouched' is not guaranteed by the placement constraint alone).

**How it works.**

```pseudocode
INPUT: profile_store P (agent -> {prefix_signature, context_growth, expert_affinity, step_time_samples}),
       placement M (agent -> instance), new/modified agent a, delta budget K

PHASE 1 — Sandboxed shadow profiling
  spawn shadow instance S with a copy of the base model, no live traffic
  replay a's recorded invocation traces (from its registration payload) against S
  collect per-invocation: prefix hash, context length, expert IDs, step latency
  emit profile p_a = {prefix_signature, context_growth, expert_affinity, step_time_samples}
  if a is a modification of existing agent a_old:
      compute profile delta d_a = p_a - P[a_old]; flag a_old as dirty

PHASE 2 — Profile-store merge
  P[a] <- exponential moving average of p_a with P[a_old] (alpha = 0.5)
  mark a and a_old as "delta-bearing"; all other agents remain "clean"

PHASE 3 — Bounded incremental re-solve
  candidate set C = {a, a_old} union {agents sharing an instance with a or a_old} union
                     {agents whose prefix_signature overlaps a's by >= tau=0.1}
  pin all agents not in C to their current instances (KV preserved)
  run Cast cost model on C over candidate groupings, scoring:
      cost(G) = w1 * missed_prefill(C,G) + w2 * (1 - prefix_retention(C,G)) + w3 * shared_step_time(C,G)
  accept the grouping that minimizes cost(G) subject to |C| <= K (default K = 16)
  if cost reduction < epsilon (1%), keep M unchanged

PHASE 4 — KV-preserving migration
  for each agent moving from instance i to j:
      transfer its prefix KV cache via peer-to-peer copy, not recompute
  for all pinned agents: retain KV caches untouched
  commit M' and P
OUTPUT: updated placement M', merged profile store P, migration log
```

**Why this design.** We chose sandboxed shadow profiling over live-traffic profiling because live profiling of a newly registered agent would contaminate the very placement decision it is meant to inform, accepting the cost that shadow traces must be supplied at registration and may be stale. We chose a bounded candidate set C over a full re-solve because full re-optimization would move unaffected agents and invalidate their reusable KV, accepting the cost that a globally better placement reachable only by moving many agents is not found. We chose pinning plus peer-to-peer KV transfer over recomputation because recomputation would erase the prefix-retention benefit that Cast's cost model is built to exploit, accepting the cost of inter-instance bandwidth. We chose an exponential moving average with alpha = 0.5 for profile merging over wholesale replacement because single-observation signatures are noisy, accepting the cost that a genuinely abrupt agent modification is damped for a few registrations. Compared with Cast's fixed-population placement and with Loquetier's static multi-adapter runtime, ICast is not a variant of either: it introduces a registration-to-placement closure loop in which profile collection, cost-model input, and KV-preserving migration are coupled by the pinning constraint, a property neither prior system possesses.

**Why it measures what we claim.** The quantity `missed_prefill(C,G)` measures the motivation-level concept of placement-policy closure under agent-set extension because the assumption that a bounded candidate set C contains every agent whose prefix traffic can change is what makes the incremental re-solve equivalent to a full re-solve on the affected subgraph; this assumption fails when a newly added agent's prefix signature overlaps many existing agents beyond the tau = 0.1 threshold, in which case missed_prefill reflects only the truncated neighborhood and not the true global prefill demand. The quantity `prefix_retention(C,G)` measures KV survival for unaffected agents because the assumption that pinned agents' KV caches are not invalidated by migrations of agents in C holds only when instances have isolated KV partitions; this assumption fails under shared-prefix paging across instances, in which case retention reflects paging eviction rather than placement. The quantity `profile delta d_a` measures whether an agent is genuinely modified because the assumption that sandbox replay traces are representative of live invocation signatures makes the delta equivalent to a behavioral change; this assumption fails when registration traces are drawn from a narrow task slice, in which case d_a reflects trace-slice bias rather than a real signature shift. The candidate-set size `|C| <= K` measures the trade-off between closure and KV preservation because the assumption that locality of prefix overlap implies locality of placement impact makes bounding C safe; this assumption fails for hub agents invoked by many workflows, in which case the bound silently excludes high-impact agents.

## Contribution

(1) A registration-to-placement closure mechanism for locality-aware multi-agent LLM serving that couples sandboxed shadow profiling, incremental profile-store merging, and KV-preserving bounded re-placement. (2) The design principle that placement-policy closure under dynamic agent-set extension requires pinning unaffected agents and bounding the re-solve neighborhood, trading global optimality for KV survival. (3) A shadow-profiling protocol and profile-delta representation that lets a newly added or modified worker agent enter Cast's cost model without re-profiling the full agent population.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Multi-agent workflows with dynamic agent registration | Exercises the registration-to-placement loop |
| Primary metric | Mean job completion time | Captures both prefix reuse and migration cost |
| Baseline | Cast | Tests the value of incremental re-solving |
| Baseline | Agentix | Tests co-location benefit over no locality awareness |
| Baseline | Loquetier | Tests dynamic placement against static multi-adapter runtime |
| Ablation-of-ours | ICast without pinning | Isolates KV-preservation contribution |
| Ablation-of-ours | ICast with recompute instead of peer-to-peer KV transfer | Separates KV-transfer bandwidth from prefix-retention gain |
| Ablation-of-ours | ICast with full re-solve (no candidate-set bound) | Tests whether bounded C is equivalent to full re-solve |
| Ablation-of-ours | ICast with tau in {0.05, 0.1, 0.2} and K in {8, 16, 32} | Sensitivity of closure to candidate-set parameters |

### Why this setup validates the claim

The central claim is that a registration-to-placement closure loop which couples shadow profiling, bounded re-solving, and KV-preserving migration can improve serving efficiency when the agent set changes, without the disruption of full re-optimization. The multi-agent workflow dataset with dynamic agent registration is the right stress case because it directly instantiates the trigger the method is designed for: new or modified agents whose prefix and expert traffic alter the optimal co-location. Cast is the decisive baseline because it shares the cost model but assumes a fixed population; if ICast beats Cast only when agents are added or modified, and not on static workloads, the incremental mechanism is doing the work. Agentix tests whether any co-location benefit survives without locality-aware placement, while Loquetier tests whether a static multi-adapter runtime can absorb dynamic arrival without the registration loop. The pinning ablation is the falsification lever: if removing pinning does not hurt, then KV preservation is not the causal channel. The recompute-instead-of-transfer ablation separates the KV-transfer bandwidth cost from the prefix-retention gain, and the full-re-solve ablation tests whether the bounded candidate set C is equivalent to a full re-solve on the affected subgraph. Mean job completion time is the right primary metric because it aggregates missed-prefill delay, migration bandwidth, and decoding interference into one observable that the mechanism is predicted to move.

### Expected outcome and causal chain

**vs. Cast** — On a case where a newly registered agent shares prefixes with several existing agents on different instances, Cast keeps the fixed-population placement and never re-solves, so the new agent's prefixes miss and its prefill delays co-located decoding. Our method shadow-profiles the agent, merges its signature, and re-solves only the bounded neighborhood while pinning the rest, so the new agent lands near its prefix partners without invalidating their KV. We expect a noticeable mean job completion time gap concentrated on registration-heavy workloads and near-parity on static ones.

**vs. Agentix** — On a case where repeatedly invoked agents share long growing contexts, Agentix places agents without locality awareness, so prefix KV is repeatedly evicted and recomputed across instances. Our method uses Cast's profile-based cost model inside the incremental loop, retaining reusable prefixes for pinned agents and migrating only the delta-bearing neighborhood. We expect a substantial gap on multi-agent workflows with high prefix reuse, with the advantage shrinking when contexts are short and prefixes rarely overlap.

**vs. Loquetier** — On a case where a modified agent's invocation signature shifts toward a different expert and prefix mix, Loquetier's static multi-adapter runtime keeps the original co-location, so the shift produces missed prefill and expert-load imbalance. Our method detects the profile delta through sandbox replay, flags the dirty agent, and re-solves its neighborhood while transferring KV rather than recomputing. We expect a clear gap on modification-heavy traces and parity when agent signatures remain stable.

### What would falsify this idea

If ICast's advantage over Cast is uniform across static and registration-heavy workloads rather than concentrated where agent-set changes occur, or if removing pinning produces no degradation, then the claimed registration-to-placement closure and KV-preservation channel are not what drives the result and the central claim is wrong. Additionally, if the full-re-solve ablation matches ICast on hub-agent workloads, then the bounded candidate set C is not equivalent to a full re-solve on the affected subgraph and the load-bearing assumption is false.

## References

1. Cast: Locality-Aware Co-location for Efficient Multi-Agent LLM Serving
