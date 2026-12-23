# Distributed Closure Ledgers for Self-Managing Agent Teams

## Motivation

Self-Managing Agent Teams (SMAT) grant every member equal authority to join, pause, resume, leave, and curate shared context, but they inherit no mechanism that certifies the team's task decomposition remains solvable and non-redundant after those membership changes; AOP instead relies on a single meta-agent and reward-model evaluator to enforce solvability, completeness, and non-redundancy (E3, E7). The same structural gap recurs in AgentNet's decentralized dynamic topology (E9, E11) and MetaAgent's finite-state-machine construction (E4, E8): removing centralized scheduling authority without substituting a distributed closure rule leaves global task closure unestablished at exactly the moments when membership churn invalidates it.

## Key Insight

If every member maintains a monotone local partial-order ledger over sub-task preconditions and membership changes commit only when a quorum's ledgers agree on a closure witness, then solvability and non-redundancy become checkable local invariants rather than a global judgment that a meta-agent must perform.

## Method

**What it is.** Closure-Ledger Teams (CLT) is a decentralized protocol that takes a team's current sub-task set, per-member capability declarations, and a membership-change event (join, pause, resume, leave) as input, and outputs either a committed ledger revision or a rejection with a minimal blocking precondition set. Each member holds a local partial-order ledger L_i: a DAG whose nodes are sub-tasks with declared preconditions, capability requirements, and owner sets, and whose edges encode precedence. **Explicit load-bearing assumption (stated plainly):** CLT's witness is only meaningful if every sub-task's true capability requirement and precondition set is explicitly and identically declared in every member's ledger, so that local owner-existence plus signature-duplicate checks are equivalent to global solvability and non-redundancy after membership churn. This assumption is not guaranteed by the protocol; it is a precondition on the ledger's input contract, and the method below records the declaration hash so that violations are detectable rather than silently certified.

**How it works.**
```pseudocode
# Each member i holds local ledger L_i and a capability vector c_i
# Membership event e = (member m, action in {join, pause, resume, leave})
# Ledger node schema: node_id, precondition_set, capability_req (declared),
#   declaration_hash = sha256(canonical_json(precondition_set, capability_req)),
#   owner_set, replica_flag

PHASE 1 — LOCAL REVISION (every member, in parallel)
  L_i' = apply_event(L_i, e)                  # add/remove m from owner sets
  L_i' = propagate_preconditions(L_i')         # transitively close precondition edges
  local_witness_i = (
      solvable:  every node has >=1 owner with required capability
                 OR a declared substitute edge to an owner that does,
      nonredundant: no two nodes have identical (precondition_set, capability_req)
                    unless explicitly marked as a parallel replica,
      acyclic:   topological sort of L_i' succeeds
  )
  # Witness content (not just the bitvector) is what gets compared:
  witness_content_i = {
      bitvector: local_witness_i,
      contract_hashes: {node_id: declaration_hash for all nodes in L_i'},
      blocking_sets: {node_id: minimal precondition set that failed, if any}
  }

PHASE 2 — LIGHTWEIGHT CONSENSUS CHECK
  broadcast witness_content_i over a reliable, ordered broadcast channel
    (assumed: no message loss, FIFO per sender, all members receive all
     messages before the round closes; this assumption is stated because
     digest disagreement is only attributable to closure violations under it)
  if all received witness_content agree on the bitvector AND on every
     contract_hash:
      commit L_i' locally; emit COMMIT(e, hash(witness_content_i))
  else:
      run one round of conflict resolution:
        each dissenting member broadcasts its blocking precondition set B_i
        the union B = merge(B_i) is broadcast
        if every member can locally repair B (add substitute owner or
           mark replica) within one revision:
            commit repaired ledger; emit COMMIT(e, hash(repaired))
        else:
            reject e; emit REJECT(e, B) and leave L_i unchanged

PHASE 3 — LEDGER GARBAGE COLLECTION (periodic, local)
  prune nodes whose preconditions are satisfied and whose outputs are
  consumed by >=1 downstream node; compact digests
```

**Why this design.** We chose a per-member DAG ledger over a shared central task table because SMAT's equal-authority premise forbids a single writer, accepting the cost that every membership event requires a broadcast round and witness comparison. We chose a quorum-agreement witness bitvector over AOP's reward-model evaluator because solvability and non-redundancy are structural properties of the precondition graph that a learned scorer can only approximate, accepting the cost that CLT cannot certify semantic task quality—only graph-level closure. We chose one-round conflict resolution with a minimal blocking set over iterative negotiation because membership churn is frequent in long-horizon SMAT runs and multi-round negotiation would dominate cost, accepting the cost that unresolvable conflicts are rejected rather than repaired. A domain expert would not describe CLT as a variant of AOP: AOP's meta-agent decomposes queries and scores sub-tasks with a reward model (E3, E7), whereas CLT performs no decomposition and no learned scoring—it verifies a graph invariant distributed across members. It is also not a variant of AgentNet's dynamic topology (E9, E11), which adapts connectivity by retrieval-based specialization without any closure check on task preconditions.

**Why it measures what we claim.** The witness bitvector's `solvable` bit measures the motivation-level concept of solvability because the assumption that every sub-task's capability requirement is explicitly declared in the ledger makes local owner-existence equivalent to global solvability; this assumption fails when a sub-task's true capability requirement is implicit in natural-language instructions, in which case the bit reflects only declared-capability coverage rather than actual solvability. The `nonredundant` bit measures non-redundancy because the assumption that sub-tasks with identical precondition sets and capability requirements are interchangeable makes duplicate detection equivalent to redundancy; this assumption fails when two sub-tasks share a signature but differ in output semantics, in which case the bit flags a false redundancy. The digest agreement across members measures distributed consistency because the assumption that all members apply the same deterministic `apply_event` and `propagate_preconditions` functions makes hash equality equivalent to ledger convergence; this assumption fails under message loss or non-deterministic ordering, in which case disagreement reflects transport failure rather than genuine closure violation. The `contract_hashes` comparison measures declaration agreement because the assumption that all members hold the same declaration for each node makes hash equality equivalent to a shared contract; this assumption fails when a member's ledger is stale, in which case the hash mismatch reflects ledger divergence rather than a closure violation.

## Contribution

['A distributed closure-ledger protocol (CLT) that replaces centralized task decomposition and reward-model evaluation with per-member partial-order ledgers and a quorum witness check for solvability and non-redundancy.', 'A lightweight consensus-and-repair procedure for membership changes (join, pause, resume, leave) that commits a ledger revision only when a closure witness is agreed or locally repairable, otherwise rejecting with a minimal blocking precondition set.', "An empirical characterization of how often SMAT-style membership churn produces closure violations and how CLT's rejection/repair rates trade off against coordination cost across long-horizon tasks."]

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | SMAT's ProgramBench, SWE-sweep, Terminal-Bench 4.1 | Long-horizon tasks with frequent membership churn |
| Primary metric | Closure-valid commit rate per membership event | Directly measures the claimed invariant, not task score |
| Secondary metric | Downstream task success rate on ProgramBench/SWE-sweep | Tests whether closure-invalid commits cause task failures |
| Baseline | Fixed-size decentralized team | Tests whether equal-authority churn handling is needed |
| Baseline | Orchestrator-led team | Tests whether central coordination masks closure failures |
| Baseline | Independent runs | Tests whether any coordination at all is required |
| Ablation-of-ours | CLT without closure witness | Isolates the structural check from the broadcast round |
| Ablation-of-ours | CLT under 5% packet loss | Separates transport-fault disagreement from closure violations |
| Calibration | Synthetic 200-instance suite with implicit capability requirements | Quantifies witness misclassification under assumption violation |

### Why this setup validates the claim

The central claim is that CLT's structural closure check, not the mere presence of multiple agents, is what preserves a consistent task ledger under membership churn. The three baselines partition that claim: fixed-size decentralized teams hold membership constant, so they test whether churn handling is the operative ingredient; orchestrator-led teams centralize the write, so they test whether the decentralized protocol is doing work beyond a single writer; independent runs test whether coordination contributes at all. The ablation removes the witness bitvector while keeping the broadcast round, so any gap between it and full CLT isolates the closure check specifically rather than the cost of communication. The packet-loss ablation is included because digest agreement measures distributed consistency only under the assumption that all members execute identical deterministic `apply_event`/`propagate_preconditions` functions over a reliable ordered broadcast; under 5% packet loss, disagreement reflects transport failure rather than closure violation, and this ablation separates the two causes. The synthetic 200-instance suite deliberately violates the declared-capability assumption (implicit capability requirements) to quantify how often the witness bit misclassifies. Closure-valid commit rate is the right primary metric because it is the property CLT asserts and the property the baselines lack: a team can score well on tasks while silently committing an unsolvable or redundant ledger, and a task-success metric would not distinguish those cases. Membership events are the unit of analysis because they are where the predicted failure mode lives.

### Expected outcome and causal chain

**vs. Fixed-size decentralized team** — On a case where a member leaves mid-run, the fixed-size team produces a ledger whose sub-tasks still name the departed owner, because its design assumes membership is static and it never re-checks owner-capability coverage. Our method instead recomputes the witness after applying the leave event and rejects or repairs the revision when solvability fails, because closure is checked on every event. We expect a visible gap in closure-valid commit rate concentrated on high-churn episodes, with near-parity on low-churn episodes, and a corresponding gap in downstream task success on ProgramBench/SWE-sweep episodes where closure-invalid commits occur.

**vs. Orchestrator-led team** — On a case where the orchestrator is unreachable or its task table drifts from members' local views, the orchestrator-led team produces commits that no member can independently verify, because consistency is asserted by one writer rather than witnessed. Our method instead requires witness-content agreement across members before committing, because the witness bitvector and contract hashes are computed locally and compared. We expect CLT to match the orchestrator on closure-valid commits in stable runs but to avoid the orchestrator's commit stalls and silent drift when the single writer is degraded.

**vs. Independent runs** — On a case where sub-tasks have cross-member preconditions, independent runs produce no shared ledger at all, because no coordination mechanism exists to propagate precondition edges. Our method instead propagates preconditions transitively and checks acyclicity before commit, because the DAG is the shared object. We expect independent runs to show near-zero closure-valid commits on coupled sub-task instances while CLT remains high, with the gap shrinking on fully independent sub-tasks.

**vs. CLT without closure witness** — On a case where a membership event introduces a duplicate sub-task signature, the ablated variant commits it because it broadcasts witness content but never evaluates non-redundancy. Our method instead flags and repairs the duplicate before commit, because the witness includes the nonredundancy bit. We expect the ablation to match full CLT on solvability but to fall behind specifically on redundancy-triggering events, isolating the witness as the source of the gain.

**vs. CLT under 5% packet loss** — On a case where a witness message is dropped, the packet-loss variant shows digest disagreement that is not attributable to any closure violation, because the reliable-ordered-broadcast assumption is violated. Our method under the same loss rate should show the same disagreement pattern, confirming that the disagreement is transport-induced; the gap between the two isolates the closure check from transport noise. We expect the packet-loss ablation to reduce closure-valid commit rate by a margin explained by message loss alone, not by witness logic.

**vs. Synthetic implicit-capability suite** — On the 200-instance suite where capability requirements are implicit in natural-language instructions, the witness bit is expected to misclassify solvability at a measurable rate because the declared-capability assumption is violated. This quantifies the boundary of the claim: CLT certifies declared-capability coverage, not semantic solvability, and the misclassification rate is the empirical size of that gap.

### What would falsify this idea

If CLT's closure-valid commit advantage over the fixed-size and orchestrator baselines is uniform across all episodes rather than concentrated on high-churn, precondition-coupled instances, then the witness check is not what produces the effect and the central claim is wrong. Likewise, if removing the closure witness leaves closure-valid commit rate unchanged, the structural check is doing no work; and if the packet-loss ablation shows disagreement indistinguishable from the full method, then digest agreement is measuring transport rather than closure.

## References

1. Self-Managing Agent Teams Achieve Collective Intelligence
