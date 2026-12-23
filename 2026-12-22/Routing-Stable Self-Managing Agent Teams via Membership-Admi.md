# Routing-Stable Self-Managing Agent Teams via Membership-Admitted Potential Certificates

## Motivation

SMAT makes membership and organizing decisions peer-governed, but its abstract gives no mechanism that keeps task routing well-defined while members concurrently join, pause, resume, or leave; AgentNet instead removes this problem by routing through a dynamically evolving DAG, and AOP/MetaAgent externalize routing validity to a meta-agent or finite-state control layer. Thus the shared structural gap is that decentralized membership authority is separated from any routing-stability invariant, so a team can change its membership faster than its task-routing state can converge.

## Key Insight

A monotone routing potential defined on the current membership graph makes concurrent membership decisions safe exactly when each admitted decision preserves a bounded churn condition and supplies a routing-convergence certificate, so routing validity becomes a peer-verifiable admission invariant rather than a property of a central controller.

## Method

### **What it is**

We introduce **MAP-Cert** (Membership-Admitted Potential Certificates), a peer-to-peer admission protocol for self-managing agent teams. Its inputs are the current membership graph $G_t=(V_t,E_t)$, each member's local task-routing state $r_i^t$, a candidate membership event $e$ (join, pause, resume, or leave), and a bounded churn budget $B$. Its outputs are an admit/reject decision for $e$ together with an updated routing state $r^{t+1}$ and a certificate $C_e$ that every member can verify locally. MAP-Cert does not choose tasks; it constrains when membership may change so that task routing remains well-defined and convergent under concurrent peer decisions.

**Load-bearing assumption (stated explicitly).** MAP-Cert assumes that the scalar, graph-local routing potential $P(G,r)=\sum_{(a,b)\in E} w_{ab}\, d(r_a,r_b)$ is a sufficient statistic for task-routing quality on the current graph, so that a non-positive potential change $\Delta P\le 0$ under a membership event is equivalent to that event not degrading routing validity or convergence. This assumption fails when a membership event changes task semantics (e.g., a new member brings a task type absent from the current routing state), in which case $\Delta P$ reflects only graph-local disagreement and not true routing quality. To make the admission invariant sound even when the potential is not a sufficient statistic, MAP-Cert gates admission on a task-conditioned feasibility witness in addition to $\Delta P\le 0$: the admitting event must supply, for each affected routing path, an explicit reachability/capacity witness (a matching or flow certificate showing every currently queued task still has an assigned member with positive slack under the new graph), and admission requires both the witness to exist and $\Delta P\le 0$. This is a richer certificate message, not a new mechanism.

### **How it works**

```pseudocode
# MAP-Cert: peer-verifiable membership admission for SMAT
# State per member i: r_i (routing state), G (known membership graph),
#                     P (current potential), lam (decay), B (churn budget)
# Concrete definitions:
#   r_i in {0,1}^{|T|}  task-queue indicator over the shared task-type set T
#   d(r_a, r_b) = ||r_a - r_b||_1  (L1 distance over task-queue indicators)
#   w_ab = 1 / (1 + deg(a) + deg(b))  (inverse-degree edge weight, normalized)
#   slack_a(r_a, G) = cap_a - sum_{t in T} r_a[t]  (cap_a = per-member task capacity)
#   project(r_i, G') = clip r_i to the task types reachable in G' (zero out
#                      indicators for task types with no incident edge in G')
#   tau = 0.1 * median_slack (fixed, reported)
#   eta = 0.2, eps = 1e-3, B = 0.25 (fraction of edges changed per event)

1. RECEIVE candidate event e = (type, member j, edges E_new)
2. COMPUTE tentative graph G' = apply(G, e)
3. COMPUTE local routing potential
       P_i(G', r_i) = sum_{(a,b) in E'} w_ab * d(r_a, r_b)
   where w_ab is the edge weight and d is the routing distance
   between routing states (L1 distance over task-queue indicators)
4. COMPUTE certificate components:
       delta_P = P_i(G', r_i) - P_i(G, r_i)
       churn   = |E' symmetric_difference E| / max(1, |E|)
       margin  = min_{a in V'} slack_a(r_a, G')
       witness = flow_certificate(G', r, cap)   # matching/flow over queued tasks
   where slack_a is the member's remaining routing capacity and witness
   is an explicit reachability/capacity certificate for every affected
   routing path (each queued task has an assigned member with positive slack)
5. CHECK admission invariant:
       ADMIT iff  delta_P <= 0
              AND churn <= B
              AND margin >= tau
              AND witness is valid
   with tau = 0.1 * median_slack (fixed, reported)
6. IF ADMIT:
       broadcast (e, delta_P, churn, margin, witness, signature_i)
       commit G <- G', r_i <- project(r_i, G')
   ELSE:
       broadcast REJECT(e, violated_component)
7. CONCURRENT DECISIONS:
       collect votes until quorum q = ceil(0.5 * |V'|) + 1
       ADMIT globally iff all q voters report ADMIT and
       max_voter(delta_P) <= 0 and max_voter(churn) <= B and
       all q voters validate the same witness
8. ON GLOBAL ADMIT:
       run one synchronous routing-relaxation step
       r_i <- r_i - eta * grad_{r_i} P(G', r)   (eta = 0.2)
       recompute P and re-broadcast; stop when |delta_P| < eps (eps = 1e-3)
```

The protocol is deliberately local: each member computes the same potential from its known graph and routing state, and admission requires a quorum that agrees on the three certificate components plus the feasibility witness. The routing-relaxation step is a standard gradient step on the potential, not a new optimizer; the contribution is the admission invariant that gates membership changes.

### **Why this design**

We chose a **peer-verifiable potential certificate over a central router** because SMAT's defining property is equal authority over membership, and a central router would reintroduce the single control layer that AOP and MetaAgent already provide and that SMAT removes; the cost is that every member must maintain a consistent view of $G_t$, which we accept because the membership graph is small relative to task state and can be gossiped. We chose a **monotone potential ($\Delta P \le 0$) over a learned stability score** because monotonicity is checkable from local quantities and does not depend on calibration of an LLM confidence signal, accepting the cost that some beneficial but temporarily potential-increasing membership changes are rejected. We chose a **bounded churn condition ($churn \le B$) over unrestricted concurrent changes** because it caps the rate at which the routing state must re-converge, accepting the cost of reduced responsiveness to sudden task shifts. We chose a **quorum vote over a single proposer** because concurrent join/pause/resume decisions must be admitted only when a majority of the resulting membership agrees on the same certificate, accepting the cost of extra communication rounds. We chose a **task-conditioned feasibility witness alongside $\Delta P \le 0$** because the scalar potential is not a sufficient statistic for task-routing quality when a membership event changes task semantics; the witness makes the invariant sound in that case, accepting the cost of a richer certificate message. Unlike AgentNet, which routes tasks through a dynamically evolving DAG and thus makes routing validity a property of graph-mediated routing, MAP-Cert makes routing validity a property of membership admission itself; a domain expert would not describe MAP-Cert as a variant of AgentNet because AgentNet's invariant lives on the routing graph, whereas MAP-Cert's invariant lives on the membership-event admission decision and is verified by peers rather than by graph structure.

### **Why it measures what we claim**

The potential change $\Delta P$ measures **routing stability under a membership event** because, under the assumption that the routing state is a sufficient statistic for task-routing quality on the current graph, a non-positive potential change is equivalent to the event not increasing routing disagreement; this assumption fails when a membership event changes task semantics (e.g., a new member brings a task type absent from the current routing state), in which case $\Delta P$ reflects only graph-local disagreement and not true routing quality. The churn ratio measures **membership-change rate** because, under the assumption that routing relaxation converges at a rate bounded by the number of changed edges, capping churn caps the re-convergence work; this assumption fails when a single edge change alters a high-fan-in routing path, in which case churn understates the actual routing disruption. The slack margin measures **routing headroom** because, under the assumption that each member's routing capacity is an upper bound on the tasks it can hold without degradation, a positive margin means the member can absorb the event's routing load; this assumption fails when capacity is task-dependent, in which case margin reflects aggregate load rather than the specific tasks being routed. The feasibility witness measures **task-routing validity under the new graph** because, under the assumption that the witness is a valid matching/flow over currently queued tasks, its existence certifies that every queued task still has an assigned member with positive slack; this assumption fails when the witness is computed from a stale task queue, in which case the witness certifies feasibility of a superseded task set rather than the current one. The quorum agreement measures **peer-consensus on the certificate** because, under the assumption that members' local graphs are consistent at vote time, agreement implies a single global certificate; this assumption fails under message delay, in which case quorum agreement reflects stale views rather than a valid global invariant.

## Contribution

(1) MAP-Cert, a peer-verifiable membership-admission protocol that represents each member's task-routing state as a monotone potential over the current membership graph and admits join/pause/resume/leave events only when they preserve a bounded churn condition and a routing-convergence certificate. (2) A design principle for self-managing agent teams: routing stability under concurrent membership changes can be enforced at the membership-admission boundary rather than by a central router or a graph-level routing invariant, making the invariant local and checkable by every peer. (3) An open-source reference implementation and a configurable churn-budget/relaxation harness for evaluating membership-admission policies on SMAT-style teams.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | ProgramBench, SWE-sweep, Terminal-Bench 4.1 | Long-horizon team tasks with shifting membership needs |
| Dataset (synthetic) | 5–10 synthetic agents, controlled churn rates (0.05, 0.15, 0.30 per episode) and routing graphs (path, star, random) | Isolates admission invariant from LLM cost |
| Primary metric | Task success at matched token cost | Detects stability gains without buying them via extra compute |
| Secondary metric | Routing-relaxation rounds to convergence ($|\Delta P|<10^{-3}$) and failed/abandoned task rate | Directly measures routing thrash |
| Baseline | Orchestrator-led teams | Central single-mind control, no peer admission |
| Baseline | Fixed-size decentralized teams | Equal authority but static membership |
| Baseline | Unbounded-churn SMAT | Self-managing membership without admission gating |
| Baseline | MAP-Cert layered onto AgentNet-style DAG routing | Tests layering onto an existing framework |
| Ablation-of-ours | MAP-Cert with quorum check removed | Isolates peer-verification from potential gating |
| Ablation-of-ours | MAP-Cert with feasibility witness removed | Isolates task-conditioned witness from $\Delta P$ gate |
| Budget | 3 seeds per benchmark; token budget matched per task (reported per benchmark) | Reproducibility and cost control |

### Why this setup validates the claim

The central claim is that gating membership events on a peer-verifiable potential, churn, and slack certificate keeps task routing well-defined and convergent under concurrent peer decisions, so self-managing teams should convert their organizational flexibility into task success rather than into routing thrash. Each baseline isolates one sub-claim. Orchestrator-led teams test whether admission gating matters beyond centralized control; fixed-size decentralized teams test whether the gain comes from membership change at all or merely from decentralization; unbounded-churn SMAT tests whether the certificate, not churn alone, is what prevents instability. The AgentNet-layering baseline tests whether MAP-Cert can be layered onto an existing framework without redesigning its routing. The two ablations remove quorum verification and the feasibility witness respectively, testing whether peer agreement and the task-conditioned witness are load-bearing or decorative. Task success at matched token cost is the right primary metric because MAP-Cert's predicted benefit is fewer wasted re-convergence and communication rounds, so any stability gain must appear as more solved tasks at equal or lower cost; a metric that ignores cost could be satisfied by simply slowing membership changes. The synthetic simulation isolates the admission invariant from LLM cost, so the core claim can be validated cheaply before committing to the three expensive benchmarks. The three benchmarks span different horizons and membership pressures, so a gain concentrated where membership churn is frequent is diagnostic of the mechanism rather than of benchmark quirks.

### Expected outcome and causal chain

**vs. Orchestrator-led teams** — On a case where the team must reorganize mid-task after several members exhaust their routing capacity, the orchestrator-led baseline produces delayed or poorly sized reorganization because a single mind must observe, decide, and serialize every membership change. Our method instead admits pause and join events through the peer-verifiable certificate, so each member can trigger and verify reorganization locally. We expect MAP-Cert to show a noticeable success gap on long-horizon subsets with frequent capacity exhaustion, while remaining at parity on short tasks where membership never changes.

**vs. Fixed-size decentralized teams** — On a case where a long task requires temporarily adding a specialist and later shedding idle members, the fixed-size baseline produces either overloaded members or wasted capacity because its membership cannot adapt. Our method instead admits the join and later the leave through the same potential-and-slack certificate, keeping routing headroom positive throughout. We expect MAP-Cert to show a modest but consistent success advantage concentrated on tasks whose optimal team size shifts over time, with near-parity on tasks solvable by a fixed team.

**vs. Unbounded-churn SMAT** — On a case where several peers concurrently propose join and leave events during an active routing phase, the unbounded-churn baseline produces routing thrash because concurrent changes are committed without a shared monotone potential, so members relax against inconsistent graphs. Our method instead requires quorum agreement on the same certificate components before any change commits, so concurrent events are serialized into admitted, potential-non-increasing steps. We expect MAP-Cert to show fewer failed or abandoned tasks and lower token cost on high-concurrency subsets, with parity when churn is naturally low.

**vs. MAP-Cert layered onto AgentNet-style DAG routing** — On a case where an AgentNet-style DAG evolves its connectivity during a task, the DAG baseline routes through a dynamically evolving graph without a membership-admission invariant. Our method layers the same admission certificate onto the DAG's membership events without redesigning its routing. We expect MAP-Cert to reduce routing-relaxation rounds and failed tasks on high-churn subsets, with parity when the DAG is static.

**Ablation: quorum check removed** — On high-concurrency subsets, removing the quorum check should increase failed or abandoned tasks and routing-relaxation rounds, because concurrent events are no longer serialized into admitted, potential-non-increasing steps. If the ablation shows no change, peer verification is decorative.

**Ablation: feasibility witness removed** — On subsets where membership events introduce task types absent from the current routing state, removing the witness should increase failed tasks, because $\Delta P \le 0$ alone reflects only graph-local disagreement. If the ablation shows no change, the task-conditioned witness is decorative.

### What would falsify this idea

If MAP-Cert's advantage over unbounded-churn SMAT is uniform across subsets rather than concentrated where concurrent membership changes and routing-capacity exhaustion occur, then the certificate is not doing the causal work and the claim that admission gating stabilizes routing is unsupported. Likewise, if removing the quorum check or the feasibility witness changes nothing on high-concurrency or task-semantics-shift subsets, then peer verification or the task-conditioned witness is decorative and the central mechanism claim fails.

## References

1. Self-Managing Agent Teams Achieve Collective Intelligence
