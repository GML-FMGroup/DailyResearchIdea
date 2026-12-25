# Credit-Assignment Invariance for Rewritten Evolutionary Loops via Typed Reward-Attribution Graphs

## Motivation

Across recursive self-improvement systems, the mapping from trajectory-level credit to the improvement operators that produced those trajectories is assumed fixed, so when the loop rewrites its own selection or mutation operators the credit signal silently refers to a stale operator set. Multivac-RSI's Unified Loop supports dynamic rewriting and recursive nesting of evolutionary algorithms, but its abstract reports no mechanism that re-derives operator fitness after a rewrite, and AgentEvolver's self-attributing mechanism assigns differentiated trajectory-state rewards under a fixed policy assumption. The root cause is structural: credit is stored as scalars attached to trajectories rather than as a typed attribution structure that names which operator version consumed which trajectory state, so a rewrite cannot be checked for invariance and the Unified Gate's scalar signal becomes an exogenous ground truth rather than one evidence node.

## Key Insight

If every trajectory-state reward is recorded as a typed edge in a reward-attribution graph whose operator-version nodes are the only consumers of that credit, then a loop rewrite is credit-assignment invariant exactly when re-deriving operator fitness from the rewritten graph's trajectory structure reproduces the pre-rewrite operator-fitness ranking, making invariance a checkable structural property of the graph rather than an assumption about a fixed policy.

## Method

**What it is.** CAIL (Credit-Assignment Invariance Layer) is a typed reward-attribution graph layer inserted inside the Unified Loop of Multivac-RSI. Its inputs are (i) the loop's trajectory stream with per-state differentiated rewards, (ii) the Unified Gate's scalar signal, and (iii) a rewrite event emitted when the loop composes or rewrites a selection/mutation operator; its outputs are (a) an operator-fitness vector re-derived from graph structure, (b) a boolean invariance verdict with a counterexample witness when the verdict is false, and (c) a rewritten graph in which every operator node is versioned and every credit edge is typed.

**Load-bearing assumption (stated explicitly).** CAIL assumes that operator fitness is a structural function of trajectory-state credit alone, independent of operator identity, so that re-deriving f(o_v) from the post-rewrite attribution graph and comparing rankings against the pre-rewrite graph is a valid test of credit-assignment invariance. This assumption fails when a rewrite changes trajectory DAG topology so that the same operator version consumes structurally different states — which a selection/mutation rewrite does by construction. To keep the invariance verdict from conflating topology-induced re-ranking with stale-credit misattribution, CAIL therefore evaluates invariance against a topology-matched counterfactual control graph G_post^null (Phase 3) and reports topology-shift magnitude as an explicit covariate (Phase 3b).

**How it works.**

```pseudocode
# Graph schema: nodes = {TrajectoryState s, OperatorVersion o_v, GateSignal g}
# Typed edges: CONSUMED_BY(s -> o_v, weight w), PRODUCED_BY(s -> o_v),
#              GATE_OBSERVED(g -> s, scalar z), DERIVED_FITNESS(o_v -> f)
# Hyperparameters: depth cap D=8; rank-correlation threshold tau=0.9;
#                  topology-shift covariate delta_topo; sensitivity grid
#                  D in {4,8,16}, tau in {0.7,0.8,0.9,0.95}

PHASE 1  INGEST(trajectory tau, rewards r, gate signal z):
    for each state s in tau:
        create node TrajectoryState(s)
        create node GateSignal(z_s) and edge GATE_OBSERVED(g -> s, z_s)   # gate is ONE node, not ground truth
        for each operator version o_v that produced or consumed s:
            add edge CONSUMED_BY(s -> o_v, weight = r_s)                 # typed credit, not scalar

PHASE 2  DERIVE_FITNESS(graph G):
    for each operator node o_v:
        f(o_v) = sum over CONSUMED_BY edges (s -> o_v) of w(s,o_v) * phi(s, o_v)
        where phi(s, o_v) = version-conditioned structural credit of state s
        for operator version o_v = mean over PRODUCED_BY descendants of s
        (restricted to descendants reachable through o_v's own versioned
        edges) of normalized gate-observation z, computed by backward
        traversal of the trajectory DAG (depth cap D=8)
    return f

PHASE 3  ON_REWRITE(G, rewrite R):
    G_pre  = G
    G_post = apply_rewrite(G, R)          # rewrites selection/mutation operators; versions bumped
    # topology-matched counterfactual control: bump operator versions but hold
    # the consumed-state distribution fixed at the pre-rewrite distribution
    G_post_null = apply_rewrite(G, R, hold_consumption_distribution = G_pre)
    f_pre       = DERIVE_FITNESS(G_pre)
    f_post      = DERIVE_FITNESS(G_post)
    f_post_null = DERIVE_FITNESS(G_post_null)
    # invariance check: post-rewrite fitness must agree with the topology-matched
    # control, not with the pre-rewrite graph (which differs in DAG topology)
    verdict = (rank_correlation(f_post, f_post_null) >= 0.9) and
              (no operator node in G_post lacks a CONSUMED_BY edge) and
              (every GATE_OBSERVED edge in G_post points to a state reachable
               from a versioned operator node)
    # topology-shift covariate: how much the rewrite changed consumed-state structure
    delta_topo = 1 - rank_correlation(f_pre, f_post_null)
    if not verdict:
        witness = minimal subgraph of G_post where f_post vs f_post_null ranking flips
        return (verdict=False, witness, G_post, delta_topo)
    return (verdict=True, None, G_post, delta_topo)

PHASE 3b  ATTRIBUTION OF FLIP (triggered whenever verdict=False):
    # separate stale-credit flips from topology-induced re-ranking using delta_topo
    if delta_topo >= 0.1:
        label flip as topology-shift-dominated; report delta_topo alongside witness
    else:
        label flip as credit-staleness-dominated

PHASE 4  CONSISTENCY RE-DERIVATION (triggered whenever verdict=False):
    # re-derive operator fitness from trajectory structure alone, ignoring
    # the gate node, and compare against gate-inclusive fitness
    f_struct = DERIVE_FITNESS(G_post with all GATE_OBSERVED edges masked)
    if rank_correlation(f_struct, f_post) < 0.9:
        flag gate-dependence: the gate signal is load-bearing for fitness,
        not merely one node; record as attribution anomaly for the loop.
    else:
        accept G_post and continue.
```

**Why this design.** We chose a typed graph with explicit CONSUMED_BY edges over a flat reward vector because a flat vector cannot name which operator version consumed a trajectory state, so a rewrite cannot be checked for invariance; accepting the cost that graph construction adds per-state bookkeeping overhead. We chose to make the Unified Gate's scalar signal a GATE_OBSERVED node rather than an exogenous fitness term because treating it as ground truth would let the gate mask stale credit after a rewrite; accepting the cost that fitness derivation now requires a backward traversal with depth cap D=8 rather than a single lookup. We chose a rank-correlation invariance threshold (0.9) over exact equality because stochastic evolutionary operators legitimately perturb fitness magnitudes across rewrites; accepting the cost that small genuine ranking reversals below the threshold are not flagged. We chose to trigger the consistency re-derivation only on verdict=False rather than on every rewrite because full graph re-derivation is expensive and the invariance check already localizes anomalies; accepting the cost that gate-dependence anomalies that do not flip rankings go undetected until a later rewrite. We chose to compare f_post against a topology-matched control graph G_post_null rather than against f_pre because a selection/mutation rewrite changes which states are consumed by construction, so f_pre vs f_post would conflate legitimate topology-induced re-ranking with stale-credit misattribution; accepting the cost that each rewrite requires constructing and deriving fitness on a second control graph, and that delta_topo must be reported as a covariate. A domain expert would not describe CAIL as a variant of AgentEvolver's self-attributing mechanism, because AgentEvolver assigns differentiated rewards under a fixed policy and never re-derives operator fitness from trajectory structure after the policy or operator set changes, whereas CAIL's load-bearing operation is the post-rewrite re-derivation and invariance verdict over versioned operator nodes.

**Why it measures what we claim.** The rank correlation between post-rewrite operator fitness and the topology-matched control's operator fitness measures credit-assignment invariance because the assumption that operator fitness is a structural function of trajectory-state credit (not of operator identity) makes agreement under held-constant consumption distribution equivalent to invariance; this assumption fails when a rewrite changes the trajectory DAG topology so that the same operator version consumes structurally different states, in which case the correlation reflects DAG-topology shift rather than credit misattribution — which is why delta_topo is reported as an explicit covariate and flips with delta_topo >= 0.1 are labeled topology-shift-dominated. The GATE_OBSERVED node's contribution to phi(s, o_v) measures the gate signal's evidentiary role because the assumption that gate observations are one evidence source among trajectory-structure evidence makes masking them a valid counterfactual for gate-dependence; this assumption fails when the gate is the only source of outcome information for a state, in which case the masked re-derivation reflects missing evidence rather than gate over-reliance. The minimal-subgraph witness measures the localization of credit misattribution because the assumption that ranking flips are caused by a minimal connected set of CONSUMED_BY edges makes the witness a causal explanation; this assumption fails when multiple disjoint subgraphs jointly cause a flip, in which case the witness reflects one contributing component rather than the full cause.

## Contribution

(1) CAIL, a typed reward-attribution graph layer that makes credit-assignment invariance a checkable structural property of rewritten evolutionary loops by versioning operator nodes and re-deriving operator fitness from trajectory structure. (2) A design principle: treating the Unified Gate's scalar signal as one evidence node in the attribution graph rather than an exogenous fitness term, with a masked re-derivation consistency check that flags gate-dependence anomalies. (3) A rewrite-invariance verdict with minimal-subgraph counterexample witnesses that localize credit misattribution to specific CONSUMED_BY edges.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | Multivac-RSI rewrite-event traces (all four domains: scientific discovery, computer use, embodied manipulation, network optimization) | Native source of operator rewrites and gate signals |
| Dataset (pilot) | Network-optimization domain subset only | Validates pipeline before scaling to all four domains |
| Primary metric | Post-rewrite credit-attribution error rate, scored against a held-out oracle of true operator performance | Directly measures stale or misattributed operator credit, not loop self-consistency |
| Secondary metric | Topology-shift covariate delta_topo = 1 - rank_correlation(f_pre, f_post_null) | Separates topology-induced re-ranking from stale-credit flips |
| Secondary metric | Invariance-verdict precision/recall against oracle-labeled stale-credit events | Tests whether the verdict predicts real misattribution |
| Baseline | Multivac-RSI Unified Loop (unmodified) | Tests whether a graph layer is needed at all |
| Baseline | AgentEvolver self-attributing rewards | Tests fixed-policy differentiated-reward attribution |
| Baseline | Flat scalar reward vector | Tests whether typing and versioning matter |
| Ablation-of-ours | CAIL without rewrite re-derivation | Isolates the load-bearing invariance check |
| Ablation-of-ours | CAIL with f_pre vs f_post comparison (no topology-matched control) | Isolates the topology-shift confound |
| Sensitivity grid | D in {4,8,16}, tau in {0.7,0.8,0.9,0.95} | Shows verdict is not an artifact of hyperparameters |

### Why this setup validates the claim

The central claim is that credit assignment must be re-derived from trajectory structure after an operator rewrite, and that a typed, versioned attribution graph is what makes this possible. Multivac-RSI rewrite-event traces are the right dataset because they are the only source that pairs live operator rewrites with gate signals and per-state rewards, so a misattribution can be scored against a held-out oracle of true operator performance rather than against the loop's own pre-rewrite output. The unmodified Unified Loop baseline tests whether the problem exists at all; AgentEvolver's self-attributing rewards test whether differentiated rewards under a fixed policy already suffice; the flat reward vector tests whether typing and operator versioning are doing real work rather than decoration. The ablation removes only the post-rewrite re-derivation, so any gap between it and full CAIL is attributable to the invariance check rather than to graph bookkeeping. The second ablation replaces the topology-matched control with the naive f_pre vs f_post comparison, so any gap between it and full CAIL is attributable to the topology-shift confound. Credit-attribution error rate is the right primary metric because the predicted effect is silent and structural: a stale credit edge produces no accuracy drop on the benchmark, only wrong operator fitness, which the error rate surfaces directly. The pilot on the network-optimization domain validates the pipeline before scaling to all four domains, and the sensitivity grid over D and tau shows that conclusions are not artifacts of these hyperparameters.

### Expected outcome and causal chain

**vs. Multivac-RSI Unified Loop (unmodified)** — On a case where the loop rewrites a selection operator mid-run, the unmodified loop carries forward fitness computed under the old operator set because it has no representation of which operator version consumed which state. Our method instead attaches typed CONSUMED_BY edges to versioned operator nodes and re-derives fitness after the rewrite against a topology-matched control, so stale credit is replaced by structural credit. We expect the unmodified loop's attribution error to climb sharply after the first rewrite while CAIL's stays flat, with the gap concentrated in the post-rewrite window rather than in the pre-rewrite prefix.

**vs. AgentEvolver self-attributing rewards** — On a case where the policy or operator set changes after rewards were assigned, AgentEvolver's differentiated rewards remain tied to the fixed policy that produced them because its attribution never re-derives from trajectory structure. Our method instead re-derives operator fitness from the post-rewrite DAG and checks ranking invariance against the topology-matched control, so credit follows the new operator versions. We expect AgentEvolver to match CAIL before any rewrite and diverge after rewrites, with the divergence largest on operators whose consumed-state distribution shifted most.

**vs. Flat scalar reward vector** — On a case where two operator versions consume overlapping trajectory states, the flat vector cannot name which version consumed which state, so a rewrite leaves both versions with indistinguishable credit. Our method instead types each credit edge to a specific operator version, so the rewrite bumps versions and the ranking check can localize the flip. We expect the flat vector to show near-chance operator-fitness ranking after rewrites while CAIL preserves ranking, with the gap appearing only on the overlapping-consumption subset.

**vs. CAIL without rewrite re-derivation (ablation)** — On a case where a rewrite bumps operator versions, the ablation keeps pre-rewrite fitness and never re-derives, so its attribution error should match the unmodified loop's post-rewrite error. We expect full CAIL to beat the ablation only in the post-rewrite window, confirming that the invariance check is the load-bearing mechanism.

**vs. CAIL with f_pre vs f_post comparison (ablation)** — On a case where a selection rewrite changes which states are consumed, the naive comparison conflates topology-induced re-ranking with stale-credit misattribution. We expect the naive comparison to produce false-positive invariance failures on high-delta_topo rewrites, while the topology-matched control's verdict precision/recall against oracle-labeled stale-credit events is higher, with the gap concentrated on rewrites where delta_topo >= 0.1.

### What would falsify this idea

If CAIL's attribution-error advantage appears uniformly across pre-rewrite and post-rewrite windows rather than concentrating after rewrites, the invariance check is not the cause of the gain. If the ablation without re-derivation matches full CAIL on post-rewrite error, the load-bearing mechanism claim is wrong. If the topology-matched control's verdict precision/recall does not exceed the naive f_pre vs f_post comparison on high-delta_topo rewrites, the topology-shift confound is not the cause of the naive comparison's errors.

## References

1. Multivac-RSI: Enabling General Recursive Self-Improvement with a Unified Loop and Gate
2. AgentEvolver: Towards Efficient Self-Evolving Agent System
3. AlphaEvolve: A coding agent for scientific and algorithmic discovery
