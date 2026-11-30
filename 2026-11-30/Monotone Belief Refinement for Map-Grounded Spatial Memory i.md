# Monotone Belief Refinement for Map-Grounded Spatial Memory in Embodied Navigation

## Motivation

Across the spatial-memory navigation literature, memory is accumulated as a store indexed by task relevance or novelty rather than maintained under any formal consistency constraint: SuperNav-1.5 annotates an area-segmented occupancy map with agent-maintained memory nodes but specifies no closure property ensuring that repeated query–update cycles over the same region stay mutually consistent, and 3DLLM-Mem fuses episodic features by relevance-driven attention with no reconciliation between successive fused states. The root cause is structural — because node annotations are overwritten by whatever the latest observation implies, a single noisy or partially occluded re-observation can silently contradict a previously grounded annotation, and later queries then route on an inconsistent map with no record of the contradiction. This is the meta-level bottleneck: every generation treats memory as an append/overwrite buffer, so cross-entry reconciliation is never a first-class operation.

## Key Insight

If each memory node's annotation is constrained to move only upward in a per-node partial order of informational refinement — with any contradicting observation forced through an explicit retraction that is itself recorded — then the memory store becomes a monotone lattice whose state at any time is a well-defined join of its evidence, making repeated query–update cycles order-independent and therefore consistent by construction.

## Method

**What it is.** We introduce MOBIUS (Monotone Belief-Invariant Update Scheme), a drop-in replacement for the node-update and query-time reconciliation layer of SuperNav-1.5's structured spatial memory. Its inputs are the stream of (observation, pose, grounded candidate annotation) triples produced by the existing perception/grounding front-end plus the current belief lattice over the area-segmented occupancy map; its outputs are (i) a per-node belief state in a fixed lattice, (ii) an executable route to any queried node whose belief clears a commitment threshold, and (iii) an explicit retraction log whenever a contradiction is admitted.

**Load-bearing assumption (stated explicitly).** The per-node product lattice L = O × S × H with componentwise order is assumed to faithfully encode informational containment, so that incomparability under ⊑ corresponds to genuine physical contradiction (e.g., occupied vs. free at the same footprint) rather than to pose-prior drift, projection error, or grounding mislabeling. This assumption is load-bearing: if it fails, RETRACT fires on correct observations and the order-invariance property guarantees only that the map is consistently wrong. To make the assumption testable and to bound its failure, we condition the lattice element on a pose-uncertainty term and gate retraction on pose consistency, as specified below.

**How it works.** Each memory node n carries a belief state b_n drawn from a product lattice L = O × S × H × P, where O is a 3-level occupancy posterior (free / occupied / unknown) over the node's footprint, S is a 3-level semantic-agreement level (confirmed / tentative / conflicting), H is an evidence-history counter capped at K=8, and P is a 3-level localization-confidence level (high / medium / low) derived from the pose covariance projected onto the node footprint. The lattice order ⊑ is componentwise: refinement means occupancy moving unknown→free or unknown→occupied, semantic moving tentative→confirmed, history monotonically non-decreasing up to K, and localization confidence moving low→medium→high. Update and query share one reconciliation operator. Monotonicity is formally restricted to O × S × P; the capped counter H is not a lattice component with unbounded refinement, and we state that order-invariance of the committed map holds under the restricted lattice O × S × P, with H serving only as a bounded evidence-mass tie-breaker that does not affect the join/meet result.

```pseudocode
# ---- per node n, on each query-update cycle ----
# observation o_t = (pose, grounded candidate annotation a_t, confidence-free mask m_t, pose_covariance Sigma_t)

function RECONCILE(n, a_t, m_t, Sigma_t):
    # 1. project observation into node frame using stored pose prior
    a_proj = PROJECT_TO_NODE(a_t, n.pose_prior, m_t)

    # 2. compute pose-uncertainty level for this projection
    p_t = POSE_CONFIDENCE(Sigma_t, n.footprint_scale)  # high if sigma < 0.1 * footprint_scale, medium if < 0.5 * footprint_scale, else low

    # 3. compute join candidate: least upper bound of current belief and observation
    b_join = LUB(n.b, LIFT(a_proj, p_t))          # LIFT maps raw annotation + pose confidence to lattice element

    # 4. monotonicity test: is the join an upper bound of current belief?
    if n.b ⊑ b_join:                          # refinement, always admissible
        n.b = b_join
        n.h = min(n.h + 1, K)
        return REFINE

    # 5. contradiction: observation is INCOMPARABLE to current belief
    #    (e.g., current=occupied, observation=free) -> gate on pose confidence
    if p_t == LOW:
        # high pose uncertainty: defer, do not demote or reset H
        n.deferred_log.append((t, n.b, a_proj, p_t, reason=DEFERRED_HIGH_POSE_UNCERTAINTY))
        return DEFERRED

    # 6. pose-consistent contradiction: require explicit retraction
    n.retraction_log.append((t, n.b, a_proj, p_t, reason=INCOMPARABLE))
    n.b = RETRACT(n.b, a_proj)               # demote to the greatest lower bound on O x S x P
    n.s = CONFLICTING                        # mark node as untrusted for routing
    n.h = 0                                  # reset evidence history
    return RETRACTED

# ---- query time: route only through committed nodes ----
function QUERY(goal_node):
    if goal_node.b.s == CONFIRMED and goal_node.b.o != UNKNOWN and goal_node.b.p != LOW:
        return ROUTE(goal_node)              # executable geometric route
    else:
        return FRONTIER_GUIDE(goal_node)     # fall back to exploration
```

**Why this design.** We chose a fixed finite lattice (3×3×capped-counter×3) over a continuous Bayesian posterior because the monotonicity test `n.b ⊑ b_join` must be decidable in constant time inside the agent's query–update loop, accepting the cost that fine-grained occupancy gradations are quantized away; a continuous posterior would make the refinement test itself require inference and would reintroduce the very inconsistency we are removing. We chose an explicit retraction log over silent overwrite because the structural point of the invariant is that contradictions become *auditable events* rather than invisible state changes, accepting the cost of unbounded log growth (mitigated by the K=8 history cap per node). We chose to demote conflicting nodes to the lattice bottom (greatest lower bound) rather than to the latest observation because demotion preserves the property that no node's belief ever asserts more than its surviving evidence supports, accepting the cost that a single bad observation can temporarily un-commit a genuinely correct node and force re-exploration. We added the pose-confidence component P and the DEFERRED gate because the load-bearing assumption (incomparability implies physical contradiction) fails under pose-prior drift; gating retraction on pose consistency removes the assumption that incomparability always implies physical contradiction, at the cost that high-uncertainty contradictions are logged but not acted upon until relocalization tightens. Unlike 3DLLM-Mem, whose working-memory tokens attend over episodic features with no cross-step consistency constraint, and unlike a generic Bayesian-filter or occupancy-grid SLAM update (the closest named prior), MOBIUS does not merely fuse evidence — it makes the *order* of evidence application irrelevant to the final committed map, which fusion-based filters do not guarantee under non-commuting noisy updates.

**Why it measures what we claim.** The component `n.b ⊑ b_join` measures *refinement admissibility* because the assumption is that the lattice order is a faithful encoding of informational containment (a confirmed-occupied node genuinely contains more information than a tentative one); this assumption fails when a grounding front-end systematically mislabels a region, in which case the order reflects labeler bias rather than evidence, and the invariant silently ratifies wrong beliefs. The component `RETRACT` measures *contradiction handling* because the assumption is that incomparability in the lattice corresponds to genuine physical contradiction (occupied vs. free at the same footprint); this fails when pose-prior drift makes a correct observation project into the wrong node frame, in which case retraction reflects localization error rather than scene change — the DEFERRED gate on `p_t == LOW` is the concrete mechanism that prevents this failure from triggering demotion. The component `n.s == CONFIRMED` as the routing gate measures *commitment readiness* because the assumption is that confirmed-semantic + known-occupancy + non-low pose confidence is necessary and sufficient for a node to yield an executable route; this fails for nodes whose route is geometrically blocked by a neighbor's occupancy, in which case the gate reflects local node state rather than global traversability.

## Contribution

(1) MOBIUS, a monotone belief-refinement invariant and reconciliation operator layered onto SuperNav-1.5's map-grounded memory nodes, turning the accumulating store into a partially ordered belief lattice with explicit retraction semantics. (2) A design principle — order-independence of the committed map under repeated query–update cycles — that follows from the lattice construction and distinguishes it from relevance-driven memory fusion. (3) A retraction-log audit artifact enabling post-hoc diagnosis of where and why the agent's spatial memory changed its mind.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | 3DMem-Bench multi-session object-goal split | Long-horizon, cross-session memory is the target regime |
| Primary metric | Success rate on successive-goal episodes | Directly measures committed-map correctness over time |
| Secondary metric | Failure decomposition (map-state vs. perception vs. planning) | Tests whether order-dependent node states dominate failures |
| Baseline | SuperNav-1.5 (unmodified) | Tests whether monotone reconciliation beats its update layer |
| Baseline | 3DLLM-Mem | Tests whether cross-step consistency beats attention fusion |
| Baseline | Occupancy-grid Bayesian filter | Tests whether order-invariance beats plain fusion |
| Baseline | ATMS (Assumption-Based Truth Maintenance) | Tests whether monotone reconciliation beats classical truth maintenance |
| Ablation-of-ours | MOBIUS minus retraction log | Isolates the contribution of auditable contradiction handling |
| Ablation-of-ours | MOBIUS minus pose-confidence gate (P fixed to HIGH) | Isolates the contribution of the DEFERRED gate under pose drift |

### Why this setup validates the claim

The central claim is that making evidence-application order irrelevant to the final committed map yields more reliable routes across sessions and successive goals. 3DMem-Bench's multi-session, successive-object-goal structure is the only setting where order-of-arrival differences actually manifest, so it is the right substrate; a single-session benchmark would let a fusion baseline look equivalent by accident. Success rate on successive-goal episodes is the right metric because it is sensitive to a single mis-committed node poisoning a later route — exactly the failure the invariant is meant to prevent — whereas per-step localization error would average that away. The failure-decomposition diagnostic is the right secondary metric because it directly tests the assumption that route failures on multi-session episodes are dominated by contradictory node states rather than by perception or planning errors; without it, a uniform gain across subsets would not establish that the invariant is doing the causal work. SuperNav-1.5 tests the sub-claim that monotone reconciliation beats its native update layer; 3DLLM-Mem tests the sub-claim that a cross-step consistency constraint beats attention-based episodic fusion; the Bayesian filter tests the sub-claim that order-invariance is not already delivered by fusion; ATMS tests the sub-claim that the specific product-lattice join/meet operator is not merely a reimplementation of classical truth maintenance. The retraction-log ablation isolates whether the retraction log contributes beyond mere demotion, distinguishing "auditable contradiction" from "quiet reset"; the pose-confidence-gate ablation isolates whether the DEFERRED mechanism prevents spurious retractions under pose drift.

### Expected outcome and causal chain

**vs. SuperNav-1.5 (unmodified)** — On a case where a second session revisits a room whose furniture moved, the baseline's image-text and map-grounded nodes are overwritten or blended without an order-invariant rule, so a stale occupied footprint can survive into the committed map and block a later route. Our method instead detects incomparability at that node, demotes it to the lattice bottom, and forces frontier re-exploration only there, so we expect a noticeable success-rate gap concentrated on multi-session revisit episodes with parity on single-session ones. The failure-decomposition diagnostic should show that a larger fraction of baseline failures on revisit episodes are attributed to map-state causes than to perception or planning causes.

**vs. 3DLLM-Mem** — On a case where a long trajectory accumulates many observations of the same doorway across hours, the baseline's working-memory tokens attend over episodic features with no consistency constraint, so contradictory doorway states can both remain salient and the planner flips between them. Our method instead makes the doorway's belief a single lattice element whose final value is order-invariant, so the planner sees one committed state; we expect fewer route-reversal failures and a modest but consistent success-rate edge on long-horizon episodes.

**vs. Occupancy-grid Bayesian filter** — On a case where a noisy pose prior and a correct observation arrive in different orders across two runs, the baseline's non-commuting updates yield different posteriors for the same evidence set, so success depends on arrival order. Our method instead returns the same committed map regardless of order by construction, so we expect a variance-reduction signature: similar mean success but visibly tighter spread across order-permuted replays, with the largest gain on the noisiest-pose subset. The pose-confidence-gate ablation should show that without the DEFERRED gate, the variance reduction is offset by spurious retractions under high pose uncertainty.

**vs. ATMS** — On a case where multiple assumptions (grounding labels, pose estimates) support contradictory node states, ATMS maintains all consistent assumption sets but does not impose a per-node partial order that makes the committed map order-invariant; we expect MOBIUS to match ATMS on auditability (both log contradictions) but to outperform on success rate for successive-goal episodes because the lattice join/meet operator yields a single committed state per node rather than a set of assumption environments that the planner must disambiguate.

### What would falsify this idea

If the gain over SuperNav-1.5 and the Bayesian filter is uniform across single-session and multi-session subsets rather than concentrated on the revisit/contradiction episodes where the predicted failure mode lives, the invariant is not doing the causal work claimed. Likewise, if the retraction-log ablation matches full MOBIUS on contradiction-heavy episodes, the auditable-contradiction mechanism is inert; and if the failure-decomposition diagnostic shows that map-state causes account for less than 20% of baseline failures on multi-session episodes, the addressable failure mass is too small to support the success-rate claim.

## References

1. SuperNav-1.5: Structured Spatial Memory For Agentic Navigation Systems
