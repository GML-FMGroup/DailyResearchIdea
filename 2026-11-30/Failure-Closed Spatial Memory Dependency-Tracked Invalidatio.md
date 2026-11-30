# Failure-Closed Spatial Memory: Dependency-Tracked Invalidation and Retraction for Executable Navigation Routes

## Motivation

Structured spatial memories in embodied navigation systems are treated as append-only reference stores: SuperNav-1.5 writes map-grounded memory nodes and executable geometric routes, 3DLLM-Mem fuses episodic memory tokens, and 3D-Mem incrementally grows Memory Snapshots, but none of these systems defines what happens to a stored entry when the environment that justified it changes or when relocalization against it fails. The structural root cause is that memory entries and the routes computed from them carry no recorded justification, so when one node becomes stale there is no mechanism to determine which other nodes and which executable routes were derived from it — invalidation cannot propagate, and the store silently remains 'closed' only under the false assumption that written entries stay valid. This is especially consequential for SuperNav-1.5 because its memory yields executable geometric routes, so a single stale node can silently corrupt every downstream route without any observable error.

## Key Insight

If every memory node and executable route records the exact set of antecedent nodes and observations that justified it, then invalidation becomes a graph reachability operation whose output is a provably failure-closed store — the set of retracted entries is exactly the transitive dependents of any failed node, so no route can survive on stale support and no valid entry is lost.

## Method

```pseudocode
# FCSM: Failure-Closed Spatial Memory (extends SuperNav-1.5 memory)

# ---- Phase 0: First-class geometric support ----
# Each route's feasibility is verified against a set of occupancy-map regions.
# We record those regions as first-class support elements, alongside node ids
# and observation ids, so that invalidation propagates over the geometry that
# actually determines collision-freeness.
#   - map regions are identified by their area-segment id in SuperNav-1.5's
#     area-segmented occupancy map (one id per segmented free-space area)
#   - observation ids are the raw RGB-D frame ids used to ground a node
#   - a route's support is the union of: goal node id, traversed node ids,
#     the set of area-segment ids its collision check touched, and the
#     observation ids of the frames that grounded those nodes

# ---- Phase 1: Justified write ----
WRITE(node n, evidence obs, antecedents A):
    n.support   <- A ∪ {obs}          # antecedent node ids + observation ids
    n.dependents <- {}                 # reverse index, filled below
    for a in A: a.dependents.add(n)
    store.add(n)

WRITE_ROUTE(route r, goal g, path_nodes P, map_regions R):
    # R = set of area-segment ids whose occupancy cells the collision check
    #     for r actually queried (recorded by the collision checker)
    r.support <- {g} ∪ P ∪ R          # goal + traversed nodes + touched regions
    for p in r.support: p.dependents.add(r)
    store.add(r)

# ---- Phase 2: Failure event ----
# Triggered by: relocalization failure vs stored map, sensor evidence
# contradicting a node's grounded observation, OR a staleness flag raised on
# an area-segment id by the occupancy-map staleness detector (see Phase 5).
ON_FAILURE(f):
    queue <- {f}
    retracted <- {}
    while queue not empty:
        x <- queue.pop()
        if x in retracted: continue
        retracted.add(x)
        for d in x.dependents:        # transitive propagation over nodes,
            queue.push(d)             # observations, AND map regions
    # ---- Phase 3: Substitution attempt before final retraction ----
    for x in retracted (topological order):
        alt <- FIND_SUBSTITUTE(x)     # nearest node with DISJOINT support
        if alt exists and VERIFY_ROUTE(x, alt):
            REWIRE(x, alt)            # replace x's support edge with alt
            un-retract x
    # ---- Phase 4: Closure check ----
    ASSERT store.routes ⊆ routes_with_all_support_valid(retracted)
    return retracted

FIND_SUBSTITUTE(x):
    # candidate must have support disjoint from retracted set, where
    # disjointness is checked over BOTH node ids AND area-segment ids:
    #   support(n) ∩ retracted = ∅  (node/observation ids)
    #   regions(n) ∩ retracted_regions = ∅  (area-segment ids)
    # This prevents a substitute from re-inheriting a stale free-space
    # region that is not encoded as a node.
    return argmin_{n ∈ store, support(n) ∩ retracted = ∅
                              and regions(n) ∩ retracted_regions = ∅}
           dist(n, x)

VERIFY_ROUTE(x, alt):
    # re-run geometric feasibility of x's route through alt's map region
    return collision_free(path(x, alt)) and alt in occupancy_map.free_region

# ---- Phase 5: Occupancy-map staleness detector ----
# Guards the closure assertion against a stale map: before Phase 4 asserts,
# re-check each area-segment id in the surviving routes' support against the
# current sensor stream. A region is flagged stale if the fraction of its
# cells whose occupancy label disagrees with the latest observation exceeds
# tau_stale = 0.10 (calibrated on a 512-frame held-out set of clean sessions
# so that <1% of clean regions are flagged). Flagged regions are fed back
# into ON_FAILURE as failure events, so the assertion cannot pass on a map
# that no longer matches the environment.
```

**What it is.** FCSM augments SuperNav-1.5's structured spatial memory with a justification record on every memory node and executable route — including the area-segment ids of the occupancy map that each route's collision check touched — plus a failure handler that computes the transitive dependent set of any invalidated node or region, attempts disjoint-support substitution (disjoint over both node ids and map regions), and returns a store guaranteed closed under failure substitution.

**Why this design.** We chose explicit antecedent tracking over periodic full re-verification because re-verification is O(store) per failure and cannot tell which routes were affected, accepting the cost that every write must record support edges. We chose transitive retraction over single-node deletion because a stale node's dependents are exactly the routes whose geometric feasibility was conditioned on it, accepting that a single failure can cascade — the cascade is the correct semantics, not a bug. We chose substitution with a disjoint-support requirement over nearest-neighbor repair because a substitute sharing any retracted ancestor — node or map region — would re-inherit the same invalidity, accepting that some failures yield no substitute and must propagate fully. This is not a variant of standard RAG-style memory retrieval (which returns nearest entries without justification graphs) nor of 3D-Mem's incremental snapshot construction (which has no retraction operator): the mechanism is a dependency-closure computation, not a retrieval or append operation.

**Why it measures what we claim.** The retracted set measures failure-closure because transitive reachability over support edges is equivalent to 'derived from a failed node' under the assumption that support edges exactly capture justification; this assumption fails when a route's feasibility depends on unrecorded geometric facts (e.g., free-space connectivity not encoded as a node), in which case the retracted set under-approximates invalidity. To make this assumption explicit and enforceable, Phase 0 records the area-segment ids that each route's collision check touched as first-class support, so free-space connectivity is no longer unrecorded; the residual failure mode is a route whose feasibility depends on a geometric fact not captured by any area-segment id (e.g., a connectivity relation between two segments), in which case the retracted set still under-approximates. The disjoint-support condition on substitutes measures non-reinheritance because disjointness is equivalent to independence from the failure under the assumption that support sets are complete; it fails when two nodes share an unrecorded common observation, in which case a substitute can silently re-inherit the failure. Phase 3 checks disjointness over both node ids and area-segment ids, so a shared stale region is caught; the residual failure mode is a shared unrecorded observation that is not an area-segment id. The closure assertion measures store consistency because route-survival-implies-valid-support is equivalent to failure-closure under the assumption that VERIFY_ROUTE's collision check is sound; it fails when the occupancy map itself is stale, in which case the assertion passes while routes remain physically infeasible. Phase 5's staleness detector (tau_stale = 0.10, calibrated on 512 held-out clean frames) feeds flagged regions back as failure events, so the assertion cannot pass on a stale map; the residual failure mode is a staleness pattern below the 0.10 threshold.

## Contribution

['A failure-closure operator for structured spatial memory — dependency-tracked invalidation with disjoint-support substitution and retraction — that guarantees every surviving executable route has valid support after any node failure.', 'A design principle: memory entries must carry justification records (antecedent nodes and observations) rather than being append-only, and the cost of this record is bounded by the number of entries a route traverses.', 'A closure-assertion protocol that makes stale-route corruption observable rather than silent, applicable to any map-grounded navigation memory.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | 3DMem-Bench multi-session tasks | Long-horizon, multi-room, tests memory reuse across sessions |
| Dataset (failure-injection harness) | Fixed scripted mutation set on 3DMem-Bench: (i) moved landmark, (ii) blocked corridor, (iii) unreachable frontier — each with ground-truth affected-node labels | Enables direct retraction precision/recall measurement, not only end-task success |
| Primary metric | Success rate on failure-injected sessions | Directly probes recovery after memory invalidation |
| Secondary metric | Retraction precision / recall vs ground-truth affected-node labels | Tests whether the retracted set equals the true invalidated set |
| Secondary metric | Substitute re-inheritance rate: fraction of rewired routes whose substitute later fails | Tests the non-reinheritance claim directly |
| Baseline | SuperNav-1.5 | Parent memory; no retraction operator |
| Baseline | 3DLLM-Mem | Episodic fusion memory; no justification graph |
| Baseline | 3D-Mem | Snapshot memory; append-only, no closure |
| Baseline (transfer) | 3D-Mem + FCSM support edges | Tests whether the retraction operator transfers to a non-SuperNav memory |
| Ablation-of-ours | FCSM w/o disjoint-substitute | Tests whether substitution or raw retraction drives gains |
| Ablation-of-ours | FCSM w/o map-region support (node-id support only) | Tests whether first-class geometric support is load-bearing |
| Ablation-of-ours | FCSM w/o staleness detector (tau_stale = 1.0) | Tests whether the closure assertion is vacuous on a stale map |

### Why this setup validates the claim

The central claim is that justification-tracked memory with transitive failure closure recovers navigation after a memory-invalidating event better than append-only or retrieval-style memories. 3DMem-Bench's multi-session structure is the right testbed because it forces the agent to reuse stored spatial memory across sessions, so a single stale node can corrupt many later routes — exactly the regime where closure matters. The fixed scripted mutation set (moved landmark, blocked corridor, unreachable frontier) with ground-truth affected-node labels lets us measure retraction precision and recall directly, so a gain in success rate can be attributed to correct retraction rather than to incidental exploration. SuperNav-1.5 tests the sub-claim that structured memory alone is insufficient without retraction; 3DLLM-Mem tests whether episodic fusion can substitute for explicit justification; 3D-Mem tests whether incremental snapshotting without a retraction operator can match closure; 3D-Mem + FCSM support edges tests whether the mechanism is a general memory-management primitive rather than a SuperNav-specific patch. The ablations isolate substitution from retraction, node-id support from map-region support, and the staleness detector from the closure assertion, so each load-bearing component is separately testable. Success rate on failure-injected sessions is the correct primary metric because it is the only metric that directly rewards post-failure route survival; plain success rate would be dominated by easy sessions where no failure occurs and would not detect the predicted effect.

### Expected outcome and causal chain

**vs. SuperNav-1.5** — On a case where relocalization fails after a moved landmark invalidates one memory node, SuperNav-1.5 keeps the stale node and every route built on it, so the agent confidently re-executes a route through now-blocked geometry and stalls. Our method instead propagates the invalidation transitively to dependent routes — including routes whose collision check touched the now-stale area-segment id — and rewires them to a disjoint-support substitute, so we expect a noticeable success-rate gap concentrated on failure-injected multi-session tasks and near-parity on clean single-session tasks. We further expect retraction recall to be high on the moved-landmark and blocked-corridor mutations, where the affected area-segment id is directly observed, and lower on the unreachable-frontier mutation, where the affected region is inferred rather than observed.

**vs. 3DLLM-Mem** — On a case where a long-horizon task revisits a room whose contents changed, 3DLLM-Mem's episodic fusion attends to stale working-memory tokens and produces a plan conditioned on outdated observations, with no mechanism to mark those tokens invalid. Our method instead retracts the affected node and its dependents and verifies the substitute route geometrically, so we expect a gap that grows with session count and with the number of dependent routes per failed node.

**vs. 3D-Mem** — On a case where a frontier snapshot region becomes physically unreachable, 3D-Mem's append-only memory retains the snapshot and continues to select it as an exploration target, wasting the episode. Our method instead closes over the failure and either substitutes a reachable region or removes the route, so we expect a gap on exploration-heavy failure subsets but parity on pure object-goal subsets where no invalidation occurs.

**vs. 3D-Mem + FCSM support edges** — If the retraction operator is a general memory-management primitive, wrapping 3D-Mem snapshots with support edges should recover most of the gap to full FCSM on failure-injected sessions; if the gap remains large, the mechanism is SuperNav-specific and the generality claim is not supported.

**Ablation: FCSM w/o map-region support** — If first-class geometric support is load-bearing, removing it should lower retraction recall on the blocked-corridor mutation (where the affected region is not a node) and raise the substitute re-inheritance rate; if the ablation matches full FCSM, the map-region support is not doing the work and the load-bearing assumption is not repaired.

**Ablation: FCSM w/o staleness detector** — If the closure assertion is vacuous on a stale map, disabling the detector should let routes survive on a stale occupancy map and lower success rate on the blocked-corridor mutation without changing retraction recall; if success rate is unchanged, the staleness detector is not needed.

### What would falsify this idea

If our gain over SuperNav-1.5 is uniform across clean and failure-injected sessions rather than concentrated where invalidation occurs, the closure mechanism is not what produces the improvement. Likewise, if the disjoint-substitute ablation matches full FCSM on failure-injected sessions, substitution is not doing the work and the central claim about non-reinheritance is wrong; and if the map-region-support ablation matches full FCSM, the load-bearing assumption repair is not effective.

## References

1. SuperNav-1.5: Structured Spatial Memory For Agentic Navigation Systems
