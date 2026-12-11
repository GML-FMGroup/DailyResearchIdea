# Map-Refinement-Triggered Interface Revalidation for Two-Tier Mobile Manipulation Primitives

## Motivation

Two-tier primitive hierarchies such as MobileRUA query an offline language prior and an online TSDF map at separable timescales, so a goal-level primitive committed at time t is never re-bound to its motion-level controller when the SLAM map is refined at time t+k; the interface consistency that made the composition valid is silently invalidated. This is a meta-level structural gap, not a local bug: the same separability assumption recurs wherever a planner commits to a symbolic subgoal while a metric map keeps changing underneath it, and MobileRUA's reported gains on BEHAVIOR-1K are obtained under exactly this unverified compositionality. Because the map update is treated as background state rather than a first-class event, no existing two-tier system can tell whether a mid-episode refinement has made a previously valid goal/motion pairing unreachable or unsafe.

## Key Insight

Treating every TSDF update as a trigger for re-checking the goal/motion interface invariant — rather than as a passive state refresh at a slower query timescale — converts an implicit drift into an explicit, verifiable composability condition that can be re-established or rejected before the next motion primitive executes.

## Method

**What it is.** MRTI (Map-Refinement-Triggered Interface revalidation) is a wrapper around a two-tier primitive agent that takes as input a goal-primitive stream from an offline language prior, a motion-primitive library, and a stream of TSDF map deltas from SLAM, and outputs either a revalidated (goal, motion-controller) binding or a forced re-query of the goal tier. It does not change the M-LLM or the motion controllers; it changes when and how their interface is allowed to remain valid.

**Load-bearing assumption (stated explicitly).** The composability invariant `(Sigma_G, M.precondition)` is treated as a *necessary* geometric condition for executability, not a sufficient one. To avoid certifying bindings that are geometrically valid but dynamically or perceptually infeasible, `Sigma_G` is augmented with an empirically calibrated executability score `p_exec(G, M, patch)` over the local map patch, and execution is gated on `p_exec >= theta_exec`. The calibration set is 512 (goal, controller, local-patch) tuples collected from 50 scripted rollouts in the same simulator, labeled by binary execution success; `p_exec` is a logistic regression on 6 features (reachability-mask IoU with `M.requires`, minimum clearance to nearest TSDF surface, local surface normal variance, base-to-target distance, arm joint-limit margin, and 2D detection confidence at the target). `theta_exec` is set to the value maximizing balanced accuracy on a held-out 128-tuple split. This keeps the delta-triggered revalidation structure while removing the sufficiency assumption.

**How it works.**

```pseudocode
# State carried across the episode
G          = current goal primitive (from offline prior / M-LLM)
M          = bound motion-level controller for G
Map        = TSDF voxel grid maintained by SLAM
Sigma_G    = reachability mask / feasible-set certificate for G under Map
p_exec     = calibrated executability score for (G, M, local patch)
Delta      = TSDF delta since last validation (voxels added/removed)

loop over control steps:
    Map <- SLAM.update()
    Delta <- Map.diff(last_validated_map)
    if |Delta| > tau_vox  (tau_vox = 0.02 m^3 equivalent surface change):
        # 1. Recompute the certificate for the CURRENT goal, not a new one
        Sigma_G' <- feasibility(G, Map)          # reachability mask projected to head view
        p_exec'  <- p_exec(G, M, local_patch(Map, G))
        # 2. Composability invariant check (geometric necessary condition + calibrated executability gate)
        if Sigma_G' is subset of Sigma_G and M.requires subset of Sigma_G' and p_exec' >= theta_exec:
            Sigma_G <- Sigma_G'                  # monotone tightening, keep binding
            p_exec  <- p_exec'
        else:
            # 3. Interface broken: re-tie before executing
            M' <- match_motion_controller(G, Sigma_G', Map)
            if M' exists and M'.precondition subset of Sigma_G' and p_exec(G, M', local_patch(Map, G)) >= theta_exec:
                M <- M'                          # re-tie goal to a valid controller
                Sigma_G <- Sigma_G'
                p_exec  <- p_exec(G, M', local_patch(Map, G))
            else:
                G <- requery_goal_tier(M-LLM, Map, Sigma_G')  # map shift invalidated goal
                M <- match_motion_controller(G, feasibility(G, Map), Map)
                p_exec <- p_exec(G, M, local_patch(Map, G))
        last_validated_map <- Map
    execute(M, G)   # only executed under a currently-valid certificate and p_exec >= theta_exec
```

Hyperparameters: `tau_vox = 0.02` volumetric change; certificate recomputed only on delta-triggered steps (not every frame) to bound M-LLM calls; `match_motion_controller` is a deterministic lookup over the motion library keyed by (goal type, required reachability patch), not a learned router; `theta_exec` calibrated on 128 held-out tuples as above; `p_exec` logistic regression with 6 features, trained on 512 tuples from 50 scripted rollouts.

**Why this design.** We chose a delta-triggered certificate recomputation over per-frame re-querying because per-frame M-LLM calls destroy MobileRUA's inference budget, accepting the cost that a map change smaller than `tau_vox` can slip through one validation cycle. We chose to keep the goal primitive fixed when the invariant still holds (monotone tightening of `Sigma_G`) rather than re-querying on every update, because re-querying would reintroduce the separable-timescale assumption under a new name and would discard valid commitments; the cost is that a goal which becomes suboptimal-but-feasible is not revised. We chose a deterministic `match_motion_controller` lookup over a learned router because the router is exactly the controller-as-hard-problem failure mode that MobileRUA avoids by using fixed primitives; the cost is that the motion library must cover the reachability patches that refinements can produce. We chose to augment the geometric subset test with a calibrated executability score `p_exec` rather than relying on static reachability alone, because static geometry is a necessary but not sufficient condition for manipulation executability (contact dynamics, base-arm coupling, and perception modality all matter); the cost is that `p_exec` must be calibrated per simulator and may not transfer across embodiments. A domain expert would not describe this as MobileRUA plus a refresh timer, because the load-bearing object is the composability invariant on `(Sigma_G, M.precondition, p_exec)` re-checked against map deltas, which MobileRUA never forms.

**Why it measures what we claim.** The quantity `|Delta| > tau_vox` measures "map refinement is material to the current commitment" because we assume that TSDF surface change below `tau_vox` cannot alter the binary feasibility of a goal primitive's reachability mask; this assumption fails when a thin obstacle is added with sub-threshold surface area but blocks a narrow corridor, in which case the trigger reflects volumetric change rather than commitment-relevant change. The quantity `Sigma_G' subset of Sigma_G and M.requires subset of Sigma_G' and p_exec' >= theta_exec` measures "the goal/motion interface remains composable and executable" because we assume the calibrated executability score `p_exec` is a sufficient statistic for controller success under the current map; this assumption fails when execution depends on dynamics not captured by the 6 features (e.g., object slip under friction change), in which case the invariant reflects calibrated geometric-perceptual feasibility only. The event `requery_goal_tier` measures "the map shift invalidated the goal, not merely the controller" because we assume no motion controller in the library can satisfy the tightened certificate and executability gate; this assumption fails when the library is incomplete, in which case the re-query reflects library coverage rather than genuine goal invalidation.

## Contribution

['A map-refinement-triggered interface-revalidation mechanism (MRTI) that makes TSDF updates a first-class event for re-checking a goal/motion composability invariant in two-tier mobile manipulation, rather than a background state refresh.', 'A design principle: goal-tier re-querying should be conditioned on failure of the composability invariant under a tightened certificate, not on a fixed timescale, which decouples inference budget from map-update frequency.', 'An explicit certificate-tightening rule (monotone subset check on reachability masks) that preserves valid goal commitments across map refinements while forcing re-tying only when the invariant is broken.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | Curated subset of 30 BEHAVIOR-1K household tasks instrumented with scripted mid-episode map-refinement events (door-opening, clutter-insertion) | Guarantees refinement-triggered episodes; full 100-task suite reported as secondary table |
| Primary metric | Success rate on refinement-triggered episodes | Isolates episodes where map deltas actually matter |
| Secondary metric | Success rate on full 100-task suite | Checks no regression on static-map episodes |
| Baseline | MobileRUA (GPT-6.2-sol) | Two-tier primitive agent our wrapper modifies |
| Baseline | RoboHarness V2 | Weaker two-tier agent, tests gain beyond agent quality |
| Baseline | AC-DiT | End-to-end whole-body coordination, tests interface vs. retraining |
| Ablation-of-ours | MRTI with per-frame re-query (no invariant) | Removes delta-trigger and composability check |
| Ablation-of-ours | MRTI with delta-trigger but no invariant (geometric subset only) | Isolates the composability invariant |
| Ablation-of-ours | MRTI with invariant but no delta-trigger (per-frame certificate) | Isolates the delta-trigger |
| Ablation-of-ours | MRTI with geometric-only certificate (no p_exec gate) | Tests the calibrated executability augmentation |
| Stress test | Sub-threshold corridor-blocking obstacle injection (thin obstacle with surface area < tau_vox placed in a narrow corridor) | Quantifies miss rate of the materiality assumption |

### Why this setup validates the claim

The central claim is that re-validating the goal/motion interface only on material TSDF deltas, and keeping the binding when the composability invariant (including the calibrated executability gate) still holds, yields higher success than both per-frame re-querying and unguarded primitive execution. MobileRUA is the right primary baseline because it is exactly the two-tier agent we wrap: any gain over it must come from our interface-revalidation logic, not from a better M-LLM or better primitives. RoboHarness V2 tests whether the gain survives a weaker underlying agent, separating our mechanism from MobileRUA's absolute quality. AC-DiT tests the competing hypothesis that whole-body coordination should be learned end-to-end rather than mediated by an explicit interface; if our wrapper beats it, the interface object is doing real work. The per-frame re-query ablation is the load-bearing control: it holds the M-LLM, primitives, and map fixed and removes only the delta-trigger and invariant, so any gap between it and full MRTI is attributable to our design choices rather than to compute or model differences. The split ablations (delta-trigger without invariant, invariant without delta-trigger) independently attribute each component. The geometric-only ablation tests whether the calibrated executability gate `p_exec` is doing work beyond static reachability. The sub-threshold corridor-blocking stress test directly measures the miss rate of the materiality assumption. Success rate on refinement-triggered episodes is the right primary metric because it concentrates measurement exactly where the predicted failure mode lives, avoiding dilution by episodes whose maps never shift materially; the full-suite secondary table guards against regressions elsewhere.

### Expected outcome and causal chain

**vs. MobileRUA (GPT-6.2-sol)** — On a case where a door opens mid-episode and the reachability mask for the current goal shrinks, MobileRUA keeps executing the previously bound motion primitive because it never forms a certificate over the current map, producing reach-and-collide failures. Our method recomputes `Sigma_G`, detects that `M.requires` is no longer a subset or `p_exec` drops below `theta_exec`, and re-ties to a valid controller or re-queries the goal tier. We expect a noticeable success gap concentrated on refinement-triggered episodes, with near-parity on static-map episodes.

**vs. RoboHarness V2** — On a case where clutter is added near the target during cross-room search, RoboHarness V2 re-plans from scratch at its slower cadence and loses the commitment, producing oscillation between stance and arm choices. Our method preserves the goal commitment under monotone tightening of `Sigma_G` and only re-ties the motion controller, so it should show a larger gain over RoboHarness V2 than over MobileRUA, with the gap widening as map-change frequency rises.

**vs. AC-DiT** — On a case requiring a stage transition from semantic search to precise 3D placement, AC-DiT's fixed multimodal weighting misallocates perception and accumulates base-arm coordination error under high degrees of freedom. Our method keeps the interface explicit and re-validates it against the map, so we expect parity on short single-stage tasks but a clear advantage on long tasks with mid-episode map refinement.

**vs. MRTI with per-frame re-query (ablation)** — On a case where many small TSDF deltas accumulate without changing feasibility, the per-frame ablation re-queries the goal tier constantly, exhausting the inference budget and producing stale or dropped commitments under latency. Our delta-trigger suppresses these calls, so we expect the ablation to match us on episodes with few deltas but fall behind sharply as delta frequency increases.

**vs. MRTI with delta-trigger but no invariant (geometric subset only)** — On a case where the map refines such that the geometric subset test passes but the calibrated executability score `p_exec` drops below `theta_exec` (e.g., a thin obstacle appears near the target, reducing clearance without changing the binary mask), the geometric-only ablation certifies the binding as valid and executes, producing collision or grasp failures. Our full method gates on `p_exec` and re-ties or re-queries, so we expect a success gap concentrated on episodes with sub-threshold geometric changes that affect dynamics.

**vs. MRTI with invariant but no delta-trigger (per-frame certificate)** — On a case with many small TSDF deltas that do not change feasibility, the per-frame certificate ablation recomputes `Sigma_G` and `p_exec` every frame, incurring latency that delays motion execution and causes missed dynamic opportunities. Our delta-trigger suppresses these recomputations, so we expect the ablation to match us on episodes with few deltas but fall behind as delta frequency increases.

**vs. MRTI with geometric-only certificate (no p_exec gate)** — On a case where the geometric mask is unchanged but the local patch becomes less executable (e.g., surface normal variance increases due to clutter), the geometric-only ablation keeps the binding and fails at execution. Our calibrated gate detects the drop in `p_exec` and re-ties, so we expect a success gap on episodes with perception-relevant map changes.

**Sub-threshold corridor-blocking stress test** — We inject thin obstacles with surface area < `tau_vox` into narrow corridors. The materiality assumption predicts these are missed by the delta-trigger. We expect a measurable miss rate (reported as the fraction of injected obstacles that do not trigger revalidation) and a corresponding success-rate drop on those episodes, quantifying the failure mode named in the method.

### What would falsify this idea

If MRTI's gain over MobileRUA is uniform across static-map and refinement-triggered episodes rather than concentrated on refinement-triggered ones, the interface-revalidation mechanism is not the cause and the central claim is wrong. Likewise, if the per-frame re-query ablation matches full MRTI on high-delta episodes, or if the geometric-only ablation matches full MRTI on episodes with perception-relevant map changes, the delta-trigger and composability invariant (including the calibrated executability gate) are doing no work.

## References

1. MobileRUA: An Agent Framework for Household Mobile Manipulation
