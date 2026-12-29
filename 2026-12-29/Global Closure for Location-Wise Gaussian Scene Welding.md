# Global Closure for Location-Wise Gaussian Scene Welding

## Motivation

TerraWeld reconstructs persistent 3D Gaussian scenes by welding texture one sampled location at a time, using TerraFix to restore directional views and then consolidating local Gaussian updates; however, this location-wise procedure never enforces a scene-level invariant, so neighboring welds can accumulate photometric and geometric disagreement that is invisible to any single local update. The same structural gap recurs across image-based 3D scene reconstruction: GraphGS introduces camera-graph consistency across a whole scene, and 3D Gaussian Flats jointly optimizes planar and freeform primitives, yet both rely on local or pairwise constraints assumed to compose globally. TerraWeld's evolution replaces scene-wide camera-graph consistency with location-wise welding, making the absence of a global closure constraint the concrete bottleneck for persistent novel-view fidelity.

## Key Insight

A cross-location consistency graph whose edges carry shared-surface photometric and depth residuals turns location-wise welding into a constrained system in which any local Gaussian update must remain compatible with already-welded neighbors, so local texture consolidation cannot drift from the global scaffold.

## Method

**What it is.** We introduce **ClosureWeld**, a global consistency closure for TerraWeld-style location-wise 3D Gaussian welding. It takes TerraWeld's sparse generated panoramas, TerraAlign-refined geometric scaffold, TerraInit Gaussian initialization, and the sequence of 3D Spot-Welding locations with TerraFix-restored directional targets, and outputs a persistent 3D Gaussian scene in which every welded location satisfies coupled photometric and geometric constraints against its overlapping neighbors.

**Load-bearing assumption (stated explicitly).** ClosureWeld assumes that the shared-surface mask M_ij used to define each graph edge identifies the same physical surface in both directional renders, i.e. that the frozen TerraAlign scaffold depth is locally accurate within tau and that the surfaces are Lambertian enough that depth agreement implies surface correspondence. This assumption is load-bearing because every residual r_ij and the primary seam metric are evaluated on M_ij; it fails when the scaffold depth is systematically biased (the exact cross-view surface separation TerraAlign is meant to reduce), or when specular/transparent surfaces produce depth agreement without true correspondence, in which case r_ij reflects rendering noise rather than genuine cross-location inconsistency. To make the assumption checkable rather than implicit, M_ij is computed once from the frozen TerraAlign scaffold (never from the Gaussians being optimized) and is held fixed during closure, and a calibration diagnostic (see experiment) measures M_ij precision/recall against ground-truth surface correspondence on synthetic scenes and reports seam residual under an oracle mask.

**How it works.**

```pseudocode
Input: scaffold S (TerraAlign, frozen), Gaussians G0 (TerraInit), locations L = {l_1..l_N},
       TerraFix-restored directional targets T_i for each l_i
Hyperparams: overlap radius r=0.15*scene_extent, edge threshold tau=0.05,
             lambda_geo=0.5, lambda_photo=1.0, K_alt=3, M_local=8,
             mask_mode in {depth_agreement, feature_match, oracle} (default: depth_agreement)

1. Build initial graph H = (L, E):
   for each pair (l_i, l_j) with ||l_i - l_j|| < r:
       render directional views V_i, V_j from current G
       compute shared-surface mask M_ij from the FROZEN scaffold S:
           depth_agreement: |d_i^S - d_j^S| < tau  (d^S = scaffold depth, not G depth)
           feature_match:   dense feature correspondence (e.g. LoFTR/SuperPoint) with
                            mutual-nearest-neighbor + epipolar check, threshold 0.5
           oracle:          ground-truth surface correspondence (synthetic scenes only)
       if |M_ij| > 0: add edge e_ij with residual vector
           r_ij = [ photometric(V_i[M_ij], V_j[M_ij]),
                    geometric(d_i[M_ij], d_j[M_ij]) ]

2. For each location l_i in welding order:
   a. Local weld (inherited 3D Spot-Welding):
      render directional views around l_i; restore with TerraFix -> T_i
      perform M_local=8 Gaussian updates minimizing ||render(G) - T_i||^2
   b. Incremental graph update:
      add edges from l_i to all already-welded neighbors j with ||l_i-l_j||<r
      recompute r_ij on shared-surface masks M_ij (masks fixed from step 1)
   c. Closure step (alternating optimization, K_alt=3):
      for k in 1..K_alt:
          E_photo = sum_{(i,j) in E} lambda_photo * ||V_i[M_ij] - V_j[M_ij]||^2
          E_geo   = sum_{(i,j) in E} lambda_geo  * ||d_i[M_ij] - d_j[M_ij]||^2
          update Gaussians in the union of neighborhoods of edges with ||r_ij||>tau
          by gradient descent on E_photo + E_geo, keeping T_i fixed as anchors
      re-render affected views and refresh r_ij

3. Global projection after all N locations:
   solve min_G sum_edges (lambda_photo*E_photo + lambda_geo*E_geo)
   subject to per-location anchor terms ||render(G at l_i) - T_i||^2 <= eps
   via projected gradient (projection = clip Gaussian opacity/scale to scaffold bounds)

Output: G_final, graph H with final edge residuals
```

**Why this design.** We chose an incrementally maintained cross-location graph over a post-hoc global pass because TerraWeld's location-wise welding can otherwise propagate an inconsistent texture into later locations before any correction is possible, accepting the cost that each weld now triggers K_alt=3 closure iterations and re-rendering of neighboring views. We chose shared-surface masks defined by depth agreement rather than full-view photometric comparison because overlapping directional views contain non-shared regions whose disagreement is legitimate parallax, accepting the risk that a wrong depth mask can hide a real inconsistency; to bound that risk we compute the mask from the frozen TerraAlign scaffold rather than from the Gaussians being optimized, and we expose a feature-matching mask mode and an oracle mask mode so the depth-agreement choice can be calibrated rather than assumed. We chose alternating optimization with TerraFix targets held fixed as anchors rather than jointly re-running TerraFix, because re-running diffusion restoration inside the loop would let the target drift toward the current (possibly inconsistent) Gaussians and destroy the reference signal, accepting that anchors from imperfect generated views can cap achievable consistency. We chose a final projected-gradient global step over a single local pass because local updates alone cannot move mass across locations to resolve a cycle of pairwise disagreements, accepting additional optimization time proportional to graph edges. A domain expert would not describe ClosureWeld as a variant of GraphGS: GraphGS builds a camera graph over input images to constrain 3DGS optimization from the start, whereas ClosureWeld operates on TerraWeld's location-wise welding process and imposes a scene-level closure invariant that couples already-welded locations to future ones through shared-surface residuals, a property neither GraphGS's camera graph nor TerraWeld's local welding produces.

**Why it measures what we claim.** The edge residual r_ij = [photometric(V_i[M_ij], V_j[M_ij]), geometric(d_i[M_ij], d_j[M_ij])] operationalizes cross-location consistency because the shared-surface mask M_ij assumes that depth agreement identifies the same physical surface in both directional views; this assumption fails when the scaffold depth is itself wrong or when a specular/transparent surface produces depth agreement without true surface correspondence, in which case r_ij reflects rendering noise rather than genuine cross-location inconsistency. Because M_ij is computed from the frozen TerraAlign scaffold and held fixed during closure, mask shrinkage cannot be mistaken for consistency: the primary seam metric is additionally reported on an independently defined overlap set (held-out view overlap / ground-truth correspondence on synthetic scenes) rather than only on M_ij. The incremental graph update operationalizes locality of welding because adding edges only to already-welded neighbors assumes that welding order does not hide conflicts with future locations; this assumption fails when a later location overlaps an early one through a region not yet covered by any shared-surface mask, in which case the graph under-constrains the early weld until the final global projection. The closure step's anchor term ||render(G at l_i) - T_i||^2 operationalizes fidelity to TerraFix restoration because holding T_i fixed assumes the restored directional views are a valid reference for the local surface; this assumption fails when TerraFix hallucinates detail inconsistent with neighboring views, in which case the anchor term competes with the consistency term and the projection trades off fidelity against closure. The final projected-gradient step operationalizes global consistency closure because the projection onto scaffold bounds assumes the TerraAlign geometry is a trustworthy feasible set; this assumption fails when the scaffold has systematic surface separation, in which case closure enforces consistency to a biased geometry rather than to the true scene.

## Contribution

(1) ClosureWeld, a cross-location consistency graph and incremental alternating-optimization closure that augments TerraWeld's 3D Spot-Welding with shared-surface photometric and geometric residuals between overlapping welded locations. (2) A design principle showing that location-wise Gaussian welding requires an explicit scene-level closure invariant—maintained incrementally during welding and enforced by a final projected global step—to prevent local texture consolidation from drifting across neighboring locations. (3) An edge-residual diagnostic that exposes where location-wise welding accumulates cross-location disagreement, enabling targeted closure updates rather than uniform global re-optimization.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | TerraWeld 50-scene panorama benchmark | Matches the sparse generated-view setting we modify |
| Dataset (secondary) | 10-scene subset of TerraWeld for timing/scalability | Reports per-scene GPU-hours and closure overhead |
| Dataset (mask calibration) | Synthetic scenes with ground-truth surface correspondence | Tests precision/recall of M_ij against true correspondence |
| Primary metric | Cross-location seam inconsistency on overlap masks | Directly measures the closure property claimed |
| Primary metric (independent) | Seam inconsistency on held-out view overlap / GT correspondence | Prevents mask shrinkage from being read as consistency |
| Secondary metric | Novel-view PSNR / LPIPS / SSIM on held-out views | Checks fidelity is not traded away for closure |
| Secondary metric | Cycle-closing residual over closed loops of H | Isolates the global projection's effect |
| Baseline | TerraWeld (location-wise welding) | Isolates the effect of adding closure |
| Baseline | GraphGS | Tests whether a camera-graph prior already suffices |
| Baseline | Post-hoc global 3DGS fine-tuning | Tests whether closure must be incremental |
| Ablation-of-ours | ClosureWeld without final global projection | Isolates the global cycle-resolution step |
| Ablation-of-ours | ClosureWeld with feature-match mask M_ij | Tests sensitivity to the depth-agreement mask |
| Ablation-of-ours | ClosureWeld with oracle mask M_ij (synthetic) | Quantifies the gap between proxy and true correspondence |

### Why this setup validates the claim

The central claim is that location-wise welding leaves cross-location inconsistencies that an incrementally maintained shared-surface graph can close without sacrificing TerraFix fidelity. TerraWeld is the right primary baseline because it is the exact process ClosureWeld wraps: any seam reduction over it is attributable to the closure mechanism rather than to a different reconstruction paradigm. GraphGS tests a competing hypothesis—that a camera-topology graph over inputs already supplies the needed consistency—so a gain over GraphGS on the same generated panoramas would show the closure invariant is doing work that a camera graph does not. Post-hoc global fine-tuning tests whether the incremental, order-aware graph matters or whether a single end pass suffices. The ablation removes the global projection, separating local closure from cycle resolution. Cross-location seam inconsistency on depth-agreed overlap masks is the right primary metric because it operationalizes exactly the residual the method minimizes; because that metric is defined on M_ij, we additionally report it on an independently defined overlap set (held-out view overlap, and ground-truth correspondence on synthetic scenes) so that a method which merely shrinks M_ij cannot appear to improve consistency. The mask-calibration diagnostic (precision/recall of M_ij vs. ground-truth correspondence, plus oracle-mask and feature-match-mask ablations) directly tests the load-bearing assumption that depth agreement identifies the same physical surface, and the 10-scene timing subset reports per-scene GPU-hours for K_alt=3 closure iterations and the final projected-gradient pass.

### Expected outcome and causal chain

**vs. TerraWeld (location-wise welding)** — On a case where a later welding location overlaps an early one through a texture-rich region, TerraWeld produces a visible seam and duplicated texture because each weld optimizes only against its own TerraFix target with no term coupling it to already-welded neighbors. Our method instead adds shared-surface edges to welded neighbors and runs closure iterations that pull both locations toward a common rendering, so we expect a clear reduction in overlap-mask seam residual concentrated on scenes with high location overlap, with near-parity on sparsely overlapping scenes. The reduction should also appear on the independent held-out overlap metric, not only on M_ij.

**vs. GraphGS** — On a case where sparse generated panoramas have weak or inconsistent camera topology, GraphGS produces uneven Gaussian density and residual cross-view disagreement because its camera graph constrains optimization from the input images but has no notion of a welded location's restored target. Our method instead anchors each location to its TerraFix restoration and closes residuals between welded locations, so we expect lower seam inconsistency on the overlap subset while GraphGS may remain competitive on global novel-view sharpness where its denser input supervision helps.

**vs. Post-hoc global 3DGS fine-tuning** — On a case where an early weld propagates an inconsistent texture into several later locations, post-hoc fine-tuning produces a globally smoothed but locally blurred result because a single end pass cannot identify which location caused the drift and has no per-edge residual to target. Our method instead detects high-residual edges during incremental updates and corrects the offending neighborhoods before later welds inherit the error, so we expect the gain to be largest on scenes with long welding chains and to shrink toward parity on short chains.

**vs. ClosureWeld without final global projection (ablation)** — On a case where three or more locations form a cycle of pairwise disagreements, the ablated variant produces locally consistent pairs but a residual cycle error because local updates cannot move Gaussian mass across locations. Our method's projected-gradient global step resolves the cycle, so we expect the ablation to match on pairwise seam residual but fall behind on cycle-closing residual and on scenes with dense overlap graphs.

**vs. ClosureWeld with feature-match / oracle mask (mask ablations)** — On synthetic scenes where the TerraAlign scaffold has systematic depth bias, the depth-agreement mask is expected to have lower recall on genuinely inconsistent regions, so the oracle-mask variant should show a larger seam reduction than the default; the gap between default and oracle quantifies how much of the closure gain is limited by the mask proxy, and the feature-match variant should sit between them.

### What would falsify this idea

If ClosureWeld's seam-inconsistency gain over TerraWeld is uniform across scenes rather than concentrated on high-overlap and long-welding-chain cases, or if the gain disappears when the final global projection is removed while cycle residuals remain unchanged, or if the gain vanishes on the independent held-out overlap metric while persisting only on M_ij, then the closure mechanism is not the cause of the improvement and the central claim is wrong.

## References

1. TerraWeld: Persistent 3D Worlds from Imperfect Generated Views
