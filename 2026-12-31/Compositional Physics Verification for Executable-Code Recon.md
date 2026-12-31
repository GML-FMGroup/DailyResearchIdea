# Compositional Physics Verification for Executable-Code Reconstruction of Multi-Object Scenes

## Motivation

VisionCoder verifies each reconstructed object in isolation by executing its simulation program in a physics engine, so a program that is individually feasible can still be physically inconsistent when composed with other objects; PhysBench and MAPS likewise evaluate physical reasoning at isolated-item granularity, leaving multi-body contact, support, collision, and stability uncertified. The root cause is structural: per-object execution traces contain no cross-body constraints, so no reward signal can penalize composition-level failures. This gap recurs across the field because verification harnesses are built around single-asset executables rather than scene-level executables.

## Key Insight

A scene-level executable program makes multi-body physical constraints explicit as a joint simulation trace, so violations of contact, support, collision, and stability become directly observable and attributable to specific generated code segments, yielding a verifiable reward that single-object physics checks cannot produce.

## Method

**What it is.** We introduce ComposePhys-RL, a training and verification framework for executable-code physical reconstruction of multi-object scenes. Its inputs are multi-view video observations of a scene and a library of reconstructed object programs; its outputs are scene-level executable programs (Python simulation scripts) and a compositional physics reward that drives reinforcement learning. The framework extends VisionCoder's Code-as-Generator loop from single-object reconstruction to scene composition by adding a multi-body physics-engine test harness that derives contact, support, collision, and stability constraints across all reconstructed assets and feeds composition-level failure signals back into RL.

**Load-bearing assumption (stated explicitly).** The composition reward is computed entirely inside a physics engine whose material, friction, restitution, and solver parameters are chosen by the generated scene program itself. The framework therefore assumes that constraint residuals computed under a *distribution* of such parameters — not a single nominal setting — are faithful, attributable proxies for real-world multi-body physical consistency, so that a reward derived from them transfers to real scenes rather than rewarding simulator-specific artifacts. This assumption fails when the simulator's material parameters or friction model diverge from the real scene; in that case r_comp reflects simulator-specific artifacts rather than physical consistency. To make the assumption testable rather than assumed, the verifier executes each scene program under an ensemble of dynamics settings it did not choose, and the reward is defined on the worst-case / variance-penalized residual across that ensemble.

**How it works.**

```pseudocode
# Phase 1: Scene decomposition and asset retrieval
Input: multi-view video V of a scene with N objects
1. Run a segmentation/tracking front-end to obtain object masks and tracks.
2. For each tracked object i, generate or retrieve an object program P_i
   (using the frozen VisionCoder backbone from the single-object loop).
3. Estimate pairwise spatial relations R_ij (contact, support, adjacency)
   from depth and segmentation geometry.

# Phase 2: Scene-level executable synthesis
4. The MLLM generates a scene program S = Compose(P_1..P_N, R_ij)
   that instantiates all bodies in one physics engine world with
   initial poses and joint constraints consistent with R_ij.
   S declares a nominal dynamics block D_0 = (friction, mass, restitution,
   solver tolerance); the verifier overrides D_0 with the ensemble below.

# Phase 3: Compositional verifier (multi-body test harness)
5. Execute S in the physics engine for T=200 steps at dt=1/120 s under an
   ensemble of K=8 dynamics settings D_1..D_K drawn by domain randomization:
   friction mu ~ U[0.3, 1.0], restitution e ~ U[0.0, 0.3],
   mass scale ~ U[0.8, 1.2], solver tolerance ~ {1e-3, 1e-4}.
   (Reduced-scale prototype: N=3 objects, T=50 steps, K=4 settings.)
6. For each ensemble member k, derive constraint residuals:
   - contact residual c_k: penetration depth / separation error for each
     expected contact pair.
   - support residual s_k: vertical force balance and center-of-mass
     projection inside support polygon.
   - collision residual col_k: unintended interpenetration events.
   - stability residual st_k: drift of object poses from initial rest state.
7. Aggregate into a composition reward defined on the ensemble, not on a
   single nominal run:
   r_comp = - (w_c * mean_k(c_k) + w_s * mean_k(s_k)
               + w_col * mean_k(col_k) + w_st * mean_k(st_k))
            - beta * std_k(mean(c_k, s_k, col_k, st_k))
   with weights w_c=1.0, w_s=1.0, w_col=2.0, w_st=0.5, beta=0.5.
   A program is rewarded only if it is consistent under dynamics it did
   not itself choose.
8. Attribute each residual to the code segment of the object(s) involved
   via a counterfactual leave-one-out re-simulation: for each object i,
   re-run the ensemble with P_i replaced by a perturbed copy (mass and
   geometry jittered by +/-10%) and record the change in residual,
   r_i = r_comp(S) - r_comp(S with P_i perturbed).
   Credit is defined by causal effect rather than by which body touched
   the violating constraint, so coupled constraints (e.g. a support
   residual that depends on both supporter and supported geometry/mass)
   are not forced into a single-object fault decomposition.

# Phase 4: RL update
9. Reward r = r_single (from VisionCoder's per-object checks) + lambda * r_comp,
   with lambda=0.7 annealed to 0.3 over training.
10. Update the MLLM policy with PPO using r, keeping vision encoder and
    projector frozen (as in VisionCoder).
```

**Why this design.** We chose a scene-level executable program as the supervision medium over a learned scene-graph classifier because executable code exposes physical constraints as runnable assertions that a physics engine can falsify, accepting the cost that program synthesis is harder to optimize than classification. We chose to derive constraints from a multi-body simulation trace rather than from pairwise image-space heuristics because contact, support, and stability are dynamical properties that only appear under joint execution, accepting the cost of higher simulation compute per rollout. We chose to attribute residuals to specific object code segments via counterfactual leave-one-out re-simulation rather than applying a single scene-level scalar reward because credit must reach the object program that caused a composition failure, accepting the cost of K-fold re-simulation per attribution. We chose to combine the composition reward with VisionCoder's single-object reward rather than replacing it because per-object feasibility remains a necessary prerequisite, accepting the cost of reward-weight tuning. Unlike PhysBench/PhysAgent, which evaluate physical understanding at isolated-item granularity, and unlike a simple application of multi-body simulation to a new domain, ComposePhys-RL's reward is structurally derived from cross-body constraint residuals that are absent from any single-object verifier; a domain expert would not describe this as 'VisionCoder plus a simulator' because the verifier's constraint set, ensemble aggregation, and counterfactual credit attribution are new computational quantities, not a new dataset or hyperparameter.

**Why it measures what we claim.** The composition reward r_comp measures multi-body physical consistency because the named assumption is that a physics engine's constraint residuals (penetration depth, force balance, interpenetration events, pose drift) are faithful proxies for real-world contact, support, collision, and stability; this assumption fails when the simulator's material parameters or friction model diverge from the real scene, in which case r_comp reflects simulator-specific artifacts rather than physical consistency. The ensemble aggregation (mean over K=8 randomized dynamics settings minus beta times the cross-setting standard deviation) measures robustness of physical consistency because the named assumption is that a program consistent across dynamics it did not choose is more likely to be consistent in the real scene; this assumption fails when the randomization range does not cover the real scene's dynamics, in which case the ensemble reward reflects coverage of the chosen range rather than real-world consistency. The per-object credit r_i measures attribution of composition failure to a specific generated program because the named assumption is that a counterfactual perturbation of P_i isolates the causal contribution of that object's program to the violating constraint; this assumption fails when a violation is caused by an interaction between two programs' parameters, in which case r_i reflects a shared fault rather than a single-object error. The annealed weight lambda measures the trade-off between single-object feasibility and composition consistency because the named assumption is that early training needs strong per-object grounding before composition signals are informative; this assumption fails when composition failures dominate from the start, in which case the schedule delays learning the composition constraint.

## Contribution

['ComposePhys-RL, a framework that extends executable-code physical reconstruction from single objects to multi-object scenes by adding a multi-body physics-engine test harness that derives contact, support, collision, and stability constraints across all reconstructed assets and attributes violations to specific generated code segments.', 'A compositional physics reward with execution-trace-based credit attribution that feeds scene-level failure signals back into reinforcement learning, producing a verifiable training signal for multi-body physical consistency that single-object verification cannot provide.', 'A scene-level executable program representation and verification protocol for multi-object physical reasoning, together with an analysis of how composition-level constraint residuals behave under joint simulation.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Multi-object scenes from VisionCoder-Sim assets | Compositional scenes with known ground-truth physics |
| Dataset (external) | PhysBench subset (physical object relationships, physics-based dynamics) | Tests transfer to an external physical reasoning benchmark |
| Dataset (real) | 200 real multi-view scenes with human-annotated physical consistency labels | Breaks reward/metric circularity with independent labels |
| Primary metric | Compositional constraint satisfaction rate | Directly measures cross-body physical consistency |
| Secondary metric | Human-annotated physical consistency agreement on real scenes | Independent of the simulator residuals that define the reward |
| Secondary metric | PhysBench accuracy on relationship and dynamics subsets | Tests transfer beyond VisionCoder-Sim assets |
| Baseline | VisionCoder single-object verifier | Tests whether per-object checks suffice for scenes |
| Baseline | Naive multi-body extension (VisionCoder verifier run on all objects simultaneously, no cross-body residuals) | Isolates the specific residual formulation from mere joint execution |
| Baseline | PhysAgent | Tests scene-level reasoning without executable verification |
| Baseline | Scene-graph classifier | Tests whether non-executable structure predicts physics |
| Ablation-of-ours | ComposePhys-RL without r_comp | Isolates contribution of compositional reward |
| Ablation-of-ours | ComposePhys-RL with single nominal dynamics setting (K=1) | Isolates contribution of the ensemble aggregation |
| Ablation-of-ours | ComposePhys-RL with per-object scalar attribution instead of counterfactual leave-one-out | Isolates contribution of causal credit attribution |

### Why this setup validates the claim

The central claim is that cross-body constraint residuals from a multi-body physics engine provide a training signal that single-object verifiers and non-executable scene representations cannot supply. VisionCoder tests the sub-claim that per-object feasibility is insufficient: if it matches our method on multi-object scenes, composition-level verification adds nothing. The naive multi-body extension tests whether the specific residual formulation (contact, support, collision, stability) yields gains beyond mere joint execution: if it matches us, the residual formulation is not the causal ingredient. PhysAgent tests whether a strong VLM with external vision tools can infer physical consistency without executable simulation; if it matches us, the executable-code medium is unnecessary. The scene-graph classifier tests whether explicit constraint execution is needed at all, or whether structure prediction suffices. The ablation removes r_comp while keeping everything else, isolating the compositional reward as the causal ingredient. The K=1 ablation tests whether the ensemble aggregation matters, and the scalar-attribution ablation tests whether counterfactual credit matters. Compositional constraint satisfaction rate is the right primary metric because it is computed from the same physics-engine residuals that define the reward, so any improvement is directly attributable to better cross-body physical consistency rather than to a proxy correlated with it; because that metric is circular with the reward, we pair it with human-annotated physical consistency agreement on 200 real multi-view scenes and with PhysBench accuracy on relationship and dynamics subsets, both of which are independent of the simulator residuals and therefore test whether the learned reward transfers rather than merely fitting the simulator's contact model.

### Expected outcome and causal chain

**vs. VisionCoder single-object verifier** — On a case where two reconstructed objects must support and contact each other, the baseline produces individually plausible programs whose joint execution causes penetration or collapse because its verifier never executes bodies together. Our method instead derives contact, support, and collision residuals from a joint 200-step simulation under K=8 randomized dynamics settings and attributes violations to the responsible object programs via counterfactual leave-one-out re-simulation, so we expect a clear gap on multi-object contact and stability subsets but near-parity on single-object feasibility, confirming that the gain is specifically compositional.

**vs. Naive multi-body extension** — On a case where all objects are instantiated in one world but no cross-body residuals are derived, the baseline can detect that something moved but cannot localize or penalize which contact, support, or collision constraint failed, so its reward is a single undifferentiated signal. Our method instead computes per-constraint residuals (c_k, s_k, col_k, st_k) and aggregates them across the K=8 dynamics ensemble, so we expect our advantage to appear specifically on scenes with multi-body interaction chains and to shrink on scenes where joint execution alone already exposes the failure.

**vs. PhysAgent** — On a case where a VLM must judge whether a stack of objects is physically stable, the baseline produces a plausible-sounding but incorrect verdict because it reasons over images and tool outputs without runnable constraint assertions. Our method instead synthesizes an executable scene program and falsifies it through penetration depth, force balance, and pose-drift residuals across randomized dynamics, so we expect a larger advantage on stability and support subsets than on object-property subsets where visual common sense already suffices.

**vs. Scene-graph classifier** — On a case where predicted pairwise relations are locally correct but globally inconsistent, the baseline produces a scene graph that cannot be executed and therefore misses dynamical failure because it never simulates joint motion. Our method instead compiles relations into a physics world and checks them under execution, so we expect our advantage to concentrate on cases with multi-body interaction chains and to shrink on static adjacency-only scenes.

**vs. Ablation without r_comp** — Removing r_comp leaves only VisionCoder's per-object reward, so the policy has no signal about cross-body constraints; we expect performance to fall to the VisionCoder level on contact, support, collision, and stability subsets while single-object feasibility is unchanged.

**vs. Ablation with K=1 nominal dynamics** — With a single nominal dynamics setting, the policy can satisfy the reward by choosing simulator parameters that make its own program feasible; we expect the K=1 ablation to match our method on the simulator-residual metric but to fall below it on human-annotated real-scene consistency and on PhysBench, which is the signature of simulator-specific artifact fitting.

**vs. Ablation with per-object scalar attribution** — Replacing counterfactual leave-one-out credit with attribution to the body that touched the violating constraint misassigns credit on coupled constraints (e.g. a support residual that depends on both supporter and supported geometry and mass); we expect higher PPO variance and slower learning on support and stability subsets.

### What would falsify this idea

If ComposePhys-RL's gain over VisionCoder is uniform across single-object and multi-object subsets rather than concentrated on contact, support, collision, and stability cases, or if removing r_comp leaves performance unchanged, then the compositional reward is not the causal ingredient and the central claim is wrong. If the K=1 nominal-dynamics ablation matches our method on human-annotated real-scene consistency and on PhysBench, then the ensemble aggregation is not doing the work and the reward is fitting simulator artifacts rather than physical consistency.

## References

1. VisionCoder: Reinforcing Physical Understanding by Reconstructing the World as Executable Code
