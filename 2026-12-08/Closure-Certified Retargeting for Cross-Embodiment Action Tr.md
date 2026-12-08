# Closure-Certified Retargeting for Cross-Embodiment Action Transfer

## Motivation

Existing cross-embodiment pipelines such as ReEmbody and UniAct assume that a universal action space retargets totally onto any target embodiment, but neither establishes that the composition of universal actions with embodiment-specific details covers the target's executable action set. ReEmbody's LLM-agent search for target controllers is a heuristic over this unverified map, so zero-shot transfer can silently fail whenever the target requires a joint configuration outside the image of the retargeting map. The root cause is structural: the universal action space is fixed and morphology-agnostic, while the target's executable set is morphology-parameterized, and no closure check exists before transfer is attempted.

## Key Insight

Retargeting closure is a surjectivity property of a morphology-parameterized map that can be certified by a finite covering argument over the target's kinematic family, so augmenting the universal action space with morphology-parameterized primitives and checking coverage before transfer converts an unverified assumption into a decidable pre-condition.

## Method

**What it is.** ClosureCert is a retargeting layer that takes a source universal action space (UniAct-style), a declared target morphology family with kinematic parameters, and a set of task-family relation contracts, and outputs either a certified retargeting map onto the target's executable action set or a concrete witness action that the map fails to cover. It is invoked before any ReEmbody-style zero-shot data transfer.

**Load-bearing assumption (stated explicitly).** The certificate is sound with respect to the *continuous* sets A_theta(c) and R_theta(U_theta(c)), not with respect to the finite 64-point primitive grid. Concretely: for each contract c we compute (i) a certified outer approximation O(c) of the image R_theta(U_theta(c)) by propagating interval bounds and a Lipschitz constant L_R through the differentiable decoder, and (ii) a certified inner approximation I(c) of the executable set A_theta(c) by branch-and-bound over the joint-limit polytope. We declare surjectivity onto A_theta(c) only when I(c) ⊆ O(c); otherwise the branch-and-bound cell that is not contained in O(c) is emitted as the witness. The 64-point grid Phi(theta) is a *refinement heuristic* that shrinks O(c) (by adding primitives), not the object being certified. If the interval/Lipschitz bounds are loose (large L_R), O(c) is large and the certificate is conservative — it may fail to certify a map that is in fact surjective — but it never certifies a non-surjective map. This is the property the original max-min surrogate lacked.

**How it works.**

```pseudocode
INPUT: universal action set U (from UniAct), target morphology params theta,
       executable set A_theta (joint limits, kinematic constraints),
       task-family contracts C, tolerance epsilon,
       Lipschitz constant L_R of the decoder (estimated by 1000 random
       finite-difference probes, take max), interval bound width delta=1e-3

1. AUGMENT: lift U to U_theta = U x Phi(theta), where Phi(theta) is a
   finite set of morphology-parameterized primitives (grasp aperture,
   approach direction, wrist orientation) sampled on a grid of size
   n_phi = 64 per contract in C. Phi(theta) is used ONLY to tighten
   the outer approximation O(c) in step 3; it is not the certified set.

2. RETARGET: define R_theta: U_theta -> A_theta by composing the
   UniAct universal-action decoder with embodiment-specific joint
   details (limits, offsets). R_theta is differentiable; its Lipschitz
   constant L_R is estimated once per morphology (1000 probes).

3. OUTER-APPROXIMATE: for each contract c in C, compute a certified
   outer approximation O(c) of R_theta(U_theta(c)) by interval
   arithmetic through the decoder: for each u in U_theta(c), the
   image lies in the box R_theta(u) +/- L_R * delta; take the union
   of these boxes over the 64 grid points and over the continuous
   U-interval (propagated by interval arithmetic, not sampled).

4. INNER-APPROXIMATE: for each contract c in C, compute a certified
   inner approximation I(c) of A_theta(c) by branch-and-bound over
   the joint-limit polytope: recursively bisect each joint range,
   discard cells that violate c's contact/timing constraints, and
   keep cells whose entire volume satisfies the constraints. Stop
   when cell diameter < epsilon or depth > 12.

5. CERTIFY: if I(c) is contained in O(c) for all c in C, declare
   R_theta surjective onto A_theta restricted to C, and pass U_theta
   to ReEmbody's LLM-agent controller synthesis with R_theta fixed.

6. WITNESS: if some branch-and-bound cell of I(c) is not contained
   in O(c), emit that cell (its center and its joint-range bounds)
   as the witness. Expand Phi(theta) along the witness's morphology
   axis (coordinate ascent, up to 3 rounds) and repeat 3-5.
```

**Why this design.** We chose a finite morphology-parameterized primitive grid over a continuous learned action prior because the coverage question is a max-min over a compact set, and a finite grid makes the coverage program decidable with a stated tolerance, accepting the cost that very fine morphological variation may require grid refinement. We chose a differentiable retargeting map over a black-box LLM-synthesized controller because differentiability lets the coverage program's inner minimization be solved by gradient descent, accepting the cost that non-smooth joint limits must be handled by projection. We chose to emit a witness action rather than a scalar coverage score because a witness is actionable for grid expansion, accepting the cost that the witness is only as informative as the contract set. Unlike ReEmbody, which uses an LLM agent to search controllers without a coverage guarantee, and unlike UniAct, which fixes the universal action space, ClosureCert makes the retargeting map's image an explicit object that is checked and expanded; a domain expert would not describe this as a variant of ReEmbody because the LLM agent is demoted from controller synthesizer to consumer of a certified map.

**Why it measures what we claim.** The containment check `I(c) ⊆ O(c)` measures retargeting closure because the assumption that the interval/Lipschitz outer approximation O(c) is a certified superset of the image and the branch-and-bound inner approximation I(c) is a certified subset of the executable set makes containment a sound (conservative) certificate of surjectivity; this assumption fails when the Lipschitz constant L_R is loose (large interval width), in which case O(c) is large and the certificate is conservative — it may fail to certify a surjective map, but it never certifies a non-surjective one. The witness cell measures the specific uncovered region because the assumption that the branch-and-bound cell is a certified subset of A_theta(c) not contained in O(c) makes the cell a sound witness of non-coverage; this assumption fails when contact constraints are non-convex, in which case the branch-and-bound cell is a local uncovered region rather than a global one. The grid size n_phi measures coverage resolution because the assumption that morphology parameters vary smoothly within a contract makes a 64-point grid an epsilon-net for tightening O(c); this assumption fails for discontinuous morphology families, in which case n_phi under-resolves the primitive space and O(c) remains loose.

## Contribution

['A closure-certified retargeting layer (ClosureCert) that augments a fixed universal action space with morphology-parameterized primitives and decides retargeting surjectivity via a coverage program before zero-shot transfer.', 'A witness-guided grid expansion procedure that turns coverage failures into actionable morphology-axis refinements, converting an unverified assumption in ReEmbody and UniAct into a checked pre-condition.', 'An empirical protocol that measures the coverage gap across target morphology families and correlates it with downstream transfer success, identifying when zero-shot transfer is structurally impossible rather than merely hard.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | ReEmbody three-task, two-robot transfer suite | Matches the transfer setting ClosureCert gates |
| Primary metric | Certified-coverage pass rate vs. downstream success | Ties certification to real transfer outcome |
| Secondary metric | Certificate precision/recall as a failure predictor across 5 morphologies (3 ReEmbody + 2 held-out) | Tests whether the certificate is a reusable gate, not a one-suite artifact |
| Baseline | ReEmbody (uncertified LLM controller synthesis) | Tests whether certification improves transfer |
| Baseline | UniAct fixed universal actions | Tests whether fixed action space suffices |
| Baseline | CrossDex retargeting policy | Tests a learned retargeting alternative |
| Baseline | Chamfer / nearest-neighbor set-distance coverage score (no interval bounds) | Tests whether the certificate is reducible to standard set-distance metrics |
| Ablation-of-ours | ClosureCert with witness emission disabled | Isolates the value of grid expansion |
| Ablation-of-ours | ClosureCert with interval outer approximation replaced by point-sampled image (64 points, no Lipschitz bound) | Isolates the value of the sound outer approximation |
| Ablation-of-ours | ClosureCert with branch-and-bound inner approximation replaced by 64-point sampling of A_theta(c) | Isolates the value of the certified inner approximation |
| Ablation-of-ours | ClosureCert with a known non-convex contact constraint injected (e.g., a U-shaped obstacle requiring a two-phase approach) | Tests the predicted degradation of the witness under non-convex contacts |

### Why this setup validates the claim

The central claim is that checking and expanding the retargeting map's image before ReEmbody-style transfer converts coverage gaps into actionable morphology refinements, yielding better downstream transfer. ReEmbody tests the sub-claim that an LLM controller synthesizer alone is insufficient because it never asks whether the target action set is reachable from the source action space; if certification adds nothing, ReEmbody should match us on the same tasks. UniAct tests the sub-claim that a fixed universal action space cannot cover heterogeneous morphology families without morphology-parameterized augmentation. CrossDex tests whether a learned retargeting map, without explicit coverage checking, misses the same uncovered regions we detect. The Chamfer/nearest-neighbor baseline tests whether our certificate is reducible to a standard set-distance metric: if Chamfer matches our precision/recall as a failure predictor, the interval/Lipschitz machinery is unnecessary. The witness-disabled ablation isolates our mechanism: if gains come from grid expansion rather than from certification bookkeeping, disabling witnesses should erase the advantage. The point-sampled-image and point-sampled-A_theta ablations isolate the two halves of the sound certificate: if either matches the full method, the interval/branch-and-bound machinery is unnecessary. The non-convex-contact ablation tests the stated failure mode of the witness: we predict the witness degrades from a global to a local boundary point, so the certificate's recall should drop on that subset while precision stays high. The primary metric pairs the certificate's own prediction with downstream success, so a false certificate shows up as certified-but-failing transfers, which is exactly the diagnostic that distinguishes a real coverage guarantee from a plausible one. The 5-morphology precision/recall sweep tests whether the certificate is a reusable gate rather than a one-suite artifact.

### Expected outcome and causal chain

**vs. ReEmbody** — On a case where the target robot's gripper aperture and wrist envelope differ enough that the LLM-synthesized controller cannot realize the source grasp, ReEmbody produces a controller that executes but contacts the object off-center, because its LLM agent searches controllers without any check that the target action set is reachable from the universal space. Our method instead emits a branch-and-bound witness cell at the uncovered aperture boundary and expands the morphology grid along that axis before synthesis, so we expect a noticeable success gap on the morphology-shifted task and parity on the near-identical task.

**vs. UniAct** — On a case where a task-family contract requires an approach direction outside the fixed universal action image, UniAct produces actions that are decoded faithfully but land outside the target's executable set after joint-limit projection, because its universal space is fixed and never augmented per morphology. Our method instead lifts the universal set with morphology-parameterized primitives and certifies the image via interval containment before transfer, so we expect a concentrated gap on the contract subset with direction-sensitive grasps and parity on symmetric grasping tasks.

**vs. CrossDex** — On a case where the executable set is disconnected by joint limits, CrossDex produces a retargeting that covers the dominant connected component but silently leaves a smaller component uncovered, because a learned map without coverage checking optimizes average fit rather than worst-case reachability. Our method instead reports the largest uncovered branch-and-bound cell as a witness and refines the grid there, so we expect a modest average-success gap but a large gap on the disconnected-morphology subset.

**vs. Chamfer / nearest-neighbor set-distance** — On a case where the image is epsilon-dense in A_theta(c) but not surjective (a small uncovered component), Chamfer reports a small distance and certifies coverage, because it measures average nearest-neighbor distance rather than containment. Our method instead requires I(c) ⊆ O(c) and emits the uncovered cell as a witness, so we expect Chamfer to have lower precision as a failure predictor (it certifies maps that fail downstream) and our method to have higher precision, with recall comparable on the connected-morphology subset.

**vs. witness-disabled ablation** — On a case where the initial 64-point grid leaves a gap, the witness-disabled variant certifies failure but cannot refine, because it has no actionable witness to expand along. Our method instead expands Phi(theta) along the witness axis, so we expect the witness-disabled variant to match us on already-covered tasks and to fall behind on the morphology-shifted and disconnected subsets.

**vs. point-sampled-image ablation** — On a case where the decoder's Lipschitz constant is large, the point-sampled image underestimates the true image extent and certifies a map that is not surjective, because it ignores the interval width L_R * delta. Our method instead uses the interval outer approximation, so we expect the point-sampled variant to have lower precision as a failure predictor, with the gap growing with L_R.

**vs. point-sampled-A_theta ablation** — On a case where A_theta(c) is disconnected, the 64-point sampling of A_theta(c) misses the smaller component and certifies coverage, because it has no inner approximation of the executable set. Our method instead uses branch-and-bound to certify I(c), so we expect the point-sampled variant to have lower recall on the disconnected-morphology subset.

**vs. non-convex-contact ablation** — On a case where the contact constraint is non-convex (U-shaped obstacle), the branch-and-bound witness is a local uncovered cell rather than a global one, because the inner approximation I(c) is a union of cells and the witness is the first cell not contained in O(c). Our method's certificate remains sound (it never certifies a non-surjective map) but its witness is less informative for grid expansion, so we expect the certificate's recall to drop on this subset while precision stays high, and the grid-expansion loop to require more rounds (up to 3) to close the gap.

### What would falsify this idea

If our gain over ReEmbody and UniAct is uniform across all task subsets rather than concentrated on the morphology-shifted and direction-sensitive subsets where the coverage failure is predicted, then certification is not doing the causal work we claim. Equally, if certified transfers fail at the same rate as uncertified ones, the certificate is vacuous and the central claim is wrong. If Chamfer matches our precision/recall as a failure predictor, the interval/Lipschitz machinery is unnecessary and the certificate is reducible to a standard set-distance metric.

## References

1. ReEmbody: Cross-Embodiment Robot Learning via Zero-Shot Data Transfer
