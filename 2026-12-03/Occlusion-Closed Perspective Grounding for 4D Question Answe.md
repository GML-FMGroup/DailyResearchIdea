# Occlusion-Closed Perspective Grounding for 4D Question Answering

## Motivation

Question-aligned trajectory methods such as Quartet4D improve 4D QA by expressing motion from the question's perspective, but they assume the grounding module can uniquely identify the target and its reference perspective from a single forward pass. Under occlusion this assumption breaks structurally: multiple 4D world states and perspective assignments explain the same observed video, so the trajectory fed to the MLLM can be built from a physically impossible assignment (e.g., a target that is actually occluded being treated as visible), and nothing in the pipeline detects the inconsistency. NS-4DPhysics showed that symbolic consistency checks over explicit 4D states resolve such ambiguity, but that check was dropped rather than generalized when grounding became learned, leaving a recurring field-level gap: learned perspective grounding has no closure mechanism tying trajectory evidence to physical occlusion dynamics.

## Key Insight

Occlusion-induced reference ambiguity is resolvable without extra supervision because the set of perspective assignments consistent with a physically plausible 4D world state is a closure system — symbolic collision/visibility constraints shrink the ambiguity set to a unique assignment or expose it as genuinely undetermined, giving the MLLM either a certified trajectory or an explicit abstention instead of a silently wrong one.

## Method

**What it is.** OC-Perspective (Occlusion-Closed Perspective grounding) takes a video, a 4D QA question, and a set of candidate 4D world states produced by a 3D generative model with a physics prior, and outputs either a certified question-aligned relative trajectory plus its perspective assignment, or an explicit ambiguity flag. It couples trajectory construction to a symbolic occlusion/collision consistency check so the evidence handed to the Trajectory-QA MLLM is physically admissible by construction.

**Load-bearing assumption (stated explicitly).** The closure is sound only if the true 4D world state is contained in the candidate set S and the visibility/collision predicates are accurate on those states. Because the 3D generative model can produce physically plausible but wrong states (e.g., a hallucinated occluder) and because segmentation noise can eliminate a correct assignment, uniqueness of the surviving set |U|=1 is not by itself evidence of correct grounding. The method therefore does not treat |U|=1 as a certificate; it treats *stability of the surviving assignment under perturbation of S and of the predicate thresholds* as the certificate. This is the concrete repair of the load-bearing assumption: CERTIFIED is emitted only when the same assignment survives a bootstrap over the K states and a sweep of the IoU threshold; otherwise AMBIGUOUS is emitted.

**How it works.**

```pseudocode
INPUT: video V, question Q, candidate world states S = {s_1..s_K} (3D generative model + physics prior, K=8 samples)
OUTPUT: certified trajectory T*, perspective p*, or AMBIGUOUS(set)

# Phase 1: candidate perspective assignments from learned grounding
for each s_k in S:
    g_k = GroundingModule(V, Q, s_k)      # target id, candidate perspective p_k
    A_k = { (p, target) : p in PerspectiveSet(g_k), consistent with s_k at t_0 }

# Phase 2: symbolic occlusion/collision consistency closure
U = union_k A_k
for each assignment a in U:
    for each timestep t in 1..T:
        vis = VisibilityCheck(a.target, a.perspective, s_k, t)   # ray/occluder test
        col = CollisionCheck(a.target, s_k, t)                    # physics-prior collision predicate
        if vis contradicts observed pixel evidence (IoU < 0.5) or col violates prior:
            U = U \ {a}; break

# Phase 2b: coverage-aware stability check (repair of load-bearing assumption)
# Bootstrap over candidate states and IoU threshold; CERTIFIED requires stability.
B = 20 bootstrap resamples of S (with replacement, size K)
TAU = {0.40, 0.45, 0.50, 0.55, 0.60}   # IoU threshold sweep
for each (b, tau) in B x TAU:
    U_{b,tau} = closure(S_b, tau)       # same Phase 2 elimination with threshold tau
stability(a) = fraction of (b,tau) pairs with a in U_{b,tau}

# Phase 3: closure decision
if |U| == 1 and stability(U[0]) >= 0.80:
    a* = U[0]; T* = BuildRelativeTrajectory(a*.target, a*.perspective, s_{k(a*)})
    return CERTIFIED(T*, a*)
else:
    return AMBIGUOUS(U)   # downstream MLLM receives set + per-assignment trajectories
```

Hyperparameters: K=8 world-state samples; visibility IoU threshold 0.5 (swept over {0.40,0.45,0.50,0.55,0.60} in Phase 2b); collision predicate from the physics prior of NS-4DPhysics; bootstrap B=20 resamples; stability threshold 0.80. The Trajectory-QA MLLM consumes either the single certified trajectory or, when AMBIGUOUS, the set of surviving trajectories with an explicit ambiguity token so it can answer conditionally or abstain.

**Why this design.** We chose to run the symbolic consistency check over a *set* of candidate world states rather than over a single estimated state, because occlusion ambiguity is a property of the state estimate, not of the question — checking one state would certify an assignment that a competing state refutes, accepting the cost that K=8 forward passes through the 3D generative model are needed per question. We chose hard symbolic elimination (visibility IoU and physics-prior collision predicates) over a learned consistency scorer because the whole point is closure: a learned scorer returns a soft score that cannot certify uniqueness, accepting the cost that the check is brittle to segmentation noise at the 0.5 IoU boundary. We chose to expose the surviving assignment set to the MLLM as an explicit ambiguity signal rather than forcing a single argmax perspective, because a forced argmax reproduces exactly the silent-wrong-trajectory failure of Quartet4D, accepting the cost that the MLLM must be trained to consume a set-valued input. We added the Phase 2b stability check because the load-bearing assumption — that the true state is in S and the predicates are accurate — is not guaranteed by the generative model, so a certificate based on |U|=1 alone would be an artifact of model error; the stability check makes the certificate a statement about robustness to state-estimation error rather than about the cardinality of a model-dependent set. A domain expert would not describe this as Quartet4D plus NS-4DPhysics: Quartet4D's grounding is a single-pass target/perspective predictor with no notion of a consistency set, and NS-4DPhysics' symbolic reasoning operates on a fixed estimated state to answer, not to certify or abstain on the perspective assignment that another model consumes.

**Why it measures what we claim.** The size of the surviving assignment set |U| measures *reference ambiguity under occlusion* because the assumption is that the physics-prior visibility and collision predicates are sound over the candidate world states, so any assignment they eliminate is genuinely physically impossible given the video; this assumption fails when the 3D generative model produces a state that is physically plausible but wrong (e.g., a hallucinated occluder), in which case |U| reflects model error rather than true ambiguity. The visibility IoU quantity measures *occlusion consistency of a perspective assignment* because the assumption is that observed pixel evidence for the target is reliable when the target is unoccluded; this fails under heavy motion blur, where IoU drops for a correct assignment and it instead reflects image quality. The collision predicate measures *physical admissibility of the trajectory* because the assumption is that the physics prior governing collisions transfers to the scene domain; this fails in domains whose dynamics violate the prior (e.g., non-rigid fluids), where it reflects prior mismatch. The CERTIFIED vs AMBIGUOUS decision measures *whether trajectory evidence can be trusted* because uniqueness of the surviving assignment is assumed equivalent to correct grounding; this fails when two assignments are both consistent but only one matches the question's intent, in which case the flag reflects under-determination of intent rather than of physics. The Phase 2b stability score measures *robustness of the closure to state-estimation error* because the assumption is that a correct assignment survives bootstrap resampling of S and perturbation of the IoU threshold; this fails when the candidate set is too small or the segmentation is too noisy for any assignment to be stable, in which case the stability score reflects candidate-set coverage rather than grounding correctness.

## Contribution

(1) OC-Perspective, a closure module that couples a learned perspective-grounding module to symbolic occlusion/collision consistency checks over a set of candidate 4D world states, producing either a certified question-aligned trajectory or an explicit ambiguity set. (2) A design principle: treating occlusion-induced perspective ambiguity as a closure problem over candidate world states, rather than a single-pass prediction, converts silent wrong-trajectory failures into detectable, abstainable ones. (3) An ambiguity-aware interface between trajectory grounding and the Trajectory-QA MLLM that lets the answering model condition on a set of surviving assignments.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | DynSuperCLEVR | 4D dynamics QA with occlusion/collision structure |
| Dataset (transfer) | DSI-Bench and VLM4D (as used by Quartet4D) | Real-world 4D QA to test abstention signal transfer |
| Primary metric | Accuracy on occlusion-subset vs. unoccluded-subset | Isolates the predicted failure mode directly |
| Secondary metric | False-certification rate (CERTIFIED but wrong perspective) | Directly measures soundness of the closure |
| Secondary metric | Abstention precision/recall on AMBIGUOUS cases | Tests whether the flag fires on genuinely ambiguous cases |
| Baseline | Quartet4D | Single-pass perspective grounding, no consistency set |
| Baseline | NS-4DPhysics | Symbolic reasoning on a fixed estimated state |
| Baseline | Geometry-enhanced MLLM | Strong 4D QA without perspective certification |
| Ablation-of-ours | OC-Perspective w/o ambiguity flag (forced argmax) | Tests whether set exposure, not just checking, drives gains |
| Ablation-of-ours | OC-Perspective w/o Phase 2b stability check | Tests whether coverage-aware certification drives gains |
| Calibration | Predicate precision/recall vs. ground-truth occlusion/collision labels | Grounds the soundness assumption empirically |

### Why this setup validates the claim

The central claim is that certifying a question-aligned perspective against a *set* of candidate world states, rather than committing to one grounding, converts silent-wrong-trajectory failures into either correct answers or explicit abstentions. DynSuperCLEVR is the right dataset because its questions are indexed by physical concepts (velocity, acceleration, collisions) and its scenes contain occluders, so we can partition questions into an occlusion subset and an unoccluded subset — the partition is the falsifiable lever. Quartet4D tests the sub-claim that single-pass grounding silently commits to a wrong perspective under occlusion. NS-4DPhysics tests the sub-claim that symbolic reasoning over a fixed state cannot certify or abstain on the trajectory another model consumes. The geometry-enhanced MLLM tests whether the gain is merely from stronger 4D features rather than from certification. The forced-argmax ablation isolates whether the ambiguity signal itself, not just the consistency check, produces the predicted effect. The no-stability ablation isolates whether the coverage-aware Phase 2b check is what makes the certificate sound rather than an artifact of |U|=1. The calibration experiment measures the precision/recall of the visibility IoU and collision predicates against ground-truth occlusion and collision labels in DynSuperCLEVR, reporting the operating curve around the 0.5 threshold, so the soundness assumption is empirically grounded rather than stipulated. The false-certification rate directly measures the load-bearing assumption: a CERTIFIED output is counted as a false certification if the perspective assignment differs from the ground-truth perspective. Accuracy on the occlusion subset is the right metric because that is precisely where the causal mechanism should manifest; parity on the unoccluded subset is the control that rules out a general capability gain. DSI-Bench and VLM4D test whether the abstention signal transfers beyond synthetic CLEVR-style scenes.

### Expected outcome and causal chain

**vs. Quartet4D** — On a case where a target object is briefly occluded by a passing object and the question asks about its motion from a perspective the occluder blocks, Quartet4D's single-pass grounding commits to the perspective that looks most salient at the sampled frames, producing a trajectory built from a viewpoint that is physically impossible at the occluded timesteps. Our method instead eliminates that assignment during the visibility closure over the K candidate states, leaving either the correct perspective or an explicit ambiguity flag, so we expect a noticeable accuracy gap concentrated on the occlusion subset with near-parity on unoccluded questions. We further expect the false-certification rate to be lower than Quartet4D's silent-wrong rate on the occlusion subset, and the gap to persist on DSI-Bench and VLM4D.

**vs. NS-4DPhysics** — On a collision question where the estimated 4D world state is physically plausible but assigns the wrong object as the colliding body, NS-4DPhysics reasons symbolically over that fixed state and returns a confident wrong answer with no mechanism to flag the state as under-determined. Our method instead checks each candidate state's collision predicate against the observed pixel evidence and drops assignments that no surviving state supports, so we expect NS-4DPhysics to show high confidence on wrong answers in exactly the cases where our ambiguity flag fires, yielding a gap on the collision-reasoning subset.

**vs. Geometry-enhanced MLLM** — On a case requiring counterfactual reasoning about an occluded trajectory, the geometry-enhanced MLLM consumes dense geometric features but still must implicitly choose a reference frame, and under occlusion it averages across inconsistent frames, producing a trajectory that is smooth but wrong. Our method instead hands the MLLM either a certified trajectory or a set with an ambiguity token, so we expect the geometry-enhanced model to match us on unoccluded questions but fall behind on the occlusion subset, confirming the gain is from certification rather than feature quality.

**vs. OC-Perspective w/o Phase 2b stability check** — On a case where the 3D generative model hallucinates an occluder, the no-stability variant will emit CERTIFIED for a wrong assignment because |U|=1 is satisfied by the hallucinated state, whereas the full method will emit AMBIGUOUS because the assignment is not stable under bootstrap resampling of S. We expect the no-stability variant to show a higher false-certification rate and lower accuracy on the occlusion subset, confirming that the coverage-aware check is what makes the certificate sound.

### What would falsify this idea

If our accuracy gain over Quartet4D is uniform across the occlusion and unoccluded subsets rather than concentrated on the occlusion subset, the certification mechanism is not what produces the improvement. Likewise, if the forced-argmax ablation matches the full method, the ambiguity signal itself is doing no work and the central claim is wrong. If the false-certification rate of the full method is not lower than that of the no-stability ablation, the coverage-aware repair is not doing the work it is claimed to do.

## References

1. Seeing Motion from the Right Perspective: Improving MLLMs with Question-Aligned Relative Trajectories for 4D Understanding
