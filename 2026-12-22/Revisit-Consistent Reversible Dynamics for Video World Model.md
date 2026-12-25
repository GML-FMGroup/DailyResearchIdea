# Revisit-Consistent Reversible Dynamics for Video World Models

## Motivation

Across the video-world-model lineage, spatial memory is used only as a conditioning or retrieval prior: StateFlow selects frames that maximize spatio-temporal coverage, and persistent-memory world models condition generation on a stored 3D map, yet neither constrains how the latent state is allowed to evolve while it is out of view. The structural root cause is that memory selection and transition dynamics are decoupled—coverage says which past frames to attend to, not what transition law must hold when the camera returns—so state updates during occlusion are unconstrained and revisits can violate physical continuity. This recurs across StateFlow and the long-term spatial-memory and persistent-embodied world-model lines, leaving physics-consistent out-of-sight evolution unestablished even as retrieval coverage improves.

## Key Insight

If the out-of-sight transition is parameterized as a pose-conditioned invertible map, then returning along the same camera trajectory applies the inverse operator, so revisit consistency becomes an algebraic identity that the memory-conditioned dynamics must satisfy rather than a soft similarity that a retrieval prior can only encourage.

## Method

## What it is
**RID-Mem** (Reversible Invariant Dynamics Memory) augments StateFlow's Space-Time Aware Memory with an invertible, camera-pose-conditioned transition kernel acting on a compact latent state, trained with a revisit consistency loss verified by a physics-commonsense scorer. Inputs: historical frames with camera poses, current control signal, and a revisit flag. Outputs: generated video chunks whose latent state is constrained to return to the stored state when the camera revisits a previously observed pose.

**Load-bearing assumption (stated explicitly):** RID-Mem assumes that the out-of-sight state evolution between two visits to the same camera pose is a deterministic, pose-conditioned diffeomorphism whose return trajectory is the exact inverse of the outbound trajectory, so that the stored latent z_j can be recovered by applying Flow_theta^{-1} to the revisited latent z_t. This assumption is only claimed to hold on the declared **reversible-event subset** of the benchmark (continuous state change: object motion, lighting change, camera-relative pose change); it is explicitly not claimed for irreversible events (object destruction, occlusion-induced state change, stochastic dynamics), which are excluded from the L_rev term and reported separately. The assumption is empirically grounded by (i) quantifying the fraction of out-of-sight events in the StateFlow benchmark that are continuous vs. irreversible, and (ii) reporting the invertible flow's reconstruction error on held-out ground-truth revisit trajectories before any L_rev training.

## How it works
```pseudocode
# State: latent z_t in R^d (d=512), pose p_t in SE(3), time t
# Memory M: list of (z_i, p_i, t_i, frame_i)
# Flow_theta: 6 coupling layers, each a 2-layer MLP (hidden=256, GeLU),
#   alternating affine coupling masks; conditioned on delta_p (6-dim) and context (256-dim)
#   via FiLM (scale+shift) on each coupling MLP's hidden layer
# Base video model: frozen; only Flow_theta and a 2-layer memory adapter (hidden=256) are trained

1. MEMORY SELECTION (inherited from StateFlow)
   candidates = M
   selected = top_k(candidates, k=8, score=spatio_temporal_coverage(p_t, t))

2. POSE-CONDITIONED INVERTIBLE TRANSITION
   delta_p = p_t - p_{t-1}                # 6-dim SE(3) delta
   context = encode(selected)             # 256-dim memory conditioning vector
   z_t = Flow_theta(z_{t-1}; delta_p, context)   # 6 invertible coupling layers
   # Inverse is exact: z_{t-1} = Flow_theta^{-1}(z_t; delta_p, context)

3. REVISIT DETECTION
   if exists (z_j, p_j) in M with ||p_t - p_j|| < eps_pose (eps_pose = 0.05 m / 2 deg)
      and event_type(p_j -> p_t) == REVERSIBLE:
       z_revisit_pred = Flow_theta^{-1}(z_t; p_t - p_j, context_j)
       L_rev = || z_revisit_pred - z_j ||^2
   else:
       L_rev = 0

4. PHYSICS VERIFIER LOSS (training only)
   frames = decode(z_t)
   s_phys = VideoConPhysics(frames, prompt)
   L_phys = max(0, margin - s_phys)     # margin=0.5

5. TOTAL LOSS
   L = L_gen + lambda_rev * L_rev + lambda_phys * L_phys
   # lambda_rev=1.0, lambda_phys=0.1

6. MEMORY UPDATE
   M.append((z_t, p_t, t, frames))
```

**Training procedure (concrete):** Base video model frozen; Flow_theta (6 coupling layers, ~1.2M params) and memory adapter (~0.3M params) trained on precomputed latents for 20k steps, batch size 32, AdamW lr=1e-4, cosine schedule, 100-step warmup. Pose-noise augmentation: delta_p perturbed with Gaussian sigma=0.01 m / 0.5 deg during training. Revisit pairs are sampled from the StateFlow camera-revisit benchmark; only pairs labeled REVERSIBLE contribute to L_rev. Compute estimate: ~40 GPU-hours on 8x A100 for the flow+adapter training on precomputed latents; fallback to 256x256 resolution if full-resolution latents exceed budget.

## Why this design
We chose an invertible coupling-layer flow over a learned residual correction because an invertible map makes revisit consistency an exact algebraic identity (applying the inverse along the return trajectory), accepting the cost that the transition family is restricted to diffeomorphisms and cannot represent irreversible events such as object destruction; this restriction is the point, since out-of-sight evolution in the targeted benchmarks is dominated by continuous state change. We chose pose-conditioned conditioning over a global transition because camera motion is the only exogenous variable that determines which stored state a revisit should recover, accepting the cost that pose estimation errors propagate into the invariant; we mitigate this with a pose-noise augmentation during training. We chose the physics-commonsense verifier as a training-time loss rather than a post-hoc filter because a filter cannot shape the transition kernel, accepting the cost of scorer bias; we weight it low (0.1) so it regularizes rather than dominates. This is not a variant of retrieval-augmented generation (VRAG) or StateFlow's coverage selection: those retrieve which frames to condition on, whereas RID-Mem constrains the transition law itself, so a domain expert would not describe it as improved retrieval.

## Why it measures what we claim
`L_rev` (the latent revisit discrepancy) measures out-of-sight dynamics consistency because the invertibility assumption makes the return trajectory the exact inverse of the outbound trajectory, so any discrepancy is attributable to a violation of the transition law rather than to memory coverage; this assumption fails when the pose estimate at revisit is inaccurate, in which case `L_rev` reflects pose noise instead of dynamics error. `s_phys` (the VideoCon-Physics score) measures physical commonsense of the generated revisit because the scorer was trained to judge caption-adherence and physical-law compliance on real-world interaction prompts; this assumption fails when the scorer's training distribution does not cover the benchmark's material interactions, in which case it reflects scorer bias rather than physics. The spatio-temporal coverage score measures memory relevance because it assumes camera pose and time are sufficient statistics for which past state is observable at revisit; this assumption fails under large occlusions where a covered frame is not actually visible, in which case coverage reflects geometric proximity rather than observational relevance. **Missing equivalence (D sub-block):** latent `L_rev` measures physical continuity only under the assumption that the flow's latent space preserves physical state distances (i.e., a small latent discrepancy corresponds to a small physical discrepancy in the decoded frames); this assumption fails when the decoder ignores latent perturbations (decoder insensitivity), in which case `L_rev` reflects latent-space geometry rather than physical continuity. We test this with a decoder-sensitivity probe: perturb z_j by the observed L_rev magnitude and measure frame-level physical violation via VideoCon-Physics; if perturbation produces no measurable frame change, the latent metric is not a physical-continuity proxy.

## Contribution

(1) RID-Mem, a pose-conditioned invertible transition kernel coupled to StateFlow's Space-Time Aware Memory that turns revisit consistency into an algebraic identity rather than a soft retrieval prior. (2) A training-time physics-commonsense consistency loss on revisited frames that constrains out-of-sight state evolution jointly with the reversible invariant. (3) A revisit-consistency evaluation protocol isolating dynamics error from memory-coverage error via the inverse-trajectory probe.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | StateFlow camera-revisit benchmark (reversible-event subset; irreversible events reported separately) | Targets out-of-sight evolution with revisit trajectories |
| Primary metric | Revisit consistency (latent L_rev and frame coherence) | Directly measures return-to-stored-state fidelity |
| Secondary metric | VideoCon-Physics score on revisit frames | Checks physical commonsense of revisited content |
| Secondary metric | Decoder-sensitivity probe (perturb z_j, measure frame-level physical violation) | Tests latent-to-physical equivalence assumption |
| Baseline | StateFlow | Tests whether invertible transition adds beyond coverage selection |
| Baseline | VRAG | Tests whether transition-law constraint beats retrieval conditioning |
| Baseline | VideoPhy-style physical commonsense | Tests whether physics verifier shapes dynamics, not just filtering |
| Ablation-of-ours | RID-Mem without L_rev | Isolates invertible revisit constraint from physics loss |
| Ablation-of-ours | RID-Mem with identity flow (no coupling layers) | Tests whether L_rev is trivially satisfiable by no dynamics |
| Calibration | Held-out ground-truth revisit trajectories (n=200 pairs) | Empirically grounds the diffeomorphism assumption |

### Why this setup validates the claim

The central claim is that constraining the transition law itself—not merely selecting better memory frames—is what enables consistent out-of-sight state evolution on camera revisits. StateFlow isolates the value of coverage-based memory selection, so any gain over it must come from the invertible pose-conditioned transition rather than from better retrieval. VRAG isolates the value of retrieval-augmented conditioning with global state, so beating it tests whether an algebraic revisit constraint is more effective than retrieval alone. The ablation without L_rev isolates whether the revisit constraint, rather than the physics-verifier loss or general capacity, produces the effect. The identity-flow ablation tests the self-referentiality failure mode: if an identity flow (which ignores out-of-sight evolution) achieves the same L_rev as the full flow, then L_rev cannot distinguish consistent dynamics from no dynamics. The held-out ground-truth revisit calibration quantifies the fraction of out-of-sight events that are continuous vs. irreversible and reports the flow's reconstruction error on ground-truth revisits, empirically grounding the diffeomorphism assumption rather than asserting it. The decoder-sensitivity probe tests the missing equivalence that latent L_rev measures physical continuity. Revisit consistency is the right primary metric because the claim is specifically about returning to a stored state at a previously observed pose; a metric that does not condition on revisit would not detect the predicted effect. Together these form a falsifiable test: if RID-Mem does not beat both retrieval baselines specifically on revisit instances, if removing L_rev does not erase the gain, or if the identity flow matches the full flow on L_rev, the mechanism claim fails.

### Expected outcome and causal chain

**vs. StateFlow** — On a case where the camera looks away while an object's state changes and then revisits the same pose, StateFlow produces a revisited frame whose static attributes drift because its coverage selection retrieves frames but imposes no constraint that the transition law return to the stored state. Our method instead applies the inverse flow along the return trajectory, so the latent state is pulled back toward the stored z_j, and we expect a clear revisit-consistency gap over StateFlow concentrated on revisit chunks, with near-parity on non-revisit chunks. We expect this gap to hold on the reversible-event subset and to shrink or reverse on irreversible events, which we report separately.

**vs. VRAG** — On a case where the revisit occurs after a long context window and the retrieved global state is only weakly in-context-learnable, VRAG produces incoherent long-term state because retrieval conditions the input but does not constrain the transition to invert. Our method instead makes the return an algebraic inverse of the outbound transition, so we expect a larger revisit-consistency advantage on long-gap revisits than on short-gap revisits, where both methods should be closer.

**vs. RID-Mem without L_rev** — On the same revisit cases, the ablated model produces drift similar to StateFlow because without L_rev the invertible flow is not trained to satisfy the return identity, so the algebraic structure is unused. Our full method enforces the revisit discrepancy directly, so we expect the ablation to lose most of the revisit-consistency gain while retaining comparable general generation quality, confirming that L_rev is the causal ingredient.

**vs. RID-Mem with identity flow** — On the same revisit cases, the identity flow ignores out-of-sight evolution and trivially satisfies L_rev=0 by returning z_t unchanged; if this ablation matches the full flow on L_rev, then L_rev is self-referential and cannot distinguish consistent dynamics from no dynamics. We expect the identity flow to fail on the held-out ground-truth revisit calibration (high reconstruction error on ground-truth revisits) and on the VideoCon-Physics score, confirming that L_rev alone is insufficient without the non-degeneracy check.

### What would falsify this idea

If RID-Mem's gain over StateFlow and VRAG is uniform across revisit and non-revisit chunks rather than concentrated on revisit instances, if removing L_rev leaves revisit consistency unchanged, or if the identity-flow ablation matches the full flow on L_rev, then the invertible transition constraint is not what produces the effect and the central claim is wrong. Additionally, if the held-out ground-truth revisit calibration shows high reconstruction error on the reversible-event subset, the diffeomorphism assumption is empirically false and the method's scope must be restricted further.

## References

1. StateFlow: Modeling Out-of-Sight State Evolution of Video World Model
