# State-Conserving Video Reshooting via Cycle-Consistent Latent Interaction States

## Motivation

Rover distills interaction and dynamics priors from a pretrained video generator and conditions reshoots on target-view warps, but it preserves contact, deformation, and object state only implicitly through appearance-level priors, with no mechanism guaranteeing that the underlying interaction state survives a novel target viewpoint. The root cause is structural: the diffusion backbone carries no explicit variable for interaction state, so the inherited assumption that appearance priors encode physically consistent state blocks any verifiable conservation constraint — the abstract reports consistency metrics (MEt3R, PA-MPJPE) but these are appearance- and pose-level proxies, not invariants over the physical interaction itself.

## Key Insight

If the interaction state is factored into an explicit contact-graph plus per-object pose/deformation code that is decoded from every generated frame, then conservation across viewpoints becomes an observable cycle-consistency residual rather than an implicit hope, because the source viewpoint provides a ground-truth anchor the reshot state must return to under the same decoder.

## Method

**What it is.** SCoRe (State-Conserving Reshooting) augments Rover's video diffusion backbone with an explicit latent interaction-state variable — a contact graph over tracked object slots plus per-object SE(3) pose and low-rank deformation coefficients — and trains it under a source-viewpoint cycle-consistency loss that renders the reshot video back to the source camera and requires the decoded state to match the source state. Inputs: source video, target-view warps, camera trajectory. Outputs: reshot video plus the decoded interaction-state trajectory.

**Load-bearing assumption (stated explicitly).** The decoded interaction state (contact graph, SE(3) pose, rank-4 deformation) is viewpoint-invariant enough that, after warping the reshot video back to the source camera, the state encoder re-decodes the same state — i.e., the state encoder is a stable, camera-agnostic inverse of the generation, so the cycle residual measures physical drift rather than encoder/warp/occlusion error. This assumption is not enforced by construction; it is measured and bounded by the calibration procedure in Phase 0 and the viewpoint-invariance probe in Phase 3, and the reported cycle gain must exceed the measured noise floor.

**How it works.**

```pseudocode
# Phase 0: calibration of the state encoder (frozen slot attention + graph head)
# (a) source-contact agreement: decode S_src on all ObjAlive held-out clips,
#     report mean per-edge BCE vs ObjAlive contact labels (target: <0.15)
# (b) rank-4 subspace coverage: for each clip, compute fraction of GT deformation
#     energy captured by top-4 SVD components; report % clips with coverage <0.9
# (c) warp-validity threshold: for each clip, sweep target-view baseline angle
#     theta in {5,10,15,20,30,45} deg, warp GT source video to theta and back,
#     re-encode, and record state residual vs theta; define theta_max as the
#     largest theta where residual < 2x the no-warp re-encode residual
# (d) viewpoint-invariance probe: feed the same GT state through the encoder
#     from 8 perturbed cameras (azimuth +/-30 deg, elevation +/-15 deg) and
#     report the induced residual floor R_floor (mean over perturbations)

# Phase 1: state encoder (frozen slot attention + graph head)
for each frame f_t of source video V_src:
    slots_t = SlotAttention(Encoder(f_t), K=8, 3 iters)   # K object slots
    contact_t = sigmoid(GraphHead(slots_t))              # KxK contact adjacency
    pose_t, def_t = PoseHead(slots_t), DeformHead(slots_t)  # SE(3) + rank-4 coeffs
S_src = {(contact_t, pose_t, def_t)}_t

# Phase 2: state-conditioned diffusion (Rover backbone, fine-tuned)
for denoising step s = 1..T (T=50, DDIM):
    eps_hat = UNet(V_t, warp_target, S_t)   # S_t injected via cross-attention tokens

# Phase 3: cycle-consistency training signal
V_tgt = DDIM_sample(UNet, V_src, warp_target, S_src)
V_back = Warp(V_tgt, target->source camera)             # differentiable warp
S_back = StateEncoder(V_back)
L_cycle = ||contact_back - contact_src||_1
        + ||pose_back - pose_src||_Huber + lambda_d*||def_back - def_src||_2  (lambda_d=0.5)
L_contact_prior = BCE(contact_t, GT_contact)            # ObjAlive contact labels
L_total = L_diffusion + 0.3*L_cycle + 0.2*L_contact_prior
# Report L_cycle only on clips with target-view baseline <= theta_max (from Phase 0c);
# clips above theta_max are reported separately as out-of-validity-range.
# Report the cycle gain as (L_cycle_no_cycle_ablation - L_cycle_full) and require
# this gain > R_floor (from Phase 0d) for the conservation claim to hold.
```

**Why this design.** We chose an explicit slot-attention state encoder over a learned independence head because contact and pose are operationally coupled in manipulation video and cannot be manufactured separable by a head (Anti-Pattern 1); instead we make them jointly decoded and jointly constrained by the cycle. We chose a differentiable backward warp to the source camera over a learned inverse-rendering network because the source viewpoint is the only camera for which we have ground-truth state labels, accepting the cost that the warp is only valid for small-to-moderate target-view baselines (bounded empirically by theta_max in Phase 0c). We chose to inject state tokens via cross-attention into Rover's existing UNet rather than retrain a separate state-conditioned generator, because Rover's ObjAlive-distilled appearance priors remain the best available dynamics prior and retraining would discard them, accepting that the backbone is not architecturally optimized for state tokens. A domain expert would not describe this as 'Rover + a cycle loss': the cycle is over a decoded physical state, not pixels, and it is the decoded state — not the appearance — that must return, which is precisely the verifiable conservation constraint Rover's implicit warp conditioning cannot express. The Phase 0 calibration and Phase 0d viewpoint-invariance probe make the encoder's cross-view stability a measured quantity (R_floor) rather than an assumption, so the cycle residual can be decomposed into state drift versus measurement error.

**Why it measures what we claim.** The cycle residual on the contact graph measures interaction conservation because the source viewpoint is a fixed anchor where the decoded contact graph is calibrated against ObjAlive contact labels (Phase 0a reports this agreement); this assumption fails when the backward warp is occluded or the target-view baseline exceeds theta_max (Phase 0c), in which case the residual reflects warp error rather than state drift. The pose Huber residual measures object-state conservation because SE(3) pose is a sufficient statistic for rigid motion under the rigid-body assumption; this fails for non-rigid deformable objects (fluid, cloth), where the residual instead reflects the rank-4 deformation model's expressive ceiling (Phase 0b reports the fraction of clips exceeding this ceiling). The deformation L2 residual measures shape conservation because low-rank coefficients are a linear projection of the true deformation; this fails when deformation exceeds the rank-4 subspace, in which case it measures projection error, not physical drift. All three residuals are compared against the viewpoint-invariance floor R_floor (Phase 0d) so that a reported conservation gain is only claimed when it exceeds encoder/warp noise.

## Contribution

(1) A state-conserving reshooting framework that factors interaction state into an explicit contact graph plus per-object pose/deformation code decoded from every generated frame and injects it into Rover's diffusion backbone via cross-attention. (2) A source-viewpoint cycle-consistency loss that turns conservation across out-of-distribution target viewpoints into an observable, trainable residual on decoded state rather than on appearance. (3) An analysis of when the cycle residual is a valid conservation signal versus a warp/expressiveness artifact, characterized by the rigid-body and low-rank assumptions.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Rover ObjAlive held-out interaction videos (filtered to target-view baseline ≤ theta_max from Phase 0c) | Contact-rich manipulation with ground-truth state labels |
| Primary metric | State-cycle residual (contact/pose/deform), reported net of R_floor | Directly tests conservation claim, not appearance |
| Baseline | Rover (implicit warp conditioning) | Tests whether explicit state beats implicit conditioning |
| Baseline | GenProp (propagation editing) | Tests whether unified propagation conserves interaction state |
| Baseline | MAGI (autoregressive, CTF) | Tests whether frame-level autoregression preserves state |
| Baseline | Pixel-cycle ablation: SCoRe with L_cycle replaced by pixel-space cycle loss on V_back vs V_src | Isolates decoded-state formulation from cycle consistency per se |
| Ablation-of-ours | SCoRe w/o cycle loss | Isolates cycle-consistency as the conservation driver |
| Calibration report | Phase 0a contact agreement, 0b rank-4 coverage, 0c theta_max, 0d R_floor | Bounds residual as state drift vs measurement error |

### Why this setup validates the claim

The central claim is that an explicit, cycle-constrained interaction-state variable conserves contact and pose better than appearance-only conditioning. Rover is the right primary baseline because it shares our backbone and ObjAlive priors, so any gap isolates the explicit-state mechanism rather than pretraining. GenProp tests a competing sub-claim: that unified generative propagation implicitly conserves state; if it matches us on state residual, our explicit encoding adds nothing. MAGI tests whether frame-level autoregression with teacher forcing suffices, probing the compounding-error path. The pixel-cycle ablation is the novelty control: it holds the cycle-consistency idea fixed and varies only whether the cycle is over decoded state or pixels, so if the decoded-state version does not beat the pixel-cycle version, the contribution is cycle consistency per se rather than the explicit state variable. The ablation (no cycle loss) is the diagnostic core: it holds the state encoder fixed and removes only the conservation constraint, so if the full model beats the ablation the gain is attributable to the cycle, not the slots. The state-cycle residual, not FVD or human preference, is the right metric because appearance metrics cannot distinguish state drift from appearance drift; only the decoded-state return-to-source measures conservation directly, and the Phase 0 calibration ensures the reported residual exceeds the encoder/warp noise floor R_floor.

### Expected outcome and causal chain

**vs. Rover** — On a case where a manipulated object is occluded mid-trajectory in the target view, Rover's implicit warp conditioning produces plausible appearance but lets contact adjacency silently flip because nothing constrains the decoded state to return. Our method instead decodes the contact graph and requires it to match source after backward warping, so drift is penalized during training. We expect a noticeable contact-residual gap on occluded-contact subsets but near-parity on unoccluded, large-baseline-free clips; the gap is reported net of R_floor and only on clips with baseline ≤ theta_max.

**vs. GenProp** — On a case where an inserted object must exhibit independent motion while preserving source contact, GenProp's region-aware propagation blends the inserted object into the propagated field, so its pose drifts with the background because propagation has no per-object pose variable. Our method carries per-object SE(3) and constrains it through the cycle, so we expect lower pose Huber residual specifically on insertion and removal subsets where independent motion or effect removal is required, with parity on simple tracking.

**vs. MAGI** — On a long sequence where frame-level autoregression compounds small pose errors, MAGI's next-frame causal modeling drifts because teacher forcing at frame granularity cannot correct accumulated state error without an anchor. Our method anchors every decoded state to the source via the cycle, so we expect the pose-residual gap to widen with sequence length, appearing small on short clips and pronounced beyond the training horizon.

**vs. pixel-cycle ablation** — On the same occluded-contact and insertion subsets, the pixel-cycle variant minimizes appearance reconstruction after warping, which is dominated by texture and background and does not penalize a contact-adjacency flip that leaves pixels plausible. We expect the decoded-state cycle to show a lower contact and pose residual than the pixel-cycle variant on exactly those subsets, with parity on unoccluded rigid tracking where pixel and state cycles coincide.

### What would falsify this idea

If the full model's gain over the no-cycle ablation is uniform across occluded and unoccluded, rigid and deformable, and short and long subsets rather than concentrated where the predicted failure modes occur, or if the gain does not exceed the Phase 0d viewpoint-invariance floor R_floor, then the cycle is not doing conservation work and the central claim is wrong. Equivalently, if the state-cycle residual fails to correlate with human interaction-fidelity votes, the metric is not measuring what we claim.

## References

1. Rover: Interaction-Preserving Video Reshooting
