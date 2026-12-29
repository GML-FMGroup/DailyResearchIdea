# Plan-Constrained Animation: Internal Temporal Invariant Enforcement for Image-to-Animation Generation

## Motivation

Existing image animation methods enforce temporal consistency through post-hoc correction or reference conditioning rather than through a generator-internal constraint: Cinemo learns residual-motion distributions and refines noise with DCT but cannot verify that the full frame horizon satisfies a requested motion cue, FlipSketch relies on dual-attention reference conditioning, PhysAnimator uses sketch-guided video diffusion, and GIFGen repairs animations only after sprite-sheet generation via an external agentic review loop. The root cause is structural: none of these pipelines maintains a sequence-level motion-plan state that is checkable across the entire horizon and is used to constrain or re-sample frame synthesis, so consistency failures (e.g., loop discontinuity, motion drift over long sequences) are detected only after all frames are produced, when correction is expensive and cannot guarantee the invariant.

## Key Insight

A sequence-level motion-plan state expressed as a checkable temporal-consistency invariant over the full frame horizon makes the requested motion cue an explicit constraint on the generator's sampling trajectory, so frames are produced only from plan states that satisfy the invariant rather than being repaired after the fact.

## Method

**What it is.** Plan-Constrained Animation (PCA) is an inference-time generative pipeline that takes a still image, a motion cue (text or keyframe specification), and a frame horizon T, and outputs a T-frame animation in which every frame is conditioned on a sequence-level motion-plan state that is checked against a temporal-consistency invariant before and during frame synthesis. PCA wraps an existing image or video diffusion backbone without retraining it.

**Load-bearing assumption (stated explicitly).** PCA assumes that a deterministic optical-flow motion descriptor extracted from a single already-committed frame pair is a faithful, low-latency proxy for the requested motion cue, so that the per-frame predicate `SatisfiesInvariant(m_hat, inv, t)` can be evaluated and trusted before the next frame is synthesized. This assumption is known to fail for occlusion, disocclusion, non-rigid deformation, and appearance-only changes (e.g., a character turning, cloth settling, a loop returning to the start pose), where flow underestimates or is undefined for the motion the cue requests. PCA therefore treats the flow descriptor as a cheap pre-filter and adds a cue-conditioned verification step (Phase 2b) plus a calibration procedure (Phase 0) that measures where the flow proxy diverges from human cue-satisfaction judgments and sets cue-type-specific tolerances; the primary evaluation metric is decoupled from the method's own predicates (see experiment).

**How it works.**

```pseudocode
INPUT: image I, motion cue c, horizon T, invariant tolerance eps, max resamples K
       (defaults: T in {8,16,24,32}, K in {1..5}, eps=0.05 normalized displacement)
OUTPUT: frame sequence F[1..T]

# Phase 0: Flow-proxy calibration (offline, once per cue type)
#   Cue types: rigid, non-rigid, occluded, semantic
#   Calibration set: 512 GIFGen-Bench frame pairs with human cue-satisfaction labels (1-5)
#   Fit per-cue-type tolerances (lo, hi, theta_max, delta) by maximizing agreement
#   between flow-descriptor predicates and human labels; report Spearman rho per cue type.
#   Where rho < 0.5 (expected: non-rigid, semantic), widen tolerances and flag the cue
#   type as flow-unreliable so Phase 2b verifier is always invoked.

# Phase 1: Plan-state construction
P0 = MotionPlanner(I, c, T)
#   Concrete implementation: for text cues, a frozen text-to-video diffusion model
#   (same family as backbone) generates a 4-frame reference clip; per-frame motion
#   descriptors m_t = (dx_t, dy_t, angle_t) are extracted by RAFT optical flow
#   (raft_large, 20 iterations) averaged over a 16x16 grid, then linearly interpolated
#   to horizon T. For keyframe cues, descriptors are computed directly from the
#   supplied keyframes by the same RAFT extractor. Loop-closure target m_T is set
#   to m_1 when the cue contains a looping keyword ("loop", "cycle", "repeat").
inv = BuildInvariant(P0)
#   Checkable predicates over the horizon:
#   (a) per-frame motion magnitude within [lo, hi] of m_t  (lo=0.5*|m_t|, hi=1.5*|m_t|)
#   (b) direction continuity: angle(m_{t+1}, m_t) <= theta_max  (default 30 deg;
#       cue-type-specific from Phase 0 calibration)
#   (c) loop closure: ||m_T - m_1|| <= eps  (when cue requests looping)
#   (d) reference adherence: pose-normalized appearance embedding drift <= delta
#       (embedding = CLIP ViT-B/32 image embedding computed on the frame after
#       affine alignment to the input image's estimated pose/landmarks; delta=0.15
#       cosine distance, calibrated in Phase 0)

# Phase 2: Closed-loop constrained synthesis
F = []
for t in 1..T:
    for k in 1..K:                   # resample budget per frame
        f_t = Backbone(I, F[1..t-1], P0[1..t], noise=z_k)   # backbone conditioned on plan prefix
        m_hat = MotionExtractor(F, f_t)                     # RAFT optical flow, 16x16 grid average
        # Phase 2a: cheap flow pre-filter
        if not FlowPreFilter(m_hat, inv, t):
            continue                                        # reject before verifier
        # Phase 2b: cue-conditioned verifier (invoked when flow-unreliable cue type
        # or when flow pre-filter passes but residual is within 20% of tolerance)
        v = CueVerifier(I, F[-1] if F else I, f_t, c)
        #   CueVerifier: 2-layer MLP (hidden=256, GeLU) over concatenated
        #   [CLIP ViT-B/32 embeddings of (prev frame, candidate frame, cue text),
        #    RAFT flow summary (mean, std, max magnitude, mean angle)]
        #   trained on 512 calibration pairs to predict human cue-satisfaction (1-5);
        #   threshold v >= 3.5 to accept.
        if SatisfiesInvariant(m_hat, inv, t) and v >= 3.5:
            F.append(f_t); break
        else:
            P0 = PlanRepair(P0, m_hat, inv, t)              # adjust future plan entries to restore feasibility
    if not satisfied after K resamples:
        F.append(f_t)                                       # keep best-scoring candidate by invariant residual

# Phase 3: Invariant audit
report = Audit(F, inv)               # per-frame residual vector; flags any violated predicate
return F, report
```

**Why this design.** We chose to make the invariant a set of explicit predicates over motion descriptors rather than a learned consistency score because a learned score cannot be checked before committing a frame and cannot localize which horizon position violates the requested cue, accepting the cost that hand-specified predicates (magnitude bounds, angle continuity, loop closure, appearance drift) may be too rigid for highly expressive motion. We chose per-frame resampling with a plan-repair step over whole-sequence resampling because whole-sequence rejection is exponentially expensive in T and cannot tell the planner which future entries are infeasible, accepting the cost that early frames may be committed before a later infeasibility is discovered. We chose to keep the backbone frozen and operate purely at inference time over an agentic post-hoc repair loop like GIFGen because GIFGen's review-and-repair operates on a completed sprite sheet and cannot alter the sampling trajectory, whereas an internal plan state can steer synthesis before a frame is fixed; this is not a variant of GIFGen because GIFGen never conditions the image model on a horizon-wide invariant. We chose a deterministic optical-flow motion extractor over a learned motion classifier because the invariant must be checkable at every resample step with low latency, accepting the cost that flow-based descriptors miss semantic motion attributes (e.g., "waving" vs "swinging"); the Phase 0 calibration quantifies this cost per cue type and the Phase 2b verifier is invoked precisely where the calibration shows flow is unreliable.

**Why it measures what we claim.** The per-frame invariant residual `SatisfiesInvariant(m_hat, inv, t)` operationalizes the motivation-level concept of temporal consistency of the requested motion cue because we assume that optical-flow displacement and direction over consecutive frames are a faithful proxy for the motion cue's temporal trajectory; this assumption fails when the cue involves non-rigid or occluded motion that flow underestimates, in which case the residual reflects flow-estimation error rather than true motion inconsistency. The loop-closure predicate `||m_T - m_1|| <= eps` measures horizon-wide loop continuity because we assume the first and last frame descriptors bracket the full cycle; this assumption fails when the requested animation is non-periodic, in which case the predicate penalizes legitimate open-ended motion. The plan-repair step `PlanRepair(P0, m_hat, inv, t)` measures feasibility of the remaining horizon because we assume local descriptor deviations predict downstream invariant violations; this assumption fails when a violation is caused by a global appearance drift that local repair cannot correct, in which case repair reflects a local patch rather than restored global consistency. The pose-normalized appearance-drift predicate measures reference adherence because we assume embedding distance from the input image after pose alignment tracks identity preservation; this assumption fails under large pose changes where embedding distance grows without identity loss, in which case it reflects pose variation rather than fidelity loss. The Phase 0 calibration reports Spearman rho between each flow-derived predicate and human cue-satisfaction labels per cue type, so the gap between the proxy and the concept is measured rather than assumed.

## Contribution

(1) Plan-Constrained Animation (PCA), an inference-time pipeline that introduces a sequence-level motion-plan state with explicit, checkable temporal-consistency predicates and a closed-loop per-frame resampling plus plan-repair mechanism that constrains an unmodified diffusion backbone to satisfy the invariant across the full frame horizon. (2) A design principle for internalizing post-hoc animation repair: expressing the requested motion cue as horizon-wide predicates over motion descriptors and using them to gate frame commitment and repair future plan entries, rather than reviewing a completed sequence. (3) An invariant audit report that localizes which horizon positions violate which predicate, enabling targeted diagnosis of motion-planning failures in image animation models.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | GIFGen-Bench (205 cases; text, still-image, GIF inputs) | Purpose-built for cue-conditioned animation, includes loop cases |
| Primary metric | Human cue-faithfulness score (1–5, 3 raters, Krippendorff α ≥ 0.7) | Independent of method's own predicates; breaks self-reference |
| Secondary metric | Loop-continuity score (GIFGen-Bench dimension, held-out VLM judge) | Directly measures the loop failure mode |
| Diagnostic metric | Invariant-pass rate (PCA's own predicates) | Diagnostic only; not primary |
| Baseline | GIFGen | Post-hoc repair only, no sampling-time plan conditioning |
| Baseline | Cinemo | Motion-residual diffusion without explicit horizon invariant |
| Baseline | FlipSketch | Text-guided sketch animation without plan-state repair |
| Baseline | Rejection sampling (same backbone, same predicates, no persistent plan state) | Isolates plan-state contribution from generic rejection |
| Ablation-of-ours | PCA without PlanRepair | Isolates closed-loop plan repair contribution |
| Ablation-of-ours | PCA with flow-only predicates (no Phase 2b verifier) | Isolates cue-conditioned verifier contribution |
| Backbone generality | PCA wrapped on two backbones: image-diffusion sprite-sheet model and video-diffusion model | Tests backbone-agnostic transfer of plan-state gains |
| Calibration | 512 GIFGen-Bench frame pairs with human cue-satisfaction labels; Spearman rho per cue type (rigid, non-rigid, occluded, semantic) | Quantifies where flow proxy diverges from cue satisfaction |
| Cost | Wall-clock per animation for K=1..5, T=8..32 | Bounds resampling budget feasibility |

### Why this setup validates the claim
GIFGen-Bench is the right testbed because it is the only benchmark in the evidence explicitly built around whether frames form the requested animation, with cases spanning text, still-image, and GIF inputs plus loop-continuity dimensions. The central claim of PCA is that conditioning synthesis on an explicit horizon-wide plan state and checking it during sampling yields more cue-faithful, temporally consistent animations than post-hoc repair or unconstrained diffusion. GIFGen tests the sub-claim that post-completion review cannot steer the sampling trajectory; Cinemo tests whether motion-residual diffusion alone supplies sufficient temporal control; FlipSketch tests whether text-guided frame generation without a checkable plan state suffices; the rejection-sampling baseline tests whether the persistent plan state, rather than generic rejection on the same predicates, is the novel contributor. The ablation isolates the plan-repair loop, so any gain can be attributed to closed-loop feasibility maintenance rather than to backbone choice. The primary metric is human cue-faithfulness, decoupled from PCA's own flow-based predicates, so a flow estimator that underestimates non-rigid motion cannot inflate the headline result; invariant-pass rate is reported only as a diagnostic. The Phase 0 calibration reports Spearman rho between flow descriptors and human labels per cue type, making the load-bearing flow-proxy assumption measurable rather than assumed, and the two-backbone wrap tests whether gains transfer across backbones.

### Expected outcome and causal chain

**vs. GIFGen** — On a looping cue where the sprite sheet drifts off the requested cycle, GIFGen produces a completed sheet whose final cell does not match the first because its review-and-repair operates after all frames are fixed and cannot alter the sampling trajectory. Our method instead checks the loop-closure predicate at each frame and calls PlanRepair to adjust future plan entries before synthesis commits, so we expect a clear gap on loop-continuity cases with near-parity on non-looping cases where the predicate is inactive.

**vs. Cinemo** — On a cue with abrupt direction changes, Cinemo produces frames whose motion magnitude is smooth but whose direction violates the requested trajectory because its DCT-based noise refinement controls smoothness rather than an explicit per-step direction bound. Our method instead evaluates the direction-continuity predicate at every resample and repairs the plan when the extracted flow angle exceeds theta_max, so we expect higher cue-faithfulness scores concentrated on high-curvature motion subsets and parity on gentle linear motion.

**vs. FlipSketch** — On a static drawing with a complex multi-stage motion cue, FlipSketch produces fluid frames that lose reference adherence over the horizon because its reference-frame mechanism preserves the input sketch locally but has no horizon-wide appearance-drift bound. Our method instead tracks the pose-normalized appearance-drift predicate across the full sequence and triggers resampling when embedding distance exceeds delta, so we expect a noticeable gap on long-horizon cases and parity on short sequences where drift is negligible.

**vs. Rejection sampling (same backbone, same predicates, no persistent plan state)** — Rejection sampling can reject a frame that violates a predicate but cannot update future plan entries, so on a cue where an early frame is locally acceptable yet makes the remaining horizon infeasible, it commits the frame and later fails. Our method's PlanRepair adjusts P0[1..t] before synthesis commits, so we expect PCA to outperform rejection sampling specifically on long-horizon and loop-closure subsets, isolating the persistent plan state as the contributor.

**vs. PCA without PlanRepair** — Without PlanRepair, the pipeline can only resample the current frame and cannot restore feasibility of future plan entries, so on cues where a local deviation predicts a downstream violation we expect invariant-pass rate and human cue-faithfulness to drop, confirming the closed-loop repair mechanism is doing the work we attribute to it.

**vs. PCA with flow-only predicates (no Phase 2b verifier)** — On non-rigid, occluded, and semantic cue subsets where Phase 0 calibration shows low Spearman rho, flow-only predicates will accept frames that humans judge as not advancing the cue; we expect the verifier to raise human cue-faithfulness on those subsets while leaving rigid-cue performance unchanged.

### What would falsify this idea
If PCA's gain over GIFGen, Cinemo, and rejection sampling is uniform across all subsets rather than concentrated on loop-closure, high-curvature, and long-horizon cases where the predicted failure modes occur, then the invariant predicates are not the causal driver and the central claim is wrong. Likewise, if removing PlanRepair leaves human cue-faithfulness unchanged, the closed-loop repair mechanism is not doing the work we attribute to it; and if Phase 0 calibration shows Spearman rho < 0.5 on the cue types where PCA claims gains, the flow-proxy assumption is falsified for those cue types.

## References

1. Can Image Models Animate on Cue? A Benchmark and Agentic Workflow for GIF Generation
