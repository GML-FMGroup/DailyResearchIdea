# Composable Motion Plans: Segment-Sequential Plan Representation with Stitching-Consistent Trajectory Rewards for Long-Horizon Image-to-Video Generation

## Motivation

MoPlan (Decide Motion Before Pixels) makes an explicit motion decision before pixel generation, but its motion plan is a single atomic four-second displacement field in first-frame coordinates, and both its Stage-2 plan-following fine-tuning and its Stage-3 trajectory reward are defined only on that atomic unit. This means any horizon longer than four seconds must be produced by naively re-anchoring a fresh four-second plan, so velocity and identity discontinuities appear at segment boundaries, and — structurally — there is no reward term that can distinguish a genuinely continuous long motion from a stitched sequence of locally-plausible but mutually inconsistent four-second chunks. The root cause is representation, not training: a fixed-horizon displacement field has no slot for boundary state (position and velocity at the segment edge), so compositional consistency is not even expressible, let alone optimizable.

## Key Insight

If each sub-plan carries an explicit boundary state — terminal position plus terminal velocity in a shared first-frame coordinate frame — then temporal composition becomes a boundary-matching constraint rather than an emergent hope, and the trajectory reward can be written so that it is invariant to where the stitched boundary is placed, making long-horizon consistency a checkable property of the plan representation itself.

## Method

**What it is.** Composable Motion Plans (CMP) is a plan representation and training objective that replaces MoPlan's single four-second displacement field with a sequence of sub-plan segments, each carrying a boundary state, plus a stitching-consistent trajectory reward that is invariant to segment-boundary placement. Inputs: a first frame, a text prompt, and a requested horizon T (any multiple of the base segment length L=4s). Outputs: a segment-sequential motion plan and a video whose generated motion follows it across the whole horizon.

**How it works.**

```pseudocode
# Stage 1: Composable Planner (per-object, first-frame coords, no camera motion)
# Planner is a 4-layer Transformer (hidden=256, 8 heads) with a linear displacement head
# and a linear boundary-state head; trained by supervised regression on measured plans.
for each object o in first frame:
    b_0 = (p_0, v_0)                      # position, velocity at t=0 (v_0 = 0 at rest)
    for segment k = 1..K  (K = T / L):
        s_k = Planner(o, prompt, b_{k-1}, k)   # predicts displacement field d_k(t), t in [0,L]
        b_k = (d_k(L) + b_{k-1}.p, d_k'(L))    # boundary state: terminal pos + terminal velocity
        append s_k = (d_k, b_{k-1}, b_k) to plan P

# Stage 2: plan-following fine-tune on MEASURED plans (as in MoPlan, but on segments)
# Measured multi-segment plans are precomputed once by chaining existing 4s MoPlan supervision
# and re-anchoring coordinates; stored as a fixed dataset of 2,000 plans (8s/12s/16s horizons).
for each measured plan P and its video V:
    fine_tune(generator, condition = P)   # generator sees the full stitched plan, not one chunk

# Stage 3: trajectory reward with stitching-consistency term
# r_stitch is gated by a per-boundary discontinuity indicator g_k in {0,1}.
# g_k = 1 if an impact/entry/exit event is detected in the measured plan within ±0.5s of boundary k
# (detected by thresholding |v_k^+ - v_k^-| > 0.5 m/s in the measured plan and checking for a sign change
#  or a magnitude drop > 50%); otherwise g_k = 0.
for each predicted plan P_hat and generated video V_hat:
    r_follow   = mean_t  || x_obj(V_hat, t) - x_plan(P_hat, t) ||      # per-frame plan adherence
    r_stitch   = sum_k  g_k * [ || b_k.p - b_{k+1}.p ||_2 ]            # boundary-position mismatch (0 if consistent)
             + sum_k  g_k * [ || v_k^+ - v_k^- ||_2 ]                  # velocity continuity across boundary k
    r_identity = mean_t  cosine( f_id(obj, V_hat, t), f_id(obj, first_frame) )
    R = r_follow - lambda_s * r_stitch + lambda_i * r_identity          # lambda_s=1.0, lambda_i=0.1
    update generator with policy-gradient on R (trajectory reward as in MoPlan Stage 3)

# Boundary-placement invariance check (used as a training regularizer and as an eval metric)
# Re-segmentation operator: given a plan P with boundaries at {kL}, shift all boundaries by delta
# and re-run the planner from the shifted initial state to obtain P'.
for random boundary shift delta in [-L/2, L/2]:
    P' = re-segment(P, shifted boundaries at delta)
    assert  R(P) == R(P')   # stitching term is invariant to where segments are cut

# Seam-local motion diagnostic (reported at eval, not used in training):
# for each boundary k, compute mean speed of the object in a ±0.2s window around the seam;
# report the ratio of seam speed to the mean speed over the whole segment.
```

Hyperparameters: base segment length L=4s (matching MoPlan's atomic horizon so Stage-2 supervision is reused unchanged); horizon T ∈ {8s, 12s, 16s}; boundary-velocity tolerance used in the reward is a smooth L2, not a hard constraint; lambda_s=1.0, lambda_i=0.1; discontinuity gate threshold 0.5 m/s; seam window ±0.2s.

**Why this design.** We chose an explicit boundary-state representation over a longer single-horizon planner because the atomic four-second planner in MoPlan has no slot for boundary state, so extending its horizon would require retraining a new planner from scratch and would still not make composition checkable; accepting the cost that CMP needs measured multi-segment plans for Stage-2 supervision (which we obtain by chaining existing four-second MoPlan supervision and re-anchoring coordinates). We chose a stitching-consistency penalty inside the trajectory reward over a post-hoc smoothing pass because a post-hoc smoother can hide discontinuities in the pixels without the generator learning to produce continuous motion; accepting the cost that the reward now has two competing terms (adherence vs. continuity) whose trade-off lambda_s must be tuned. We chose boundary-placement invariance as a regularizer over simply training on more horizons because invariance is what distinguishes a genuinely composable representation from a longer fixed-horizon one; accepting the cost that the invariance check adds a re-segmentation pass per training step. A domain expert would not describe CMP as a variant of MoPlan: MoPlan's trajectory reward is defined on a single four-second plan and has no boundary term, so the quantity CMP optimizes (velocity continuity across re-segmented boundaries) is not expressible in MoPlan's objective at all.

**Why this measures what we claim.** The stitching-consistency term r_stitch measures compositional consistency of the motion plan because we assume that a continuous physical trajectory has equal left- and right-limits of velocity at every interior time, so a plan whose sub-plan boundaries disagree in velocity is by construction not a sample from a continuous trajectory; this assumption fails when the true scene contains a genuine velocity discontinuity (an impact, a bounce, an object leaving the scene as in Frame In-N-Out), in which case r_stitch reflects a physically real discontinuity and would wrongly penalize it — this is why r_stitch is gated to zero by g_k at detected impact/entry/exit events. The boundary-position term measures plan-segment agreement because we assume first-frame coordinates are a shared frame across segments (MoPlan's coordinate convention), so a segment's terminal position must equal the next segment's start position; this assumption fails when camera motion is present, in which case the coordinate frame drifts and the term reflects camera motion rather than plan inconsistency. The boundary-placement invariance check measures whether the reward is a property of the plan rather than of the segmentation because we assume re-segmenting the same underlying displacement field at shifted boundaries yields the same physical trajectory; this assumption fails when sub-plans are predicted independently (not derived from one field), in which case invariance reflects the planner's consistency rather than the reward's, which is exactly the property we want to test. The identity term measures object persistence because we assume the first-frame identity feature is a sufficient statistic for the object's appearance; this assumption fails under large viewpoint change, in which case the term reflects viewpoint rather than identity drift. The seam-local motion diagnostic measures whether the generator satisfies r_stitch by damping motion near seams (velocity collapse) because we assume that a generator optimizing r_stitch will maintain motion magnitude at the seam; this assumption fails when the generator collapses velocity to zero near boundaries, in which case the diagnostic reports a seam-speed ratio near zero and flags the failure mode.

## Contribution

(1) A composable motion-plan representation in which each sub-plan carries an explicit boundary state (terminal position and velocity in a shared first-frame coordinate frame), turning temporal composition into a boundary-matching constraint that is expressible and optimizable. (2) A stitching-consistent trajectory reward whose continuity term is invariant to where segment boundaries are placed, together with a re-segmentation invariance check that distinguishes a composable plan from a longer fixed-horizon plan. (3) A design principle for long-horizon image-to-video generation: plan extension should be posed as boundary-state propagation rather than as horizon retraining, with the base four-second segment retained as the atomic supervised unit.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | PisaBench, extended to 8–16s horizons | Physics-grounded motion with real reference times |
| Primary metric | Half-fall time error vs. real, long horizon | Directly quantifies motion-timing fidelity |
| Baseline | MoPlan (4s, chained) | Tests single-horizon plan without stitching |
| Baseline | Wan2.2-I2V-A14B | Tests raw I2V motion prior, no planning |
| Baseline | CMP w/o r_stitch | Ablation isolating the stitching term |
| Ablation-of-ours | CMP with fixed non-shifted boundaries | Tests boundary-placement invariance claim |
| Baseline | Naive spline/chained MoPlan with post-hoc velocity matching | Tests boundary-state representation beyond stitching heuristics |
| Diagnostic | Seam-local motion magnitude ratio | Detects velocity collapse near seams |

### Why this setup validates the claim

The central claim is that composable, boundary-state-carrying plans plus a stitching-consistent reward yield motion that stays physically faithful beyond a single four-second atomic horizon, where prior planners degrade. PisaBench is the right substrate because it supplies measured real motion (half-fall times) to anchor the metric, and extending it to 8–16s horizons forces the composition question to actually arise. Chained MoPlan tests whether simply concatenating atomic plans suffices — if CMP only matches it, the boundary-state representation buys nothing. Wan2.2-I2V-A14B tests the no-planning floor, establishing that gains are not merely from the planner's existence. The no-stitch ablation isolates the reward's continuity term, and the fixed-boundary ablation tests whether invariance regularizes rather than decorates. The naive spline baseline tests whether the boundary-state representation adds anything beyond known post-hoc stitching heuristics. The seam-local motion diagnostic directly tests the velocity-collapse failure mode. Half-fall-time error is the right metric because it is the one diagnostic PisaBench already showed separates planned from unplanned motion; a composition failure manifests as drift accumulating with horizon, which this metric captures directly.

### Expected outcome and causal chain

**vs. MoPlan (chained)** — On a case where an object must fall, settle, and re-fall across an 8s horizon, chained MoPlan produces a velocity discontinuity at the 4s seam because each atomic planner is re-anchored with zero initial velocity and has no slot for the terminal velocity of the previous segment. Our method instead carries b_k = (terminal position, terminal velocity) forward, so the second segment starts with the correct momentum, and r_stitch penalizes any residual mismatch (gated off at the impact event). We expect a noticeable gap in half-fall-time error concentrated at horizons ≥8s, with parity at 4s where composition is trivial.

**vs. Wan2.2-I2V-A14B** — On a case where the prompt says an object falls but the model invents a hand or coupling camera and object motion, Wan2.2-I2V-A14B produces inertia and confabulation because no component explicitly decides which object moves and where. Our method instead predicts an explicit displacement field per object and conditions generation on the full stitched plan, so the motion decision precedes pixels. We expect a large gap on the confabulation and inertia subsets, and a smaller gap on simple single-object translations where the prior already succeeds.

**vs. CMP w/o r_stitch** — On a case where segment boundaries are placed mid-fall, CMP without r_stitch produces a visible velocity kink at the seam because Stage-2 supervision on stitched plans does not by itself enforce left/right velocity agreement. Our method instead adds the boundary-velocity continuity term (gated at impacts), so the generator is pushed toward smooth trajectories across seams. We expect the gap to concentrate at shifted-boundary evaluations and shrink under boundary-placement-invariance scoring, confirming the term targets composition rather than overall quality.

**vs. Naive spline/chained MoPlan with post-hoc velocity matching** — On a case where an object falls across multiple segments, the naive spline baseline smooths the seam post-hoc but does not carry boundary state into the planner, so the second segment's plan is still generated from a zero-velocity anchor and the spline only hides the mismatch in pixels. Our method instead makes the boundary state an explicit input to the planner, so the plan itself is continuous. We expect CMP to outperform the spline baseline on half-fall-time error at shifted boundaries, with the gap shrinking when boundaries align with impact events (where g_k=0).

### What would falsify this idea

If CMP's gain over chained MoPlan is uniform across horizons rather than concentrated at ≥8s and at shifted-boundary evaluations, the boundary-state representation and stitching reward are not doing the claimed compositional work. Equally fatal: if the fixed-boundary ablation matches CMP on the invariance metric, then boundary-placement invariance is not a property the reward actually confers; and if the seam-local motion diagnostic shows a seam-speed ratio near zero for CMP, the generator is satisfying r_stitch by velocity collapse rather than by compositional consistency.

## References

1. Decide Motion Before Pixels: Planning Object Motion for Image-to-Video Generation
