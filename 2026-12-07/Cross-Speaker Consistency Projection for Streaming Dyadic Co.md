# Cross-Speaker Consistency Projection for Streaming Dyadic Co-Speech Gesture Generation

## Motivation

Interactive dyadic gesture generators such as InterMo produce two participants' motion streams through shared self-attention over interleaved speech and motion, but the temporal coupling that links the two streams is only an optimized learned dependency inherited from Co$^{\mathbf{3}}$Gesture's Temporal-Interaction Module — no invariant of mutual consistency between the simultaneously generated streams is ever enforced or checked. Structurally this is because both branches are trained with per-stream reconstruction and movement-regularization losses, so nothing in the objective or the runtime pipeline penalizes a joint output in which the two speakers' gestures are mutually incoherent (e.g., both turning, nodding, or gesturing with contradictory timing), and the shared attention has no surface on which such a constraint could be expressed. The result is that coherence between speakers is hoped-for rather than verified, and errors in one stream propagate freely into the other through the shared representation.

## Key Insight

Because the two participants' gesture streams already share one self-attention representation at every streaming step, a low-dimensional cross-speaker consistency subspace exists in that shared space whose distance-to-manifold is a measurable, checkable quantity, so mutual consistency can be enforced as a projection constraint on the joint output rather than learned implicitly as a loss-shaped dependency.

## Method

**What it is.** We introduce CROSS-PROJECT (Cross-Speaker Consistency Projection), a streaming generator that augments InterMo's interleaved self-attention with a shared consistency projector $P_\theta$ mapping the joint hidden state at each step to a low-dimensional consistency manifold $\mathcal{M}$, plus a runtime residual check that flags or corrects joint outputs whose manifold residual exceeds a threshold $\tau$. Inputs: both speakers' speech streams and the motion history, as in InterMo. Outputs: two time-aligned upper-body motion streams together with a per-step consistency residual $r_t$.

**Load-bearing assumption (stated explicitly).** The method assumes that ground-truth dyadic co-speech gesture pairs concentrate near a low-dimensional manifold in the shared self-attention space, such that a 2-layer MLP projector $P_\theta$ plus 64 learned anchors yields a residual $r_t$ that separates genuinely coupled dyads from incoherent or shuffled ones, and that this residual is invertible enough to decode back to per-speaker sub-states without destroying motion quality. This assumption is not taken for granted: it is tested before the residual is used as a runtime gate (see calibration below), and the primary outcome is an independent coherence metric, not $r_t$ itself.

**How it works.**

```pseudocode
# per streaming step t
h_t = SharedSelfAttention(interleave(speech_A[<=t], speech_B[<=t], motion_hist[<t]))
# split into the two speakers' sub-states
u_A, u_B = split(h_t)
# consistency projector: maps the joint pair onto manifold coordinates
z_t = P_theta(concat(u_A, u_B))            # P_theta: 2-layer MLP, hidden=256, GeLU, dim 64 -> 16
# manifold residual: distance of z_t from its nearest anchor on M
r_t = min_{a in A} || z_t - a ||_2       # A = 64 learned anchors, fixed after warmup
# residual check
if r_t > tau:                              # tau = 0.35, set from validation quantile
    z_t = project_to_nearest_anchor(z_t)   # snap to manifold
    u_A, u_B = P_theta^{-1}(z_t)           # decode back to sub-states
motion_A[t], motion_B[t] = MotionHead(u_A), MotionHead(u_B)
# training losses
L = L_recon(motion_A, motion_B) + lambda_mov * L_movement + lambda_c * L_contrast
# L_contrast: InfoNCE between z_t and a positive anchor (z_t from ground-truth dyad)
#             and negatives (z_t from shuffled cross-speaker pairings); lambda_c = 0.5
```

**Calibration and verification of the manifold assumption (before using $r_t$ as a gate).** We do not fit the anchor set and $\tau$ on the same data used to evaluate the invariant. Concretely: (i) we hold out a disjoint set of 200 real interacting dyads (approx. 40 h) from the InterMo benchmark; (ii) on this held-out set we compute $r_t$ for real dyads and for shuffled-pair dyads (cross-speaker states randomly re-paired within the same speaking-turn structure) using a frozen copy of $P_\theta$ and the anchor set $\mathcal{A}$; (iii) we report the separation margin (difference of means divided by pooled standard deviation) and the overlap of the two residual distributions; (iv) we set $\tau$ to the 95th percentile of the real-dyad residual distribution on this held-out set, and we only activate the runtime gate if the separation margin exceeds 1.0 and the distribution overlap (measured as the fraction of shuffled dyads with $r_t$ below $\tau$) is below 0.2. If these criteria are not met, we report that the anchor manifold is not supported and fall back to a data-derived subspace (PCA of $z_t$ on real dyads, retaining components explaining 90% variance) and re-derive $r_t$ as distance to that subspace, without changing the rest of the pipeline. The linear decode head $P_\theta^{-1}$ is constrained: after snapping $z_t$ to an anchor, we decode to $(u_A, u_B)$ and then reject-and-resample if the decoded motion falls outside the generator's own output distribution, defined as the 99th percentile of per-joint velocity magnitude observed on the training set; rejected steps are re-generated with the unprojected state and flagged in the residual log rather than snapped.

**Why this design.** We chose a projection onto a learned anchor set over a free-form contrastive-only loss because the anchor set gives a concrete, checkable residual at inference time, accepting the cost that the manifold is only as expressive as the anchors (mitigated by keeping 64 anchors and re-fitting them once after warmup). We chose to project the joint state rather than each speaker's state independently because the consistency property is a relation between the two streams, accepting the cost that the projector must be invertible enough to decode back to $u_A,u_B$ (we use a linear decode head rather than a second MLP to keep this cheap, and we add the reject-and-resample guard above to keep corrected states on the generator's output distribution). We chose a runtime residual check with a hard threshold over a soft penalty alone because a soft penalty cannot certify that a given generated dyad is consistent, accepting the cost that a mis-set $\tau$ will either over-correct (flattening natural asynchrony) or under-correct (missing incoherent dyads); the held-out calibration above is how $\tau$ is set and how we check that it is not merely a validation quantile. A domain expert would not describe this as a variant of Co$^{\mathbf{3}}$Gesture's Temporal-Interaction Module or of InterMo's shared attention: those learn a temporal association between speakers, whereas CROSS-PROJECT adds a measurable invariant (manifold residual) that the joint output must satisfy and that can be checked after generation.

**Why it measures what we claim.** The residual $r_t$ measures mutual consistency of the dyadic streams because we assume that ground-truth dyadic gestures concentrate near a low-dimensional manifold whose anchors are estimated from real interacting pairs; this assumption fails when the anchor set is fit to a narrow speaker population, in which case $r_t$ reflects distance from that population's typical interaction style rather than incoherence per se. The contrastive loss $L_\text{contrast}$ measures cross-speaker coupling because we assume that shuffling the pairing of the two speakers' states destroys genuine interaction structure while preserving marginal gesture statistics; this assumption fails when the shuffled negatives differ in speaking-turn structure rather than in cross-speaker coupling, in which case the loss reflects turn-taking detection instead of consistency. The threshold $\tau$ measures the boundary of acceptable incoherence because we assume the validation-set residual distribution separates true dyads from shuffled dyads; this assumption fails when the two distributions overlap, in which case $\tau$ reflects a quantile of the validation set rather than a semantic consistency boundary. To avoid the residual being its own evidence, the primary outcome in the experiment is an independent coherence metric (listener-response timing correlation, defined below), and $r_t$ is reported as a secondary diagnostic.

## Contribution

(1) A cross-speaker consistency projector with a runtime residual check that turns InterMo's implicit shared-attention coupling into an explicit, checkable invariant on jointly generated dyadic gesture streams. (2) A design principle — manifold-anchored residual as a measurable consistency surface — showing that consistency between concurrently generated streams can be operationalized as a distance rather than as an additional learned loss term. (3) A contrastive pairing objective that supervises the projector using shuffled cross-speaker pairings as negatives, with a validation procedure for setting the residual threshold.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | InterMo 1,614 h dyadic benchmark, with a held-out 200-dyad (approx. 40 h) calibration split disjoint from test | Matches streaming two-speaker setting; calibration split prevents circular $\tau$ |
| Primary metric | Listener-response timing correlation (LRTC): Pearson correlation between speaker A's gesture-onset times and listener B's gesture-onset times within 0.5 s response windows, computed on held-out dyads | Independent of $r_t$; directly measures cross-speaker coupling |
| Secondary metric | Manifold residual $r_t$ on held-out dyads (reported, not primary) | Diagnostic of the invariant; not used as its own evidence |
| Baseline | InterMo | Isolates effect of adding projector over shared attention |
| Baseline | Co$^{3}$Gesture (TIM) | Tests whether temporal-association modeling alone suffices |
| Ablation-of-ours | CROSS-PROJECT w/o residual check (soft loss only) | Isolates the runtime residual certification mechanism |
| Ablation-of-ours | CROSS-PROJECT with shuffled-pair negatives only (no anchor projection) | Tests whether anchor manifold adds beyond contrastive signal |

### Why this setup validates the claim

The central claim is that enforcing a measurable manifold invariant on the joint dyadic state yields more mutually consistent two-speaker motion than temporal-association modeling alone. InterMo tests this because it shares our interleaved self-attention and streaming inputs, so any gain is attributable to the projector and residual check rather than to the backbone. Co$^{3}$Gesture's TIM tests the competing hypothesis that learned temporal association between speakers is sufficient, which would make our invariant redundant. The ablation without the residual check isolates the runtime residual certification from the contrastive training signal, testing whether certification at inference adds anything beyond a soft training penalty. The ablation with shuffled-pair negatives only tests whether the anchor manifold itself contributes beyond the contrastive signal. The primary metric, listener-response timing correlation, is independent of the method's own residual: it is computed directly from generated motion onset times and does not involve $P_\theta$ or the anchors, so a method that improves LRTC while leaving $r_t$ unchanged would still have validated the coherence claim, and a method that improves only $r_t$ would not. The held-out calibration split ensures that $\tau$ and the anchor set are not fit on the test dyads, breaking the circularity where the residual is evaluated against its own training distribution.

### Expected outcome and causal chain

**vs. InterMo** — On a case where two speakers alternate turns with overlapping backchannels, InterMo generates each stream from shared attention but with no constraint tying the pair together, so its outputs drift toward per-speaker plausible motion that is mutually uncorrelated because the shared state is never checked for joint consistency. Our method projects the joint state onto the anchor manifold and snaps out-of-manifold pairs, so we expect a higher LRTC concentrated on overlapping-speech segments, with near parity on clean turn-taking where InterMo already stays consistent. We also expect a lower residual $r_t$ on the same segments, but LRTC is the primary outcome.

**vs. Co$^{3}$Gesture (TIM)** — On a case where the listener's gesture should mirror the speaker's rhythm during a shared anecdote, TIM models a temporal association between the two sequences but has no notion of an invariant the joint output must satisfy, so its association can be satisfied by coincidental co-movement rather than genuine coupling. Our method instead enforces that the joint state lies near anchors estimated from real interacting pairs, so we expect an LRTC gap that widens on listener-response windows and shrinks on independent-speech windows.

**vs. CROSS-PROJECT w/o residual check** — On a case where the contrastive loss is under-trained for a rare interaction pattern, the soft-loss-only variant produces a joint state that is off-manifold but unpenalized at inference because nothing checks it, so its residual tail is heavy. Our method flags and snaps those steps, so we expect the two to match on the LRTC median but diverge sharply in the lower tail of LRTC (i.e., the worst dyads), which is the diagnostic signature of the runtime check.

**vs. CROSS-PROJECT with shuffled-pair negatives only** — On a case where the anchor manifold is not supported by the data (calibration margin below 1.0), this ablation should match the full method on LRTC, indicating that the contrastive signal alone is sufficient. If the full method outperforms this ablation on LRTC, the anchor projection adds value beyond the contrastive signal.

### What would falsify this idea

If the LRTC gain over InterMo is uniform across turn-taking, overlap, and listener-response subsets rather than concentrated where cross-speaker coupling is required, then the projector is merely smoothing outputs and the invariant claim is wrong. Likewise, if the residual-check ablation matches the full method in the lower tail of LRTC, runtime certification adds nothing beyond the training loss; and if the held-out calibration shows residual distributions of real and shuffled dyads overlapping (margin < 1.0), the anchor manifold assumption is not supported and the method must fall back to the data-derived subspace.

## References

1. InterMo: Streaming Interactive Co-Speech Motion Generation via Speech-Motion Interleaving
