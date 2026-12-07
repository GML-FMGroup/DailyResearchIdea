# Compositional Consistency Certificates for Multi-Stage Human Motion Recovery

## Motivation

Multi-stage and multi-modal HMR pipelines (e.g., EnvPoser's uncertainty-aware hypotheses followed by environment refinement, ClimbingCap's camera-coordinate and global-coordinate reconstructions, ExecHMR's human and action branches) each assume that stage-wise or modality-wise decomposition preserves global consistency, but no branch supplies a certificate when the stages disagree. The structural root cause is that each stage minimizes its own residual against its own observation model, so the composition can satisfy every local objective while violating a shared kinematic invariant that no single stage observes — a disagreement that is invisible until deployment, where it manifests as foot sliding, drift, or non-executable motion. Existing work such as EnvPoser explicitly models multi-hypothesis uncertainty but never verifies that the refined estimate remains in the same kinematic basin as the hypothesis it came from.

## Key Insight

A composed multi-stage recovery is globally consistent exactly when the stage outputs agree on a shared, stage-agnostic kinematic invariant (relative bone transforms plus contact-consistent world velocity), so a residual computed on that invariant is a certificate that is independent of any stage's private observation model.

## Method

**What it is.** CoCC (Compositional Consistency Certificate) wraps an existing multi-stage HMR pipeline and produces, for every frame, a scalar certificate residual plus a certified fused motion. Inputs: ordered stage outputs $\{M_s\}_{s=1}^{S}$ (each a sequence of SMPL-style poses with root translation in some coordinate frame), each stage's stated observation model (camera intrinsics/extrinsics, sparse VR signals, LiDAR point cloud, or none), and contact annotations derived from foot velocity. Outputs: per-frame certificate $c_t \in \mathbb{R}_{\ge 0}$, a binary certified/uncertified flag, and a fused motion $\hat{M}_t$ that is certified or explicitly flagged.

**Load-bearing assumption (stated explicitly).** CoCC assumes that the pairwise residual on bone-relative rotations plus Procrustes-aligned root velocity is a *calibrated proxy* for per-frame motion error: that low cross-stage disagreement implies high accuracy and high disagreement implies genuine error rather than benign ambiguity or gauge/scale mismatch. This assumption is not guaranteed by construction; it is verified empirically in Phase 5 by calibrating $c_t$ against held-out ground-truth per-frame error and reporting reliability/ECE. If calibration fails (e.g., flagged frames are no less accurate than certified frames), the certificate is measuring coordinate misalignment rather than motion disagreement and the method's central claim is falsified.

**How it works.**

```pseudocode
# Phase 1: lift every stage output into a shared invariant space
for each stage s, frame t:
    B_s[t] = bone_relative_transforms(M_s[t])          # 23 bone rotations, root-relative
    v_s[t] = root_world_velocity(M_s[t], stage_frame_s) # world velocity via stage's camera/global frame
    k_s[t] = contact_indicator(foot_height < 0.03m, |v_s[t]| < 0.05m/s)  # binary foot contact

# Phase 2: pairwise certificate residuals on the invariant
for each pair (s, s') and frame t:
    r_pose[t]   = mean_geodesic(B_s[t], B_s'[t])                 # radians
    r_vel[t]    = || v_s[t] - v_s'[t] ||_2                       # m/s, after Procrustes-aligned root frame
    r_contact[t]= Hamming(k_s[t], k_s'[t])                       # fraction of mismatched feet
    c_pair[t]   = w_p*r_pose[t] + w_v*r_vel[t] + w_c*r_contact[t]  # w_p=1.0, w_v=2.0, w_c=0.5
c[t] = max over pairs c_pair[t]                                  # certificate = worst disagreement

# Phase 3: certified fusion
if c[t] <= tau_cert (tau_cert = 0.15):
    M_hat[t] = weighted_average(M_s[t], weights = 1/(c_pair[t]+eps))   # certified: stages agree
else:
    # uncertified: resolve by projecting onto the invariant that the majority of stages satisfy
    M_hat[t] = invariant_projection(M_ref[t], target = median_stage_output)
    flag[t]  = UNCERTIFIED

# Phase 4: temporal certificate smoothing (only over certified frames)
c_smooth[t] = max(c[t], 0.5*(c[t-1]+c[t+1])) if both neighbours certified else c[t]

# Phase 5: calibration of the certificate against held-out ground truth
# (fit on a calibration split of 512 frames, disjoint from test)
# Fit a monotone mapping g: c_smooth -> predicted per-frame MPJPE (isotonic regression, 1D)
# Report reliability diagram (10 equal-mass bins) and ECE of the binary certified/uncertified flag
# against the event {MPJPE > median MPJPE of certified frames}.
```

**Why this design.** We chose a shared invariant space (bone-relative rotations plus contact-consistent world velocity) over comparing raw stage outputs in their native frames because raw outputs live in different coordinate systems (camera vs. global vs. robot-kinematic) and a naive comparison would measure coordinate misalignment rather than motion disagreement, accepting the cost that stages whose private outputs cannot be lifted to this space (e.g., a stage that only outputs joint angles without a root frame) must be excluded. We chose a max-over-pairs certificate over an average because a single disagreeing stage is exactly the failure mode the certificate must catch, accepting the cost of higher sensitivity to one noisy stage. We chose a hard threshold $\tau_{cert}=0.15$ with an explicit UNCERTIFIED flag over a learned confidence gate because the certificate is a geometric residual in metric units whose scale is fixed by the invariant, accepting the cost that the threshold must be tuned per skeleton scale and that borderline frames are conservatively flagged. This differs from ExecHMR's bidirectional kinematic alignment: ExecHMR trains two branches to agree via a shared loss, whereas CoCC is a post-hoc runtime check that does not retrain the pipeline and can flag disagreement that ExecHMR's training objective would silently absorb; a domain expert would not describe CoCC as a variant of ExecHMR because CoCC's output is a certificate and a flag, not a trained joint model.

**Why it measures what we claim.** The pose residual $r_{pose}$ measures cross-stage pose consistency because bone-relative transforms are invariant to the root frame and to camera extrinsics, which is the assumption that makes $r_{pose}$ equivalent to stage disagreement rather than frame disagreement; this assumption fails when a stage's output has systematic bone-length scale error (e.g., a stage trained on a different skeleton), in which case $r_{pose}$ reflects skeleton mismatch rather than motion disagreement. The velocity residual $r_{vel}$ measures global-motion consistency because Procrustes-aligning the root frame before differencing removes the per-stage world-origin offset, which is the assumption that makes $r_{vel}$ equivalent to world-trajectory disagreement; this assumption fails when a stage's root trajectory is only defined up to a per-shot gauge (as in multi-shot video), in which case $r_{vel}$ reflects shot-boundary gauge error rather than true drift. The contact residual $r_{contact}$ measures physical-plausibility consistency because foot contact is a stage-agnostic physical event, which is the assumption that makes $r_{contact}$ equivalent to a violation of the shared contact invariant; this assumption fails when contact annotations are derived from noisy foot-height thresholds on a stage whose foot height is itself unreliable, in which case $r_{contact}$ reflects annotation noise rather than physical inconsistency.

**Fallback protocol for non-liftable stages.** If a stage outputs joint angles without a root frame (or without a defined world frame), it is excluded from the pairwise certificate and its output is not fused; the certificate is computed over the remaining stages, and the excluded stage is noted in the per-frame metadata. If fewer than two stages remain liftable, CoCC returns $c_t = \infty$ and flags all frames UNCERTIFIED (no certificate can be issued).

## Contribution

["A stage-agnostic invariant space (bone-relative transforms plus contact-consistent world velocity) and a pairwise certificate residual computed on it, which converts the informal claim of 'global consistency' into a per-frame scalar that any multi-stage HMR pipeline can emit without retraining.", 'A certified-fusion rule that either averages stage outputs when the certificate is below threshold or projects onto the majority-satisfied invariant and flags the frame UNCERTIFIED, giving a principled alternative to unconditional stage fusion.', 'An analysis of which stages can and cannot be lifted into the invariant space, yielding a practical admissibility criterion for composing new stages into an HMR pipeline.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Multi-shot in-the-wild video (HumanMM-style) | Shot transitions stress velocity-gauge consistency across stages |
| Primary metric | Certified-frame rate at fixed residual budget | Directly tests whether agreement flags track real correctness |
| Secondary metric | Calibration: ECE of certified/uncertified flag vs. per-frame MPJPE; reliability diagram (10 bins) | Tests whether residual is a calibrated error proxy |
| Baseline | ExecHMR | Trained joint recovery; tests post-hoc vs. learned agreement |
| Baseline | GENMO | Single-pipeline recovery; tests whether certificate adds signal |
| Baseline | ClimbingCap-style RGB+LiDAR fusion | Multi-modal fusion; tests cross-modal disagreement detection |
| Ablation-of-ours | CoCC without contact residual | Isolates whether contact term drives flagging |
| Ablation-of-ours | CoCC with shuffled stage pairing (random permutation of stage outputs across frames) | Tests whether certificate detects true disagreement vs. random noise |

### Why this setup validates the claim

The central claim is that CoCC's certificate residual is a *calibrated* signal: low residual frames are actually more accurate, and UNCERTIFIED flags concentrate on genuinely wrong frames. The multi-shot in-the-wild dataset is the right stress test because it is exactly where the stated assumptions break — shot boundaries create per-shot root gauges, and dynamic backgrounds create foot-height noise — so if the certificate is measuring what we claim, its flags should cluster there. ExecHMR tests the sub-claim that post-hoc flagging catches disagreement a trained joint model silently absorbs; GENMO tests whether the certificate adds discriminative signal beyond a single strong pipeline; the multi-modal baseline tests whether cross-modal stage disagreement is detectable in the invariant space. The ablation is the causal lever: if removing the contact term collapses the flag-accuracy correlation, the contact residual is doing the work we attribute to it. Certified-frame rate at a fixed residual budget is the right primary metric because it ties the certificate directly to a correctness outcome rather than to raw residual magnitude. The calibration secondary metric (ECE and reliability diagram on a held-out 512-frame calibration split) directly tests the load-bearing assumption that $c_t$ is a calibrated proxy for per-frame error; the shuffled-pairing ablation tests whether the certificate is sensitive to true stage disagreement rather than to random residual noise.

### Expected outcome and causal chain

**vs. ExecHMR** — On a case where a shot transition produces a per-shot root gauge offset, ExecHMR's shared training objective absorbs the discontinuity into a smooth but globally drifted trajectory because its bidirectional alignment has no runtime signal that the two branches disagree. Our method instead lifts both stages to bone-relative rotations and Procrustes-aligned velocities, so the gauge offset surfaces as a large $r_{vel}$ and the frame is flagged UNCERTIFIED. We expect a concentrated spike in flag rate at shot boundaries, with certified frames elsewhere matching ExecHMR accuracy and flagged frames showing visibly larger trajectory error. The calibration curve (isotonic fit of $c_t$ vs. MPJPE) should be monotone increasing with ECE ≤ 0.10; if ECE > 0.20, the certificate is not calibrated and the claim fails.

**vs. GENMO** — On a case where GENMO's foot contact flips between frames under dynamic background noise, GENMO produces a plausible-looking but internally inconsistent motion because a single pipeline has no second opinion to contradict it. Our method compares GENMO against a second stage's contact indicator, so the Hamming mismatch raises $c_{pair}$ and the frame is flagged. We expect the certificate to separate GENMO's high-error frames from low-error frames, with the gap largest on frames where foot-height is near the 0.03m threshold. The shuffled-pairing ablation should show near-chance flag-accuracy correlation, confirming that the certificate responds to structured disagreement rather than noise.

**vs. ClimbingCap-style RGB+LiDAR fusion** — On a case where RGB and LiDAR stages disagree about global position because the LiDAR stage's global frame is only locally consistent, the fusion baseline averages the two in native coordinates and produces a blended position that is wrong in both. Our method instead compares bone-relative pose and Procrustes-aligned velocity, so the disagreement is measured in the invariant space and the frame is flagged rather than silently blended. We expect the fusion baseline to show uniform error while our flags concentrate on the frames where the two modalities' root gauges diverge. The calibration reliability diagram should show that flagged frames have higher mean MPJPE than certified frames by a margin of at least 20%.

### What would falsify this idea

If the certificate residual fails to correlate with actual per-frame error — i.e., if flagged frames are no less accurate than certified frames, or if the flag rate is uniform across shot boundaries and steady-state segments rather than concentrated at the predicted failure triggers — then the certificate is measuring coordinate misalignment rather than motion disagreement, and the central claim is wrong. Additionally, if the calibration ECE exceeds 0.20 or the reliability diagram is non-monotone, the load-bearing assumption that $c_t$ is a calibrated proxy for per-frame error is falsified.

## References

1. ExecHMR: Transition-Aware Recovery of Robot-Executable Human Motion with Bidirectional Alignment
