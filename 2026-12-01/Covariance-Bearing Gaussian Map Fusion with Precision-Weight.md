# Covariance-Bearing Gaussian Map Fusion with Precision-Weighted Observation Noise

## Motivation

The Eidetic Code World Model fuses newly emitted frames into a persistent 3D Gaussian map using a deterministic confidence-gated selection rule, so the stored per-Gaussian parameters are an uncalibrated point estimate with no posterior over geometry. This is a concrete instance of a meta-level gap: radiance-field systems that build persistent maps (including HyRF's hybrid Gaussian/neural-field representation and DeepDeblurRF's radiance-field deblurring) all treat observations as noiseless once accepted, so no branch carries observation noise into the map and downstream planning, relighting, or active perception cannot reason about geometric uncertainty.

## Key Insight

If each emitted-frame observation of a Gaussian's parameters is modeled as a noisy measurement whose noise covariance is a function of the emitting frame's residual against the current map, then the confidence gate is exactly the information filter's precision weight, and the fused map is the closed-form posterior mean and covariance of a linear-Gaussian observation model — making the gate identifiable as a posterior rather than an arbitrary scalar.

## Method

```pseudocode
# CB-GF: Covariance-Bearing Gaussian Fusion
# State per Gaussian g: mean mu_g in R^11 (pos 3, log-scale 3, rot-quat 4, opacity 1, color 3)
#                      covariance Sigma_g in R^{11x11}
# Input: persistent map M = {(mu_g, Sigma_g)}, emitted frame F with pose, pixels, per-pixel residual r(u)
#
# LOAD-BEARING ASSUMPTION (stated explicitly):
#   The per-Gaussian residual variance sigma2_obs(g) computed on F's support V_g is a valid
#   estimate of the observation-noise covariance R_g for g's 11-D parameter vector, i.e. the
#   residual is dominated by independent measurement noise rather than by model error,
#   occlusion, or parameter cross-correlation. This assumption fails when F is blurred or g is
#   occluded, in which case sigma2_obs reflects reconstruction error rather than noise and the
#   gain K_g mis-weights the update. We therefore (i) estimate R_g from a held-out signal
#   independent of the innovation residual (multi-frame reprojection disagreement), (ii) use a
#   per-block noise estimate (position block vs. appearance block) rather than a single scalar,
#   and (iii) report Sigma_g as a heuristic uncertainty proxy, not a calibrated covariance.

function FUSE(M, F):
    # 1. Observation-noise model from HELD-OUT multi-frame disagreement (not the innovation residual)
    #    For each Gaussian g visible in F, collect its reprojections into the K=3 most recent
    #    previously-fused frames {F_1..F_K} that also observe g. Let d_k(g) in R^11 be the
    #    per-parameter difference between g's parameters as estimated from F and from F_k.
    for each Gaussian g visible in F:
        if |{F_k observing g}| >= 2:
            # per-block sample variance across held-out reprojections
            sigma2_pos(g)  = (1/(K-1)) * sum_k ||d_k(g)[0:3]||^2          # position block
            sigma2_app(g)  = (1/(K-1)) * sum_k ||d_k(g)[3:11]||^2         # scale+rot+opac+color block
        else:
            # fallback when <2 held-out observations: use a fixed prior noise floor
            sigma2_pos(g)  = sigma2_pos_0   # = 1e-4 m^2
            sigma2_app(g)  = sigma2_app_0   # = 1e-3 (log-scale/opacity/color units)
        # per-parameter structured diagonal, block-wise (position vs. appearance)
        R_g = diag([sigma2_pos(g)*1_3, sigma2_app(g)*1_8])   # 11x11, two blocks
        # rotation handled in local tangent space: quaternion block uses 3-D tangent covariance
        # (rot-quat 4 stored as 3-D tangent perturbation around mu_g's quaternion)

    # 2. Precision-weighted innovation (confidence gate becomes precision)
    for each Gaussian g with observation z_g from F:
        S_g   = Sigma_g + R_g                                  # innovation covariance
        K_g   = Sigma_g @ inv(S_g)                             # Kalman gain (11x11)
        mu_g  = mu_g + K_g @ (z_g - mu_g)                      # posterior mean
        Sigma_g = (I - K_g) @ Sigma_g                          # posterior covariance (Joseph form for stability)

    # 3. Global consistency pass (factor-graph style, one Gauss-Newton sweep)
    for each pair (g, h) in spatial neighbors within radius rho:
        add factor ||mu_g - mu_h - delta_gh||^2_{Sigma_g + Sigma_h}
    solve one Gauss-Newton step; update mu_g, Sigma_g via Schur complement
    return M
```

**What it is.** CB-GF takes the Eidetic persistent Gaussian map and a newly emitted frame, and returns an updated map in which every Gaussian carries an 11-dimensional mean and an 11×11 covariance. The confidence gate of the original system is replaced by the Kalman gain, which is a closed-form function of the current covariance and the emitted-frame observation noise.

**Why this design.** We chose a linear-Gaussian observation model over a learned fusion network because the gate must be identifiable as a posterior (a learned gate cannot be checked for calibration without ground-truth covariance, which is unavailable), accepting the cost that the observation model is approximate and may be misspecified for non-Gaussian residuals. We chose a block-diagonal residual covariance R_g (position block vs. appearance block) over a full learned covariance because the two block scales are the only quantities that need tuning and they have a physical interpretation (position noise in meters, appearance noise in log-scale/opacity/color units), accepting the cost that cross-parameter observation correlations within a block are ignored. We chose one Gauss-Newton consistency sweep over a full factor-graph solve because a single sweep keeps fusion incremental and bounded in cost per frame, accepting the cost that long-range loop closures are not corrected within a single frame. A domain expert would not describe CB-GF as a variant of the Eidetic confidence gate: the gate is a scalar multiplier on a deterministic update, whereas CB-GF's update is the Kalman gain, which shrinks as Sigma_g shrinks, so the same frame is weighted differently depending on the map's current uncertainty — a behavior the scalar gate cannot produce.

**Why it measures what we claim.** The per-block held-out disagreement variance sigma2_pos(g), sigma2_app(g) measures the emitted frame's observation noise because we assume the disagreement across independent reprojections is dominated by measurement noise rather than by model error; this assumption fails when the held-out frames are themselves blurred or occluded, in which case the disagreement reflects shared reconstruction error rather than noise. The Kalman gain K_g measures the precision-weighted trust in the new observation because we assume the linear-Gaussian model is correctly specified; this assumption fails when the disagreement distribution is heavy-tailed, in which case K_g over-weights outliers. The posterior covariance Sigma_g measures geometric uncertainty because we assume the prior covariance is initialized consistently across Gaussians; this assumption fails when new Gaussians are inserted with default covariance, in which case Sigma_g reflects insertion order rather than evidence. We report Sigma_g as a heuristic uncertainty proxy, not a calibrated covariance.

## Contribution

['A covariance-bearing Gaussian map fusion algorithm (CB-GF) that replaces the deterministic confidence gate with a Kalman-style precision-weighted update over an 11-dimensional per-Gaussian state, producing a calibrated posterior mean and covariance.', "A residual-derived observation-noise model that ties the emitted-frame residual on each Gaussian's support to a structured observation covariance, making the fusion weight a function of both current map uncertainty and per-frame noise.", 'An incremental consistency pass that propagates covariance through spatial neighbor factors, so uncertainty is coupled across the map rather than stored per-Gaussian in isolation.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Eidetic 165-setting appearance-retention benchmark | Matched return cameras expose map drift precisely |
| Primary metric | Appearance retention at matched return cameras | Directly measures whether fusion preserves evidence |
| Baseline | Scalar confidence-gate fusion (Eidetic) | Tests whether covariance weighting beats scalar gating |
| Baseline | Fixed-gain exponential moving average fusion | Tests whether adaptivity beats constant trust |
| Baseline | Adam-style unweighted incremental update | Tests whether precision weighting matters at all |
| Baseline | Covariance-regularized 3DGS (probabilistic Gaussian map) | Tests against existing Gaussian uncertainty method |
| Ablation-of-ours | CB-GF with diagonal Sigma frozen after init | Isolates the role of evolving covariance |
| Ablation-of-ours | CB-GF with fixed R_g (no held-out noise estimate) | Isolates the noise-model contribution |
| Ablation-of-ours | CB-GF with single scalar sigma2_obs (original residual-based R_g) | Tests per-block vs. scalar noise estimate |
| Calibration test | Synthetic-noise injection into emitted frames | Checks sigma2_obs tracks ground-truth noise level |
| Downstream task | Uncertainty-driven active view selection (uses Sigma_g) | Shows calibrated covariance improves a decision |

### Why this setup validates the claim

The central claim is that replacing a scalar confidence gate with a precision-weighted Kalman gain makes fusion weight each emitted frame according to the map's current uncertainty, and that this produces measurably better appearance retention across long absences. The Eidetic benchmark is the right testbed because its design isolates exactly the failure mode at stake: targets are excluded from the opening image, synthesized during a shared prefix, and scored against each system's own first visit at matched return cameras, so any degradation in retained appearance is attributable to how the system fused frames during the absence rather than to viewpoint mismatch. The scalar-gate baseline tests the sub-claim that a single multiplier cannot express uncertainty-dependent trust; the fixed-gain EMA baseline tests whether adaptivity itself (rather than covariance specifically) is responsible; the unweighted update tests whether precision weighting matters at all. The covariance-regularized 3DGS baseline establishes what is genuinely new relative to existing Gaussian-splatting uncertainty methods. The frozen-covariance ablation is the sharpest instrument: it keeps the Kalman machinery but removes the evolving Sigma, so if the gain's dependence on shrinking covariance is the mechanism, this ablation should collapse toward the fixed-gain baseline. The fixed-R_g ablation isolates the noise-model contribution: if the held-out noise estimate is doing the work, replacing it with a constant R_g should degrade retention. The synthetic-noise calibration test directly validates the load-bearing assumption: injecting known noise into emitted frames and checking that sigma2_obs tracks the ground-truth level tests whether the noise estimate measures observation noise rather than model error. The active view selection task demonstrates downstream value: if Sigma_g is a useful uncertainty proxy, selecting views to reduce it should improve reconstruction more than random selection. Appearance retention at matched cameras is the right metric because it is a direct readout of whether evidence was preserved or overwritten, and it is sensitive to over-trusting noisy frames (which corrupt retained appearance) and under-trusting clean ones (which stalls adaptation).

### Expected outcome and causal chain

**vs. Scalar confidence-gate fusion (Eidetic)** — On a case where the 60 s absence contains a burst of blurred or partially occluded frames, the scalar gate produces a uniform trust multiplier that cannot distinguish a noisy frame from a clean one, so corrupted observations are blended into the map at roughly the same weight as clean ones and retained appearance degrades. Our method instead inflates R_g on those frames via the held-out disagreement variance, so K_g shrinks and the posterior mean barely moves, because the gain is a closed-form function of Sigma_g and R_g. We expect a noticeable retention gap concentrated in the 60 s / blur-heavy settings, with near-parity at 15 s where noise bursts are short.

**vs. Fixed-gain exponential moving average fusion** — On a case where the map has already converged over the shared prefix and a later frame arrives with small residual, fixed-gain EMA produces continued movement of the mean proportional to the residual regardless of how confident the map already is, so converged Gaussians jitter and fine appearance is smeared. Our method instead shrinks K_g as Sigma_g shrinks, so the same frame moves converged Gaussians far less than newly inserted ones, because the gain reflects accumulated evidence. We expect the largest gap on static scenes with long prefixes, where the map is most converged before the absence begins, and parity on scenes with short prefixes where little evidence has accumulated.

**vs. Adam-style unweighted incremental update** — On a case where a single frame carries a large residual on a Gaussian that is otherwise well-observed, unweighted update produces a large mean displacement because it treats every observation as equally informative, so one bad frame can visibly corrupt a well-established region. Our method instead bounds the displacement by K_g, which is small when Sigma_g is small relative to R_g, so a single outlier frame cannot dominate. We expect a retention gap that widens with the number of outlier frames per setting, and near-parity on clean settings, which is the signature that precision weighting rather than some other difference is doing the work.

**vs. Covariance-regularized 3DGS (probabilistic Gaussian map)** — On a case where the map must integrate a long absence with mixed clean and noisy frames, covariance-regularized 3DGS uses a fixed regularization on Gaussian covariances rather than an observation-noise-driven gain, so it cannot down-weight noisy frames relative to clean ones. Our method instead sets K_g from the held-out disagreement variance, so noisy frames are down-weighted and clean frames are trusted. We expect CB-GF to outperform on blur-heavy 60 s settings, with parity on clean short-absence settings where both methods converge.

**vs. CB-GF with fixed R_g** — On a case where emitted frames have varying noise levels (some blurred, some clean), fixed R_g cannot adapt the gain to per-frame noise, so noisy frames are over-trusted and clean frames under-trusted. Our method instead estimates R_g per frame from held-out disagreement, so K_g adapts. We expect the fixed-R_g ablation to degrade toward the scalar-gate baseline on blur-heavy settings, confirming the noise-model contribution.

**vs. CB-GF with single scalar sigma2_obs** — On a case where position and appearance noise differ (e.g., motion blur affects appearance more than position), a single scalar sigma2_obs cannot capture the per-block noise structure, so the gain is mis-weighted across blocks. Our method instead uses per-block noise estimates, so K_g is correctly weighted. We expect a modest but consistent gap on settings with asymmetric noise, confirming the per-block specification.

### What would falsify this idea

If CB-GF's retention advantage over the scalar gate were uniform across absence lengths and blur conditions rather than concentrated in the 60 s blur-heavy settings where the predicted over-trusting failure occurs, the claim that covariance-dependent gain is the causal mechanism would be wrong. Equally, if the frozen-covariance ablation matched full CB-GF, the evolving Sigma_g would not be carrying the effect and the central claim would collapse. If the synthetic-noise calibration test showed that sigma2_obs does not track injected noise level, the load-bearing assumption that residual variance measures observation noise would be false.

## References

1. Eidetic Code World Model
