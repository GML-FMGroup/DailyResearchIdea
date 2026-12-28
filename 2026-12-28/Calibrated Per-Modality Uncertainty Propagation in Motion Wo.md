# Calibrated Per-Modality Uncertainty Propagation in Motion World Models for Robot Control

## Motivation

Motion World Models (MWMs) map a Motion Dreamer's internal features directly to robot action chunks in one forward pass, with no explicit estimate of whether the imagined RGB, motion, and depth futures are reliable. Because the Action Expert is trained to trust these features uniformly, confidently hallucinated motion or depth under viewpoint shift or novel object configurations can produce action chunks that are treated as equally trustworthy as well-predicted ones, and the framework offers no mechanism to down-weight unreliable imagined modalities at action time.

## Key Insight

The reliability of an imagined RGB-motion-depth future is not a single scalar property of the diffusion model's output; it decomposes into per-modality predictive uncertainty that must be estimated against a held-out distribution-shift calibration set and then carried as an explicit, learned input to the Action Expert, so that action confidence is a function of modality-level predictive error rather than of latent feature magnitude.

## Method

## CAMP-MWM: Calibrated Modality-Predictive Uncertainty Propagation

**(A) What it is.** CAMP-MWM augments a Motion World Model with a per-modality uncertainty head and a reliability-gated Action Expert. Inputs are the current RGB observation, language instruction, and camera view set; outputs are the same RGB-motion-depth future video and action chunk as MWMs, plus per-modality uncertainty maps and a scalar reliability weight per modality that gates the Action Expert's features.

**Load-bearing assumption (stated explicitly).** The method assumes that a per-modality heteroscedastic variance head trained with a Gaussian NLL on the diffusion latent, then monotonically recalibrated on a held-out shift split, yields a scalar u_m whose ranking tracks realized per-modality predictive error well enough that a softmax gate over u_m can be learned by the Action Expert to down-weight the failing modality under test-time shift. This assumption is not guaranteed: calibration maps fit on one shift distribution may not transfer to qualitatively different shifts, and the ranking (not just the level) of uncertainty can invert. The calibration and verification steps below are specified so that this assumption is tested rather than assumed.

**(B) How it works.**

```pseudocode
# Stage 1: Motion Dreamer with per-modality uncertainty head
# (inherits MWM Motion Dreamer: pretrained image-text-to-video diffusion model, view tiling)
for each denoising step t:
    z_t = Dreamer(obs_rgb, instruction, views)          # shared latent, as in MWM
    rgb_hat, motion_hat, depth_hat = Decode(z_t)        # RGB, dense pixel motion, relative depth

# Uncertainty head: one heteroscedastic Gaussian head per modality,
# predicting log-variance maps aligned to each modality's spatial grid
# Architecture: 2-layer conv MLP (hidden=256, GeLU) applied to z_t at each modality's resolution
sigma2_rgb    = Softplus(UncHead_rgb(z_t))              # H x W
sigma2_motion = Softplus(UncHead_motion(z_t))           # H x W x 2
sigma2_depth  = Softplus(UncHead_depth(z_t))            # H x W

# Stage 2: Calibration on held-out distribution-shift set
# D_cal = held-out viewpoints + novel object configurations (from same robot benchmarks)
# Construction: D_cal is drawn from a shift split disjoint from the test shift split;
#   no test-time shift condition (viewpoint or object configuration) appears in D_cal.
# Size: 512 calibration episodes per modality (1,536 total), matching the 3-head budget.
for (obs, instr, target_video, target_action) in D_cal:
    pred_video, sigma2 = CAMP_MWM(obs, instr)
    # per-modality standardized residual
    e_rgb    = |pred_rgb    - target_rgb|    / sqrt(sigma2_rgb    + eps)
    e_motion = |pred_motion - target_motion| / sqrt(sigma2_motion + eps)
    e_depth  = |pred_depth  - target_depth|  / sqrt(sigma2_depth  + eps)
    # fit a monotone isotonic recalibration map per modality:
    #   calibrated_sigma_m = g_m(raw_sigma_m)  minimizing NLL on D_cal
    update g_rgb, g_motion, g_depth via isotonic regression on (raw_sigma_m, |error_m|)
    # Extrapolation rule: beyond the calibration support, g_m is extended linearly
    #   with slope equal to the average slope over the top 10% of calibration support,
    #   so that calibrated_sigma_m remains monotone and does not saturate at the support edge.

# Stage 3: Reliability-gated Action Expert (single forward pass, as in MWM)
# Instead of raw Dreamer features only, Action Expert receives:
#   [Dreamer features, per-modality calibrated uncertainty summaries, gate weights]
for each modality m in {rgb, motion, depth}:
    u_m = mean_pool(g_m(sigma2_m))          # scalar calibrated uncertainty
    w_m = exp(-u_m / tau) / sum_k exp(-u_k / tau)   # softmax reliability gate, tau=1.0
    h_m = w_m * Pool(FeatureMap_m(z_t))     # gate the modality's feature contribution

h_act = Concat(h_rgb, h_motion, h_depth, MLP([u_rgb, u_motion, u_depth]))
action_chunk = ActionExpert(h_act)          # one forward pass, as in MWM

# Training: joint loss = MWM RGB+motion+depth diffusion loss
#                    + lambda_unc * heteroscedastic NLL on D_cal (lambda_unc=0.1)
#                    + lambda_act * action L1 (lambda_act=1.0)
# Calibration maps g_m are frozen after Stage 2 and applied at test time.
# Training schedule: joint fine-tuning for 20k steps, batch size 64, AdamW lr=1e-4,
#   cosine decay; ~48 GPU-hours on 4x A100-80GB for the full joint run.
```

**(C) Why this design.** We chose a per-modality heteroscedastic Gaussian head over a single ensemble of full diffusion models because the three modalities have different spatial structure (RGB frames, dense pixel motion fields, relative depth maps) and a shared ensemble would conflate their error sources, accepting the cost that the head must be trained jointly with the diffusion objective and can under-fit rare modality-specific failures. We chose isotonic recalibration on a held-out distribution-shift set over temperature scaling on the raw log-variance because isotonic regression is monotone and distribution-free, so it corrects the systematic overconfidence of diffusion models under viewpoint shift without assuming a parametric error shape, accepting the cost that it requires a labeled calibration split and cannot extrapolate beyond its support (mitigated by the linear-tail rule above). We chose a softmax reliability gate over hard modality dropping because hard gating produces discontinuous action chunks at gate boundaries, accepting the cost that soft gates can still let a confidently wrong modality contribute. This is not a variant of prior log-probability gating (e.g., Kadavath-style self-confidence) or of ensemble-based epistemic uncertainty: the signal is a per-modality predictive variance calibrated against held-out shift data, and it is injected as a learned input to the Action Expert rather than used as an abstention threshold, so the Action Expert can learn modality-specific trust rather than a single scalar confidence.

**(D) Why it measures what we claim.** The per-modality calibrated uncertainty u_m measures the reliability of the imagined modality m as a control signal because the isotonic map g_m is fit on held-out distribution-shift data to make calibrated_sigma_m monotone in realized absolute error, under the assumption that the held-out viewpoints and novel object configurations are representative of test-time shift; this assumption fails when test shift is qualitatively different (e.g., unseen lighting or contact dynamics), in which case u_m reflects in-distribution calibration rather than true out-of-distribution reliability. The reliability gate w_m measures the relative trustworthiness of modality m for action prediction because the softmax over calibrated uncertainties is monotone in -u_m, under the assumption that lower calibrated predictive error implies more useful control features; this assumption fails when a modality is well-predicted but task-irrelevant, in which case w_m reflects predictive accuracy rather than control relevance. The Action Expert's action chunk measures the downstream effect of uncertainty propagation because the gate weights and uncertainty summaries are inputs to the same forward pass that produces actions, under the assumption that the Action Expert learns to down-weight uncertain modalities during joint training; this assumption fails when the action loss is dominated by easy in-distribution samples, in which case the gate may not be exercised on hard shift cases.

**Why this design (expanded).** The design has three coupled decisions. First, per-modality heads rather than a shared scalar: RGB, motion, and depth errors are structurally different (photometric vs. geometric vs. kinematic), and a shared scalar would average away the modality that is actually failing, at the cost of three heads and a larger calibration set. Second, isotonic recalibration rather than parametric temperature scaling: diffusion models are known to be miscalibrated in a non-uniform way across the image, and isotonic regression corrects monotone miscalibration without a parametric assumption, at the cost of needing enough calibration samples per modality. Third, soft gating into the Action Expert rather than post-hoc action rejection: the Action Expert is trained end-to-end with the gate, so it can learn to compensate for uncertain modalities rather than simply abstaining, at the cost that the gate is not a hard safety guarantee. A domain expert would not describe this as an ensemble or as log-prob gating because the uncertainty is a calibrated per-modality predictive variance trained with a heteroscedastic NLL and injected as a feature, not a scalar confidence used for routing.

**Why this measures what we claim (expanded).** The chain from computation to motivation is: (i) the heteroscedastic head produces raw sigma2_m, which measures per-modality predictive spread because it is trained with a Gaussian NLL against realized targets, under the assumption that the Gaussian likelihood is a reasonable model of prediction error; this fails when errors are heavy-tailed, in which case sigma2_m underestimates tail risk. (ii) The isotonic map g_m produces calibrated_sigma_m, which measures reliability because it is fit to make sigma monotone in held-out absolute error, under the assumption that held-out shift is representative; this fails under unseen shift types. (iii) The gate w_m measures relative modality trust because it is a monotone function of calibrated uncertainty, under the assumption that predictive accuracy implies control usefulness; this fails for task-irrelevant but well-predicted modalities. (iv) The action chunk measures the effect of uncertainty propagation because the gate and uncertainty summaries are inputs to the Action Expert, under the assumption that joint training exercises the gate on hard cases; this fails if the action loss is dominated by easy samples.

## Contribution

(1) A per-modality heteroscedastic uncertainty head with isotonic recalibration on held-out distribution-shift data for RGB, motion, and depth futures in a Motion World Model. (2) A reliability-gated Action Expert that receives calibrated per-modality uncertainty summaries and soft gate weights in the same forward pass, producing action chunks that are down-weighted when imagined modalities are uncertain. (3) A calibration evaluation protocol for imagined robot futures under viewpoint shift and novel object configurations, including uncertainty-error correlation and selective prediction metrics.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Meta-world & PandaGym with viewpoint and object-configuration shift splits; plus a held-out qualitatively different shift split (unseen lighting and contact dynamics) | Matches stated distribution-shift calibration assumption and tests transfer |
| Primary metric | Task success rate under distribution shift | Directly measures downstream control effect |
| Baseline | RGB-only world model | Tests whether motion and depth modalities help |
| Baseline | MWM without uncertainty gating | Tests whether calibrated uncertainty propagation adds value |
| Baseline | Uncalibrated per-modality uncertainty gating | Tests whether isotonic calibration is necessary |
| Baseline | Shared-scalar uncertainty head with modality-agnostic gate | Tests whether per-modality decomposition is necessary |
| Ablation-of-ours | CAMP-MWM with uniform modality gates | Tests whether learned reliability gating matters |
| Diagnostic | Per-modality calibration curves (reliability diagrams) and Spearman correlation between calibrated u_m and realized per-modality error on held-out shift data | Grounds the claim that calibration tracks error |
| Diagnostic | Counterfactual modality masking (zero out one modality's features at action time) to measure task-relevance of each modality | Tests the assumption that lower predictive error implies more useful control features |

### Why this setup validates the claim

The central claim is that calibrated per-modality predictive uncertainty improves robot control under distribution shift by letting the Action Expert down-weight unreliable imagined modalities. The RGB-only world-model baseline tests the sub-claim that motion and depth modalities provide useful control signal at all; if CAMP-MWM cannot beat it, the modality-predictive premise fails. The MWM-without-gating baseline tests the sub-claim that uncertainty propagation, not merely the extra modalities, drives gains. The uncalibrated-gating baseline isolates the contribution of isotonic recalibration from the existence of a gate. The shared-scalar-head baseline isolates whether per-modality decomposition is necessary for the claimed gains. The uniform-gate ablation isolates whether the gate learns modality-specific trust rather than acting as a fixed average. Task success rate under viewpoint and object-configuration shift is the right primary metric because the predicted mechanism should matter most when imagined modalities become unreliable; a metric measured only in-distribution would not exercise the claimed causal path. The calibration-curve and correlation diagnostics directly test the load-bearing assumption that calibrated u_m tracks realized per-modality error, and the counterfactual modality-masking diagnostic tests the assumption that lower predictive error implies more useful control features. The qualitatively different shift split (unseen lighting and contact dynamics) tests whether the calibration maps transfer or fail, verifying rather than assuming the calibration claim. Together these comparisons form a falsifiable test: gains must be concentrated under shift and must disappear when calibration or gating is removed.

### Expected outcome and causal chain

**vs. RGB-only world model** — On a case where the camera viewpoint shifts and the RGB-only model hallucinates object geometry, the baseline produces an action chunk that mislocalizes the target because it has no explicit motion or depth prediction to expose scene change. Our method instead predicts dense pixel motion and relative depth, and the calibrated uncertainty summaries tell the Action Expert which modality is unreliable, so we expect a noticeable success-rate gap on viewpoint-shift subsets but near parity on in-distribution subsets.

**vs. MWM without uncertainty gating** — On a case where motion prediction degrades under novel object configurations while RGB remains plausible, the baseline feeds raw Dreamer features to the Action Expert and cannot down-weight the failing modality, producing overconfident actions. Our method instead computes calibrated per-modality uncertainty and gates the feature contribution, so we expect a moderate but consistent gain concentrated on object-configuration-shift cases where one modality fails selectively.

**vs. Uncalibrated per-modality uncertainty gating** — On a case where the diffusion model is systematically overconfident under viewpoint disturbance, the baseline's raw variance maps understate error and the gate trusts the wrong modality, producing actions similar to no gating. Our method instead applies isotonic recalibration fit on held-out shift data, making the uncertainty ranking track realized error, so we expect the largest gap on the most severe viewpoint-shift subset and little difference on mild shift. We also expect the calibration curves and Spearman correlation between calibrated u_m and realized error to be materially better than for the uncalibrated baseline on the held-out shift split, and to degrade on the qualitatively different shift split (unseen lighting/contact dynamics) where the isotonic map cannot extrapolate beyond its support.

**vs. Shared-scalar uncertainty head with modality-agnostic gate** — On a case where one modality fails selectively (e.g., motion corrupted while depth is reliable), the shared-scalar baseline averages the error across modalities and cannot down-weight the failing one, producing actions similar to no gating. Our method instead decomposes uncertainty per modality, so we expect a gain concentrated on cases with asymmetric modality degradation and near parity when all modalities fail together.

**vs. CAMP-MWM with uniform modality gates** — On a case where depth is reliable but motion is corrupted, the uniform-gate ablation weights both equally and dilutes the useful depth features, producing noisier action chunks. Our method instead learns softmax reliability weights from calibrated uncertainties, so we expect a modest gain specifically on cases with asymmetric modality degradation and near parity when all modalities are equally reliable.

### What would falsify this idea

If CAMP-MWM's gain over the uncalibrated-gating baseline is uniform across in-distribution and shift subsets rather than concentrated where viewpoint or object-configuration shift degrades a specific modality, then the claimed calibration-and-propagation mechanism is not what drives performance. Likewise, if removing the gate entirely yields the same success rate under shift, the central claim that calibrated per-modality uncertainty improves control is wrong. Additionally, if the calibration curves and Spearman correlation between calibrated u_m and realized per-modality error do not improve over the uncalibrated baseline on the held-out shift split, or if the counterfactual modality-masking diagnostic shows that the modality with lowest calibrated uncertainty is not the one whose removal most degrades control, then the load-bearing assumption that calibrated uncertainty tracks control-relevant reliability is falsified.

## References

1. Motion World Models for Robot Control
