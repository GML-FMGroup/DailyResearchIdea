# Action-Conditioned Counterfactual Verification for Robot Video-Action Augmentation

## Motivation

Existing robot video-action augmentation pipelines treat visible robot and object track correspondence as a sufficient proxy for action-label validity: ManyWorlds (One Trajectory, Many Worlds) screens re-rendered variants by comparing source and edited tracks, yet its own human audit leaves an estimated 3.3% action-incompatible videos and cannot detect edits that preserve tracks while altering contact or latent dynamics. The root cause is structural rather than a thresholding issue: a track-based screen is a passive observation of the generated video and never intervenes on the generative process, so it cannot distinguish a visually consistent edit from a causally incompatible one. The same residual gap appears across generative robot data synthesis such as AnchorDream, which enforces embodiment consistency through motion renderings but provides no test that the recorded action still produces the task-relevant outcome under the synthesized scene.

## Key Insight

Action-label validity under a generative edit is identifiable only by the invariance of task-relevant contact/state outcomes under a counterfactual intervention on the generative latents, which is exactly the quantity an action-conditioned re-renderer can be trained to make measurable via an inverse-dynamics consistency loss.

## Method

**What it is.** CACV (Counterfactual Action-Conditioned Verification) is a training-time and inference-time procedure that takes a recorded demonstration (frames, action sequence, embodiment) and a generative re-renderer, and outputs a per-variant validity score plus a binary keep/drop decision. It replaces post-hoc visible-track comparison with a causal counterfactual test: for each edited variant, the recorded action is re-executed (in simulation where available, or through a learned forward dynamics probe otherwise) under perturbed generative latents, and the variant is kept only if task-relevant contact/state outcomes remain invariant across the perturbation.

**Load-bearing assumption (stated explicitly).** The invariance score is treated as a measure of causal action-label validity only under the assumption that the learned forward dynamics probe F_phi remains calibrated on the generatively edited scenes, so that outcome divergence under latent perturbation reflects action-label invalidity rather than probe error on novel object geometry, lighting, and contact configurations. This assumption is not assumed to hold by construction; it is checked and bounded by the calibration procedure in step 3b below, and the method abstains (falls back to simulator re-execution or emits no score) for embodiments where no calibration set can be obtained.

**How it works.**

```pseudocode
# Inputs: demo D = (frames x_0..x_T, actions a_0..a_T, embodiment e)
#         re-renderer G_theta(latent z, action a, frame x) -> x'
#         dynamics probe F_phi(x_t, a_t) -> (contact_t, state_{t+1})
#           implemented as an ensemble of M=5 small MLPs (2 layers, hidden=256, GeLU),
#           each trained on (x_t, a_t) -> (contact_t, state_{t+1}) from source demos;
#           ensemble spread sigma_phi(v_k) = std over M members
#         perturbation set P = {delta_1..delta_K}, K=8, each delta ~ N(0, sigma_z^2 I)
#           with sigma_z = 0.05 * std(z) over the source demo pool
#         calibration set C = 512 human-audited edited variants (256 known-compatible,
#           256 known-incompatible) following the ManyWorlds audit protocol

1. RENDER: for each variant v_k = G_theta(z + delta_k, a, x), k=1..K
2. ACTION-CONDITIONED TRAINING SIGNAL (applied to G_theta):
     L_fwd = || F_phi(v_k_t, a_t) - v_k_{t+1} ||^2          # forward-dynamics consistency:
                                                             # predict next frame from (frame, action)
     L_cond = cross_entropy( inverse_dynamics_head(v_k_t, v_k_{t+1}), a_t )
     G_theta <- G_theta - lr * grad(L_fwd + lambda * L_cond),  lr=1e-4, lambda=0.1
3. COUNTERFACTUAL TEST (per variant, after G_theta is frozen):
     for each delta in P:
         v'_k = G_theta(z + delta_k + delta, a, x)
         outcome_k = rollout(F_phi, v'_k, a)          # contact/state trajectory
     invariance_score(v_k) = 1 - normalized_edit_distance(outcome_k, outcome_0)
3b. PROBE-CALIBRATION CONTROL (per variant):
     err_band(v_k) = 1.96 * sigma_phi(v_k)            # ensemble uncertainty band on edited scene
     reject v_k only if (1 - invariance_score(v_k)) > err_band(v_k)
     # threshold tau is fit on calibration set C by maximizing balanced accuracy of
     # invariance_score vs. human-audited compatibility; report probe false-reject rate on C
     # if no calibration set exists for embodiment e: fall back to simulator re-execution or abstain
4. DECISION: keep v_k iff invariance_score(v_k) >= tau (tau fit on C; default tau=0.9 if C unavailable)
5. OUTPUT: screened dataset {(v_k, a) : invariance_score >= tau}
```

**Why this design.** We chose a counterfactual latent-perturbation test over ManyWorlds' visible-track comparison because track correspondence is a passive observation that is invariant to edits that change contact dynamics while preserving pixel trajectories, whereas perturbing the generative latent and re-executing the recorded action directly probes whether the action still causes the recorded outcome. We chose to enforce action-conditioning inside the re-renderer via an inverse-dynamics consistency loss rather than as a post-hoc classifier because a post-hoc filter can only reject incompatible variants after generation, while the consistency loss pushes the generator's latent space to be action-identifiable, reducing the rate of incompatible variants at the source. We chose a learned forward dynamics probe F_phi over simulator re-execution because most real-world embodiments in the ManyWorlds pool lack calibrated simulators, accepting the cost that the probe's own error becomes a floor on verification accuracy; the ensemble uncertainty band and the human-audited calibration set are the concrete controls that keep that floor from being mistaken for action invalidity. We chose a hard threshold tau over a soft weighting because the downstream policy should not be trained on partially valid labels, accepting that borderline variants are discarded rather than down-weighted; tau is fit on the calibration set rather than fixed a priori so that the threshold reflects the probe's measured error on edited scenes. A domain expert would not describe this as a variant of ManyWorlds' screening: ManyWorlds compares two observed videos, whereas CACV intervenes on the generative latent and measures outcome invariance, which is a different computational object and requires the action-conditioned re-renderer to be trained for it.

**Why it measures what we claim.** The invariance_score measures causal action-label validity because the assumption is that a generative edit which preserves the recorded action's causal effect on task-relevant contact/state outcomes will produce the same outcome trajectory under small latent perturbations; this assumption fails when the dynamics probe F_phi is miscalibrated for the edited scene (e.g., novel object geometry), in which case the score reflects probe error rather than action validity. The inverse-dynamics consistency loss measures action-conditioning of the re-renderer because the assumption is that if the generator's latent is action-identifiable, the inverse-dynamics head can recover a_t from consecutive rendered frames; this assumption fails when the action sequence is ambiguous (e.g., near-static contact phases), in which case the loss reflects action entropy rather than conditioning quality. The hard threshold tau measures label validity because the assumption is that the invariance distribution is bimodal between compatible and incompatible edits; this assumption fails when edits are partially compatible, in which case the threshold reflects a conservative bias rather than a clean separation. The ensemble uncertainty band err_band(v_k) measures probe calibration on the edited scene because the assumption is that ensemble spread tracks predictive error under covariate shift; this assumption fails when all M members share the same OOD failure mode, in which case the band underestimates probe error and the calibration set C is the only remaining check.

## Contribution

['A counterfactual action-conditioned verification procedure (CACV) that replaces passive visible-track comparison with latent-perturbation outcome-invariance testing for robot video-action augmentation.', 'An action-conditioning training signal for generative re-renderers combining an inverse-dynamics consistency loss with an action-to-latent cross-attention head, which structurally enforces action-label validity rather than statistically filtering it.', 'A screened video-action dataset release protocol and a per-variant invariance score that can be used as a training weight for downstream imitation policies.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | ManyWorlds re-rendered video-action pool, restricted to 3-5 embodiments with available simulators | Contains known action-incompatible variants for screening |
| Dataset (second pipeline) | AnchorDream-generated variants on the same embodiments | Tests generality beyond a single re-rendering pipeline |
| Primary metric | Downstream policy success rate | Directly measures whether kept labels are valid |
| Secondary metric | Fraction of track-passing but action-incompatible variants caught; probe false-reject rate on the 512-variant human-audited calibration set | Bounds the verification floor and the claimed gain |
| Baseline | Random selection from same pool | Tests whether screening itself adds value |
| Baseline | ManyWorlds visible-track screening | Tests whether causal intervention beats passive comparison |
| Baseline | Strongest 2D augmentation | Tests whether generative re-rendering plus screening beats appearance-only |
| Baseline | Post-hoc action-conditioned classifier trained on the same data | Isolates whether the counterfactual intervention itself drives the gain |
| Ablation-of-ours | CACV without counterfactual latent perturbation | Isolates causal test from action-conditioning loss |
| Ablation-of-ours | CACV without inverse-dynamics loss (latent perturbation only) | Tests whether action-conditioning loss is necessary |
| Ablation-of-ours | CACV without ensemble uncertainty band / calibration-set tau | Tests whether probe-calibration control is load-bearing |

### Why this setup validates the claim

The central claim is that intervening on the generative latent and re-executing the recorded action yields a validity signal that passive visible-track comparison cannot recover. Random selection tests only whether screening in general helps; ManyWorlds' track screening tests the specific sub-claim that causal counterfactual testing finds incompatible variants that track correspondence misses; the 2D augmentation baseline tests whether the gain is merely from richer visual diversity rather than screening; the post-hoc action-conditioned classifier baseline tests whether the counterfactual intervention itself, rather than action-conditioning alone, drives the gain. The ablation removing the counterfactual perturbation while keeping the action-conditioned generator isolates the causal test from better rendering, and the ablation removing the inverse-dynamics loss tests whether action-conditioning is necessary. Downstream success rate is the right primary metric because the claim is about label validity for policy learning, not about detector accuracy; a screening method that improves its own score without improving policy success has not validated the claim. Because all methods draw equal numbers of variants per demonstration from the same pool, differences in success rate are attributable to selection quality rather than data quantity. Restricting to embodiments with simulators lets simulator re-execution serve as ground truth for the learned probe, and the 512-variant human-audited calibration set measures the probe's false-reject rate on edited scenes so that the verification floor is reported rather than assumed.

### Expected outcome and causal chain

**vs. Random selection** — On a demonstration where the re-renderer produces a variant in which the bottle rises before the fingers close, random selection admits that variant, so the policy learns an action label inconsistent with the visible contact sequence and degrades on that task. Our method re-executes the recorded action under perturbed latents and sees the contact trajectory diverge, so it drops the variant before training. We expect a clear success-rate gap concentrated on contact-rich tasks, with near-parity on tasks where edits are purely cosmetic.

**vs. ManyWorlds visible-track screening** — On a case where the edit changes contact dynamics while preserving pixel trajectories—for example, a grasp that looks identical in track coordinates but occurs at a different finger closure time—visible-track comparison passes the variant because the tracks still correspond. Our method perturbs the latent and re-executes the action, so the outcome trajectory shifts and the variant is rejected. We expect our gain to appear specifically on the subset of variants that pass track screening but fail action compatibility, with parity on variants both methods reject, and we report the fraction of track-passing but action-incompatible variants caught on both the ManyWorlds and AnchorDream pipelines.

**vs. Strongest 2D augmentation** — On a task requiring the policy to associate a specific action with a specific contact outcome, 2D augmentation changes appearance without creating new action-consistent scenes, so it cannot supply the diverse but valid labels the policy needs. Our method keeps only variants whose action-conditioned outcome is invariant, so the policy receives more valid scene-action pairs. We expect our method to outperform 2D augmentation on tasks where visual diversity alone is insufficient, and to match it on tasks dominated by appearance variation.

**vs. Post-hoc action-conditioned classifier** — A post-hoc classifier trained on the same data can reject variants whose frames are inconsistent with the action, but it observes the generated video passively and cannot intervene on the latent. We expect CACV to outperform the classifier on variants where the frames are action-consistent but the contact outcome is not, and to match it on variants where the frames are visibly inconsistent.

### What would falsify this idea

If CACV's gain over ManyWorlds track screening is uniform across all tasks rather than concentrated on variants that pass track screening but fail action compatibility, then the causal counterfactual test is not doing the work we claim and the improvement is attributable to something else. If the ablation without latent perturbation matches full CACV, the counterfactual intervention itself is not the source of validity; if the ablation without the ensemble uncertainty band or calibration-set tau matches full CACV, the probe-calibration control is not load-bearing.

## References

1. One Trajectory, Many Worlds: Scaling Robot Video-Action Data with Quality-Aware Generative Re-Rendering
2. AnchorDream: Repurposing Video Diffusion for Embodiment-Aware Robot Data Synthesis
3. MimicGen: A Data Generation System for Scalable Robot Learning using Human Demonstrations
