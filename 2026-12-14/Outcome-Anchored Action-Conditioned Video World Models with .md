# Outcome-Anchored Action-Conditioned Video World Models with Generation-Time Consistency Verification

## Motivation

Across current video world-model pipelines for robotics, task-success semantics are treated as a downstream policy concern rather than a property of the generated data itself: Echo-RoboWorld's audited H-packs pair generated clips with commanded actions and provenance but assign no success label, and its action-following probes are only counterfactual trajectory perturbations, so a generated clip can be visually fluent and action-following while depicting a physically or task-wise impossible completion. The structural root cause is that the action-conditioned generation loop has no conditioning channel for task outcome and no verifier that binds commanded actions, projected end-effector targets, and observed outcome into a single consistent world state at generation time; outcome information therefore cannot constrain the denoising trajectory, and any mismatch is only discoverable after the fact by a policy learner. The same gap recurs in persistent-world-model work such as EnerVerse and Learning 3D Persistent Embodied World Models, which optimize geometric persistence and action following but leave task validity unverified, so the field's data engines cannot certify generated data as task-valid.

## Key Insight

Task-outcome identifiability in an action-conditioned video world model is an invariance of the joint (action, end-effector target, outcome) trajectory, so enforcing it as an explicit conditioning variable inside the denoising loop makes outcome-inconsistent futures structurally unreachable rather than merely detectable after generation.

## Method

## Outcome-Anchored Generation with Consistency Verification (OAG-CV)

### (A) What it is
OAG-CV extends an action-conditioned video world model (Echo-RoboWorld's head-camera model with projected end-effector targets) into a success-verified closed-loop data platform. Its inputs are an initial frame, a commanded action sequence, projected end-effector targets, a candidate outcome label, and a provenance record; its outputs are either an audited H-pack whose clip is certified consistent with the outcome label, or a rejection/repair record with a measured inconsistency residual.

**Load-bearing assumption (stated explicitly).** The outcome label is *not* assumed to be predictable from the command channels alone. The method assumes only that, for a decoded clip, the reconstructed end-effector trajectory (from the clip's own RGB-D/pose output) plus the commanded action sequence are jointly sufficient to score task outcome against an external simulator success predicate, and that this score is locally smooth in the denoising latent `z_k` so a single gradient step can reduce it. The outcome label is therefore always supplied by an external verifier applied to the decoded clip (Phase 1 oracle), never proposed from `(x0, a_1:T, e_1:T)` before generation. If the trajectory-level residual cannot separate valid from invalid clips on held-out contact-rich subsets, the in-loop conditioning claim is abandoned in favour of rejection-only.

### (B) How it works

```pseudocode
# Phase 1: outcome-oracle calibration (done once, offline)
# Oracle = simulator success predicate applied to the clip's reconstructed
# end-effector trajectory (not to frozen embeddings).
for each clip c in calibration set (N=2,048 clips, 60/20/20 train/val/test split):
    y = TASK_ORACLE(c)                 # simulator success predicate on reconstructed EE trajectory
    tau_hat = EE_TRAJECTORY(c)         # per-timestep reconstructed end-effector pose, T=16 steps
    a_hat   = ACTION_RECON(c)          # per-timestep commanded-action reconstruction
    # per-timestep contact/state-agreement features, not a single global embedding distance
    phi_t   = [tau_hat_t, a_hat_t, ||tau_hat_t - e_t||, contact_flag(tau_hat_t)]
    pi_theta <- fit logistic head (2-layer MLP, hidden=256, GeLU) on mean_t phi_t -> y
    tau_y   <- threshold maximizing balanced accuracy on held-out fold (val fold, n=410)

# Phase 2: outcome-anchored generation (generation time)
for each (x0, a_1:T, e_1:T, provenance) in request stream:
    # outcome label MUST come from an external verifier on a decoded clip;
    # no pre-generation proposal from (x0, a_1:T, e_1:T) is made.
    y_hat = outcome_label                # supplied by caller / simulator predicate
    # denoising loop over K=50 steps, with outcome as explicit conditioning channel
    z_K ~ N(0, I)
    for k = K..1:
        eps = eps_phi(z_k, k, x0, a_1:T, e_1:T, y_hat)   # y_hat concatenated as conditioning token
        z_{k-1} = denoise(z_k, eps, k)
    clip = decode(z_0)

    # Phase 3: generation-time consistency verifier (trajectory-level, per-timestep)
    tau_hat = EE_TRAJECTORY(clip)        # reconstructed EE pose per timestep
    a_hat   = ACTION_RECON(clip)         # reconstructed action per timestep
    r_t     = w_a * ||a_hat_t - a_t|| + w_e * ||tau_hat_t - e_t||
              + w_y * |pi_theta(phi_t) - y_hat|          # per-timestep residual
    r       = mean_t r_t                 # scalar residual, weights w_a=w_e=w_y=1/3
    if r <= tau_r:                       # tau_r calibrated on val fold, see Phase 1
        emit H-pack(clip, a_1:T, e_1:T, y_hat, provenance, r, VERIFIED)
    elif repair_budget > 0:              # repair_budget = 1 pass
        # residual-guided re-denoising: add gradient of r w.r.t. z_k
        z_k <- z_k - eta * grad_{z_k} r  # eta = 0.5, one repair pass
        goto denoise from current k
    else:
        emit REJECTED(clip, a_1:T, e_1:T, y_hat, provenance, r)
```

### (C) Why this design
We chose to make the outcome label an explicit conditioning token inside the diffusion denoising loop rather than a post-hoc filter on generated clips, because a post-hoc filter can only discard outcome-inconsistent samples and cannot change the conditional distribution the model samples from, accepting the cost that the denoiser must be fine-tuned with outcome-conditioned pairs (which requires the oracle calibration pass). We chose a frozen-encoder logistic oracle head with a calibrated threshold `tau_y` over a learned end-to-end outcome classifier because the frozen features are shared with the verifier's `pi_theta` term, making the generation-time residual and the oracle score live on the same surface and therefore directly comparable, accepting the cost that the oracle is only as good as the calibration set's label coverage. We chose a residual-guided single repair pass (gradient of `r` w.r.t. the latent) over rejection-only or full resampling because rejection-only would discard most clips whose outcome is recoverable by small latent corrections, and resampling would not use the measured disagreement, accepting the cost that the repair pass can push the clip toward the conditioning channels at the expense of visual fidelity. This is not a variant of Echo-RoboWorld's counterfactual action-following probe, nor of the retrieval-augmented video generation of Learning World Models for Interactive Video Generation: those methods perturb or retrieve context to test coherence after generation, whereas OAG-CV couples the outcome label, action channel, and end-effector channel into a single conditioning surface whose residual is evaluated inside the loop and fed back into the latent.

### (D) Why it measures what we claim
The consistency residual `r` measures outcome-anchored world-state identifiability because the assumption is that the reconstructed end-effector trajectory `tau_hat`, the reconstructed action `a_hat`, and the shared `pi_theta` are jointly sufficient statistics for the (action, target, outcome) triple, so a clip with small `r` is one whose commanded actions, projected targets, and predicted outcome agree; this assumption fails when the clip is visually plausible but the encoders are blind to a task-relevant contact event, in which case `r` reflects encoder agreement rather than true task validity. The oracle score `pi_theta(phi_t)` measures task completion because the assumption is that the calibration set's oracle labels are an unbiased sample of the deployment task distribution, so a well-calibrated threshold transfers; this assumption fails under distribution shift in object layout or gripper morphology, in which case the score reflects calibration-set similarity rather than completion. The repair gradient `grad_{z_k} r` measures the direction of outcome inconsistency because the assumption is that `r` is locally smooth in the latent `z_k`, so a single gradient step reduces the residual; this assumption fails when the inconsistency is a discrete contact event, in which case the gradient reflects latent-space smoothness rather than a physically meaningful correction. The threshold `tau_r` measures the certification boundary because the assumption is that the residual distribution of verified clips is separable from rejected clips at `tau_r`; this assumption fails when the residual is bimodal, in which case `tau_r` reflects a mixture boundary rather than a validity boundary.

## Contribution

(1) OAG-CV, a generation-time consistency-verification mechanism that adds an outcome-conditioning channel and a residual verifier to an action-conditioned video world model, binding each generated H-pack to a verified completion label and rejecting or repairing clips whose commanded actions, projected end-effector targets, and predicted outcome disagree. (2) A design principle for success-verified closed-loop data platforms: outcome identifiability must be enforced as an invariance of the joint (action, target, outcome) trajectory inside the denoising loop, not recovered downstream by a policy, with a calibrated oracle head sharing features with the verifier. (3) A certified H-pack schema that extends Echo-RoboWorld's provenance-audited packs with outcome labels, consistency residuals, and repair/rejection records.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | RoboTwin head-view + ERWBench motion subsets (single task family for Phase 1) | Directly matches Echo-RoboWorld's evaluation surfaces |
| Primary metric | Verified H-pack yield at fixed residual threshold `tau_r` | Measures certified outcome-consistent clips, not aesthetics |
| Secondary metric | False-certification rate vs. simulator success predicate | Tests whether certification is trustworthy |
| Secondary metric | Residual–success correlation (Spearman) on held-out contact-rich clips | Substantiates separability assumption behind `tau_r` |
| Baseline | Echo-RoboWorld (unverified generation) | Tests whether verification adds certification power |
| Baseline | Post-hoc rejection filter on Echo-RoboWorld | Tests whether in-loop conditioning beats discard-only |
| Baseline | DreamDojo (ERWBench motion) | Tests motion-following against a strong external model |
| Ablation-of-ours | OAG-CV without repair pass | Isolates the contribution of residual-guided re-denoising |
| Ablation-of-ours | OAG-CV without outcome token in denoiser (verifier only) | Isolates conditioning vs. verifier contribution |
| Downstream check | Policy trained on verified vs. unverified H-packs, success-rate delta | Tests certification value for policy learning |

### Why this setup validates the claim

The central claim is that coupling the outcome label, action channel, and end-effector channel into one conditioning surface — and checking their agreement inside the denoising loop — produces a higher yield of outcome-verified clips than generating first and filtering afterward. The dataset choice is deliberate: RoboTwin head views and ERWBench motion subsets are exactly where Echo-RoboWorld already demonstrates action following, so any gain cannot be attributed to a weaker baseline or an easier distribution. Echo-RoboWorld unverified tests whether the verifier is doing real certification work rather than rubber-stamping; the post-hoc rejection filter tests the specific sub-claim that in-loop conditioning changes the sampled distribution, not merely the acceptance set; DreamDojo supplies an external motion-following reference so the effect is not an artifact of one model family. The ablation without repair isolates whether residual-guided re-denoising converts recoverable failures into verified packs, which is the mechanism the design explicitly bets on. Verified H-pack yield at a fixed residual threshold is the right primary metric because it jointly penalizes outcome inconsistency and over-rejection; a metric like FVD or aesthetic quality would reward visual plausibility even when the outcome label is wrong, which is precisely the failure the method claims to fix. The false-certification rate against the simulator success predicate and the residual–success correlation on held-out contact-rich clips directly test the load-bearing assumption that the trajectory-level residual separates valid from invalid clips; the policy-learning check tests whether certification transfers to downstream value. Together these choices make the claim falsifiable: if in-loop conditioning adds nothing beyond post-hoc filtering, the two will coincide.

### Expected outcome and causal chain

**vs. Echo-RoboWorld (unverified generation)** — On a case where the commanded trajectory implies a grasp that the generated clip never completes, the baseline produces a visually smooth clip that is emitted as a valid H-pack because it has no outcome channel and no residual check. Our method instead conditions the denoiser on the outcome label and measures the action, end-effector, and oracle-score disagreement, so the same clip is either repaired or rejected. We expect a clear gap in verified H-pack yield concentrated on contact-rich and long-horizon subsets, with near-parity on short, visually simple motions where the baseline rarely fails.

**vs. Post-hoc rejection filter on Echo-RoboWorld** — On a case where the generated clip drifts into an outcome-inconsistent mode, the baseline can only discard it because filtering happens after sampling and cannot change the conditional distribution. Our method instead feeds the outcome token into the denoising loop, so the sampler is steered away from that mode before decoding, and the residual-guided repair recovers borderline clips. We expect our method to retain a substantially larger fraction of borderline clips as verified packs while the filter's yield collapses, with the gap widening as the residual threshold is tightened.

**vs. DreamDojo (ERWBench motion)** — On a case where the commanded trajectory is reversed or held, the baseline produces a plausible future that follows motion statistics but does not respect the commanded action or projected end-effector targets. Our method instead anchors generation on the action and end-effector channels and verifies their agreement with the outcome label, so counterfactual commands yield counterfactual-consistent clips. We expect a higher motion-focused overall score and a larger verified-yield gap specifically on the counterfactual and contact-event subsets, with parity on unconstrained free-motion clips.

**vs. OAG-CV without repair pass** — On a borderline clip whose residual is just above `tau_r`, the no-repair variant can only reject it. Our method applies one residual-guided gradient step and re-denoises, so the clip is recovered as a verified pack. We expect the repair pass to raise verified yield on borderline clips while leaving already-verified clips unchanged.

**vs. OAG-CV without outcome token in denoiser (verifier only)** — On a clip where the outcome label is wrong, the verifier-only variant can only reject it because the denoiser never saw the outcome channel. Our method conditions the denoiser on the outcome token, so the sampled distribution is steered toward outcome-consistent futures. We expect the conditioning ablation to show a yield gap concentrated on outcome-inconsistent requests, isolating conditioning from verifier contribution.

### What would falsify this idea

If adding the in-loop outcome channel produces no yield gain over the post-hoc rejection filter at matched rejection rates, or if the gain is uniform across all subsets rather than concentrated on contact-rich and long-horizon cases where the predicted failure mode occurs, then the central claim that in-loop outcome anchoring changes the conditional distribution is wrong. Additionally, if the trajectory-level residual fails to separate valid from invalid clips on held-out contact-rich subsets (low Spearman correlation, high false-certification rate), the in-loop conditioning claim must be abandoned in favour of rejection-only.

## References

1. Action-Conditioned Video World Model as a Generalist Robotic Data Platform
