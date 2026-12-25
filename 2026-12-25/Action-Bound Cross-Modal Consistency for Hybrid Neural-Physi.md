# Action-Bound Cross-Modal Consistency for Hybrid Neural-Physics World Models

## Motivation

MoRA-World renders synchronized head and wrist views with a video model while a separate physics engine advances explicit 3D state, and the abstract gives no mechanism that ties the two to the same action-conditioned causal trajectory, so multi-step closed-loop rollouts can silently drift apart. The same structural gap recurs across the lineage: HAMSTER predicts a coarse 2D path that guides a low-level 3D-aware policy, but its intermediate action representation is never checked against the scene state that the action is supposed to produce. Because both branches condition on an action representation without ever requiring the rendered observation and the explicit state to be re-derivable from one another under that same action sequence, consistency is left to generation quality rather than enforced.

## Key Insight

Binding the shared cross-embodiment action sequence as the common conditioning variable of both the video rollout and the physics rollout turns action-conditioned consistency into a checkable invariant: re-rendering the physics state under the identical action sequence must reproduce the generated frames, so any divergence is attributable to the neural predictor rather than to an unidentifiable mismatch between two independently conditioned models.

## Method

**What it is.** Action-Bound Consistency Critic (ABCC) is a training objective and critic for hybrid neural-physics manipulation world models. It takes a shared cross-embodiment action chunk $a_{t:t+K}$, an initial observation, MoRA-World's generated head/wrist video chunk $\hat{v}_{t:t+K}$, and the explicit 3D physics-engine state $s_{t:t+K}$ produced by replaying the same action chunk, and outputs a per-step consistency residual plus a critic score used as an auxiliary loss and a rollout rejection signal.

**Load-bearing assumption (stated explicitly).** ABCC assumes that replaying the identical shared cross-embodiment action chunk through the video model and the physics engine yields two rollouts whose residual $r_k$ is attributable solely to the neural predictor. This requires that the physics engine's action-to-state mapping and the renderer $R$ are an exact, embodiment-consistent ground truth for the same action semantics the video model conditions on. Because the shared cross-embodiment action space is a learned/abstract interface (spanning seven robot platforms plus human hands in MoRA-World) rather than a physical one, and because contact/friction parameters in the physics engine are themselves unmodeled approximations, this assumption can fail: a single physics engine cannot be the correct dynamics for all embodiments, and $r_k$ can reflect simulator-model mismatch rather than neural drift. The calibration and verification story below makes this assumption checkable rather than assumed.

**How it works.**

```pseudocode
# Inputs: initial images I_t, action chunk a_{t:t+K} in shared action space,
#         physics engine P (embodiment-conditioned, parameters calibrated per embodiment
#         and per contact regime), video model V, renderer R (fixed, differentiable where possible)
# 1. Parallel rollouts under the SAME action sequence
v_hat  = V(I_t, a_{t:t+K})                 # generated head+wrist video chunk (K steps)
s_path = P.rollout(s_t, a_{t:t+K})         # explicit 3D state trajectory, K steps
# 2. Re-render the physics state at each step
v_phys = R(s_path)                         # head+wrist renders from explicit 3D state
# 3. Action-bound multi-step consistency residual, calibration-corrected
#    Estimate the simulator's own action-to-render sensitivity on held-out real-robot data:
#    J_k = d(R o P)/d a  evaluated at (s_t, a_{t:t+K}) via finite differences (sigma=0.05)
#    Normalize so residual is in units of achievable action-induced visual change:
for k in 1..K:
    r_k_raw = d_phi(v_hat[k], v_phys[k])   # learned critic distance on synchronized views
    r_k     = r_k_raw / (||J_k||_2 + eps_J) # eps_J = 1e-6; calibration-corrected discrepancy
    # action-conditioned counterfactual: perturb ONLY the action, keep I_t fixed
a_tilde = a_{t:t+K} + eps                  # small shared-action perturbation, eps ~ N(0, sigma^2)
v_hat_tilde  = V(I_t, a_tilde)
s_path_tilde = P.rollout(s_t, a_tilde)
v_phys_tilde = R(s_path_tilde)
# 4. Consistency must be action-sensitive: residual must GROW when actions differ
L_cons   = mean_k r_k
L_causal = mean_k max(0, margin - d_phi(v_hat[k], v_phys_tilde[k]))   # push apart under perturbed action
L_multistep = sum_{k=1..K} gamma^(k-1) * r_k   # drift accumulates, calibration-corrected
# 5. Critic training (critic d_phi is trained to separate consistent vs. drifted pairs)
#    Labels gated on real-robot rollouts as well as simulator-replayed pairs:
#    consistent pairs from actual hardware (label=1), drifted pairs from perturbed actions (label=0)
L_critic = BCE(d_phi(v_hat, v_phys), label=1) + BCE(d_phi(v_hat, v_phys_tilde), label=0)
# 6. Joint objective for the video model / policy
L_total = L_video + lambda_cons * L_multistep + lambda_causal * L_causal + lambda_critic * L_critic
# 7. Closed-loop gating: at rollout time, if r_k > tau for any k, reject chunk and re-roll
#    tau is set as the 95th percentile of r_k on held-out consistent rollouts,
#    and reported relative to the irreducible residual floor estimated from ground-truth replays
```

Hyperparameters set inline: chunk length $K=8$, discount $\gamma=0.9$, perturbation $\sigma=0.05$ in normalized shared-action units, margin $m=0.1$, rejection threshold $\tau$ set as the 95th percentile of $r_k$ on held-out consistent rollouts, weights $\lambda_{cons}=1.0$, $\lambda_{causal}=0.5$, $\lambda_{critic}=0.2$. The critic $d_\phi$ is a small convolutional network over synchronized head/wrist frames with a shared action embedding concatenated at each step; it is trained jointly with the video model but frozen during the closed-loop rejection check. The physics engine $P$ is embodiment-conditioned with parameters calibrated per embodiment and per contact regime; the sensitivity Jacobian $J_k$ is estimated on a held-out real-robot calibration set (512 action-render pairs) and used to normalize $r_k$ into units of achievable action-induced visual change. The irreducible residual floor is estimated by replaying known ground-truth action sequences through $P$ and comparing $R(s_path)$ to real robot observations; ABCC residuals are reported relative to this floor.

**Why this design.** We chose to replay the *identical* action chunk through both the video model and the physics engine rather than comparing independent rollouts, because only a shared conditioning variable makes the residual attributable to the neural predictor; the cost is that we must keep the physics engine in the training loop, which is slower than video-only training. We chose a learned critic distance $d_\phi$ over pixel MSE because pixel MSE is dominated by texture and lighting rather than action-relevant state, accepting the cost that the critic can itself be gamed and therefore must be trained contrastively with perturbed-action negatives. We chose a multi-step discounted residual over a single-step residual because drift is cumulative in autoregressive rollouts, accepting the cost that gradients must flow through $K$ steps and are noisier. We chose a counterfactual action-perturbation term rather than a pure consistency term because a model that ignores actions entirely would trivially minimize consistency; the cost is an extra forward pass per chunk. We chose to normalize $r_k$ by the simulator's own action-to-render sensitivity $J_k$ and to gate critic labels on real-robot rollouts because the shared cross-embodiment action space is abstract, not physical, so raw residuals can reflect simulator-model mismatch rather than neural drift; the cost is a held-out real-robot calibration set and a per-embodiment calibration pass. Crucially, a domain expert would not describe this as a variant of standard video-model distillation or of HAMSTER's hierarchical VLA: HAMSTER never compares its intermediate 2D path against a resulting scene state, and MoRA-World's physics engine is used for scene updates, not as a consistency target replayed under the same action sequence. The mechanism is an action-conditioned identifiability check between two generative surfaces, not a composition of an existing video loss with an existing physics simulator.

**Why it measures what we claim.** The quantity $r_k = d_\phi(\hat{v}_k, R(s_k)) / (\|J_k\|_2 + \epsilon_J)$ measures *action-conditioned causal consistency* between the neural video prediction and the explicit 3D state because the assumption that both were conditioned on the identical shared-action chunk makes any residual attributable to the video model's failure to respect action dynamics rather than to divergent conditioning, and the sensitivity normalization expresses the residual in units of achievable action-induced visual change; this assumption fails when the physics engine's own action mapping differs from the shared action space (e.g., unmodeled contact or embodiment-specific calibration), in which case $r_k$ reflects simulator-model mismatch rather than neural drift. The counterfactual term $\max(0, m - d_\phi(\hat{v}_k, R(\tilde{s}_k)))$ measures *action sensitivity* because the assumption that a small action perturbation changes the true state trajectory enough to be visible in the rendered views makes a large residual under perturbed actions evidence that the critic is not ignoring actions; this assumption fails when the perturbation is below the resolution of the rendered views or when contact dynamics are discontinuous, in which case the term reflects visual noise rather than causal sensitivity. The discounted multi-step sum $\sum \gamma^{k-1} r_k$ measures *cumulative rollout drift* because the assumption that per-step residuals compound approximately additively over the autoregressive horizon makes the discounted sum a proxy for end-of-horizon divergence; this assumption fails when errors partially cancel across steps, in which case the sum overstates the true drift at step $K$. The irreducible residual floor estimated from ground-truth replays bounds how much of $r_k$ can be attributed to simulator-model mismatch rather than neural drift.

## Contribution

(1) A cross-modal consistency critic and training objective (ABCC) that binds a shared cross-embodiment action chunk as the common conditioning variable between neural video rollouts and explicit 3D physics state, with a counterfactual action-perturbation term that prevents trivial consistency by action-ignoring predictors. (2) A design principle for hybrid neural-physics world models: consistency must be enforced under an identical action sequence and must be action-sensitive, so that residual divergence is identifiable as neural drift rather than conditioning mismatch. (3) A closed-loop rollout rejection rule derived from the critic residual with a threshold calibrated on held-out consistent rollouts.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | MoRA-World manipulation video and rendered rollouts | Matches hybrid neural-physics world model setting |
| Dataset (calibration) | 512 held-out real-robot action-render pairs | Estimates sensitivity Jacobian and residual floor |
| Primary metric | Closed-loop task success rate | Directly measures whether critic improves rollouts |
| Secondary metric | Calibration-corrected residual $r_k$ relative to ground-truth replay floor | Separates neural drift from simulator-model mismatch |
| Baseline | Video-only world model | Tests whether physics consistency target is necessary |
| Baseline | Pixel-MSE consistency | Tests whether learned action-sensitive critic is necessary |
| Baseline | Unfiltered MoRA-World rollouts | Tests whether rejection gating adds value |
| Baseline | Standard cycle-consistency / feature-matching loss on same paired rollouts | Tests whether action-bound counterfactual term is the distinguishing ingredient |
| Ablation-of-ours | ABCC without counterfactual action term | Tests whether action sensitivity is essential |
| Ablation-of-ours | ABCC without sensitivity normalization ($r_k$ raw) | Tests whether calibration correction matters |
| Ablation-of-ours | ABCC with critic labels from simulator only (no real-robot gating) | Tests whether real-robot label gating prevents simulator-artifact imitation |

### Why this setup validates the claim

The central claim is that an action-bound consistency critic between the neural video predictor and the replayed physics state improves manipulation rollouts by detecting and rejecting action-inconsistent predictions. The video-only baseline isolates the contribution of the physics consistency target: if ABCC only helps because it adds any auxiliary loss, this baseline should show similar gains. The pixel-MSE baseline isolates the learned, action-sensitive critic: if pixel error is sufficient, the contrastive action-perturbation machinery is unnecessary. The unfiltered rollout baseline isolates the closed-loop rejection signal from the training objective. The cycle-consistency / feature-matching baseline isolates the action-bound counterfactual term: if a standard paired-rollout loss matches ABCC, the action-sensitivity claim is not the distinguishing ingredient. The ablation removing the counterfactual term tests whether action sensitivity is essential; the ablation removing sensitivity normalization tests whether the calibration correction is load-bearing; the ablation removing real-robot label gating tests whether the critic can be minimized by imitating simulator artifacts. The calibration dataset and residual-floor metric directly test the load-bearing assumption: if ABCC residuals sit near the ground-truth replay floor, the residual is attributable to neural drift rather than simulator-model mismatch. Closed-loop task success rate is the right primary metric because the claim is about policy-relevant rollout quality, not about reducing a proxy residual; a method that lowers consistency error without improving success would not validate the mechanism.

### Expected outcome and causal chain

**vs. Video-only world model** — On a case where the video model drifts after several autoregressive steps, the video-only baseline produces plausible but action-inconsistent future frames because it has no explicit 3D state target to anchor the rollout. Our method instead replays the same action chunk through the physics engine and penalizes the discounted multi-step residual, so the video model is pushed to respect action dynamics across the horizon. We expect a noticeable success-rate gap on long-horizon or contact-rich tasks where drift accumulates, with near-parity on short, visually simple tasks.

**vs. Pixel-MSE consistency** — On a case where texture or lighting changes dominate the rendered difference, the pixel-MSE baseline produces high residuals that are not action-relevant because pixel error conflates appearance with dynamics. Our method instead uses a learned critic trained with perturbed-action negatives, so the residual is sensitive to action-conditioned state divergence rather than texture. We expect the gap to concentrate on scenes with visual distractors or viewpoint changes, where pixel-MSE gating rejects good chunks or accepts drifted ones, while both methods behave similarly on clean, static scenes.

**vs. Unfiltered MoRA-World rollouts** — On a case where the video model generates a locally plausible chunk that violates the physics state, the unfiltered baseline produces a policy action on a drifted observation because it never rejects the chunk. Our method instead computes the per-step residual and re-rolls when it exceeds the held-out threshold, so the policy acts on more consistent observations. We expect a moderate success-rate gain driven by fewer catastrophic rollout failures, with the largest effect on tasks where a single bad chunk compounds into task failure.

**vs. Standard cycle-consistency / feature-matching loss on same paired rollouts** — On a case where the video model ignores the action and predicts a mean future, a standard paired-rollout loss can be minimized because both branches agree on an action-insensitive prediction. Our method instead pushes the residual apart under perturbed actions, so the critic cannot be minimized by ignoring the action. We expect the standard loss to show weaker rejection of action-insensitive chunks and a smaller success gain, especially on tasks where the correct action changes the scene in a visually subtle way.

**vs. ABCC without counterfactual action term** — On a case where the video model ignores the action and predicts a mean future, the ablation produces a low consistency residual because both branches can agree on an action-insensitive prediction. Our method instead pushes the residual apart under perturbed actions, so the critic cannot be minimized by ignoring the action. We expect the ablation to show weaker rejection of action-insensitive chunks and a smaller success gain, especially on tasks where the correct action changes the scene in a visually subtle way.

**vs. ABCC without sensitivity normalization** — On a case where the physics engine's action-to-render sensitivity varies across embodiments or contact regimes, the unnormalized ablation produces residuals dominated by simulator-model mismatch rather than neural drift. Our method instead divides $r_k$ by $\|J_k\|_2$, expressing residual magnitude in units of achievable action-induced visual change. We expect the unnormalized ablation to show higher residual variance across embodiments and weaker correlation between residual and actual rollout failure, with the gap largest on contact-rich tasks and cross-embodiment transfer.

**vs. ABCC with simulator-only critic labels** — On a case where the physics engine has wrong contact dynamics, the simulator-only ablation rewards the critic for matching simulator artifacts rather than real dynamics. Our method instead gates critic labels on real-robot rollouts, so the critic cannot be minimized by imitating simulator artifacts. We expect the simulator-only ablation to show lower residual on simulator-replayed pairs but worse closed-loop success on real hardware, with the gap largest on contact-rich tasks.

### What would falsify this idea

If ABCC's success-rate gain is uniform across short and long horizons, clean and visually distracting scenes, and contact-rich and free-space tasks, rather than concentrated where action-conditioned drift and simulator-model mismatch are predicted to occur, then the mechanism is not doing what we claim. If the ablation without the counterfactual term matches ABCC, the action-sensitivity claim is falsified; if ABCC residuals sit at the ground-truth replay floor rather than above it, the attribution to neural drift is falsified; if the simulator-only label ablation matches ABCC on real hardware, the real-robot gating claim is falsified.

## References

1. MoRA-World: A World Robots Can Practice In
