# Rollout-Consistent Option Kernels for Vision-Language-Action Models

## Motivation

Vision-language-action models such as CoT-VLA and OTTER predict actions or visual subgoals from a single observation or short context, and LightDecision-1 produces an option distribution in a single forward pass over a fixed multimodal state; none of these models is trained to keep its option distribution coherent after its own actions change the world state. Structurally, the option kernel is optimized per observation, so the distribution at time t is never tied to the distribution the model would assign at t+1 under the transition its own action induces, which lets closed-loop rollouts drift into self-inconsistent option sequences even when each individual prediction is locally well-calibrated. This is a cross-branch gap: the same single-step assumption appears in LightDecision-1's permutation-equivariant decision head, CoT-VLA's visual chain-of-thought goal prediction, and OTTER's text-aware feature extraction, so no ancestor enforces temporal coherence of the option distribution.

## Key Insight

Enforcing a cycle-consistency invariant on the option distribution over self-induced transitions — the kernel's prediction at t must match its own prediction at t+1 given the transition its sampled action produces — constrains the option kernel to be a fixed point of its own closed-loop dynamics, a property that single-observation option heads cannot possess because their training signal contains no transition term.

## Method

**A. What it is.** ROCK (Rollout-Consistent Option Kernel) is a training-time regularizer for open-vocabulary probabilistic VLA decision models. Inputs: a short closed-loop rollout of length K=4 collected by the model's own option sampler in the target environment, consisting of multimodal states s_t, sampled options o_t, and resulting states s_{t+1}. Outputs: an updated option kernel p_theta(o | s) that assigns temporally coherent distributions across the rollout, plus a scalar consistency loss used alongside the existing SFT/RL objective.

**Load-bearing assumption (stated explicitly).** The consistency term does NOT require p_theta(.|s_t) and p_theta(.|s_{t+1}) to be equal. It requires that the *change* in the option distribution across the self-induced transition be predicted by an explicit option-effect model q_phi(s_{t+1}|s_t,o_t): the kernel at s_t, pushed through the option-effect model, must agree with the EMA kernel at s_{t+1}. Equality is the special case where the option-effect model predicts no state change; the general objective penalizes deviation from the predicted change, so legitimate progress (e.g., 'open drawer' -> 'grasp') is not penalized. The option-effect model q_phi is a 2-layer MLP (hidden=512, GeLU) over the concatenation of a frozen visual encoder feature of s_t, a learned 64-d option embedding for o_t, and a frozen visual encoder feature of s_{t+1}; it is trained by maximum likelihood on the same self-induced rollouts (no extra data) and is frozen during the kernel update.

**B. How it works.**
```pseudocode
# Given: pretrained option kernel p_theta(o | s) with permutation-equivariant head
# Given: option-effect model q_phi(s' | s, o) (2-layer MLP, hidden=512, GeLU)
# Given: environment Env, rollout horizon K=4, consistency weight lambda=0.5
# Given: stop-gradient target kernel p_theta_bar (EMA of p_theta, decay 0.99)
# Given: noise-floor control: two independently seeded EMA targets theta_bar_1, theta_bar_2

for each training iteration:
    s_0 ~ replay_buffer
    trajectory = []
    for t in 0..K-1:
        # 1. Sample option from CURRENT kernel (no grad through sampler)
        o_t ~ p_theta(. | s_t)                      # categorical over option set
        # 2. Execute option in environment; observe next multimodal state
        s_{t+1} = Env.step(s_t, o_t)               # self-induced transition
        trajectory.append((s_t, o_t, s_{t+1}))

    # 3. Transition-conditioned consistency loss over adjacent pairs
    L_rc = 0
    for t in 0..K-2:
        p_t   = p_theta(. | s_t)                    # grad flows
        p_t1  = p_theta_bar(. | s_{t+1})            # stop-grad target
        # predicted option distribution at s_{t+1} under the option-effect model:
        # p_hat(o'|s_t) = sum_o p_t(o) * q_phi(s_{t+1}|s_t,o) * p_theta_bar(o'|s_{t+1})
        # (q_phi is a scalar weight per (s_t,o_t,s_{t+1}); the sum is over the option set)
        p_hat = transition_predict(p_t, q_phi, s_t, s_{t+1}, p_theta_bar)
        # symmetric KL between predicted and target option distributions
        L_rc += 0.5 * ( KL(p_hat || p_t1) + KL(p_t1 || p_hat) )
    L_rc = L_rc / (K-1)

    # 4. Total loss: existing decision objective + consistency
    L = L_decision + lambda * L_rc
    update theta by gradient descent on L
    update theta_bar <- 0.99 * theta_bar + 0.01 * theta

    # 5. Noise-floor control (logged, not optimized): KL between two independently
    #    seeded EMA targets at the same state, to estimate lag/noise floor
    L_noise = 0.5 * ( KL(p_theta_bar_1(.|s_{t+1}) || p_theta_bar_2(.|s_{t+1}))
                    + KL(p_theta_bar_2(.|s_{t+1}) || p_theta_bar_1(.|s_{t+1})) )
```
The key operational detail is that the target distribution at t+1 is computed by an EMA copy of the same kernel on the *actual* next state produced by the model's own sampled option, not on a re-encoded or rewritten observation, and the current-side distribution is the option-effect-predicted distribution p_hat rather than p_theta(.|s_t) itself. The KL is symmetrized so that both collapse-to-uniform and collapse-to-one-hot are penalized.

**C. Why this design.** We chose an EMA target kernel over a shared-parameter target because using the same network on both sides of the KL creates a trivial fixed point where the kernel ignores the state entirely and outputs a constant distribution; the EMA target breaks this symmetry by lagging the target, accepting the cost that the consistency signal is slightly stale and requires a warm-up period. We chose self-induced rollouts over off-policy trajectories from the replay buffer because the motivation is precisely that the model's *own* actions induce the transitions it must remain coherent across; off-policy transitions would test consistency under a different policy, accepting the cost that rollouts are more expensive and require environment access during training. We chose symmetric KL over a one-directional divergence because forward KL alone permits mode-averaging collapse while reverse KL alone permits mode-seeking collapse, accepting the cost of a slightly noisier gradient. We chose a transition-conditioned objective (option-effect model q_phi) over an invariance KL because the invariance KL penalizes exactly the legitimate progress a correct option kernel must exhibit (after 'open drawer' the next option should be 'grasp', not 'open drawer' again); the option-effect model makes the predicted change explicit so the KL measures incoherence relative to the predicted transition, accepting the cost of an extra 2-layer MLP (hidden=512) trained on the same rollouts. A domain expert would not describe ROCK as a variant of LightDecision-1's post-training recipe: LightDecision-1 trains a permutation-equivariant head on hard/soft labels and RL calibration over a *fixed* option set at a *single* state, whereas ROCK introduces a transition operator between two states and constrains the kernel to be a fixed point of that operator — a constraint that has no analogue in the LightDecision-1 objective and cannot be expressed as a reweighting of its labels.

**D. Why it measures what we claim.** The symmetric KL between the option-effect-predicted distribution p_hat(.|s_t) and the EMA target p_theta_bar(.|s_{t+1}) measures temporal coherence of the option distribution because the assumption that s_{t+1} is a sufficient statistic for the option-relevant consequences of o_t makes the two distributions comparable as predictions of the same underlying decision problem; this assumption fails when the environment is non-Markovian with respect to the multimodal state (e.g., hidden task phase not visible in the image), in which case the KL reflects irreducible state-aliasing rather than model inconsistency. The use of a self-induced transition measures self-consistency-under-own-actions because the assumption that the sampled option o_t is the sole cause of the state change makes the transition a valid intervention; this assumption fails when environment stochasticity dominates the transition, in which case the KL reflects aleatoric environment noise rather than kernel drift. The EMA target measures a stable consistency target because the assumption that theta_bar changes slowly relative to theta makes the target approximately stationary; this assumption fails early in training when theta moves fast, in which case the KL reflects transient lag rather than a genuine coherence gap. The option-effect model q_phi measures the predicted change in option distribution because the assumption that q_phi is an unbiased estimator of the transition effect (trained by maximum likelihood on the same self-induced rollouts) makes p_hat a valid prediction of the next-state distribution; this assumption fails when q_phi is under-trained or the transition is multimodal, in which case the KL reflects option-effect-model error rather than kernel incoherence. The noise-floor control (KL between two independently seeded EMA targets at the same state) measures the lag/noise floor because the assumption that the two EMA targets differ only by initialization noise makes their KL an estimate of the irreducible noise in the consistency signal; this assumption fails when the two targets have diverged structurally, in which case the control over-estimates the floor.

## Contribution

['A rollout-consistency regularizer (ROCK) that constrains an open-vocabulary option kernel to be a fixed point of its own closed-loop transition operator via symmetric KL between current and EMA-target option distributions over self-induced rollouts.', 'A design principle: temporal coherence of probabilistic option distributions is a trainable property that is orthogonal to per-step calibration, and it can be enforced without modifying the permutation-equivariant decision head or the option set.', 'A training procedure that integrates ROCK with existing SFT/RL post-training of VLA decision models while leaving inference unchanged (the EMA target and rollout collection are training-only).']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Closed-loop manipulation rollouts with hidden task phase (instrumented Robosuite/ManiSkill task with a logged hidden phase variable) | Aliased states expose temporal incoherence directly |
| Primary metric | Option-distribution drift rate over K=4 self-rollouts, reported separately on aliased vs. unambiguous subsets | Directly measures the coherence ROCK claims to enforce |
| Secondary metric | Closed-loop task success rate on CALVIN and SimplerEnv | Ties drift reduction to downstream performance |
| Baseline | LightDecision-1 SFT+RL (no consistency term) | Tests whether coherence is missing without ROCK |
| Baseline | Shared-parameter KL target (no EMA) | Tests whether EMA is the load-bearing design choice |
| Baseline | One-directional forward KL | Tests whether symmetrization matters for collapse |
| Baseline | Invariance KL (no option-effect model q_phi) | Tests whether transition-conditioning is load-bearing |
| Ablation-of-ours | ROCK with off-policy replay transitions | Tests whether self-induced transitions are necessary |
| Control | Noise-floor KL between two independently seeded EMA targets | Estimates lag/noise floor for drift metric |

### Why this setup validates the claim

The central claim is that a transition-operator constraint between adjacent states — absent from LightDecision-1's single-state label/RL recipe — is what makes the option kernel temporally coherent under its own actions. Each baseline isolates one sub-claim. The no-consistency baseline (LightDecision-1's own objective) tests whether coherence is genuinely missing without any transition operator, so any ROCK gain over it is attributable to the added constraint rather than to the shared probabilistic head. The shared-parameter KL baseline tests the specific EMA argument in section C: if a shared-parameter target performs comparably, the symmetry-breaking rationale is wrong and the design choice is unmotivated. The forward-KL baseline tests the symmetrization argument against mode-averaging collapse. The invariance-KL baseline tests whether the option-effect model q_phi is load-bearing: if invariance KL matches ROCK, the transition-conditioning rationale is wrong and the load-bearing assumption is not doing work. The off-policy ablation tests whether self-induced transitions are load-bearing versus any transition constraint. The noise-floor control estimates the lag/noise floor so that drift-rate differences can be interpreted against it. The primary metric — drift rate of the option distribution across the model's own K=4 rollout, reported separately on aliased and unambiguous subsets — is the right detector because it is exactly the quantity the loss penalizes, so a real coherence effect must show up there first; a method that improves task success without reducing drift would mean our mechanism story is wrong even if numbers look good. The secondary success-rate metric on CALVIN and SimplerEnv ties the self-defined drift metric to downstream task performance, so significance does not rest solely on a self-defined quantity.

### Expected outcome and causal chain

**vs. LightDecision-1 SFT+RL (no consistency term)** — On a case where the scene is visually aliased (hidden task phase, e.g. a drawer that is either pre- or post-grasp), the baseline produces near-identical option distributions across the two adjacent states because its objective only constrains each state's distribution against labels or reward, never against the next state. Our method instead pulls the option-effect-predicted distribution p_hat toward the EMA target at s_{t+1} because the symmetric KL makes the two distributions mutually predictive, so we expect a visible drift-rate reduction concentrated on aliased-state subsets with near-parity on unambiguous ones, and a corresponding success-rate gain on CALVIN and SimplerEnv.

**vs. Shared-parameter KL target (no EMA)** — On a case where the kernel could trivially satisfy consistency by emitting a constant distribution, the shared-parameter baseline collapses to that fixed point because both sides of the KL are the same network evaluated simultaneously, giving zero gradient for state-dependent output. Our method instead lags the target with the EMA copy because the target is approximately stationary relative to theta, so we expect the shared-parameter variant to show high entropy and low state-discriminability while ROCK retains option-distribution variance across states.

**vs. One-directional forward KL** — On a case where the true next-state option set is bimodal (two plausible continuations), the forward-KL baseline produces mode-averaging behavior because forward KL penalizes mass where the target is zero, pushing the kernel toward the mean of the two modes. Our method instead penalizes both collapse directions because the symmetric KL includes the reverse term, so we expect the forward-KL variant to show reduced option entropy on bimodal subsets while ROCK preserves the mode structure and lower drift.

**vs. Invariance KL (no option-effect model q_phi)** — On a case where executing an option legitimately changes the correct next option (e.g., 'open drawer' -> 'grasp'), the invariance-KL baseline penalizes the correct distribution shift because it requires p_theta(.|s_t) and p_theta_bar(.|s_{t+1}) to be equal, so it suppresses the progress signal and shows high drift on unambiguous progress states. Our method instead penalizes deviation from the option-effect-predicted change because q_phi makes the predicted transition explicit, so we expect the invariance-KL variant to show elevated drift on progress states while ROCK reduces drift on aliased states without suppressing legitimate progress.

**vs. ROCK with off-policy replay transitions** — On a case where the replay buffer contains transitions from a different policy, the off-policy ablation tests consistency under a different policy rather than the model's own actions, so its drift reduction should be smaller on self-induced rollouts. Our method instead uses self-induced transitions because the motivation is own-action coherence, so we expect ROCK to outperform the off-policy ablation on the primary drift metric and on success rate.

### What would falsify this idea

If ROCK's drift-rate gain is uniform across aliased and unambiguous state subsets rather than concentrated where the predicted state-aliasing failure mode occurs, the mechanism story is wrong and the gain is a generic regularization artifact. Likewise, if the off-policy ablation matches ROCK, then self-induced transitions are not the load-bearing ingredient and the central claim about own-action coherence is unsupported; and if the invariance-KL baseline matches ROCK, the option-effect model q_phi is not load-bearing and the transition-conditioning rationale is wrong.

## References

1. LightDecision-1: An Open-Vocabulary Probabilistic Multimodal Decision Model
