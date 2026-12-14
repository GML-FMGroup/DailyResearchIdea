# Policy-Invariant World-Model Supervision via Counterfactual Action-Outcome Pairs

## Motivation

Across the world-model-for-language-agent literature, world-model targets are defined relative to the agent's own action distribution: Web Agents with World Models (E1) trains next-observation prediction on trajectories collected by the agent's own exploration, WALL-E (E3) extracts symbolic dynamics from the agent's exploration trajectories, and CoWISE (E4) goes further by letting the current agent's task outcome select which predictions the world model expresses. This shared structural property means the learned world model is only ever supervised on the state-action pairs the current policy visits, so its accuracy on counterfactual actions and under policy shift is never established, and CoWISE's outcome-selected objective actively intensifies the coupling by discarding predictions that do not help the present agent. The field therefore lacks a world-model objective whose supervision is decoupled from whichever policy is currently being trained, which is exactly the condition needed if world models are to serve as reusable environment knowledge rather than policy-specific heuristics.

## Key Insight

A world model is identifiable as environment dynamics, rather than as a policy-conditioned predictor, exactly when its supervision distribution is a policy-independent mixture over state-action pairs and its output is constrained to be an invariant function of the state-action pair, so that any residual policy dependence is observable as a consistency violation rather than silently absorbed into the prediction.

## Method

## PIWM: Policy-Invariant World-Model training

**(A) What it is.** PIWM is a joint-training objective for a shared-backbone LLM agent and world-model head (as in CoWISE) in which the world-model head receives two auxiliary signals alongside the task-outcome signal: (i) counterfactual action-outcome supervision drawn from a *behavior-agnostic* mixture of action samplers that is independent of the current agent policy, and (ii) a policy-invariance consistency loss that forces the same predicted outcome for the same (state, action) pair regardless of which policy produced the action. Inputs: environment interaction traces, an action sampler mixture. Outputs: a world-model head whose predictions are accurate on held-out and shifted policies, plus the jointly trained agent.

**Load-bearing assumption (stated explicitly).** The invariance term is only informative if the world-model head is given a policy-identity signal that it could in principle use, so that invariance is a constraint on a function that has access to the producing policy rather than a tautology on identical inputs. Concretely: the world-model head is conditioned on a producing-policy embedding `z_pi` (a 64-dim vector produced by a 2-layer MLP over the producing-policy identifier: `agent`, `uniform`, `infogain`, `pi_old_k`), and `L_inv` penalizes the dependence of the predicted outcome on `z_pi` for the same `(s, a)`. If `z_pi` were omitted, `g_phi(s, a)` would be a deterministic function of identical inputs and `||g_phi(s,a) - g_phi(s,a)||^2` would be identically zero with zero gradient; the policy-conditioned form is what makes the term non-vacuous and the `PIWM without L_inv` ablation meaningful.

**(B) How it works.**

```pseudocode
# Shared backbone f_theta; world-model head g_phi(s, a, z_pi); agent policy pi_theta
# Every environment step produces (s_t, a_t, s_{t+1}, pi_id)
# z_pi = MLP_psi(one_hot(pi_id)) in R^64, pi_id in {agent, uniform, infogain, pi_old_1..K}

for each training iteration:
    # 1. Rollout collection under the CURRENT agent policy (unchanged from CoWISE)
    trace_agent = rollout(pi_theta, env)          # agent-selected actions, pi_id="agent"

    # 2. Counterfactual supervision: sample actions from a policy-INDEPENDENT mixture
    #    q(a | s) = 0.5 * Uniform(valid_actions(s)) + 0.5 * InfoGain(a | s)
    #    InfoGain ranks actions by entropy reduction of the world-model predictive
    #    distribution over s_{t+1}, computed from a FROZEN policy-agnostic ensemble
    #    of 5 world-model heads trained only on uniformly sampled transitions
    #    (no gradient through the sampler). Diagnostic: Spearman correlation between
    #    q(.|s) and pi_theta(.|s) over 512 sampled states must be < 0.3; if >= 0.3,
    #    the InfoGain weight is reduced from 0.5 to 0.25 and the diagnostic is logged.
    for (s_t) in trace_agent.states:
        a_cf ~ q(. | s_t)                          # NOT from pi_theta
        s_next_cf = env.step(s_t, a_cf)            # real environment outcome
        add_to_buffer (s_t, a_cf, s_next_cf, pi_id=sampler_id, source="counterfactual")

    # 3. Policy-invariance pairs: for the SAME (s, a) pair, obtain the outcome
    #    under two different action-producing policies (agent vs. counterfactual
    #    sampler vs. a frozen earlier checkpoint pi_old)
    for (s, a) in matched_pairs(buffer):
        # matched by exact (s, a) hash, tolerance 1e-6 on abstracted state string;
        # each pair carries two distinct pi_id values (z_pi_1 != z_pi_2)
        y_1 = g_phi(s, a, z_pi_1)                  # prediction conditioned on policy 1
        y_2 = g_phi(s, a, z_pi_2)                  # prediction conditioned on policy 2
        L_inv += || y_1 - y_2 ||^2                 # must be ~0; non-zero gradient w.r.t. z_pi

    # 4. Losses
    L_wm_cf  = CE( g_phi(s, a_cf, z_pi_cf),  abstract(s_next_cf) )   # counterfactual supervision
    L_wm_ag  = CE( g_phi(s, a_ag, z_pi_ag),  abstract(s_next_ag) )   # standard agent supervision
    L_task   = task_loss(pi_theta, trace_agent)                     # unchanged CoWISE task loss
    L_inv    = consistency_loss(g_phi, matched_pairs)               # policy-invariance

    L_total = L_task + lambda_cf * L_wm_cf + lambda_ag * L_wm_ag + lambda_inv * L_inv
    update(theta, phi, psi) with L_total

# Evaluation (decoupled from task success):
#   - held-out policy accuracy: predict s_{t+1} for actions from a policy
#     never seen in training
#   - shifted-policy accuracy: policy trained on a different task distribution
#   - counterfactual accuracy: actions the current agent never takes
```

Hyperparameters: `lambda_cf = 1.0`, `lambda_ag = 1.0`, `lambda_inv = 0.5`; counterfactual sampler mixture weight `0.5` uniform / `0.5` information-gain; buffer size `N = 10k` state-action pairs; consistency pairs matched by exact `(s, a)` hash with a tolerance of `1e-6` on the abstracted state string; policy-embedding dimension `64`; frozen policy-agnostic ensemble size `5`; sampler-policy correlation diagnostic computed over `512` sampled states with threshold `0.3`.

**(C) Why this design.** We chose a *policy-independent action-sampler mixture* over simply increasing the volume of agent-policy rollouts because the failure mode is distributional, not volumetric: more on-policy data cannot make the world model accurate on actions the policy never selects, so we accept the cost of extra environment interactions (roughly 2x steps per iteration) to cover the counterfactual support. We chose a *policy-conditioned consistency loss* over a learned disentanglement or independence head because the state-action pair is the sufficient statistic for the transition, so invariance is a property of the function `g_phi` once it is given a policy-identity input that it could otherwise exploit; conditioning on `z_pi` makes the constraint falsifiable, whereas an unconditional head would make the loss identically zero. The cost is that exact matching yields fewer pairs than approximate matching would. We chose to *retain the CoWISE task-outcome signal* alongside the new terms rather than replace it because outcome selection is what makes the world model useful to the agent, and dropping it would trade identifiability for task performance; the cost is that the two objectives can conflict, which `lambda_inv` mediates. A domain expert would not describe PIWM as a variant of CoWISE: CoWISE's world-model target is selected by the current agent's task outcome, whereas PIWM's supervision distribution is defined independently of the current policy and its invariance is enforced on a policy-conditioned head over identical `(s, a)` inputs.

**(D) Why it measures what we claim.** The counterfactual supervision loss `L_wm_cf` measures *policy-independence of the world-model supervision distribution* because the sampler `q(a|s)` is defined without reference to `pi_theta`, so the loss gradient cannot be shaped by which actions the agent prefers; this assumption fails when the information-gain term is computed from a world model that is itself policy-coupled, in which case `L_wm_cf` reflects the sampler's own bias rather than environment dynamics. The consistency loss `L_inv` measures *policy invariance of the world model's output* because identical `(s, a)` inputs with different policy embeddings `z_pi` must map to identical predictions; this assumption fails when state abstraction merges distinct underlying states (e.g., two HTML pages with the same visible text but different hidden form state), in which case `L_inv` reflects abstraction coarseness rather than genuine policy invariance. Held-out and shifted-policy prediction accuracy measures *identifiability under policy shift* because the evaluation actions are drawn from policies never used in training; this assumption fails when the shifted policy's action distribution overlaps heavily with the counterfactual sampler's support, in which case the metric reflects support overlap rather than generalization.

## Contribution

(1) PIWM, a policy-invariant world-model training objective that augments CoWISE-style joint training with a policy-independent counterfactual action-sampler mixture and an exact-input consistency loss, decoupling world-model supervision from the current agent's action distribution. (2) A design principle: world-model identifiability under policy shift is governed by the supervision distribution's independence from the policy and by output invariance on identical state-action pairs, not by the volume of on-policy data. (3) An evaluation protocol that measures world-model prediction accuracy under held-out and shifted policies and on counterfactual actions the current agent never takes, rather than only task success under the jointly trained agent.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | WebArena + Mind2Web | Long-horizon web transitions with irreversible actions |
| Dataset | Synthetic gridworld with known transition probabilities | Ground-truth dynamics for controlled policy-shift invariance test |
| Primary metric | Held-out-policy next-state accuracy | Directly tests policy-independent world-model identifiability |
| Secondary metric | Shifted-policy next-state accuracy | Tests generalization to unseen action-producing policies |
| Secondary metric | Counterfactual-action accuracy | Tests predictions on actions the agent never selects |
| Diagnostic | Spearman correlation between sampler q(a|s) and pi_theta(a|s) | Verifies sampler is policy-independent (threshold < 0.3) |
| Baseline | CoWISE | Outcome-selected world model trained on agent-policy data |
| Baseline | WMA web agent | Transition-focused abstraction without policy-independent sampling |
| Baseline | WALL-E | Neurosymbolic alignment without counterfactual action coverage |
| Ablation-of-ours | PIWM without L_inv | Isolates whether policy-conditioned invariance loss adds anything |
| Ablation-of-ours | PIWM without L_wm_cf | Isolates whether counterfactual supervision adds anything |

### Why this setup validates the claim

The central claim is that world-model supervision must be defined independently of the current agent policy, and that this independence, not volume of on-policy data, is what buys accuracy under policy shift. CoWISE tests the sub-claim that outcome-selected supervision is insufficient when the evaluation policy differs from the training policy, because its world-model target is chosen by the current agent's task outcome and therefore concentrates on the actions that agent already prefers. WMA tests whether observation abstraction alone, without policy-independent action coverage, can recover transitions on actions the agent never selects. WALL-E tests whether symbolic alignment of dynamics, without counterfactual action supervision, generalizes to unseen action-producing policies. The synthetic gridworld with known transition probabilities provides a controlled policy-shift setting where the world model's accuracy can be measured against exact transition probabilities, isolating the invariance mechanism from web-specific confounds. The ablation isolates the invariance term: if removing L_inv leaves held-out-policy accuracy unchanged, the policy-conditioned consistency loss is not doing the work we claim. Held-out-policy next-state accuracy is the right primary metric because it is decoupled from task success — a world model can improve an agent's returns while remaining wrong on off-policy actions, and only a prediction metric on actions drawn from policies never used in training can detect the distributional failure the method targets.

### Expected outcome and causal chain

**vs. CoWISE** — On a case where the agent must evaluate an action it never selects, such as a refund path it learned to avoid, the baseline produces a confidently wrong next-state prediction because its world-model target is filtered by the current policy's task outcome, so the action's transition was never supervised. Our method instead samples that action from the policy-independent mixture and supervises it against the real environment outcome, so the prediction is grounded regardless of agent preference. We expect a clear gap on the off-policy action subset and near-parity on the on-policy subset the baseline already covers.

**vs. WMA web agent** — On a case where the current policy has drifted to a narrow action repertoire, such as repeatedly taking the same navigation link, the baseline produces accurate predictions for that link but poor predictions for alternative links, because its transition-focused abstraction is trained only on observations the agent actually generated. Our method instead collects counterfactual transitions from the behavior-agnostic sampler, covering the alternative links, so the abstraction is learned over a broader action support. We expect the baseline to match us on frequently visited states and to fall behind on rarely visited states and unseen policies.

**vs. WALL-E** — On a case where the environment's dynamics are stable but the evaluation policy is new, the baseline produces predictions biased toward the symbolic rules extracted from its own exploration trajectories, because its aligned world model is regulated by rules learned under one policy's behavior. Our method instead enforces identical predictions for identical (state, action) pairs across producing policies via the policy-conditioned head, so the symbolic bias cannot leak into the transition function. We expect our advantage to concentrate on shifted-policy evaluation, with both methods comparable on the original policy's distribution.

### What would falsify this idea

If held-out-policy accuracy gains vanish once the counterfactual sampler's action support overlaps the shifted policy's support — that is, if our advantage is fully explained by support overlap rather than by policy-independent supervision — the central claim is wrong. Likewise, if removing L_inv leaves shifted-policy accuracy unchanged while counterfactual supervision alone accounts for all gains, then policy-conditioned invariance is not the mechanism we claimed.

## References

1. CoWISE: Jointly Training LLM Agents and World Models to Express and Use World Information
