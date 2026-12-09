# Progress-Weighted Ordered State-Change Prediction for Oracle-Free Auxiliary Supervision

## Motivation

Auxiliary prediction methods for foundation-model RL agents, such as OSCP (arxiv:2612.13675), construct their auxiliary target space exclusively from successful rollouts, so in any policy-update iteration where the success oracle returns no positive trajectories the auxiliary loss is undefined and the agent receives no multi-step state-evolution supervision — precisely the early-training and hard-task regime where such supervision is most needed. The same dependency recurs across the auxiliary-signal branch: CRA (venue:neurips:2025:6d1ce840074f) also requires an external reward/success oracle to certify that its shaped reward encodes useful knowledge. The structural root cause is that auxiliary-signal validity is validated by an external oracle rather than by an intrinsic property of the trajectory, so the auxiliary predictor inherits the oracle's sparsity.

## Key Insight

The temporal ordering of state changes along a rollout is itself a valid supervision signal independent of task success, because a monotone learned progress/advantage signal provides the ordering that the success oracle previously supplied, making the auxiliary target space non-empty for every rollout the policy collects.

## Method

**What it is.** We introduce PROSPER (Progress-Weighted Ordered State-Change Prediction), an auxiliary prediction objective for RL of foundation-model agents that replaces OSCP's success-conditioned target construction with an oracle-free, progress-weighted one. Inputs: the current policy's rollout batch (including failed and partial trajectories), a learned scalar progress head $p_\phi$ attached to the shared policy model, and the per-step textual observations. Outputs: an auxiliary cross-entropy loss $\mathcal{L}_{\text{aux}}$ that is always defined (non-empty target set) and is optimized jointly with the RL objective.

**Progress head architecture.** $p_\phi$ is a 2-layer MLP (hidden size 256, GeLU activation) that takes the shared policy model's final hidden state $h_t$ at step $t$ as input and outputs a scalar via a sigmoid, so $p_t \in [0,1]$. It adds 65,793 parameters to the shared policy model.

**How it works.**

```pseudocode
# Phase 1: rollout collection (standard RL loop)
rollouts = policy.rollout(env, n_steps=N)         # includes failures
for each trajectory tau in rollouts:
    for each step t in tau:
        s_t = extract_state_change(o_t, o_{t-1})   # textual delta
        p_t = progress_head(h_t)                   # scalar in [0,1]
    # Phase 2: progress-weighted ordering
    w_t = softmax_t( beta * p_t )                  # beta = 2.0 temperature
    order_tau = argsort(p_t descending)            # learned ordering
    for each step t with w_t > tau_w (tau_w = 0.05):
        target_t = [s_{order_tau[0]}, ..., s_{order_tau[k]}]  # k = 3
        query_t  = (history_{<=t}, prediction_instruction)
        loss_t   = CE(policy(query_t), target_t)
    L_aux += sum_t w_t * loss_t
L_total = L_RL + lambda_aux * L_aux                # lambda_aux = 0.1
update(policy, progress_head) with grad(L_total)
```

**Progress-head training target.** The progress head $p_\phi$ is trained by regression to the bootstrapped return $R_t = \sum_{t'=t}^{T} \gamma^{t'-t} r_{t'}$ (with $\gamma=0.99$), using mean-squared error $\mathcal{L}_{\text{prog}} = \frac{1}{N}\sum_t (p_t - \hat{R}_t)^2$ where $\hat{R}_t$ is the return normalized to $[0,1]$ by the running maximum return in the batch. This loss is added to $\mathcal{L}_{\text{total}}$ with weight $\lambda_{\text{prog}} = 0.05$. The head is updated jointly with the policy, so it is never independent of the RL objective.

**Why this design.** We chose a learned progress head over the success oracle because the oracle is structurally sparse in early iterations, accepting the cost that the progress head may be miscalibrated initially and must be trained from the same RL advantage signal (we use the bootstrapped return as its regression target, so it is never independent of the RL objective). We chose softmax weighting over hard thresholding on $p_t$ because hard thresholds reintroduce a sparsity failure mode when all $p_t$ are near zero, accepting the cost that low-weight steps still contribute a small gradient that could add noise. We chose ordering by $p_t$ rather than by raw temporal index because the original temporal order is always available but carries no information about which state changes are task-relevant; ordering by progress makes the target reflect the policy's own estimate of what mattered, accepting the cost that if $p_\phi$ is wrong the target ordering is wrong. This is not a variant of OSCP: OSCP's target set is empty without successes, whereas PROSPER's target set is always non-empty, and this difference is structural, not a hyperparameter change. It is also not a variant of Process Reward Models (Lightman 2023), which learn step-level correctness labels from an oracle; PROSPER learns an ordering, not a correctness label, and requires no oracle.

**Why it measures what we claim.** The progress weight $w_t = \text{softmax}(\beta p_t)$ measures task-relevant step importance because the assumption that the bootstrapped return is a monotone proxy for progress along a trajectory holds when the reward is dense enough that return differences reflect state-change relevance; this assumption fails when rewards are extremely sparse and the return is constant across a trajectory, in which case $w_t$ reflects only the progress head's prior and the auxiliary target collapses to uniform weighting. The ordering $\text{argsort}(p_t)$ measures the learned causal order of state changes because the assumption that higher progress implies later-in-task state changes holds when the policy is near-monotone in task completion; this assumption fails when the policy revisits states (non-monotone progress), in which case the ordering reflects the progress head's noise rather than task structure. The joint loss $\mathcal{L}_{\text{RL}} + \lambda_{\text{aux}}\mathcal{L}_{\text{aux}}$ measures oracle-free auxiliary supervision because the assumption that $\mathcal{L}_{\text{aux}}$ is always defined follows directly from the softmax weights being positive for every rollout; this assumption fails only when $\beta \to 0$ (uniform weights), in which case $\mathcal{L}_{\text{aux}}$ reduces to a standard next-state prediction baseline.

## Contribution

["PROSPER, an oracle-free auxiliary prediction objective that replaces OSCP's success-conditioned target construction with progress-weighted ordered state-change prediction, guaranteeing a non-empty auxiliary target set for every rollout batch.", 'A design principle showing that a learned progress head trained from bootstrapped returns can supply the ordering that the success oracle previously supplied, decoupling auxiliary-signal validity from oracle sparsity.', "An empirical demonstration (to be run) that PROSPER maintains auxiliary supervision in iterations where OSCP's target set is empty, with ablation over the progress-weighting temperature and ordering source."]

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Two long-horizon foundation-model agent tasks with sparse rewards (e.g., ALFWorld and WebShop) | Stresses failed-rollout and progress-ordering regimes |
| Primary metric | Success rate on held-out task instances | Directly reflects policy learning from auxiliary supervision |
| Baseline | OSCP (success-conditioned ordered prediction) | Tests whether oracle-free targets beat success-gated targets |
| Baseline | Next-state reconstruction auxiliary loss | Tests whether ordering/weighting adds value over plain prediction |
| Baseline | No auxiliary task (RL only) | Tests whether any auxiliary supervision helps at all |
| Ablation-of-ours | PROSPER with uniform weights (β→0) | Isolates contribution of progress weighting |
| Ablation-of-ours | PROSPER with random monotone surrogate for $p_t$ | Tests whether ordering, not mere non-emptiness, drives gain |
| Diagnostic | Rank correlation between $p_\phi$ and ground-truth task progress on a diagnostic task with known progress labels | Measures calibration of the progress head |

### Why this setup validates the claim

The central claim is that PROSPER's oracle-free, progress-weighted target construction produces useful auxiliary supervision where OSCP's success-conditioned construction yields empty targets. The dataset choice is what makes this falsifiable: on long-horizon sparse-reward tasks, early rollouts are overwhelmingly failures, so OSCP's target set is empty exactly when supervision is most needed. The OSCP baseline directly tests the structural claim (non-empty targets vs. empty targets), the next-state reconstruction baseline tests whether ordering and weighting add anything beyond plain prediction, and the RL-only baseline establishes whether auxiliary supervision helps at all. The uniform-weight ablation isolates the progress-weighting mechanism from the mere presence of a non-empty target set. The random-monotone-surrogate ablation tests whether the specific ordering from $p_\phi$ matters or whether any monotone ordering suffices. The calibration diagnostic measures whether $p_\phi$ actually tracks task progress, which is the load-bearing assumption. Success rate on held-out instances is the right metric because the claimed effect is improved action learning, not better auxiliary loss values; a gain that shows up only in auxiliary loss but not in success rate would not validate the claim. We pre-register the early-training iteration window (first 10k steps) where the empty-target claim is testable, and fix a compute budget of 24 GPU-hours per run.

### Expected outcome and causal chain

**vs. OSCP** — On an early-training case where every rollout in the batch fails, OSCP's success-conditioned extraction yields an empty target set, so its auxiliary loss contributes nothing and the policy learns only from sparse RL reward. Our method instead assigns softmax weights over the progress head's estimates, producing a non-empty weighted target set on the same failed rollouts, so the policy receives multi-step state-evolution supervision from the very first iterations. We expect a visible gap in early learning-curve slope (first 10k steps) and a larger final success rate on the sparse-reward subset, with parity on dense-reward tasks where OSCP already has successes.

**vs. Next-state reconstruction** — On a case where the next textual observation is largely redundant with the current one (small state deltas mid-trajectory), the reconstruction baseline spends capacity predicting trivial deltas and provides little signal about which changes mattered. Our method instead orders and weights state changes by estimated progress, so supervision concentrates on task-relevant transitions. We expect a noticeable gap on tasks with long low-delta segments and near-parity on short tasks with large per-step changes.

**vs. No auxiliary task (RL only)** — On a case where sparse rewards give a near-constant return across a trajectory, the RL-only baseline has no gradient signal distinguishing good from bad intermediate steps and learns slowly or stalls. Our method instead supplies an auxiliary cross-entropy gradient through the shared policy model at every weighted step, shaping the representation even when reward is uninformative. We expect faster early success-rate growth and a higher plateau, with the gap largest on the sparsest tasks.

**vs. PROSPER with uniform weights (β→0)** — This ablation removes the progress weighting but keeps the non-empty target set. If PROSPER's gain over this ablation is negligible, then the progress weighting is not doing the claimed work and the central claim is wrong. We expect PROSPER to outperform uniform weights on tasks where the progress head is well-calibrated (rank correlation > 0.5), and to match uniform weights when calibration is poor.

**vs. PROSPER with random monotone surrogate for $p_t$** — This ablation replaces $p_\phi$ with a random monotone function of step index, preserving the non-empty target set and the softmax weighting but destroying the learned ordering. If PROSPER's gain over this ablation is negligible, then the specific ordering from $p_\phi$ is not driving the gain, and the mechanism claim must be revised. We expect PROSPER to outperform the random surrogate on tasks where the progress head is well-calibrated.

**Calibration diagnostic** — On a diagnostic task with known progress labels, we measure Spearman's rank correlation between $p_\phi$ and ground-truth task progress. We expect correlation to be positive (>0.3) after 5k steps and to increase over training. If correlation is near zero, the auxiliary loss may still help through non-emptiness alone, but the mechanism claim about progress weighting would be unsupported.

### What would falsify this idea

If PROSPER's gain over OSCP is uniform across sparse- and dense-reward subsets rather than concentrated where OSCP's target set is empty, or if the uniform-weight ablation or the random-monotone-surrogate ablation matches PROSPER's performance, then the progress-weighting mechanism is not doing the claimed work and the central claim is wrong.

## References

1. OSCP: Ordered State-Change Prediction for Reinforcement Learning of Agents
