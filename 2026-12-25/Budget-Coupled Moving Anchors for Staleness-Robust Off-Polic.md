# Budget-Coupled Moving Anchors for Staleness-Robust Off-Policy RL of Language Models

## Motivation

Existing off-policy RL methods for language models stabilize stale, mismatched rollouts heuristically rather than structurally: Nesterov Policy Optimization (NPO) regularizes toward a slow-averaged-plus-lookahead anchor without ever certifying that anchor tracking preserves general-capability perplexity, and TOPR's tapered importance sampling likewise treats staleness only as a variance-control device. The root cause is that neither method couples the anchor's update rate or lookahead horizon to an explicit general-text drift budget, so staleness distributions that violate the implicit tuning assumptions can still cause task-accuracy collapse and perplexity drift.

## Key Insight

A staleness-indexed Lyapunov certificate on the f-divergence between the moving anchor and a fixed general-capability reference distribution turns the anchor update rate and lookahead horizon into Lagrange-multiplier-controlled variables, so that any admissible staleness sequence is guaranteed to keep general-text perplexity within a pre-specified budget while the task objective is maximized.

## Method

**What it is.** Budget-Coupled Moving Anchors (BCMA) is an off-policy RL algorithm for language models that takes as input a task reward stream, a fixed general-capability reference distribution $\pi_{\text{ref}}$ (a held-out general pre-training text corpus), a staleness sequence $\{\tau_t\}$ (number of policy updates between rollout generation and consumption), and a perplexity-drift budget $B_{\text{ppl}}$; it outputs a sequence of policy updates whose general-text perplexity is constrained to stay within $B_{\text{ppl}}$ of the reference while maximizing task reward.

**Load-bearing assumption (stated explicitly).** The drift certificate $\Phi_t$ is treated as a *measured* quantity, not an analytically proven invariant. We assume that the Rényi-2 divergence $D_t$ estimated on a fixed probe set of 1,000 held-out general-text sequences is a sufficient statistic for general-capability perplexity drift, and that the diagonal-Fisher quadratic term $\alpha(\theta_t-\bar\theta_t)^\top H(\theta_t-\bar\theta_t)$ plus the anchor-motion term $\beta\|\bar\theta_t-\bar\theta_{t-1}\|^2$ bound the per-step change in $D_t$ under stale rollouts. This assumption is *not* asserted as a theorem: it is verified empirically at every step by the trust-region test in step 2b, and the fraction of steps where the analytic decrease condition $\Phi_{t+1}\le(1-\gamma_t S_t)\Phi_t$ is violated is logged and reported. If the assumption fails (e.g., under task-general gradient anti-alignment or probe/deployment domain shift), $\gamma_t$ is a conservative adaptive rate rather than a certified maximal safe rate, and $\lambda_{t+1}$ reflects local curvature rather than a global shadow price.

**How it works.**

```pseudocode
Input: task reward r, reference distribution pi_ref, staleness {tau_t},
       perplexity budget B_ppl, base step size eta=1e-6, lookahead beta=0.5, EMA gamma=0.9,
       dual step rho=0.05, Rényi alpha=2, Fisher weight alpha_H=1.0, anchor-motion weight beta_m=0.1,
       probe set P = 1,000 held-out general-text sequences, backtracking factor 0.5, max backtracks 4
Initialize: anchor theta_bar_0 = theta_0, dual lambda_0 = 0, running max staleness S_0 = 0
For each training step t:
  1. Compute staleness-indexed drift certificate on probe set P:
       D_t = Rényi_2(pi_{theta_t} || pi_ref)   # estimated on P (1,000 sequences)
       S_t = max_{s<=t} tau_s                     # running max staleness
       Phi_t = D_t + alpha_H * (theta_t - theta_bar_t)^T H (theta_t - theta_bar_t)
               + beta_m * ||theta_bar_t - theta_bar_{t-1}||^2
       where H is the diagonal Fisher approximation on general text (estimated on P)
  2. Update dual variable by projected dual ascent:
       lambda_{t+1} = max(0, lambda_t + rho * (Phi_t - B_ppl))
  2b. Trust-region verification (empirical check of the load-bearing assumption):
       Compute candidate anchor rate gamma_t = clip((1 - lambda_{t+1} * S_t) / (1 + S_t), 0, 1)
       and candidate update theta_{t+1} from step 4 with (gamma_t, eta).
       Measure D_{t+1} on P and check Phi_{t+1} <= (1 - gamma_t * S_t) * Phi_t.
       If violated: backtrack gamma_t <- 0.5 * gamma_t and eta <- 0.5 * eta (up to 4 times);
       if still violated, accept the update with gamma_t = 0 and log a violation event.
       Record violation_flag_t in {0,1} and the number of backtracks.
  3. Compute budget-coupled anchor:
       theta_bar_{t+1} = (1 - gamma_t) * theta_bar_t + gamma_t * theta_t
       lookahead direction: theta_look = theta_bar_{t+1} + beta * (theta_t - theta_bar_t)
  4. Mirror-descent policy update toward coupled anchor:
       theta_{t+1} = argmin_theta  -eta * E[r * log pi_theta]
                     + KL(pi_theta || pi_{theta_look})
                     + lambda_{t+1} * Rényi_2(pi_theta || pi_ref)
  5. Log Phi_t, lambda_t, gamma_t, violation_flag_t, backtrack_count_t, and held-out perplexity on P
     for certificate audit; report violation rate = mean(violation_flag_t) over training.
```

**Why this design.** We chose a dual-variable coupling between the anchor update rate $\gamma_t$ and the staleness-indexed certificate $\Phi_t$ over NPO's fixed slow-averaging-plus-lookahead schedule because a fixed schedule cannot adapt when the staleness distribution shifts; accepting the cost that a dual variable must be tuned and can lag. We chose an f-divergence (Rényi-$\alpha$ with $\alpha=2$) rather than KL because Rényi divergence is finite even when the reference distribution has support gaps, accepting a looser bound for robustness. We chose a diagonal Fisher approximation $H$ over full Hessian because full Hessian is intractable at LLM scale, accepting approximation error in the Lyapunov term. We chose a ratio-free mirror-descent objective over importance-sampling corrections because ratio clipping introduces its own bias under extreme staleness, accepting slower per-step progress. A domain expert would not describe BCMA as a variant of NPO because NPO's anchor is a heuristic function of parameter history, whereas BCMA's anchor is the solution of a constrained optimization whose Lagrange multiplier is driven by an explicit perplexity budget and a staleness-indexed Lyapunov certificate; the anchor is a control variable, not a smoothing filter. Because the certificate is measured rather than proven, the trust-region test in step 2b makes the load-bearing assumption explicit and auditable: the reported violation rate quantifies how often the analytic decrease condition fails in practice.

**Why it measures what we claim.** The computational quantity $\Phi_t$ (the staleness-indexed Lyapunov certificate) measures the general-capability drift budget because the assumption that the f-divergence between the current policy and $\pi_{\text{ref}}$ on the 1,000-sequence probe set is a sufficient statistic for general-capability perplexity drift makes $\Phi_t$ equivalent to the budget violation; this assumption fails when the probe corpus is not representative of the deployment distribution (domain shift), in which case $\Phi_t$ reflects divergence on the probe corpus rather than true general-capability drift. The quantity $\gamma_t$ (budget-coupled anchor rate) measures the anchor's tracking speed under staleness because the assumption that the Lyapunov decrease condition $\Phi_{t+1} \leq (1 - \gamma_t S_t) \Phi_t$ holds for the chosen f-divergence makes $\gamma_t$ equivalent to the maximal safe tracking rate; this assumption fails when the reward gradient and the general-text gradient are anti-aligned (task-general conflict), in which case $\gamma_t$ reflects a conservative rate that may under-track task progress. The quantity $\lambda_{t+1}$ (dual variable) measures the shadow price of the perplexity budget because the assumption that the constrained problem is convex in the policy parameters near the anchor makes $\lambda_{t+1}$ equivalent to the marginal cost of budget violation; this assumption fails when the policy update crosses a sharp loss-landscape ridge, in which case $\lambda_{t+1}$ reflects local curvature rather than the global budget trade-off.

## Contribution

(1) BCMA, a budget-coupled moving-anchor algorithm that replaces NPO's heuristic slow-averaging-plus-lookahead anchor with a dual-variable-controlled anchor whose update rate is determined by a staleness-indexed Lyapunov certificate and an explicit general-text perplexity budget. (2) A design principle showing that staleness-to-perplexity drift can be operationalized as a constrained optimization with a Lagrange multiplier rather than a fixed smoothing schedule, enabling adaptation to arbitrary staleness distributions. (3) A certificate-audit logging protocol that records $\Phi_t$, $\lambda_t$, $\gamma_t$, and held-out perplexity at every step for post-hoc verification of budget adherence.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | Reasoning tasks under asynchronous rollouts (GSM8K, MATH) | Staleness and task-general conflict are realistic |
| Dataset | Non-reasoning domain: code generation (MBPP) and dialogue (HH-RLHF) | Tests generality beyond reasoning tasks |
| Dataset | Domain-shift probe: deliberately mismatched probe corpus (e.g., code probe for dialogue deployment) | Tests probe-to-deployment equivalence assumption |
| Primary metric | Joint task accuracy and general-text perplexity drift on 1,000-sequence probe set | Directly tests the budgeted trade-off |
| Secondary metric | Certificate violation rate: fraction of steps where $\Phi_{t+1} > (1-\gamma_t S_t)\Phi_t$ | Audits the load-bearing assumption empirically |
| Baseline | GRPO | Standard on-policy-style reference point |
| Baseline | NPO | Fixed-anchor off-policy reference |
| Baseline | TOPR | Off-policy REINFORCE reference |
| Baseline | PPO with adaptive KL coefficient to $\pi_{\text{ref}}$ (no moving anchor) | Isolates dual variable from staleness-indexed certificate |
| Ablation-of-ours | BCMA with fixed anchor schedule | Removes dual-variable coupling |
| Ablation-of-ours | BCMA without trust-region verification (step 2b disabled) | Measures effect of empirical certificate check |
| Ablation-of-ours | BCMA with KL instead of Rényi-2 divergence | Tests f-divergence choice |
| Ablation-of-ours | BCMA with full-batch probe (all held-out) vs. 1,000-sequence subsample | Tests estimator variance |

### Why this setup validates the claim

The design tests whether coupling the anchor update rate to a staleness-indexed drift certificate and a perplexity budget improves the task-accuracy versus general-capability trade-off under asynchronous, stale rollouts. GRPO provides the standard reference point that lacks explicit drift control; NPO tests whether our claimed improvement over a fixed slow-averaging-plus-lookahead anchor is real; TOPR tests whether our gains are merely from using an off-policy REINFORCE-style objective. The PPO-with-adaptive-KL baseline isolates the dual variable from the staleness-indexed certificate: if BCMA's advantage disappears against this baseline, the certificate rather than the dual variable is not the source of the gain. The fixed-anchor ablation isolates the contribution of the dual-variable coupling: if BCMA's advantage disappears when the anchor schedule is fixed, the central mechanism is unsupported. The trust-region-disabled ablation measures whether the empirical verification step is necessary for the claimed budget adherence. The non-reasoning domains (code, dialogue) test whether the mechanism generalizes beyond reasoning tasks. The domain-shift probe tests whether the certificate still bounds deployment perplexity when the probe corpus is mismatched. Joint task accuracy and general-text perplexity drift is the right primary metric because the claim is explicitly a constrained trade-off, not raw task performance; a method that raises accuracy while drifting outside the budget has not validated the claim. The certificate violation rate directly audits the load-bearing assumption: a high violation rate would show that $\gamma_t$ is a heuristic scalar rather than a certified safe rate.

### Expected outcome and causal chain

**vs. GRPO** — On a case where rollouts are generated several policy updates before consumption, GRPO produces a task-accuracy collapse or large general-text perplexity drift because it has no explicit staleness-indexed drift certificate or budget-coupled anchor. Our method instead computes $\Phi_t$, raises $\lambda_{t+1}$ when the certificate approaches the budget, and slows anchor tracking through $\gamma_t$, so we expect GRPO to show a clear accuracy-perplexity trade-off failure under high staleness while BCMA stays near the budget with smaller task-accuracy loss.

**vs. NPO** — On a case where the staleness distribution shifts mid-training, NPO produces either unnecessary conservatism or budget overshoot because its slow-averaging-plus-lookahead anchor follows a fixed schedule rather than responding to the current certificate. Our method instead adapts $\gamma_t$ through the dual variable driven by $\Phi_t - B_{\text{ppl}}$, so we expect BCMA to track the budget more tightly and retain more task accuracy specifically on the shifted-staleness subset, with parity on stable-staleness subsets.

**vs. TOPR** — On a case where positive and negative examples are both present under off-policy staleness, TOPR produces unstable or budget-violating updates because its tapered importance sampling controls variance but not general-capability drift. Our method instead uses the ratio-free mirror-descent objective regularized toward the budget-coupled anchor, so we expect BCMA to show lower perplexity drift at comparable task accuracy, with the gap concentrated where staleness and task-general gradient conflict are strongest.

**vs. PPO with adaptive KL coefficient** — On a case where the KL coefficient adapts to the reference distribution but no moving anchor is used, PPO-with-adaptive-KL produces either budget overshoot or excessive conservatism because its dual variable responds to instantaneous KL rather than a staleness-indexed certificate. Our method instead couples the dual variable to $\Phi_t$ which includes the anchor-motion and Fisher terms, so we expect BCMA to show tighter budget adherence specifically on high-staleness steps, with parity on low-staleness steps.

### What would falsify this idea

If BCMA's advantage over NPO and the fixed-anchor ablation is uniform across staleness levels rather than concentrated where the certificate actually binds, or if BCMA matches task accuracy only by exceeding the perplexity budget, then the claimed budget-coupled control mechanism is not what produces the result and the idea is falsified. Additionally, if the certificate violation rate is high (e.g., >20% of steps) and BCMA's budget adherence is no better than the trust-region-disabled ablation, then the load-bearing assumption is empirically unsupported and the certificate is a heuristic scalar rather than a verified control variable.

## References

1. Nesterov Policy Optimization
