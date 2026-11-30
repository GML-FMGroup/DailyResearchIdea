# Closure-Constrained Joint Allocation for Mixed-Task RL Rollout Compute

## Motivation

Maco-RL couples two rollout-compute control loops — a quota scheduler that balances gradient contributions across task domains and Tri-Buffer Sampling (TBS) that allocates compute by sample mastery — but treats them as independent knobs, so their composition is never specified. The structural problem is that both loops write to the same scarce resource (rollout budget) through different objectives (domain balance vs. mastery-frontier exploration), and without an explicit interaction contract the scheduler's balancing rule can silently override TBS's frontier allocation (or vice versa) whenever a low-mastery frontier domain is also a low-quota domain. This is a recurring meta-level failure in multi-task/mixed-task RL: prior work such as ARS (venue:icml:2025:624484beba22) and CRA (venue:neurips:2025:6d1ce840074f) also introduce separate reward-shaping or scaling loops whose interaction with the underlying allocation policy is assumed benign rather than established, so the field repeatedly stacks orthogonal-looking controllers without a closure rule.

## Key Insight

Because both Maco-RL loops are functions of the same per-domain rollout mass, casting them as a single constrained allocation problem with a shared closure rule yields an allocation that is provably feasible for both objectives simultaneously, so domain-balance and mastery-frontier signals cannot conflict beyond a bounded ratio rather than merely being assumed orthogonal.

## Method

**What it is.** Closure-Constrained Joint Allocation (CCJA) replaces Maco-RL's two independent loops with one allocation policy over a per-domain, per-mastery-bucket rollout mass matrix M[d,b]. Inputs: per-domain gradient-contribution estimates g_d, per-bucket mastery scores m_b, and total rollout budget B. Outputs: a feasible mass matrix M and a certified conflict ratio ρ = max_d (quota-driven mass / mastery-driven mass) that bounds how far the two objectives can diverge.

**Load-bearing assumption (stated explicitly).** CCJA assumes that the per-domain gradient-contribution estimate g_d is a sufficient statistic for a domain's marginal effect on the shared policy gradient, so a static quota field q[d,b] computed from g_d at the start of each rollout window correctly encodes domain balance for the entire window. This assumption fails under high off-policy drift, in which case g_d reflects stale gradient magnitude rather than current balance. To make this assumption testable rather than hidden, CCJA uses a receding-horizon solve: g_d is recomputed from the most recent rollout batch (not a stale estimate) and the entropic program is re-solved every k sub-windows (k=4 by default), and rho_observed is reported as a trajectory over the window rather than a single certified scalar, so the 'certificate' is a bound on the drift of the conflict ratio rather than a one-shot feasibility claim. A drift diagnostic (per-domain gradient-cosine between consecutive sub-windows) is logged alongside rho_observed to flag when the sufficient-statistic assumption is violated.

**How it works.**

```pseudocode
# Phase 1: two objective fields over the same mass matrix
for each domain d, mastery bucket b:
    q[d,b]  = softmax_d( g_d / tau_q ) * B / n_domains      # quota field, tau_q=0.5
    f[d,b]  = (1 - m_b)^gamma * B / n_buckets               # frontier field, gamma=2.0

# Phase 2: shared closure rule (single constrained program)
#   minimize  sum_{d,b} M[d,b] * ( log(M/q) + lambda * log(M/f) )
#   s.t.      sum_{d,b} M[d,b] = B
#             rho_min <= (sum_b M[d,b]) / (sum_b q[d,b]) <= rho_max   for all d
#   with lambda = 1.0, rho_min = 0.5, rho_max = 2.0  (the interaction contract)
M = solve_entropic_program(q, f, B, lambda, rho_min, rho_max)   # Sinkhorn-style, 50 iters

# Phase 3: emit rollouts and certify
sample rollouts according to M; update policy
record rho_observed = max_d (quota_mass_d / mastery_mass_d)
assert rho_min <= rho_observed <= rho_max   # non-conflict invariant check
return M, rho_observed
```

The closure rule is the crux: the ratio bounds [rho_min, rho_max] are the explicit interaction contract, so the quota field and the frontier field are resolved jointly inside one entropic program rather than sequentially. The receding-horizon re-solve (every k=4 sub-windows, with g_d recomputed from the latest batch) is the concrete calibration that keeps the load-bearing assumption from being silently violated: rho_observed is logged as a trajectory, and the drift diagnostic (gradient-cosine between consecutive sub-windows) is reported alongside it so a reader can see when the sufficient-statistic assumption breaks.

**Why this design.** We chose a single entropic program over Maco-RL's sequential scheduler-then-TBS pipeline because the sequential form lets whichever loop runs second overwrite the first's allocation, accepting the cost that we must solve a small convex program (50 Sinkhorn iterations) each rollout window instead of two cheap independent updates. We chose hard ratio bounds [rho_min, rho_max] over a soft Lagrangian penalty because a soft penalty cannot certify a non-conflict invariant — it only biases toward one — accepting the cost that the bounds must be set conservatively and can bind, throttling frontier exploration when a domain is genuinely starved. We chose the entropic (KL-to-field) objective over a plain weighted average of q and f because the entropic form keeps the allocation a proper distribution over the mass matrix and makes the two fields commensurable on the same surface, accepting the cost that the temperature tau_q and gamma now interact and must be co-tuned. A domain expert would not describe CCJA as 'Maco-RL plus a ratio clamp': the ratio bounds are not a post-hoc guard on two existing loops but the feasibility region of a single program whose solution *is* the allocation, which is a different object than Maco-RL's composition of two independent controllers.

**Why it measures what we claim.** The certified conflict ratio rho_observed measures the non-conflict invariant because the entropic program's feasibility region is exactly the set of allocations satisfying both the quota field's domain-balance constraint and the frontier field's mastery constraint, so any feasible M has a bounded ratio by construction; this assumption fails when the two fields are jointly infeasible (e.g., a frontier domain with near-zero gradient contribution), in which case rho_observed reflects the binding constraint rather than a genuine non-conflict. The per-domain gradient-contribution estimate g_d measures 'domain balance' because we assume g_d is a sufficient statistic for a domain's marginal effect on the shared policy gradient; this assumption fails under high off-policy drift, in which case g_d reflects stale gradient magnitude rather than current balance — the receding-horizon re-solve (every k=4 sub-windows) and the gradient-cosine drift diagnostic are the concrete checks that flag this failure. The mastery score m_b measures 'frontier exploration need' because we assume low mastery implies high marginal learning value; this assumption fails when a bucket is low-mastery due to irreducible noise, in which case f over-allocates to an unlearnable bucket, which the ratio bound then caps.

## Contribution

(1) A joint rollout-compute allocation framework (CCJA) that casts Maco-RL's quota scheduler and Tri-Buffer Sampling as one constrained entropic program with an explicit ratio-bounded interaction contract. (2) A certifiable non-conflict invariant — the observed conflict ratio rho_observed is checked against [rho_min, rho_max] at every rollout window — giving an operational diagnostic for when the two objectives diverge. (3) A design principle: allocation loops that share a resource should be resolved in one feasibility region rather than composed sequentially, with the ratio bound as the contract.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | Five mixed-task benchmarks from Maco-RL | Direct comparability to the source pipeline |
| Primary metric | Aggregate benchmark score under continual domain expansion | Captures both balance and frontier progress |
| Baseline | Maco-RL (quota scheduler + TBS) | Tests sequential two-loop composition |
| Baseline | Single-task specialists | Tests whether joint allocation beats specialization |
| Baseline | Initial Qwen3.5-27B (no mixed-task training) | Tests the value of allocation at all |
| Ablation-of-ours | CCJA with soft Lagrangian penalty (no ratio bounds) | Tests whether certification, not just balancing, drives gains |
| Ablation-of-ours | CCJA with static per-window solve (k=∞, no receding horizon) | Tests whether the receding-horizon re-solve (the load-bearing-assumption repair) is necessary |
| Diagnostic metric | rho_observed trajectory and per-domain gradient-cosine drift | Externally validates the conflict-ratio contract and flags sufficient-statistic violations |

### Why this setup validates the claim

The central claim is that resolving quota and frontier allocation jointly inside one entropic program—with hard ratio bounds as a feasibility region—produces better continual-expansion performance than Maco-RL's sequential scheduler-then-TBS composition. Maco-RL is the right primary baseline because it isolates exactly the mechanism gap: two independent loops where the second can overwrite the first. The single-task specialists test a different sub-claim—that a joint allocation policy can match or exceed per-task specialization by sharing rollout mass intelligently rather than duplicating it. The untrained Qwen3.5-27B baseline anchors the lower bound, confirming any gain is attributable to allocation rather than base model capacity. The soft-Lagrangian ablation is the decisive control: it keeps the entropic program and both fields but removes the hard feasibility bounds, so if CCJA's advantage comes from certifiable non-conflict rather than merely from joint optimization, the ablation should recover most of the joint-program benefit but lose the expansion-stability benefit. The static-solve ablation (k=∞) isolates the load-bearing-assumption repair: if the receding-horizon re-solve is what keeps g_d from going stale, removing it should degrade performance specifically under high off-policy drift, and the gradient-cosine diagnostic should spike in that condition. The aggregate score under continual expansion is the right primary metric because the predicted effect is not a uniform lift but a pattern—parity early, divergence as domains accumulate and conflict between quota and frontier pressure intensifies.

### Expected outcome and causal chain

**vs. Maco-RL** — On a case where a newly added domain has near-zero gradient contribution but low mastery, Maco-RL's sequential pipeline lets the TBS loop overwrite the scheduler's domain balance, starving the new domain of rollout mass and stalling its mastery progress. Our method instead resolves both fields inside one entropic program whose ratio bounds force a feasible compromise, so the new domain receives enough mass to escape low mastery without collapsing balance elsewhere. We expect a noticeable gap concentrated in the continual-expansion phase—rough parity on the initial task set, then a widening advantage as domains accumulate.

**vs. Single-task specialists** — On a case where two domains share transferable structure but differ in reward scale, specialists each learn their task in isolation and cannot exploit shared rollout mass, paying full per-task cost. Our method instead allocates a single shared budget across domains via the entropic program, letting gradient-contribution estimates shift mass toward domains where shared learning pays off. We expect CCJA to match specialists on well-separated domains but exceed them on domains with overlapping structure, with the gap growing as the number of domains increases.

**vs. Initial Qwen3.5-27B (no mixed-task training)** — On a case where the base model has partial competence across several domains but no unified policy, the untrained baseline produces inconsistent per-domain behavior with no mechanism to prioritize frontier exploration. Our method instead drives rollout mass toward low-mastery buckets through the frontier field while the quota field preserves domain coverage. We expect a large uniform improvement over the untrained baseline across all domains, confirming the allocation mechanism rather than base capacity drives gains.

**vs. CCJA with soft Lagrangian penalty** — On a case where a domain is genuinely starved and the two fields are jointly infeasible, the soft-penalty variant biases toward one objective without certifying non-conflict, so the allocation drifts toward whichever field dominates and the conflict ratio is unbounded. Our method instead enforces the ratio bounds as a feasibility region, so the binding constraint is explicit and the certified ratio stays within contract. We expect the ablation to recover most of the joint-program benefit on balanced task sets but lose stability—higher variance in expansion-phase scores—when domains are imbalanced.

**vs. CCJA with static per-window solve (k=∞)** — On a case where off-policy drift is high within a rollout window, the static-solve variant freezes g_d at the start of the window, so the quota field becomes stale and the gradient-cosine diagnostic should spike. Our method instead recomputes g_d every k=4 sub-windows and reports rho_observed as a trajectory, so the conflict-ratio contract tracks the drifting balance rather than a one-shot snapshot. We expect the static-solve ablation to match CCJA under low drift but degrade under high drift, with the degradation correlated with the gradient-cosine diagnostic.

### What would falsify this idea

If CCJA's gain over Maco-RL is uniform across balanced and imbalanced domain subsets rather than concentrated in the continual-expansion phase where quota-frontier conflict is predicted to occur, the joint-closure mechanism is not the cause. Likewise, if the soft-Lagrangian ablation matches CCJA even on imbalanced domains, the hard ratio bounds provide no certifiable benefit and the central claim fails; and if the static-solve ablation matches CCJA even when the gradient-cosine diagnostic spikes, the receding-horizon re-solve is not necessary and the load-bearing assumption is not actually load-bearing.

## References

1. Maco-RL: Scaling Agent Capabilities with Mixed-Task Reinforcement Learning
