# Budget-Conditioned Vector Critic for Pareto-Frontier Certification in Simultaneous Machine Translation

## Motivation

Across the SiMT literature, Confucius4-T3PO's Satisficing Pareto Advantage, SimulPL's latency-preference objective, and SimulMEGA's implicit read/write policy all compress the quality–latency trade-off into a scalar signal before or during policy optimization, so the learned read/write policy is only ever certified at a single scalarized operating point rather than as a set-valued map from latency budgets to achievable quality. The structural root cause is that scalarization is applied before the policy is queried, which makes the frontier unidentifiable: two policies with identical scalar advantage can induce different achievable quality at a given latency budget, and no existing method audits whether the realized (quality, latency) decisions lie epsilon-close to the empirical Pareto frontier across budgets. Confucius4-T3PO's SPA reorders trajectories by Pareto rank but still collapses within-rank latency preferences into a scalar advantage, leaving frontier identifiability unaudited.

## Key Insight

Conditioning the read/write policy on an explicit latency-budget variable and training it against a vector-valued (quality, latency) critic makes the policy's achievable-quality curve a directly queryable set-valued map, so frontier identifiability becomes an empirical audit of realized decisions against the empirical Pareto frontier rather than an assumption buried in a scalar reward.

## Method

**What it is.** PARCERT (Pareto-frontier Audit via Regime-Conditioned Critic and Explicit-budget Training) takes a SiMT policy π_θ, a vector-valued critic Q_φ(s, a) → (q̂_quality, q̂_latency), and a latency-budget conditioner b ∈ {0.5, 1.0, 1.5, 2.0, 3.0} s, and outputs (i) a budget-conditioned read/write policy π_θ(a | s, b) and (ii) a frontier-certification report measuring ε-identifiability of the realized (quality, latency) decisions against the empirical Pareto frontier at each budget.

**Load-bearing assumption (stated explicitly).** PARCERT assumes that the quality head q̂_quality(s, a) is a valid, budget-independent estimate of the quality consequence of a READ/WRITE decision, so that the budget-conditioned scalar advantage A_b = A_q − λ(b)·A_l is a faithful scalarization of a real two-objective trade-off rather than a re-weighting of one shared, budget-entangled latent. This assumption is load-bearing because in SiMT the quality increment r_t^quality is a deterministic function of how much source has been read (i.e. of cumulative lag), and the two heads share the encoder state and the same TD backup; if the heads are redundant, the 'vector' critic is a scalarization in disguise and the set-valued map is not identifiable. The method therefore includes an explicit calibration/verification story for this assumption (Phase 1b and the cross-head residual-correlation diagnostic below), and the audit is constructed so that it can falsify the assumption rather than only confirm the method.

**How it works.**
```pseudocode
# Phase 1: Vector-valued critic training (frozen policy rollouts)
for each source sentence x in train_set:
    roll out π_θ to collect trajectories τ = {(s_t, a_t in {READ, WRITE}, r_t^quality, r_t^latency)}
    # r_t^quality = token-level BLEU/COMET increment; r_t^latency = lag incurred at step t
    fit Q_φ(s_t, a_t) -> (q̂_q, q̂_l) by vector TD:
        target = (r_t^q + γ q̂_q(s_{t+1}, a_{t+1}), r_t^l + γ q̂_l(s_{t+1}, a_{t+1}))
        loss = ||Q_φ(s_t,a_t) - target||_2^2   # NO scalarization

# Phase 1b: Off-support calibration of the quality head (verification of the load-bearing assumption)
# Collect a calibration set of 512 sentences with a randomized read/write policy
# (epsilon-greedy with epsilon = 0.3 over {READ, WRITE}) so that q̂_q is defined off the
# frozen policy's support and is not a deterministic function of cumulative lag.
for each calibration sentence x in calib_set (512 sentences):
    roll out the randomized policy to collect trajectories τ_cal
    refit Q_φ on τ_cal ∪ τ_train with the same vector TD loss
    # Disentanglement diagnostic: regress the latency head on lag alone and the quality head
    # on a residualized quality signal (quality increment conditioned on remaining source,
    # not on elapsed lag); report the cross-head residual correlation ρ_res.
    ρ_res = corr(q̂_q(s,a) - E[q̂_q | lag], q̂_l(s,a) - E[q̂_l | lag])
    # If ρ_res > 0.5, the heads are redundant and the frontier-certification claim is dropped
    # (the contribution reduces to budget-conditioned scalarization).

# Phase 2: Budget-conditioned policy optimization
for each training episode with sampled budget b ~ Uniform(B):
    at each step t, form state s_t^b = [encoder_state_t ; b ; b - cumulative_lag_t]
    sample a_t ~ π_θ(. | s_t^b)   # READ or WRITE
    compute vector advantage:
        A_q = q̂_q(s_t^b, a_t) - V_q(s_t^b)
        A_l = q̂_l(s_t^b, a_t) - V_l(s_t^b)
    form budget-conditioned scalar advantage by Lagrange conditioning:
        A_b = A_q - λ(b) * A_l,   where λ(b) = softplus(w_λ · b + c_λ)
        # λ(b) is a learned monotone function of the explicit budget, NOT a fixed scalar
    update π_θ with PPO-clip using A_b; update Q_φ with vector TD; update w_λ,c_λ
    by minimizing (cumulative_lag - b)^2  (budget-consistency loss)

# Phase 3: Frontier-identifiability audit (frozen π_θ, Q_φ)
# F* is constructed at the SAME granularity as the realized points (per-sentence non-dominated
# sets), so ε(b) measures policy suboptimality rather than aggregation mismatch.
# F* construction: exhaustive prefix re-scoring with a fixed reference translator (the same
# target model used for SIBS-style segment-aligned data), 20 prefixes per sentence, on a
# stratified subsample of 200 test sentences per language pair; bootstrap CIs over 1000 resamples.
for each b in B:
    for each test sentence x in the 200-sentence stratified subsample:
        roll out π_θ(. | ., b) -> realized (Q_x^b, L_x^b)  # per-sentence BLEU/COMET, avg lag
    compute empirical Pareto frontier F_b = non-dominated set of {(Q_x^b, L_x^b)}_x
    # also compute reference frontier F* from oracle re-scoring of all prefixes (20 per sentence)
    for each realized point p in {(Q_x^b, L_x^b)}_x:
        d(p, F*) = min_{f in F*} ||p - f||_2
    report ε(b) = max_p d(p, F*)   # frontier-identifiability gap at budget b
    report coverage(b) = fraction of F* within ε of some realized point
    report bootstrap 95% CI on ε(b) and coverage(b) (1000 resamples)

# Phase 3b: Post-hoc audit of published SiMT systems (same F*, same granularity)
# Apply the audit to wait-k and a streaming LLM baseline on the same 200-sentence subsample,
# reporting ε(b) and coverage(b) for each system.
```

**Why this design.** We chose a vector-valued critic over a scalarized reward because scalarization before the policy is queried collapses distinct (quality, latency) points onto one indifference curve, making frontier identifiability unauditable; the cost is a higher-variance critic that requires more rollouts to fit two heads jointly. We chose an explicit budget conditioner b over a learned implicit latency preference because it makes the policy a queryable set-valued map at test time, accepting the cost that the policy must generalize across budgets rather than specializing to one operating point. We chose a learned monotone λ(b) over a fixed Lagrange multiplier because a fixed multiplier cannot track the non-convex frontier across budgets, accepting the cost of an extra budget-consistency loss term and potential instability when λ(b) saturates. We chose an empirical frontier audit over a scalarized reward comparison because the audit directly tests the motivation-level claim (ε-identifiability) and can falsify the method; the cost is that the oracle reference frontier F* requires expensive prefix re-scoring, which we bound by subsampling 200 sentences per language pair and reporting bootstrap CIs. We chose to calibrate the quality head on a randomized-policy calibration set (512 sentences) and to report the cross-head residual correlation ρ_res because the load-bearing assumption is that the two heads are non-redundant; if ρ_res > 0.5 the frontier-certification claim is dropped. This is not a variant of Confucius4-T3PO's SPA: SPA reorders trajectories by Pareto rank but still emits a scalar advantage and never conditions the policy on an explicit budget or audits realized decisions against an empirical frontier; PARCERT makes the frontier itself the object of certification.

**Why it measures what we claim.** The budget-conditioned policy π_θ(a | s, b) operationalizes "frontier identifiability" because conditioning on b makes the achievable-quality curve a set-valued map; this assumption fails when the policy's b-conditioning is ignored at inference (e.g., b is out-of-distribution), in which case the map reflects the training-budget distribution rather than the queried budget. The vector critic Q_φ(s, a) → (q̂_q, q̂_l) measures "quality–latency trade-off" because vector TD preserves the two objectives separately; this assumption fails when the two heads are correlated through shared features (e.g., both driven by encoder state), in which case the vector critic reflects a shared latent rather than independent objectives — which is why we report the cross-head residual correlation ρ_res and calibrate the quality head on a randomized-policy calibration set. The learned λ(b) measures "budget-conditioned scalarization" because it is a monotone function of the explicit budget; this assumption fails when λ(b) saturates or becomes non-monotone during training, in which case it reflects optimization noise rather than the budget. The audit gap ε(b) = max_p d(p, F*) measures "ε-identifiability" because it computes the distance from realized decisions to the empirical Pareto frontier at the same per-sentence granularity; this assumption fails when F* is estimated from a small oracle sample or a biased reference translator, in which case ε(b) reflects oracle sampling error rather than policy suboptimality — which is why we report bootstrap CIs and use the same reference translator as the SIBS-style data.

## Contribution

(1) PARCERT, a budget-conditioned vector-critic training framework for SiMT that replaces scalarized Pareto advantages with a vector-valued (quality, latency) critic and an explicit latency-budget conditioner, producing a queryable set-valued read/write policy. (2) A frontier-identifiability audit protocol that measures the ε-distance between realized (quality, latency) decisions and the empirical Pareto frontier across latency budgets, operationalizing frontier identifiability as an empirical certification rather than an assumption. (3) A design principle: scalarization applied before policy querying precludes frontier identifiability, and conditioning on an explicit budget is necessary for the realized policy to be auditable against the empirical frontier.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | IWSLT De→En and Zh→En SiMT test sets; 200-sentence stratified subsample per language pair for F* | Standard streaming benchmarks; bounded oracle cost |
| Primary metric | Frontier-identifiability gap ε(b) with bootstrap 95% CI (1000 resamples) | Directly tests the certification claim across budgets |
| Secondary metric | coverage(b); cross-head residual correlation ρ_res | Tests frontier coverage and head non-redundancy |
| Baseline 1 | SimulPL | Tests preference-aligned read/write policy against budget conditioning |
| Baseline 2 | Confucius4-T3PO | Tests scalarized Pareto optimization against vector critic |
| Baseline 3 | Fixed-λ PARCERT | Tests learned monotone λ(b) against static scalarization |
| Baseline 4 | wait-k and a streaming LLM baseline (post-hoc audit) | Tests whether the audit exposes a general blind spot |
| Ablation-of-ours | PARCERT without budget conditioner | Isolates explicit b-conditioning from the vector critic |
| Ablation-of-ours | PARCERT with scalarized critic (no vector heads) | Isolates the vector critic from the budget conditioner |

### Why this setup validates the claim

The central claim is that a budget-conditioned policy with a vector-valued critic makes the quality–latency frontier auditable at explicit budgets, and that this yields lower ε(b) than scalarized or preference-aligned alternatives. SimulPL tests the sub-claim that human-preference optimization without an explicit budget cannot steer the policy to a queried operating point; Confucius4-T3PO tests the sub-claim that Pareto-rank reordering with a scalar advantage still collapses the frontier before policy queries; the fixed-λ variant tests whether the learned monotone λ(b) is doing real work rather than the vector critic alone. The ablation removes the budget conditioner, so any gap between it and full PARCERT is attributable to the set-valued map; the scalarized-critic ablation tests whether the vector heads are doing work beyond the budget conditioner. The post-hoc audit of wait-k and a streaming LLM baseline tests whether ε(b) exposes a community-wide blind spot rather than only comparing PARCERT to its own baselines. ε(b) is the right primary metric because it measures distance from realized decisions to the oracle frontier at the same per-sentence granularity, so a method can only win by actually placing decisions near the frontier at each budget—exactly the property the motivation asserts. The cross-head residual correlation ρ_res is reported alongside ε(b) because the load-bearing assumption is that the two heads are non-redundant; if ρ_res > 0.5 the frontier-certification claim is dropped.

### Expected outcome and causal chain

**vs. SimulPL** — On a sentence where the source prefix is locally ambiguous and the reference translation requires waiting, SimulPL produces an early WRITE because its preference objective rewards low latency without an explicit budget query, so the policy commits before disambiguating context arrives. Our method instead conditions on b and the residual budget b − cumulative_lag, so the read/write decision shifts toward READ when the residual budget is large enough. We expect a noticeably larger ε(b) for SimulPL at tight budgets (0.5–1.0 s) and near-parity at loose budgets (3.0 s), where the latency preference is no longer binding.

**vs. Confucius4-T3PO** — On a case where two trajectories trade quality against latency (an earlier commitment with slightly lower BLEU versus a later one with higher BLEU), T3PO's SPA reorders trajectories by Pareto rank but still emits a scalar advantage, so both trajectories collapse onto one indifference curve and the policy cannot be queried at a specific budget. Our method keeps the two critic heads separate and scalarizes only through λ(b), so the same state yields different actions at b = 0.5 versus b = 3.0. We expect PARCERT to show a clear advantage in coverage(b) at intermediate budgets and a smaller ε(b) gap that grows as the frontier becomes more non-convex.

**vs. Fixed-λ PARCERT** — On a budget where the true frontier is strongly non-convex, a fixed Lagrange multiplier over- or under-penalizes latency, so the realized points cluster at one end of the frontier and leave the middle uncovered. Our learned monotone λ(b) tracks the budget, so the policy spreads decisions across the frontier as b varies. We expect fixed-λ to match PARCERT at the single budget it was tuned for but to degrade sharply at other budgets, producing a characteristic V-shaped ε(b) profile that PARCERT flattens.

**vs. wait-k and streaming LLM baseline (post-hoc audit)** — These systems are not trained with an explicit budget conditioner, so their realized decisions are expected to lie farther from F* at tight and intermediate budgets. We expect the audit to report larger ε(b) and lower coverage(b) for both, showing that the blind spot is general rather than specific to PARCERT's own baselines.

### What would falsify this idea

If PARCERT's ε(b) advantage over SimulPL and T3PO is uniform across all budgets rather than concentrated at tight and intermediate budgets where the predicted mechanism binds, or if the no-budget-conditioner ablation matches full PARCERT, then the budget-conditioned set-valued map is not doing the work the claim attributes to it and the central identifiability argument fails. Additionally, if the cross-head residual correlation ρ_res exceeds 0.5 on the 512-sentence calibration set, the two critic heads are redundant and the frontier-certification claim is dropped in favor of budget-conditioned scalarization.

## References

1. Confucius4-T3PO: simulTaneous Translation via pareTo Policy Optimization
