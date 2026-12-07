# Counterfactual Case Attribution for Experience-Grounded Robot Policies

## Motivation

Experience-reuse systems such as SnowBall (arxiv:2612.05284) report aggregate success-rate gains over a fixed library (27.3% → 35.5% on held-out settings, 56.50% on RoboDojo) but never decompose that gain per retrieved case, so memory quality and the frozen VLM's in-context reasoning remain an entangled confound. The root cause is structural: retrieval, in-context conditioning, and action selection are executed as one pipeline with no intervention point, so no experiment can hold the VLM fixed while varying only the retrieved case. Across the experience-learning literature (SnowBall, PPL arxiv:2504.00420, EgoBridge) the reported improvement is always 'memory + interpreter', never memory alone, leaving the field unable to say whether better memory or better VLM interpretation is the lever.

## Key Insight

If the frozen VLM is treated as a fixed stochastic map from context to action and the retrieved case is the only intervened variable, then the per-case difference in action distribution is an identifiable causal effect of that case, making memory quality and VLM interpretation separately measurable quantities rather than a single entangled success rate.

## Method

**What it is.** CaseAttrib (Counterfactual Case Attribution) is an evaluation-and-diagnosis procedure for experience-grounded robot policies. Its inputs are a frozen VLM policy π (the one inside SnowBall or any comparable memory-conditioned policy), a task stream, and the memory agent's retrieved case set; its outputs are a per-case attribution score a(c) for every retrieved case c, a per-case 'VLM-interpretation' score v(c), and a decomposition of the success-rate gap between the full memory and a fixed library into a memory-quality term and a VLM-interpretation term.

**Load-bearing assumption (stated explicitly).** The per-case causal effect of a retrieved case on the frozen VLM's action distribution is identifiable from a single-context intervention (context(t)+c_full vs context(t)+c_null) only if the retrieved case affects action solely through the VLM's in-context conditioning and not through the robot's state history. This is the consistency/SUTVA condition for the OT-distance contrast to be a causal effect. Because SnowBall's recursive loop (experience guides execution, execution refines experience) and PPL's co-evolution of old and new prompts make memory an endogenous state, we do not assume this condition holds; we enforce it by state-matched reset (Phase 2a) and measure any residual state leakage by state-history stratification (Phase 2b). If state reset is infeasible for a task, we downgrade the claim from 'causal effect' to 'context-conditional sensitivity' for that task and report the interaction term as the primary quantity.

**How it works (pseudocode).**
```pseudocode
# Phase 1: matched case-set construction (controls applicability conditions)
for each task t in held-out stream:
    C_full  = memory_agent.retrieve(t)                  # k cases, k=5
    C_null  = fixed_library.retrieve(t)                 # k cases, same k
    C_match = caliper_match(C_full, C_null, caliper=0.1) # nearest-neighbor on
                                                        # discretized applicability vector
                                                        # (task type one-hot, object-set Jaccard,
                                                        # precondition-mask Hamming); accept pair
                                                        # if distance <= 0.1, else drop

# Phase 2a: state-matched VLM-side counterfactual probe (VLM frozen, temperature=0.7, N=20)
for each matched pair (c_full, c_null) in C_match:
    s0 = shared_checkpoint(t)                           # identical robot state for both arms
    A_with    = sample_actions(pi, s0, context(t) + c_full,  N)
    A_without = sample_actions(pi, s0, context(t) + c_null,  N)
    a(c_full) = OT_distance(A_with, A_without)          # Optimal-Transport distance
                                                        # (cosine cost on action embeddings)
    v(c_full) = H(A_with) - H(A_without)                # entropy reduction = how much
                                                        # the VLM's interpretation of the
                                                        # case narrows the action distribution

# Phase 2b: state-history stratification (measures residual state leakage)
for each matched pair (c_full, c_null) in C_match:
    stratum = discretize(state_history(t), bins=3)      # e.g., low/mid/high prior-action count
    a_stratum(c_full, stratum) = OT_distance(A_with|stratum, A_without|stratum)
    report a(c_full) and a_stratum(c_full, ·); if max_stratum |a_stratum - a| > 0.1 * a,
    flag task as state-leaky and downgrade its claim to context-conditional sensitivity

# Phase 3: factorial ablation (memory varied independently of VLM conditioning)
for each task t:
    for memory in {C_full, C_null, C_full \ c, C_null ∪ c}:
        for vlm_condition in {with_case, case_masked}:
            success[memory, vlm_condition] += rollout(pi, context(t), memory, vlm_condition)
    # 2x2 factorial per case c: memory present/absent x case visible/masked

# Phase 4: decomposition (calibrated on success-rate scale)
# Fit linear model with interaction on per-task success deltas:
#   Delta_success(t) ~ beta0 + beta1 * z(a_bar(t)) + beta2 * z(v_bar(t)) + beta3 * z(a_bar(t)) * z(v_bar(t))
# where a_bar(t) = mean_c a(c) over matched cases for task t, v_bar(t) = mean_c v(c),
# z(·) = standardization over the calibration split (first 30% of held-out tasks).
# Report beta1, beta2, beta3, R^2 on the held-out 70%.
Delta_total = success[C_full, with_case] - success[C_null, with_case]
Delta_memory = beta1 * std(a_bar)                   # memory-quality term on success scale
Delta_interpret = beta2 * std(v_bar)                # VLM-interpretation term on success scale
interaction = beta3 * std(a_bar) * std(v_bar)       # interaction term
residual = Delta_total - (Delta_memory + Delta_interpret + interaction)
report(a, v, a_stratum, beta1, beta2, beta3, R^2, Delta_memory, Delta_interpret, interaction, residual)
```

**Why this design.** We chose a factorial 2×2 ablation (memory present/absent × case visible/masked to the VLM) over a simple retrieval-quality correlation because the correlation cannot separate the two factors when the VLM always sees the case; the factorial design accepts the cost of 4× rollouts per task but yields an identifiable decomposition. We chose OT distance between action distributions over a scalar success-rate difference because success rate is a coarse Bernoulli signal that saturates and cannot attribute a single case's contribution; OT distance is continuous and defined per case, accepting the cost that it requires N=20 samples per condition and a cosine cost on action embeddings. We chose entropy reduction as the VLM-interpretation term over log-probability of the selected action because entropy reduction is computed on the action distribution (not on token likelihood, which is known to be poorly calibrated for task correctness per Kadavath et al.), accepting that entropy is only meaningful when the action space is discretized or embedded. We chose caliper-matched nearest-neighbor on a discretized applicability-condition vector (caliper=0.1) over exact matching because exact matching drops too many cases when the vector is high-dimensional; the caliper retains cases while preserving a controlled comparison in which the only difference between c_full and c_null is the case content within the caliper tolerance. We chose state-matched reset (shared checkpoint s0) over a single-context contrast because the latter violates consistency/SUTVA when memory is endogenous; the reset enforces the intervention to be a clean do-operation on context, accepting the cost that some tasks lack a shared checkpoint and must be downgraded to context-conditional sensitivity. We chose state-history stratification (3 bins) over assuming no leakage because it measures residual state dependence rather than assuming it away. We chose a linear regression with interaction terms on the success-rate scale over an additive decomposition of OT and entropy units because the latter is dimensionally incoherent; the regression calibrates a(c) and v(c) as monotone proxies for success contribution, accepting the assumption that action-distribution shift is monotone in expected task reward and the failure mode that a case shifts the action distribution in a reward-neutral direction (redundant but different actions), in which case a(c) is large while true contribution is zero. A domain expert would not describe this as a variant of SnowBall: SnowBall is the policy being measured, not the measurement procedure; CaseAttrib adds an intervention surface (case masking) and a state-matched reset that SnowBall's pipeline does not expose.

**Why it measures what we claim.** The OT distance a(c) measures the causal contribution of case c to the action distribution because the only variable changed between A_with and A_without is the presence of c in the VLM context under a shared state s0, under the assumption that the VLM's context is the sole channel through which c can affect action; this assumption fails when c leaks into the scene through the robot's own prior actions (e.g., c changes the robot's position, which then affects the next observation), in which case a(c) reflects the confound of state history rather than case content — which is why we report a_stratum(c, ·) and flag state-leaky tasks. The entropy reduction v(c) measures how much the VLM interprets c as action-relevant because entropy is computed on the action distribution conditioned on c versus a matched null case, under the assumption that a case which narrows the action distribution is one the VLM has interpreted as applicable; this assumption fails when the VLM narrows the distribution for spurious reasons (e.g., c contains a salient but irrelevant object name), in which case v(c) reflects surface salience rather than interpretation. The regression coefficient beta1 measures memory quality on the success-rate scale because it is the fitted slope of per-task success delta on standardized a_bar under matched applicability conditions, under the assumption that OT distance is monotone in expected task reward; this assumption fails when a case shifts the action distribution in a reward-neutral direction (redundant but different actions), in which case a(c) is large while true contribution is zero, and we detect this by correlating a(c) with leave-one-case-out success drop on the calibration split. The interaction term beta3 measures the non-additive coupling between memory and VLM conditioning because it is the fitted coefficient on the product z(a_bar)·z(v_bar), under the assumption that the two factors are additive when beta3=0; this assumption fails when the interaction is large, in which case the interaction term is the quantity of interest rather than noise. The residual measures what the calibrated model cannot explain because it is Delta_total minus the fitted terms, under the assumption that the linear model with interaction is adequate; this assumption fails when R^2 is low, in which case the decomposition is numerically tidy but dimensionally incoherent and the additive story is wrong.

## Contribution

["CaseAttrib, a counterfactual attribution procedure that computes per-case causal effects of retrieved experience on a frozen VLM's action distribution via matched case sets and OT distance, yielding an identifiable memory-quality term and VLM-interpretation term.", 'A factorial 2×2 ablation design (memory present/absent × case visible/masked) that decomposes the aggregate success-rate gap reported by SnowBall into memory quality, VLM interpretation, and their interaction, exposing the frozen VLM as a measured interpreter rather than an uncontrolled confound.', "An empirical finding on which factor dominates: whether gains over a fixed library come from better cases or from the VLM's in-context adaptation, with per-case attribution scores that diagnose failure modes of the memory agent."]

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | RoboDojo held-out task stream (stratified: 30% calibration, 70% test) | Same stream where SnowBall reports 27.3→35.5% gains |
| Primary metric | Regression R^2 and residual magnitude (plus per-case a(c), v(c), a_stratum) | Tests whether gap is attributable on success scale |
| Baseline | SnowBall full memory (unmatched) | Tests whether caliper matching controls applicability confound |
| Baseline | Fixed library (27.3% reference) | Tests whether memory-quality term explains the reported gain |
| Baseline | Retrieval-quality correlation (simple) | Tests whether factorial design is needed at all |
| Ablation-of-ours | Case-masking removed (always-visible case) | Tests whether masking is what yields identifiability |
| Ablation-of-ours | State-matched reset removed (single-context contrast) | Tests whether state reset is what yields causal identifiability |

### Why this setup validates the claim

The central claim is that the SnowBall-style success gap can be decomposed into a memory-quality term and a VLM-interpretation term on the success-rate scale, and that per-case attributions are causal rather than correlational. The fixed-library baseline anchors the reported 27.3%→35.5% gain as the quantity to be explained, so any decomposition that does not recover a comparable Delta_total is immediately suspect. The unmatched SnowBall baseline tests whether the caliper-matching step is doing real work: if matched and unmatched attributions diverge sharply, matching was necessary; if they agree, the confound was not operative and the simpler design would suffice. The retrieval-quality correlation baseline tests whether the factorial 2×2 is needed at all — if simple correlation already predicts per-case contribution, the extra rollouts buy nothing. The case-masking ablation tests whether the VLM-interpretation term is identifiable: without masking, memory and interpretation are entangled and the residual should inflate. The state-reset ablation tests whether the load-bearing assumption is operative: without a shared checkpoint, a(c) mixes case content with state history, so the regression R^2 should drop and the state-stratified a_stratum should diverge from a(c). The primary metric is regression R^2 and residual magnitude, because they directly measure whether the calibrated additive model is adequate; a high R^2 with concentrated per-case attributions is the predicted signature, whereas a low R^2 or large residual would mean the two-factor story is wrong.

### Expected outcome and causal chain

**vs. SnowBall full memory (unmatched)** — On a task where the retrieved full-memory case shares no applicability match within caliper=0.1 of any fixed-library case, the unmatched baseline attributes the entire success delta to memory content because it never separates which case was applicable. Our method instead drops that case during caliper matching and attributes only within the matched subset, so we expect unmatched attributions to overstate per-case contribution and a visible divergence concentrated on tasks with sparse matching, with parity on tasks where matches are dense.

**vs. Fixed library (27.3% reference)** — On a held-out task where the fixed library retrieves a superficially similar case with the wrong precondition mask, the fixed-library baseline fails because its case is inapplicable yet still conditions the VLM. Our method instead pairs that null case with a matched full-memory case, isolating the content difference, so we expect the memory-quality term beta1 to be positive and concentrated on tasks where precondition masks differ, while the interpretation term beta2 stays flat — the signature that the reported 27.3→35.5% gain is memory-quality-driven, not interpretation-driven.

**vs. Retrieval-quality correlation (simple)** — On a case whose retrieval score is high but whose content is redundant with the scene, the correlation baseline predicts a large contribution because retrieval similarity is high. Our method instead measures OT distance between action distributions with and without the case under a shared state s0, which should be near zero for redundant cases, so we expect a clear dissociation: correlation predicts contribution where OT distance does not, appearing as a rank inversion on the redundant-case subset and a lower R^2 for the correlation baseline.

**vs. Case-masking removed (ablation)** — On a task where the VLM's interpretation of the case narrows the action distribution for spurious salience reasons, the ablation (case always visible) cannot separate memory presence from interpretation, so its residual absorbs the interaction. Our method instead masks the case independently, so we expect the ablation's residual to be substantially larger than ours, with the gap concentrated on tasks containing salient-but-irrelevant object names in retrieved cases.

**vs. State-matched reset removed (ablation)** — On a task where the retrieved case changes the robot's prior action sequence (e.g., a case that recommends a different approach direction), the single-context contrast confounds case content with state history because the robot is not reset to s0. Our method instead resets to a shared checkpoint before injecting c_full vs c_null, so we expect the ablation's a(c) to diverge from a_stratum(c, ·) and its regression R^2 to drop, with the gap concentrated on tasks flagged as state-leaky by the 3-bin stratification.

### What would falsify this idea

The idea is falsified if the calibrated regression yields low R^2 (e.g., <0.3 on the held-out 70%) with a large residual while per-case attributions a(c) and v(c) are uncorrelated with the leave-one-case-out success drop — that pattern would mean the decomposition is numerically tidy but does not track causal contribution, so the additive story would be wrong. It is also falsified if matched and unmatched attributions agree closely, since that would show applicability matching was never the confound and the factorial machinery is unnecessary.

## References

1. Robots Should Not Start Over
