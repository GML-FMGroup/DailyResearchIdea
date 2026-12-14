# Policy Attribution Under Operator Interventions for Autonomous Research Agents

## Motivation

Outcome-only evaluations of autonomous research agents — such as the medal-rate reporting on MLE-bench by AI Research Agents for Machine Learning and the implementation-success-rate reporting of AI-Researcher — treat a scalar benchmark score as a sufficient statistic for crediting the agent's learned search or training policy, even though that score is jointly produced by the policy, the operator set, the evaluation rubric, and the scoring signal. Because the operator set and the evaluation methodology are varied together (or held fixed without intervention) in these benchmarks, a reported gain cannot be structurally separated from the scoring signal that produced it, so the field cannot tell whether an agent improved its research policy or merely adapted to the grader. This structural attribution gap recurs across the MLE-bench, AI-Researcher, and WebDancer branches, where outcome-only grading hides which component of the pipeline is responsible for performance.

## Key Insight

If the operator set is held fixed at a calibrated intervention level while the evaluation rubric and scoring signal are swapped across counterfactual evaluation regimes, then the portion of the outcome that is invariant to the scoring signal is identifiable as the policy-attributable component, because the scoring signal is a nuisance variable that can be randomized independently of the policy.

## Method

**What it is.** We introduce **PAX** (Policy Attribution under operator Interventions), an identification protocol for autonomous research agents that takes an agent's search policy π, a fixed operator library O, and a set of evaluation regimes R (each regime pairs a rubric and a scoring signal) and outputs a policy-attribution score A(π) together with a signal-sensitivity residual S(π). The protocol is designed to be dropped onto existing benchmarks (MLE-bench, Scientist-Bench, GAIA-style web research) without retraining the agent.

**Load-bearing assumption (stated explicitly).** PAX reads A(π) as policy-attributable only under two assumptions that we state in plain language and test rather than assume: (i) *regime independence* — the evaluation regime assigned to a trajectory is independent of the policy's true capability, i.e., the agent does not condition its search on which rubric/scorer it will be graded by; and (ii) *additive separability* — the effect of the scorer on a trajectory's score is additive and does not depend on which regime generated the trajectory, so that the regime main effect a_j is the scorer-invariant component. Both assumptions fail when a regime's rubric is structurally entangled with its scorer (e.g., rubric text embedded in an LLM judge prompt, or a reviewer trained on the same score distribution it predicts). PAX therefore includes a pre-registered collinearity diagnostic that flags such regimes and excludes them from the additive fit, and estimates the interaction term only on held-out off-diagonal cells so that S(π) is a lack-of-fit statistic rather than a saturated fit.

**How it works.**
```pseudocode
INPUT: agent policy π, operator library O = {o_1..o_k}, evaluation regimes R = {r_1..r_m}
       where each r_j = (rubric_j, scorer_j), held-out outcome probes P = {p_1..p_n}
       calibration split C (n_C = 200 task instances), τ_op = 0.05 normalized outcome

PHASE 0 — Regime collinearity diagnostic (pre-registered, run before any fit):
  For each regime r_j = (rubric_j, scorer_j):
      compute rubric-scorer overlap score c_j = fraction of rubric_j's
      grading criteria that appear verbatim (or as ≥8-token n-grams) in
      scorer_j's prompt / training target distribution
      FLAG r_j as COLLINEAR if c_j > 0.30
  Keep R* = {r_j : r_j not COLLINEAR}; require |R*| >= 3 regimes AND
  |R*| >= 3 independent scorers (scorers with pairwise prompt/target
  overlap < 0.30), else abort with 'insufficient independent regimes'
  Report the flagged set and c_j values as a pre-registered diagnostic.

PHASE 1 — Operator calibration (fix the intervention surface):
  For each operator o in O:
      estimate marginal effect Δ(o) on calibration split C by
      applying o to a fixed seed solution set and scoring with the
      *canonical* rubric r_0
  Keep O* = {o : |Δ(o)| > τ_op}   # τ_op = 0.05 normalized outcome
  Record operator-effect vector v_o for later ablations

PHASE 2 — Counterfactual regime sweep (vary the scoring signal, hold policy+operators):
  For each regime r_j in R*:
      Run π on the benchmark with operator set O* FIXED
      Collect trajectory τ_j = (states, operator choices, intermediate artifacts)
      Score τ_j under r_j -> y_j
      Also score the SAME trajectory τ_j under every other r_k in R* -> y_{j,k}
  Build the m x m cross-scoring matrix Y where Y[j,k] = score of
  trajectory from regime j under scorer k; diagonal cells Y[j,j] are
  the in-regime scores, off-diagonal cells Y[j,k] (j≠k) are the
  counterfactual cross-scores used for identification

PHASE 3 — Policy-attribution decomposition (off-diagonal, held-out fit):
  Fit additive decomposition on the OFF-DIAGONAL cells only:
      Y[j,k] = μ + a_j (policy/regime-j effect) + b_k (scorer-k effect) + ε
  using two-way fixed effects with an explicit regime-scorer interaction
  term γ_{j,k}; estimate γ on a held-out 20% of off-diagonal cells
  (stratified by j and k, fixed seed) and evaluate lack-of-fit on the
  remaining 80%:
      residual variance σ²_res = mean squared error of the additive fit
      on held-out off-diagonal cells
      lack-of-fit F = (σ²_res / σ²_null) where σ²_null is the residual
      variance of the saturated (cell-mean) model on the same cells
  Policy attribution:  A(π) = mean_j a_j  (effect invariant to scorer)
  Signal sensitivity:  S(π) = ||γ||_F / ||Y||_F  (fraction of outcome
                        explained by regime×scorer interaction,
                        computed on the held-out cells)
  Report σ²_res and F alongside A(π), S(π); if F > 2.0 the additive
  separability assumption is flagged as violated for that domain.

PHASE 4 — Counterfactual operator ablations (hold scorer, vary operator):
  For each o in O*:
      Re-run π with o ablated (o removed from O*) under canonical r_0
      Record Δ_abl(o) = y_with_o - y_without_o
  Report operator-necessity profile N(π) = {Δ_abl(o)}

PHASE 5 — Held-out outcome probes (test transfer of policy gains):
  For each probe p in P (unseen task instances, same domain):
      Run π under r_0 with O*; record outcome
  Compute probe transfer T(π) = corr(A(π), probe_outcomes)

OUTPUT: (A(π), S(π), N(π), T(π), cross-scoring matrix Y, collinearity
        diagnostic {c_j}, lack-of-fit {σ²_res, F})
```

**Why this design.** We chose to hold the operator set fixed at a calibrated O* while sweeping evaluation regimes, rather than varying operators and scorers jointly as MLE-bench's search-policy comparison does, because joint variation confounds the two effects and makes any attribution claim unfalsifiable; the cost is that we cannot attribute performance to a specific operator-scorer pairing, which we accept because the motivation is policy-level identification, not operator-level. We chose a two-way fixed-effects decomposition with an explicit interaction term over a learned disentanglement head (the shape used by representation-independence methods) because the regime and scorer are experimentally randomized, not statistically coupled latent variables, so the additive decomposition is identified by design rather than by a learned independence assumption; the cost is that we require m ≥ 3 evaluation regimes to estimate the interaction, which limits applicability to benchmarks with only a single official rubric. We chose held-out outcome probes over in-distribution re-scoring because a policy that merely overfits the grader will score well in-distribution but fail on unseen task instances; the cost is that probes must be constructed per domain, which we accept as a necessary price for a transfer check. We chose to estimate γ on held-out off-diagonal cells and to exclude collinear regimes before fitting because with m regimes and m scorers the interaction term has m² parameters estimated from m² cells, leaving zero residual degrees of freedom, so an in-sample S(π) would be large by construction; the cost is that we need at least 3 independent regimes and 3 independent scorers, which we accept because it is the minimum for the off-diagonal block to have residual degrees of freedom. A domain expert would not describe PAX as a variant of MLE-bench's search-policy comparison or of a reward-model ensemble, because those methods report a single outcome under one scorer, whereas PAX produces a cross-scoring matrix whose interaction term is the identification target — the scoring signal is treated as a randomized nuisance variable, not as ground truth.

**Why this measures what we claim.** The policy-attribution score A(π) = mean_j a_j measures the policy-attributable component of performance because the two-way fixed-effects assumption that scorer effects b_k are additive and regime effects a_j are separable from the interaction γ_{j,k} makes the regime main effect equivalent to the outcome invariant to scorer identity; this assumption fails when a regime's rubric is structurally entangled with its scorer (e.g., an LLM judge whose prompt encodes the rubric), in which case A(π) reflects rubric-scorer collinearity rather than policy quality — which is why Phase 0 flags regimes with c_j > 0.30 and excludes them before the fit. The signal-sensitivity residual S(π) measures the degree to which reported gains are attributable to the scoring signal rather than the policy because the interaction-term norm ||γ||_F / ||Y||_F is zero exactly when the scorer effect is additive and regime-independent; this assumption fails when the cross-scoring matrix is rank-deficient (fewer regimes than scorers), in which case S(π) reflects estimation noise rather than genuine signal sensitivity — which is why Phase 3 requires |R*| ≥ 3 and estimates γ on held-out off-diagonal cells, reporting the lack-of-fit F so that a saturated fit is detectable. The operator-necessity profile N(π) measures whether the policy's gains depend on specific operators because ablating o under a fixed scorer isolates o's marginal contribution; this assumption fails when operators are non-additive (o_1 and o_2 are synergistic), in which case Δ_abl(o) reflects interaction effects rather than individual necessity. The probe transfer T(π) measures whether policy-attributable gains generalize beyond the evaluation regime because held-out probes share the task distribution but not the scorer; this assumption fails when probes are drawn from a shifted distribution, in which case T(π) reflects distribution shift rather than policy transfer.

## Contribution

(1) PAX, an identification protocol that decomposes autonomous-research-agent outcomes into a policy-attributable main effect and a scoring-signal-sensitivity residual via a cross-scoring matrix over counterfactual evaluation regimes with a fixed calibrated operator set. (2) A design principle: policy attribution in autonomous research agents is identifiable only when the scoring signal is randomized independently of the operator set, and reporting a single-scorer outcome conflates policy quality with grader adaptation. (3) A reusable cross-scoring matrix artifact and operator-necessity profiling procedure applicable to MLE-bench, Scientist-Bench, and web-research benchmarks without retraining the underlying agent.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | MLE-bench lite (primary); Scientist-Bench + GAIA (deferred follow-up) | One domain first; multi-domain sweep deferred for budget |
| Regimes (R*) | 3 cheaply constructible: canonical Kaggle scorer; rubric-free LLM judge; held-out human-graded subset (n=100 tasks) | Minimum 3 independent regimes/scorers for off-diagonal fit |
| Primary metric | Interaction-norm S(π) vs. A(π) rank stability, with lack-of-fit F and residual variance σ²_res | Directly targets scorer-entanglement and separability claims |
| Baseline | MLE-bench search-policy comparison | Single-scorer outcome, no interaction term |
| Baseline | PaperBench rubric LLM judge | One rubric, no cross-scoring matrix |
| Baseline | CycleResearcher simulated review score | Review signal conflated with task score |
| Ablation-of-ours | PAX with O* held fixed, no ablation phase | Tests whether operator necessity adds signal |
| Ablation-of-ours | PAX without Phase 0 collinearity exclusion | Tests whether flagged regimes inflate S(π) |

### Why this setup validates the claim

The central claim is that a policy's reported research-agent gains can be separated into a scorer-invariant policy component and a regime×scorer interaction, and that this separation is only observable when the same trajectories are cross-scored across multiple regimes. MLE-bench's search-policy comparison tests the competing hypothesis that a single canonical scorer already ranks policies correctly; if its ranking matches PAX's A(π) ordering, the interaction term is doing no work and the protocol is unnecessary. PaperBench and CycleResearcher represent the two realistic failure modes — a rubric-encoded LLM judge and a simulated-review signal — and each predicts a specific signature: low S(π) if scoring is additive, high S(π) if rubric and scorer are collinear. The ablation removes Phase 4, so any difference isolates whether operator-necessity profiling contributes beyond the cross-scoring matrix. The primary metric is the interaction norm because it is the only quantity that is zero exactly under the additive, scorer-independent null; a single-scorer outcome metric cannot detect that null even when it is violated. Scoping the first experiment to MLE-bench lite with three cheaply constructible regimes (canonical Kaggle scorer, rubric-free LLM judge, held-out human-graded subset) keeps the core identifiability claim testable within budget, and the lack-of-fit F on held-out off-diagonal cells directly tests the additive-separability assumption rather than assuming it.

### Expected outcome and causal chain

**vs. MLE-bench search-policy comparison** — On a case where two policies tie under the canonical Kaggle-style scorer but one wins only because its operator set matches the scorer's implicit preference (e.g., a policy that over-optimizes validation-split selection), the baseline reports a single success rate and cannot distinguish the policies because it never re-scores the same trajectory under a second regime. Our method cross-scores both trajectories under all m regimes, so the scorer-preference policy loads onto the interaction term γ rather than onto a_j. We expect a moderate but consistent gap: the two policies will separate on S(π) while their single-scorer outcomes remain close, and the baseline's ranking will disagree with A(π) ordering on the subset of tasks where operator choice is scorer-sensitive. We also expect the lack-of-fit F to be elevated on that subset, confirming that the additive model is misspecified there rather than the interaction being an artifact.

**vs. PaperBench rubric LLM judge** — On a case where the rubric text is embedded in the judge prompt, a policy that learns to satisfy rubric phrasing rather than replicate the underlying experiment will score high under the judge because rubric and scorer are structurally entangled, and the baseline treats that score as ground truth. Our method holds the trajectory fixed and re-scores it under regimes whose rubrics are not embedded in their scorers, so the entanglement surfaces as a large γ component rather than inflating A(π). We expect S(π) to be visibly elevated on PaperBench-style regimes relative to MLE-bench regimes, and A(π) to drop for the rubric-gaming policy while remaining stable for policies whose gains are genuine. Phase 0 should flag the rubric-embedded judge with c_j > 0.30 and exclude it from the additive fit; the ablation without Phase 0 should show inflated S(π) and a rank change in A(π), isolating the diagnostic's contribution.

**vs. CycleResearcher simulated review score** — On a case where a generated paper's simulated review score is high because the reviewer shares the generator's stylistic priors, the baseline reports the review score as evidence of research quality, conflating the scoring signal with the outcome. Our method scores the same generated artifact under independent regimes, so shared-prior inflation appears as a regime×scorer interaction rather than a policy effect. We expect the simulated-review regime to show the largest S(π) of the three domains, and the correlation between A(π) and held-out probe outcomes T(π) to be substantially higher than the correlation between raw review scores and probe outcomes.

### What would falsify this idea

If S(π) is uniformly near zero across all three domains — including the rubric-embedded PaperBench and simulated-review regimes where entanglement is predicted — then the interaction term is not detecting scorer dependence and the decomposition collapses to a single-scorer ranking. Equally, if A(π) ordering matches the single-scorer baseline ranking on every subset while T(π) shows no advantage on held-out probes, the claimed scorer-invariant policy component is not identifiable from this design; and if the lack-of-fit F stays below 2.0 on held-out off-diagonal cells while S(π) is large, the interaction is estimation noise rather than signal sensitivity.

## References

1. RSI-Compass: An Extensible Framework for Evaluating Autonomous Research, Self-Improvement, and Recursive Self-Improvement
