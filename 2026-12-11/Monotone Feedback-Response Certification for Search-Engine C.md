# Monotone Feedback-Response Certification for Search-Engine Coding Agent Benchmarks

## Motivation

Search-Engine Bench (E3) reports binary held-out pass/fail after interactive development on public validation data, so it cannot certify whether an agent's use of validation feedback yields non-decreasing generalization or silent overfitting; the same structural gap recurs across coding-agent benchmarks, where SetUpAgent (E2, E5) treats test-suite execution as a reliable success oracle and never instantiates a feedback-to-generalization invariant, and RSD-Bench (E1, E4) reports requirement-correctness without any graded feedback sweep. The root cause is that every benchmark in this family samples a single point on the feedback-budget axis, making the monotone relationship between validation-feedback exploitation and unseen-query success structurally unobservable.

## Key Insight

If held-out success is a monotone function of validation-feedback budget, then the sign of the local slope of a within-task budget sweep is a per-task certificate of non-overfitting that a single-budget pass/fail can never expose, and its violation rate is a bounded, comparable statistic across agents and harnesses.

## Method

**What it is.** MONO-CERT (Monotone Consistency Certificate) is a benchmark protocol that wraps each Search-Engine Bench task with a graded ladder of validation-feedback budgets and emits, alongside aggregate pass/fail, a per-task monotone-consistency score. Inputs: a task from the 47-task suite, an agent+harness configuration, and a budget ladder. Outputs: a per-task held-out success curve, a Spearman rank correlation, a monotone-violation rate, and a measured per-rung tolerance derived from a seed-variance null.

**Load-bearing assumption (stated explicitly).** The certificate treats held-out success as a non-decreasing function of validation-feedback budget, so that a negative local slope or rank correlation is attributed to overfitting rather than to agent stochasticity or non-monotone task structure. This assumption is not taken for granted: it is tested against a seed-variance-only null (below), and the monotone score is reported as a descriptive statistic whose diagnostic value is conditional on that null being small relative to the rung signal. When the null absorbs the rung signal, the certificate is reported as uninformative for that task rather than as evidence of overfitting.

**How it works.**

```pseudocode
LADDER = [0, 1, 2, 4, 8, 16]          # validation-feedback iterations per task
REPEATS = 3                            # seeds per rung, fixed held-out query set
C_TAU = 2.0                            # tolerance multiplier on measured SE
for each task T in Search-Engine Bench (47 tasks):
    # --- precondition: split-disjointness audit ---
    audit[T] = near_duplicate_rate(public_validation_split(T), private_held_out(T))
    # near_duplicate_rate = fraction of held-out queries with cosine similarity
    # >= 0.95 to any public-validation query under the task's embedding model;
    # tasks with audit[T] > 0.05 are flagged and reported separately.
    for each rung k in LADDER:
        for seed s in 1..REPEATS:
            agent = init(agent_cfg, seed=s)
            # rung 0: no public-validation exposure; agent sees only task spec
            for i in 1..k:
                agent.develop(public_validation_split(T))   # full split, one pass
            solution = agent.freeze()
            held_out_success[k][s] = evaluate(solution, private_held_out(T))
    # per-task curve: mean over seeds
    curve[k] = mean_s held_out_success[k][s]
    # measured per-rung tolerance from the seed-variance null
    SE[k]    = std_s held_out_success[k][s] / sqrt(REPEATS)
    TAU[k]   = C_TAU * SE[k]           # replaces fixed TAU=0.02
    rho[T]   = spearman_rank_correlation(LADDER, curve)
    viol[T]  = (1/(|LADDER|-1)) * sum_k 1[curve[k+1] < curve[k] - TAU[k]]
    # informativeness flag: is the rung signal above the seed null?
    informative[T] = (max_k curve[k] - min_k curve[k]) > C_TAU * max_k SE[k]
report: aggregate pass/fail (as in E3), mean rho, mean viol, per-task curves,
        per-rung TAU[k], audit[T], and informative[T] flags
```

**Why this design.** We chose a logarithmic budget ladder (0,1,2,4,8,16) over a linear one because feedback gains are expected to saturate, and log-spacing resolves the low-budget region where overfitting first appears, accepting that high-budget behavior is coarsely sampled. We chose Spearman rank correlation over Pearson because we want to certify ordinal monotonicity, not a specific functional form, accepting that a perfectly monotone but flat curve scores high on rho yet low on practical signal — which is why we also report violation rate with a per-rung tolerance TAU[k]=C_TAU*SE[k] (C_TAU=2.0) derived from the seed-variance null rather than a fixed constant, so that a downward step is flagged only when it exceeds twice the measured standard error at that rung. We chose a fixed held-out query set across rungs (rather than resampling per rung) so that cross-rung differences are attributable to feedback budget rather than query variance, accepting that a single held-out set can be gamed in principle and mitigating with 3 seeds per rung and reporting seed variance. We chose to keep the agent's development interface identical to E3's public-validation split rather than introducing a new feedback channel, so that the certificate measures the benchmark's existing feedback mechanism and not a new one; this is deliberately not the multi-agent self-evolution of EvoMAC (E1/E4), which changes the agent's internal update rule, nor the automated environment construction of SetUpAgent (E2/E5), which changes task sourcing — MONO-CERT changes neither the task distribution nor the agent, only the sampling of the feedback axis. The split-disjointness audit and the informativeness flag are preconditions on the existing measurement, not new mechanisms: they state when the monotone score is interpretable.

**Why it measures what we claim.** The computational quantity `curve[k]` (mean held-out success at budget k) measures *generalization under feedback exploitation* because we assume the held-out query distribution is fixed and independent of the public validation split, so any change across rungs is caused by the agent's use of validation feedback; this assumption fails when the public and private splits share near-duplicate queries, in which case curve[k] rises by leakage and the certificate reflects split contamination rather than genuine generalization — which is why we report `audit[T]` (near-duplicate rate at cosine ≥ 0.95) and flag tasks with audit[T] > 0.05. The quantity `rho[T]` (Spearman correlation between budget and held-out success) measures *monotone consistency* because we assume the agent's feedback-using update is the only varying factor across rungs, so a negative rank correlation can only arise from overfitting to validation; this assumption fails when the agent is stochastic enough that seed noise dominates the rung signal, in which case rho reflects agent variance rather than overfitting — which is why we report `informative[T]` (rung range exceeds C_TAU times the max seed SE) and read rho as uninformative where the flag is false. The quantity `viol[T]` (tolerance-flagged downward steps) measures *local overfitting events* because we assume a downward step larger than TAU[k]=C_TAU*SE[k] exceeds held-out query-sampling noise; this assumption fails when the held-out set is small, in which case viol reflects sampling noise and should be read only alongside seed variance, which we report per rung.

## Contribution

(1) A benchmark protocol, MONO-CERT, that augments a coding-agent benchmark with a graded validation-feedback ladder and emits per-task monotone-consistency certificates (Spearman rho and tolerance-flagged violation rate) alongside aggregate pass/fail. (2) A design principle: the feedback-budget axis, not the task axis, is where overfitting to validation becomes observable in coding-agent benchmarks, yielding a comparable statistic across agents and harnesses. (3) A reusable budget-sweep evaluation harness for the 47 Search-Engine Bench tasks with fixed held-out query sets and seed-controlled repeats.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | Search-Engine Bench, 47 tasks | Matches E3's public/private split design |
| Primary metric | Mean Spearman rho across tasks, reported with mean viol and per-rung TAU[k] | Ordinal monotonicity, no functional form assumed; tolerance measured from seed null |
| Baseline | Aggregate pass/fail (E3 protocol) | Tests whether curve adds signal beyond pass/fail |
| Baseline | Per-rung success without monotone scoring | Tests whether rho/viol capture overfitting specifically |
| Baseline | Seed-variance-only control (3 seeds per rung, no budget axis) | Tests whether rho reflects feedback, not agent noise; also supplies SE[k] for TAU[k] |
| Baseline | Fixed-TAU variant (TAU=0.02) | Tests whether the measured per-rung tolerance changes conclusions |
| Ablation-of-ours | Linear budget ladder, no TAU flag | Tests log-spacing and tolerance necessity |
| Precondition check | Near-duplicate audit between public validation and private held-out splits (cosine ≥ 0.95) | Flags split contamination before rho/viol are interpreted |

### Why this setup validates the claim

The claim is that held-out success responds monotonically to validation-feedback budget, and that departures from monotonicity diagnose overfitting rather than noise. Each baseline isolates a competing explanation. Aggregate pass/fail (E3) tests whether the curve is redundant: if rho and viol add nothing beyond a single success number, the certificate is decorative. The per-rung success without monotone scoring tests whether the ordinal machinery matters — if raw curves already show the pattern, rho is not earning its place. The seed-variance-only control is the critical falsifier: it establishes the noise floor against which TAU[k]=C_TAU*SE[k] is read, so any claimed violation can be attributed to feedback rather than stochasticity, and it supplies the informativeness flag that marks tasks where the rung signal does not exceed the null. The fixed-TAU variant tests whether the measured tolerance changes conclusions relative to the original constant. The linear-ladder ablation tests the log-spacing design choice: if linear spacing recovers the same rho and viol, our saturation argument is unsupported. The near-duplicate audit is a precondition: tasks with audit[T] > 0.05 are reported separately so that a rising curve cannot be mistaken for genuine generalization. Together these form a falsifiable test because a genuine monotone-consistency signal must survive all comparisons simultaneously.

### Expected outcome and causal chain

**vs. Aggregate pass/fail (E3 protocol)** — On tasks where agents produce executable solutions but degrade under heavy feedback, the baseline reports a single success number indistinguishable from a task that is uniformly mediocre, because it collapses the budget axis. Our method instead samples the feedback axis at six rungs and reports rho and viol, so a task that succeeds at k=0 but fails at k=16 shows a clear downward rank trend. We expect a noticeable gap on the subset of tasks with high held-out sensitivity but mid-range aggregate success, and parity on tasks that are either trivially solved or uniformly failed.

**vs. Per-rung success without monotone scoring** — On tasks where seed noise produces a single spurious dip, the baseline's raw curve shows a downward step that looks like overfitting but is not, because it has no tolerance and no ordinal summary. Our method applies TAU[k]=C_TAU*SE[k] and reports viol alongside seed variance, so isolated noise dips are flagged as sub-tolerance. We expect our viol to be lower than the baseline's raw downward-step count specifically on high-variance tasks, with convergence on low-variance tasks.

**vs. Seed-variance-only control** — On tasks where the agent is highly stochastic, the control attributes all cross-rung variation to seed noise, because it has no budget axis to separate feedback effects from variance. Our method holds the held-out set fixed across rungs and averages over seeds, so feedback-driven trends are separable from seed spread, and the informativeness flag marks tasks where they are not. We expect rho to remain stable across the control's variance envelope on most tasks, with the diagnostic value appearing as a divergence on tasks where seed variance is low but rho is strongly negative; on tasks where the flag is false we report rho as uninformative rather than as evidence.

**vs. Fixed-TAU variant (TAU=0.02)** — On tasks with small held-out sets or high seed variance, the fixed constant may flag noise dips as violations or miss real ones, because it ignores the measured standard error. Our method sets TAU[k]=C_TAU*SE[k] per rung, so the flag scales with the observed noise. We expect viol under the measured tolerance to differ from the fixed-TAU viol primarily on high-variance tasks, with agreement on low-variance tasks.

### What would falsify this idea

If rho and viol are statistically indistinguishable from the seed-variance-only control across all 47 tasks — i.e., the budget axis carries no signal beyond agent stochasticity, and the informativeness flag is false for most tasks — then the central claim that monotone consistency diagnoses overfitting is wrong. Equally falsifying: if the linear-ladder ablation recovers identical rho and viol, the log-spacing design rationale is unsupported and the certificate reduces to an arbitrary sampling choice; and if the near-duplicate audit shows audit[T] > 0.05 on the tasks driving the rho signal, the certificate reflects split contamination rather than generalization.

## References

1. Can Coding Agents Build Search Engines?
