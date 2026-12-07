# Distribution-Validity Auditing for Hand-Authored Agent Benchmarks

## Motivation

Benchmarks like ORGWorld verify agent behavior with closed-world programmatic checkers over 56 hand-authored company environments, establishing that an agent satisfies the authored specification but not that the authored specification covers the space of real organizational work; the same structural gap recurs in ST-WebAgentBench (222 authored tasks) and WorkArena++ (682 authored tasks), where coverage of the real task distribution is asserted rather than measured. The root cause is that the checker is an oracle for the authored universe only: anything outside the author's imagination is silently unevaluated, so reported solve rates (e.g., Claude Fable 5.2 at 69.6%) are conditional on an unmeasured environment distribution.

## Key Insight

A benchmark's own authored environments can be treated as a finite sample from a generative authoring process, so procedurally resampling that process and measuring how much agent rankings and solve rates move under resampling yields an operational coverage estimate that the closed-world checker cannot produce on its own.

## Method

**What it is.** DIVA (Distribution-Validity Audit) takes a hand-authored agent benchmark (ORGWorld's 56 environments, each a parameterized generator: business systems, handbook rules, colleague scripts, event schedule) and returns a coverage report: per-environment-family coverage estimates, a rank-stability interval over agent leaderboard positions, and a list of under-covered authoring dimensions. Inputs: the benchmark's authoring templates and its checker. Outputs: coverage metrics and a resampled evaluation set.

**How it works.**

```pseudocode
# Phase 1: recover the authoring process
for each authored environment e_i (i=1..56):
    parse e_i into a feature vector f_i over authoring axes
    # axes: #business systems touched, handbook-rule count,
    #       colleague-dependency depth, event-arrival rate,
    #       prohibited-action density, cross-dept subtask count
fit a latent-variable authoring model A over {f_i}:
    A = mixture of K=8 axis-factorized components
    # each component = independent per-axis categorical distribution
    # K chosen by BIC on the 56 vectors

# Phase 2: resample the authoring process
sample N=2000 synthetic environments from A,
    keeping only those that pass ORGWorld's own solvability check
    (checker is reused unchanged as an oracle)

# Phase 3: coverage metrics
coverage(d) = fraction of authored environments whose
    nearest synthetic neighbor under axis d is within radius r_d
    (r_d = median authored inter-environment distance on axis d)
generalization_gap = |solve_rate(authored) - solve_rate(resampled)|
    per agent, with 95% bootstrap CI over resamples
rank_stability = Kendall tau between authored ranking and
    resampled ranking, averaged over 100 bootstrap draws

# Phase 4: report
return {coverage per axis, generalization_gap per agent,
        rank_stability, under-covered axes (coverage < 0.5)}
```

**Why this design.** We chose a latent-variable authoring model over a plain nearest-neighbor density estimate because the 56 environments are too few for nonparametric density estimation to be informative on six axes, accepting the cost that the mixture model imposes a parametric assumption that may smooth over rare authored combinations. We chose to reuse ORGWorld's own programmatic checker unchanged as the solvability oracle for resampled environments rather than writing a new checker, because the point is to audit the authored distribution, not to re-litigate task correctness, accepting the cost that resampled environments are only as valid as the original checker. We chose bootstrap rank-stability as the headline metric over a single resampled solve rate, because a benchmark's downstream use is ranking agents, not absolute scores, accepting the cost that rank stability is less interpretable than a solve-rate delta. A domain expert would not describe this as a variant of standard benchmark contamination or ablation analysis: those perturb the test set while holding the distribution fixed, whereas DIVA explicitly models and resamples the authoring process itself and reports where the authored sample is thin.

**Why it measures what we claim.** `coverage(d)` measures the representativeness of the authored environments along axis d because the assumption is that the fitted mixture A is a faithful surrogate for the authoring process, so that low coverage means the authored set undersamples a region A considers plausible; this assumption fails when the authors deliberately excluded a region (e.g., no environment with zero colleague dependencies), in which case coverage reflects authoring intent rather than an oversight. `generalization_gap` measures environment-distribution validity because the assumption is that resampled environments passing the unchanged checker are drawn from the same organizational-work distribution as the authored ones, so a large gap means the authored 56 are not representative; this assumption fails when the mixture model extrapolates to axis combinations the checker accepts but that no real company exhibits, in which case the gap reflects model artifacts rather than true distribution shift. `rank_stability` measures whether leaderboard conclusions survive the distribution question because the assumption is that Kendall tau over bootstrap resamples is a sufficient summary of ranking robustness; this assumption fails when two agents are nearly tied on the authored set but diverge sharply on a thin axis, in which case tau understates the instability.

## Contribution

["A distribution-validity auditing framework (DIVA) that treats a benchmark's authored environments as a sample from a fitted authoring process and reports per-axis coverage, resampled generalization gaps, and leaderboard rank stability.", 'The design principle that closed-world programmatic checkers can be reused unchanged as solvability oracles for procedurally resampled environments, decoupling the correctness question from the coverage question.', 'An open coverage report for ORGWorld identifying which authoring axes (colleague-dependency depth, event-arrival rate) are under-covered relative to the fitted authoring distribution.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | ORGWorld 56 authored environments + 2000 resampled | Reuses the exact benchmark whose distribution is audited |
| Primary metric | Rank stability (Kendall tau, bootstrap) | Leaderboard survival is the downstream use of benchmarks |
| Baseline | Nominal authored leaderboard | Tests whether authored ranking is already stable |
| Baseline | Static perturbation (task rewrite, fixed distribution) | Tests whether fixed-distribution perturbation suffices |
| Baseline | Nearest-neighbor density coverage | Tests whether parametric authoring model is needed |
| Ablation-of-ours | DIVA without solvability-checker filtering | Tests whether checker reuse drives coverage signal |

### Why this setup validates the claim

The central claim is that DIVA exposes distributional thinness in a hand-authored agent benchmark that existing evaluation practice cannot see, and that this thinness materially changes leaderboard conclusions. The nominal authored leaderboard establishes the status quo: if ranking is already stable under DIVA resampling, the audit has nothing to add. The static-perturbation baseline is the sharpest test of the design's core distinction — it perturbs tasks while holding the authoring distribution fixed, so if it produces the same rank instability as DIVA, then modeling the authoring process itself is unnecessary and the parametric machinery is unjustified. The nearest-neighbor coverage baseline tests the parametric-vs-nonparametric choice on the same 56 vectors; if it agrees with the mixture model, the parametric assumption is doing no work. The no-checker ablation isolates whether the solvability oracle is load-bearing or merely decorative. Rank stability is the right primary metric because a benchmark's downstream function is ranking agents, so instability there is the failure that matters; a solve-rate gap alone would be interpretable but not consequential. Together these form a falsifiable test: DIVA must produce rank instability that the static baseline does not, concentrated on the axes it flags as under-covered.

### Expected outcome and causal chain

**vs. Nominal authored leaderboard** — On a case where two frontier agents are nearly tied on the authored 56 environments (e.g., a gap of a point or two in solve rate), the baseline reports a confident ranking because it treats 56 hand-authored points as the population. Our method instead resamples 2000 environments from the fitted authoring model and recomputes rankings across bootstrap draws, so near-ties on the authored set are revealed as ties within the resampled distribution. We expect the authored top-3 to remain top-3 but with adjacent pairs swapping rank across draws, so Kendall tau stays high overall yet the specific tied pair shows unstable ordering — a signal the nominal leaderboard cannot express.

**vs. Static perturbation (task rewrite, fixed distribution)** — On a case where the authored set is thin on high event-arrival-rate environments, the baseline rewrites task text but keeps the same axis profile, so agents that fail under event pressure are never stressed and the ranking is unchanged. Our method instead samples event-arrival rates from the fitted mixture, producing environments in the thin region, and agents that degrade there drop in rank. We expect a noticeable tau gap between DIVA and static perturbation on the under-covered axes but parity on well-covered axes — the concentration is the prediction, not a uniform gap.

**vs. Nearest-neighbor density coverage** — On a case where the 56 vectors cluster on five of six axes but spread thinly on colleague-dependency depth, the baseline's nonparametric estimate is dominated by local density and flags almost nothing as under-covered because every point has a neighbor. Our method's mixture model assigns mass to the thin axis via its factorized components and flags it. We expect DIVA to name one or two under-covered axes that the nearest-neighbor baseline misses, with agreement on the axes where the authored set is dense.

### What would falsify this idea

If DIVA's rank instability is uniform across all axes rather than concentrated on the axes it itself flags as under-covered, the mechanism is wrong: the audit would be adding noise rather than detecting thinness. Equally fatal, if the static-perturbation baseline reproduces DIVA's rank instability, then modeling the authoring process adds nothing over fixed-distribution perturbation and the central distinction collapses.

## References

1. ORGWorld: Benchmarking AI Agents as Collaborative Coworkers in Realistic Company Environments
2. WorkArena++: Towards Compositional Planning and Reasoning-based Common Knowledge Work Tasks
3. ST-WebAgentBench: A Benchmark for Evaluating Safety and Trustworthiness in Web Agents
