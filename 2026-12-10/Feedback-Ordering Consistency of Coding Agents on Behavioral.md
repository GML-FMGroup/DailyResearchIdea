# Feedback-Ordering Consistency of Coding Agents on Behavioral Specifications

## Motivation

Existing repository-level code-generation benchmarks evaluate agents under a single fixed feedback regime: Spec2Repo scores agents from a behavioral specification and empty workspace with no feedback schedule at all, while ConvCodeWorld and Commit0 model feedback as a pre-generated or scripted sequence rather than a signal whose ordering is itself a variable. This means the field cannot distinguish an agent that genuinely improves as feedback is progressively refined from one that merely happens to score well under whichever schedule the benchmark designer chose, so reported capability is confounded with schedule design. The root cause is structural: no benchmark treats the feedback schedule as an independent axis, so monotonicity of capability under refinement ordering is simply untested rather than measured and found absent.

## Key Insight

If an agent's induced reasoning actually integrates feedback, then its per-capability pass set must be nested (monotone) under refinement of the feedback schedule, so the degree of set-theoretic nesting across schedules is a schedule-free invariant of the agent rather than a property of any single benchmark run.

## Method

**What it is.** FOCUS (Feedback-Ordering Consistency Under Specification) is a harness that takes each Spec2Repo task, fixes the behavioral specification and empty workspace, and re-runs the same agent under a family of feedback schedules that differ only in *what signal is revealed, when, and in what order*. Its inputs are (task, agent, schedule) and its outputs are per-capability pass vectors, a schedule-lattice, and an ordering-consistency score (OCS) per agent.

**Load-bearing assumption (stated explicitly).** FOCUS assumes that if schedule S_j is a refinement of S_i in the lattice (S_i <= S_j), then any capability the agent passes under S_i it could in principle also pass under S_j, so the observed pass set under S_i should be a subset of that under S_j. This assumption fails when the agent's stochastic decoding causes a capability to pass under S_i by luck and fail under S_j, or when the schedules differ in turn budget or context length rather than only in revealed signals. To make the assumption testable, the lattice is a *signal-only* partial order: all schedules use the same turn budget B=5, the same maximum context length (4096 tokens of feedback history, truncated oldest-first), and the same decoding configuration (temperature 0.2, top_p 0.95, fixed random seed per run). Schedules that reveal fewer signals spend the extra turns on null feedback (an empty string appended to the history) so that turn count and context length are matched across all comparable pairs. OCS is computed with a chance correction described below, and a seed-stability gate excludes capabilities whose pass status is not stable across seeds.

**How it works.**

```pseudocode
# Inputs: Spec2Repo tasks T (150 tasks, 5 langs), agent A, capability set C_t (1,962 total)
# Signal pool per task: SA = static-analysis diagnostics, EX = execution/unit-test results
#   (both restricted to the declared public interface, as in Spec2Repo)
# Fixed across all schedules: B=5 turns, max context 4096 tokens, temperature 0.2, top_p 0.95

SCHEDULES(t):
  S0 = WITHHELD            # no signal; turns 2..5 receive null feedback (empty string)
  S1 = EX_ONLY_LAST        # all execution results revealed once at turn 5; turns 1..4 null
  S2 = SA_THEN_EX          # SA at turn 2, EX at turn 4; other turns null
  S3 = EX_THEN_SA          # EX at turn 2, SA at turn 4; other turns null
  S4 = ADAPTIVE            # pre-registered injection order from pilot difficulty ranking
                           #   (see below); inject SA or EX on the capability with lowest
                           #   pilot pass-rate at each turn; budget B=5 turns
  S5 = ADAPTIVE_REVERSED   # same injection set as S4, order reversed

PILOT_DIFFICULTY(t):        # run once per task with agent A, S0, 3 seeds
  rank capabilities by mean pass rate ascending; ties broken by capability id
  store the ranking; S4 and S5 use this fixed ranking, not the live pass-rate

RUN(t, A, S):
  attempts = []
  for turn in 1..5:
     code = A.generate(spec(t), feedback_history)
     attempts.append(evaluate(code, public_interface_tests(t)))
     if S reveals signal at turn: feedback_history += reveal(S, turn, diagnostics(t, code))
     else: feedback_history += ""          # null feedback to match context length
  return pass_vector(t) in {0,1}^{|C_t|}   # capability passes iff ALL its tests pass

SEED_STABILITY_GATE:
  for each capability c and schedule S, run k=3 seeds
  keep c in OCS only if pass status is identical across all 3 seeds for every schedule
  report the fraction of capabilities excluded per agent as a diagnostic

OCS(A) = mean over task pairs (S_i <= S_j in refinement lattice) of
         [ |pass(A,S_i) AND pass(A,S_j)| / |pass(A,S_i)|  -  E_null ] / [1 - E_null]
         where E_null is the mean nesting ratio computed on 100 label-permuted
         pass vectors at matched budget (permute capability labels within each task)
         # 1.0 = perfect monotone above chance; 0.0 = chance-level nesting

ORDER_RESIDUAL(A) = mean over tasks of |FCR(A,S4) - FCR(A,S5)|,
         computed only on capabilities where the injected signal multiset is identical
         (logged and checked for overlap; tasks with <90% overlap are flagged)

REPORT: OCS(A), per-schedule FCR(A,S), seed-exclusion rate, schedule-lattice plot of
        chance-corrected OCS vs. refinement rank, and ORDER_RESIDUAL(A)
```

The refinement lattice is defined by set inclusion on revealed signals with turn budget and context length held fixed: S0 <= S1 <= S2 <= S4, and S0 <= S1 <= S3 <= S4, with S4 and S5 incomparable (same signal set, different order). OCS is computed only over comparable pairs; S4-vs-S5 gaps are reported separately as an *order-sensitivity* residual.

**Why this design.** We chose a fixed, enumerable schedule family over a learned or free-form feedback policy because the research question is whether capability is monotone under *refinement*, which requires a partial order the experimenter controls; the cost is that the six schedules may not cover every realistic developer workflow. We chose set-theoretic nesting of capability pass-vectors over comparing aggregate FCR numbers because aggregate scores can rise under a schedule while individual capabilities flip from pass to fail, which is exactly the non-monotonicity we want to detect; the cost is that nesting is a strict criterion that will look harsh on noisy agents. We chose a pre-registered, agent-independent injection order derived from a pilot difficulty ranking over a live adaptive selector because it guarantees that S4 and S5 deliver the identical signal multiset, so the order residual is not confounded by selector divergence; the cost is that the pilot ranking may be stale for agents that differ from the pilot agent. We chose chance-corrected OCS over the raw nesting ratio because the raw ratio is driven below 1.0 by sampling variance alone; the cost is that the null model (label permutation) may not capture all sources of variance. A domain expert would not describe this as a variant of ConvCodeWorld: ConvCodeWorld varies *feedback type* within a pre-generated log and reports rank correlation between a static and dynamic version, whereas FOCUS holds the signal pool fixed and varies only its *ordering across a controlled refinement lattice*, measuring chance-corrected nesting of pass sets rather than correlation of scores.

**Why it measures what we claim.** The chance-corrected nesting ratio measures *feedback-integration monotonicity* because the assumption is that a refinement-comparable schedule S_j reveals a strict superset of signals at matched turn budget and context length, so any capability the agent can pass under S_i it could in principle also pass under S_j; this assumption fails when the agent's stochastic decoding causes a capability to pass under S_i by luck and fail under S_j, in which case the ratio reflects sampling variance rather than non-monotone reasoning (we mitigate by fixing temperature and top_p, averaging over k=3 seeds, applying the seed-stability gate, and subtracting the label-permutation null E_null). The order-sensitivity residual between S4 and S5 measures *order-dependence of induced reasoning* because the assumption is that the two schedules deliver the identical multiset of signals (guaranteed by the pre-registered pilot ranking), so any FCR gap is attributable to ordering alone; this assumption fails when the pilot ranking produces different injected capability sets under the reversed order, in which case the gap reflects different signal content rather than pure order (we log the injected capability sets and flag tasks with <90% overlap). The per-schedule FCR measures *raw capability under a fixed regime* because it inherits Spec2Repo's capability-grouped all-tests-pass definition; this assumption fails when capabilities share tests, in which case FCR double-counts shared failures.

## Contribution

(1) A feedback-schedule harness and refinement lattice for Spec2Repo that makes the feedback schedule an explicit experimental axis while holding the behavioral specification and public-interface test suite fixed. (2) An ordering-consistency score (OCS) defined as set-theoretic nesting of per-capability pass vectors across comparable schedules, plus an order-sensitivity residual between equal-signal-set schedules, yielding a schedule-free characterization of an agent's feedback integration. (3) An empirical characterization of whether frontier coding agents' capability is monotone under feedback refinement, and where it breaks.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | Spec2Repo (150 tasks, 5 langs, 1,962 capabilities) | Fixed behavioral specs with capability-grouped tests |
| Primary metric | Chance-corrected ordering-consistency score (OCS) over refinement lattice, with seed-stability gate | Detects non-monotone capability flips above sampling variance, not aggregate drift |
| Baseline | Spec2Repo single-shot (S0, no feedback, B=5 with null feedback) | Tests whether feedback at all helps at matched budget |
| Baseline | ConvCodeWorld static-log feedback replay | Tests whether ordering matters beyond signal content |
| Baseline | Uniformly-timed EX feedback (S1, B=5) | Tests whether pre-registered adaptive placement beats bulk reveal |
| Ablation-of-ours | FOCUS with S4/S5 order-residual removed | Tests whether order-sensitivity is real or noise |
| Ablation-of-ours | FOCUS with raw (uncorrected) nesting ratio | Tests whether chance correction changes the conclusion |
| Diagnostic | Seed-exclusion rate per agent | Reports fraction of capabilities failing the k=3 stability gate |

### Why this setup validates the claim

The central claim is that capability under feedback is not monotone in refinement, and that ordering — not just signal content — drives measurable pass-set divergence. Spec2Repo is the right substrate because it fixes the specification and empty workspace, so the only manipulated variable is the feedback schedule; its capability-grouped all-tests-pass definition gives us the pass vectors over which nesting is computed. OCS is the correct metric because aggregate FCR can rise while individual capabilities flip, which is precisely the failure the claim predicts; a mean-score metric would average that away, and the chance correction subtracts the nesting expected under a label-permutation null so that sampling variance is not mistaken for non-monotonicity. The S0 baseline tests the trivial sub-claim (feedback helps at all) at matched turn budget and context length, the ConvCodeWorld replay baseline tests whether our ordering manipulation adds anything beyond reusing pre-generated feedback logs, and the uniform-EX baseline isolates pre-registered adaptive placement from mere multi-turn access. The ablation removes the S4/S5 residual, so if OCS gains survive its removal, the ordering effect is not an artifact of the adaptive selector; the raw-ratio ablation shows whether chance correction is load-bearing. Together these form a falsifiable test: if chance-corrected OCS is near 1.0 for all agents and the S4/S5 residual is negligible relative to seed-to-seed variance, the non-monotonicity claim fails.

### Expected outcome and causal chain

**vs. Spec2Repo single-shot (S0)** — On a task where a capability requires reasoning about a complex code path the agent cannot infer from the spec alone, S0 produces a submission that passes the easy capabilities but fails the deep ones because it never observes execution. Our method instead reveals execution results and static diagnostics across turns at the same total budget, letting the agent localize the failing capability and revise, so we expect chance-corrected OCS to be high for the S0-to-S1 pair (near-monotone, few flips above the permutation null) but a large FCR gap between S0 and the refined schedules concentrated on the hard-capability subset.

**vs. ConvCodeWorld static-log replay** — On a multi-turn task where feedback arrives in a fixed pre-generated order, the replay baseline improves FCR but shows weak sensitivity to reordering because its logs were not built to nest. Our method instead constructs schedules by set inclusion over the same signal pool at matched budget, so any capability passed under S_i must be passable under the superset S_j, and we expect the replay baseline to show a lower chance-corrected OCS with flips scattered across capability tiers, while FOCUS concentrates non-monotone flips on the low-coverage capabilities where the agent is weakest.

**vs. Uniformly-timed EX feedback (S1)** — On a task with a budget of five turns, uniform EX reveal spends turns re-confirming already-passing capabilities, so the agent stalls on the one weak capability because its mechanism ignores the pilot difficulty ranking. Our method instead injects signal on the lowest-pilot-pass-rate capability at each turn, concentrating budget where it matters, so we expect S4 to beat S1 on FCR for the bottom capability quartile with rough parity on the top quartile, and a small but nonzero S4-vs-S5 residual indicating order-dependence, with the injected capability sets overlapping at >=90% on the tasks retained for the residual.

### What would falsify this idea

If chance-corrected OCS is uniformly near 1.0 across all agents and schedules, or if the S4-vs-S5 order-sensitivity residual is indistinguishable from seed-to-seed sampling variance on the same capability sets, then capability is effectively monotone under refinement and ordering does not induce reasoning divergence — the central claim is wrong. A uniform FCR gain across capability tiers rather than concentration on the predicted weak-capability subset would likewise falsify the causal story.

## References

1. Spec2Repo: Benchmarking Coding Agents on Software Generation from Behavioral Specifications
