# Paired Ablation Attribution for Intermediate Signals in Agent Code Generation

## Motivation

Across the agent-code-generation literature, intermediate signals — lessons passed between collaborating code LLMs (Lessons Learned), agentic judge critiques (Agent-as-a-Judge), and the descriptive feedback loops catalogued by Coding2Anything — are assumed to steer code improvement, yet no existing method establishes which specific signal caused a downstream improvement. Lesson banks and judge critiques therefore accumulate spurious signals that cannot be credited or pruned, because aggregate banking and holistic judging collapse many signals into one outcome and thus structurally cannot separate their individual causal contributions.

## Key Insight

A matched-pair difference between two revisions that differ only in the presence of one intermediate signal is an identifiable estimate of that signal's causal effect on code improvement, because holding the base code, task, and all other signals fixed makes the signal the sole varying cause.

## Method

**What it is.** PAAS (Paired Ablation Attribution of Signals) takes a base code artifact, a task specification, and a set of intermediate signals (lessons or judge critiques) produced by any upstream agent, and outputs a per-signal causal-effect score together with a pruned signal set that is then used for the next revision.

**Load-bearing assumption (stated explicitly).** PAAS assumes that a single matched-pair difference tau_i = score(M(t,c0,s_i),U) - score(M(t,c0,EMPTY),U), with the empty-slot control and median over R=3 replicates, isolates the causal effect of signal s_i because LLM sampling noise and prompt-template effects are smaller than and independent of the signal's content effect. This assumption fails when the code LLM's sampling noise exceeds the signal effect, in which case tau_i reflects sampling variance rather than signal causality. To make this assumption checkable rather than assumed away, PAAS measures the sampling-noise floor per task via placebo pairs (empty-slot arm against itself) and requires signal effects to exceed that measured floor before pruning.

**How it works.**

```pseudocode
Input: task t, base code c0, signal set S = {s1..sn}, code LLM M, unit-test suite U, budget k,
       replicates m=5, placebo replicates m0=5, seed set Sigma={1..m}
1. Baseline revision:  c_base <- M(t, c0)                      # no signals
2. Noise-floor calibration (placebo pairs):
     for r in 1..m0:
         c_placebo_r <- M(t, c0, EMPTY; seed=r)              # empty-slot arm against itself
     floor_t <- 95th percentile of |score(c_placebo_r,U) - score(c_placebo_r',U)| over all placebo pairs (r,r')
3. For each signal s_i in S (paired, order randomized with seed r):
     for r in 1..m:
         c_i_r     <- M(t, c0, s_i; seed=r)                  # include s_i only
         c_base_r  <- M(t, c0, EMPTY; seed=r)                # matched control, same prompt template
         delta_i_r <- score(c_i_r, U) - score(c_base_r, U)   # matched-pair difference
     tau_i <- mean_r delta_i_r                               # paired mean difference
     CI_i  <- bootstrap 95% CI of tau_i over the m paired deltas (1000 resamples)
4. Prune: S_keep <- { s_i : lower_bound(CI_i) > floor_t }   # CI excludes zero AND exceeds measured noise floor
5. Combined revision: c_final <- M(t, c0, S_keep)
6. Output (c_final, {tau_i}, {CI_i}, floor_t, S_keep)

score(c, U) = fraction of unit tests in U passed by c, computed by the
              interpreter used for the task (pytest for Commit0-style tasks)
```

Budget k bounds |S| by subsampling signals uniformly; m=5 replicates per arm, m0=5 placebo replicates, and a bootstrap 95% CI are fixed, not tuned per task. The pruning rule uses the lower confidence bound rather than the point estimate tau_i > 0.0, so a signal is kept only when its effect is distinguishable from the measured sampling-noise floor.

**Why this design.** We chose a paired per-signal ablation over the aggregate lesson-banking of Lessons Learned because banking mixes signals into one revision and therefore cannot separate their effects, accepting the cost that PAAS requires |S| extra generations per revision. We chose a matched control revision with the identical prompt template and an empty signal slot over reusing the pre-signal base code because the empty-slot control isolates the signal content rather than the act of prompting, accepting the cost of one extra generation per signal. We chose a confidence-interval lower bound over a fixed theta=0.0 threshold because a fixed rule is reproducible but ignores the measured sampling-noise floor, accepting that weak-but-real signals whose CI overlaps the floor are discarded. We chose m=5 paired replicates and a bootstrap CI over a single generation because unit-test pass counts are noisy under sampling, accepting a 5x generation cost per arm. We chose a placebo-pair noise floor over an assumed noise level because the floor is measured on the same task and model, accepting m0 extra generations per task. A domain expert would not describe PAAS as a variant of Lessons Learned, because Lessons Learned banks and selects lessons by aggregate team performance whereas PAAS intervenes on each signal individually and reports a matched-pair causal effect; nor is it a variant of Agent-as-a-Judge, which scores whole trajectories holistically rather than isolating one critique's effect.

**Why it measures what we claim.** The matched-pair difference tau_i = mean_r [score(M(t,c0,s_i;seed=r),U) - score(M(t,c0,EMPTY;seed=r),U)] measures the causal effect of signal s_i on code improvement because the assumption that the only varying input between the two revisions is the content of s_i makes the difference attributable to s_i; this assumption fails when the code LLM's sampling noise exceeds the signal effect, in which case tau_i reflects sampling variance rather than signal causality, which is why we take the mean over m=5 paired replicates, report a bootstrap 95% CI, and require the lower bound to exceed the placebo-pair noise floor floor_t. The unit-test pass fraction score(c,U) measures downstream code improvement because the assumption that unit tests are a faithful proxy for task completion makes pass fraction equivalent to improvement; this assumption fails when unit tests are incomplete or gameable, in which case score reflects test-passing rather than correct implementation. The pruning rule S_keep = {s_i : lower_bound(CI_i) > floor_t} measures signal usefulness because the assumption that a positive matched-pair effect exceeding the measured noise floor implies genuine contribution makes this criterion equivalent to usefulness; this assumption fails when a signal's effect is positive only in combination with another signal (interaction effects), in which case S_keep reflects marginal rather than joint usefulness.

## Contribution

['PAAS, a counterfactual signal-ablation protocol that converts any intermediate signal (lesson or judge critique) into an identifiable per-signal causal-effect score via matched-pair revision differences.', 'A pruning rule that uses the per-signal effect scores to filter signal banks before the combined revision, replacing aggregate lesson banking with an intervention-based selection criterion.', 'An analysis protocol that reports which signals in Lessons-Learned-style banks and Agent-as-a-Judge-style critiques carry positive matched-pair effects versus which are spurious.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Commit0 library-generation tasks | Multi-stage feedback, unit-test validation matches signal-revision loop |
| Primary metric | Unit-test pass fraction after combined revision | Directly scores downstream code improvement from pruned signals |
| Baseline | Aggregate lesson-banking (Lessons Learned) | Tests whether per-signal attribution beats mixed-signal revision |
| Baseline | Unpruned all-signals revision | Tests whether pruning removes harmful or noisy signals |
| Baseline | Random-signal-subset revision | Tests whether selection is causal rather than budget artifact |
| Ablation-of-ours | PAAS with CI-based pruning replaced by shuffled-signal control | Tests whether matched-pair tau drives the gain |
| Ablation-of-ours | PAAS with placebo-pair noise floor disabled (CI lower bound > 0 only) | Tests whether noise-floor calibration is necessary |

### Why this setup validates the claim

The central claim is that per-signal matched-pair causal effects identify which upstream signals actually improve code, and that pruning by these effects yields better revisions than mixing all signals or banking lessons by aggregate performance. Commit0 is the right testbed because it supplies a specification, an interactive environment, and unit tests that score each revision, so the same score function used inside PAAS also serves as the external outcome metric — no proxy mismatch. The aggregate lesson-banking baseline tests the sub-claim that attribution beats mixing: if banking already captured signal value, PAAS's per-signal tau adds nothing. The unpruned all-signals baseline tests the pruning sub-claim: if keeping every signal did as well, pruning is unnecessary. The random-subset baseline tests whether gains come from causal selection or merely from budget reduction. The shuffled-signal ablation is the diagnostic core: it breaks the pairing between signal content and tau, so any gain that survives shuffling is sampling noise, not causality. The noise-floor-disabled ablation tests whether the placebo-pair calibration is doing work beyond a simple CI-excludes-zero rule. Unit-test pass fraction is the correct metric because it is exactly the quantity PAAS optimizes and the quantity the task defines as success.

### Expected outcome and causal chain

**vs. Aggregate lesson-banking (Lessons Learned)** — On a case where a signal set mixes one high-value lesson with several plausible-but-inert ones, banking produces a single revision that dilutes or contradicts the useful lesson because it cannot separate individual effects. Our method instead scores each signal against a matched empty-slot control and keeps only signals whose CI lower bound exceeds the measured noise floor, so we expect a noticeable pass-fraction gap on mixed-quality signal sets and parity when all signals are uniformly good.

**vs. Unpruned all-signals revision** — On a case where one signal is actively misleading (e.g., suggests an API shape that fails the spec's tests), the unpruned revision regresses because the harmful signal enters the combined prompt with equal weight. Our method assigns that signal a negative tau and prunes it, so we expect the gap to concentrate on tasks whose signal sets contain at least one negative-tau signal, with parity on clean signal sets.

**vs. Random-signal-subset revision** — On a case where the budget k forces subsampling, random selection keeps signals in proportion to their frequency rather than their effect, so it captures useful signals only by chance. Our method subsamples uniformly but then prunes by the CI-based criterion, so we expect PAAS to exceed random selection by roughly the mass of positive-tau signals discarded by random draws, with the gap shrinking as k approaches |S|.

**vs. PAAS with shuffled-signal control** — On a case where signal content is shuffled across the signal set, the pairing between signal content and tau is broken, so any pass-fraction gain that survives shuffling is sampling noise rather than causality. We expect the shuffled control to fall to the level of the unpruned baseline, confirming that the matched-pair tau is doing the causal work.

**vs. PAAS with placebo-pair noise floor disabled** — On a case where the sampling-noise floor is high relative to signal effects, disabling the floor allows weak-but-noisy signals to pass the CI-excludes-zero rule. We expect the disabled-floor variant to keep more signals and achieve lower pass fraction than full PAAS, with the gap concentrated on tasks where floor_t is large.

### What would falsify this idea

If PAAS's gain over unpruned and random-subset baselines is uniform across tasks rather than concentrated on tasks whose signal sets contain negative- or near-zero-tau signals, then the matched-pair tau is not doing the causal work and the improvement is a budget or prompting artifact. Equally, if the shuffled-signal ablation matches PAAS, the pairing assumption fails and tau reflects sampling variance rather than signal content.

## References

1. Coding2Anything
