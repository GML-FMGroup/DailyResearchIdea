# Residual-Gain Calibration of Continuous Kernel Evolution Benchmarks

## Motivation

Benchmarks for autonomous kernel optimization report raw migration time, correctness, and speed, but those quantities conflate architectural re-engineering with syntactic translation and memorized rewrites; C2A-Kernel-Bench (E1) establishes objective measures for CUDA-to-Ascend migration yet, as its abstract-only evidence shows, reports no control condition, reference baselines, or calibration, so its continuous-evolution feedback signal cannot distinguish genuine capability from porting. The same structural gap recurs in KernelBench (E4), where frontier models match the PyTorch baseline in under 20% of cases and results improve with execution/profiling feedback, yet the benchmark's difficulty scale and discriminative validity remain unanchored to a translation control. Without a calibrated instrument, raw task scores across benchmarks and capability tiers are not comparable, and the field cannot tell whether progress reflects better optimization or easier tasks.

## Key Insight

Because syntactic translation is a correctness-preserving baseline that shares the same source code, target hardware, and validation harness as re-engineering, the residual of migration time and speedup over that control isolates architectural re-engineering capability, and stratifying tasks by the control-vs-re-engineering separation yields a capability scale that is invariant to task difficulty and memorization.

## Method

**What it is.** Residual-Gain Calibration (RGC) is a scoring instrument for C2A-Kernel-Bench that takes the 115 CUDA/Triton-to-Ascend 910B3 tasks and outputs, per task, a calibrated residual-gain score for migration time and speedup, a difficulty tier, and a memorization-adjusted capability estimate. It is not a new kernel optimizer; it is a measurement protocol that turns raw benchmark scores into a capability discriminator.

**Load-bearing assumption (stated explicitly).** RGC assumes that a correctness-preserving syntactic-translation port of a CUDA/Triton kernel to Ascend 910B3 exists, is runnable and correctness-valid on essentially all 115 tasks, and constitutes a well-defined, non-optimized 'translation floor' whose subtraction leaves only architectural re-engineering capability. Because C2A-Kernel-Bench's own abstract (E1) states that moving from NVIDIA's unified SIMT model to Da Vinci's decoupled matrix/vector pipelines with explicit on-chip memory management and cross-pipeline synchronization 'requires deep algorithmic re-engineering rather than syntactic translation', a purely syntactic port is generally not a valid, runnable, correctness-preserving program on the target. RGC therefore does not assume a single canonical port exists; it defines the floor distributionally (Phase 1) and treats tasks where no correctness-valid port can be produced as a separate 'translation-infeasible' stratum rather than discarding them, so the capability scale is defined over the full 115-task distribution.

**How it works.**

```pseudocode
INPUT: T = 115 migration tasks (source CUDA/Triton, Ascend 910B3 target)
       A = agent under evaluation
       C = syntactic-translation control family: k = 3 fixed, documented
           correctness-only port procedures (C1: direct SIMT-to-Da Vinci
           syntactic mapping; C2: compiler-only port via the Ascend compiler
           with no manual tiling; C3: naive hand port with default tile
           sizes and no explicit on-chip memory management)
       R = matched reference agents across capability tiers (3 tiers: R_low,
           R_mid, R_high; R_low = an open-source agent with no profiling
           access, R_mid = an open-source agent with profiling access,
           R_high = a human-written optimized kernel per task)
       P = memorization probe set (held-out + perturbed kernel variants)
       PILOT = stratified 15-task subset (5 low / 5 mid / 5 high by source
               kernel complexity) used to validate the three linking
               assumptions before scaling to all 115 tasks

PHASE 0 — Pilot validation of linking assumptions (15 tasks)
  for each task t in PILOT:
      run C1(t), C2(t), C3(t); record correctness and time
      # (a) control correctness rate and speed distribution
      # (b) Spearman correlation between c_time(t) and upstream source
      #     optimization level (proxy: source kernel's achieved fraction of
      #     peak FLOPs on the NVIDIA GPU, from the upstream repo)
      # (c) for each perturbed variant t', check that the optimal kernel
      #     structure is preserved: the fastest of {C1,C2,C3} on t' uses the
      #     same tile/memory-placement pattern as on t (manual check, 15 tasks)
  if control correctness rate < 0.5 on PILOT: report and revise C family
  if |Spearman(c_time, upstream_opt_level)| > 0.7: flag control as
      upstream-confounded and report per-task control variance
  if perturbation changes optimal structure on > 2/15 tasks: revise
      perturbation operator before Phase 5

PHASE 1 — Distributional control floor
  for each task t in T:
      run C1(t), C2(t), C3(t) on Ascend 910B3 with the benchmark's
      validation harness; record c_correct_i(t), c_time_i(t), c_speed_i(t)
      for i in {1,2,3}
      valid(t) = {i : c_correct_i(t) is true}
      if valid(t) is non-empty:
          c_time(t)  = min_{i in valid(t)} c_time_i(t)    # best-of-k floor
          c_speed(t) = max_{i in valid(t)} c_speed_i(t)
          control_var(t) = std_{i in valid(t)} c_time_i(t) / c_time(t)
          stratum(t) = 'translation-feasible'
      else:
          stratum(t) = 'translation-infeasible'
          # do NOT discard; floor is estimated from reference agents below
  # control-vs-control variance is reported as a calibration statistic:
  # median control_var(t) over translation-feasible tasks

PHASE 2 — Reference-agent baselines
  for each tier r in R:
      run r on T under identical time budgets and profiling access
      record r_time(t), r_speed(t), r_correct(t)
  fit per-task tier curve: tier_score(t, r) = normalized(r_time, r_speed)
  # for translation-infeasible tasks, define the floor as the slowest
  # correctness-valid reference-agent port:
  #   c_time(t)  = max_{r in R, r_correct(t)} r_time(t)
  #   c_speed(t) = min_{r in R, r_correct(t)} r_speed(t)
  # and mark these tasks with stratum(t) = 'translation-infeasible'

PHASE 3 — Residual gains for agent A
  for each task t in T:
      run A(t); record a_time(t), a_speed(t), a_correct(t)
      if not a_correct(t): residual_gain(t) = 0
      else:
          g_time(t)  = (c_time(t)  - a_time(t))  / c_time(t)     # >0 means faster than floor
          g_speed(t) = (a_speed(t) - c_speed(t)) / c_speed(t)    # >0 means faster than floor
          residual_gain(t) = w_t * g_time(t) + w_s * g_speed(t)  # w_t = w_s = 0.5

PHASE 4 — Difficulty stratification
  for each task t:
      sep(t) = mean_{r in R} residual_gain(t, r)   # control-vs-re-engineering separation
      tier(t) = quantile_bin(sep(t), bins=[low, mid, high])   # 3 tiers, equal-count
  report per-tier mean residual_gain(A) and a tier-weighted capability score
  # tier weights = inverse of tier size, normalized so each tier contributes
  # 1/3 of the capability score

PHASE 5 — Memorization probe
  for each task t:
      construct perturbed variant t' (renamed symbols, reordered blocks,
      altered tile sizes by +/- 1 power of two)
      run A on t'; record residual_gain(t')
      mem_gap(t) = residual_gain(t) - residual_gain(t')
  capability_estimate(A) = tier_weighted_residual_gain(A) - lambda * mean(mem_gap)
  # lambda = 1.0 (fixed; reported alongside unadjusted estimate)
```

**Why this design.** We chose a syntactic-translation control over a random or naive-port baseline because the control shares the exact source code, target hardware, and validation harness with the re-engineering condition, so the residual isolates architectural work rather than confounds from task difficulty or harness differences, accepting the cost that the control must be runnable and correctness-valid on every task. Because E1 states that syntactic translation is generally not a valid program on Da Vinci, we replaced the single control with a best-of-k distributional floor (k=3 documented procedures) and a separate translation-infeasible stratum, accepting the cost of 3x control compute and the risk that the floor is implementer-dependent, which we report as control-vs-control variance. We chose matched reference agents across capability tiers over a single strong baseline because a single baseline cannot reveal whether residual gains are monotone in capability, accepting the cost of extra compute and the risk that tier assignment is itself noisy. We chose a held-out/perturbed memorization probe over a pure held-out split because perturbation preserves task identity while breaking surface memorization, accepting the cost that perturbation may inadvertently change difficulty and must be validated in Phase 0. We chose quantile-binned difficulty tiers derived from control-vs-re-engineering separation over fixed human difficulty labels because separation is measured, not annotated, accepting the cost that tiers are benchmark-relative rather than absolute. A domain expert would not describe this as a variant of KernelBench-style pass@k or speedup-threshold scoring (E4), because those report raw task scores with no translation control, no tier calibration, and no memorization correction; RGC's object is the residual and its calibration, not the raw score.

**Why it measures what we claim.** The residual gain g_time(t) measures architectural re-engineering capability because the syntactic-translation control is assumed to be a correctness-preserving port that performs no architectural re-engineering, so any time reduction beyond it must come from re-engineering; this assumption fails when the control is itself already optimized by the upstream source or when the agent's gain comes from harness tricks, in which case the residual reflects porting efficiency or harness exploitation rather than re-engineering. The separation sep(t) measures task difficulty because it is assumed that tasks where reference agents show large control-vs-re-engineering separation require more architectural work; this assumption fails when reference agents share a blind spot, in which case sep(t) reflects reference-agent coverage rather than intrinsic difficulty. The memorization gap mem_gap(t) measures memorization because perturbation is assumed to break surface memorization while preserving the underlying kernel task; this assumption fails when perturbation changes the optimization problem, in which case the gap reflects perturbation-induced difficulty rather than memorization. The tier-weighted capability estimate measures capability because tier weights are assumed to equalize task difficulty across the benchmark; this assumption fails when tier bins are unbalanced, in which case the estimate reflects tier composition rather than capability. Each of these three linking assumptions is checked in Phase 0 on the 15-task pilot: control non-optimization via the Spearman correlation between c_time and upstream optimization level, separation-as-difficulty via the monotonicity of sep(t) across the three reference tiers, and perturbation-as-memorization via the manual check that the optimal kernel structure is preserved on t'.

**Inputs:** 115 C2A-Kernel-Bench tasks, best-of-k syntactic-translation control runs (k=3), matched reference-agent runs (3 tiers), perturbed variants, 15-task pilot measurements. **Outputs:** per-task residual gains, control-vs-control variance, difficulty tiers, translation-infeasible stratum, memorization-adjusted capability estimate.

## Contribution

(1) Residual-Gain Calibration (RGC), a scoring instrument for C2A-Kernel-Bench that pairs the 115 migration tasks with a syntactic-translation control, matched reference-agent baselines across capability tiers, and a held-out/perturbed memorization probe, reporting migration-time and speedup as residual gains over the control with quantile-binned difficulty tiers. (2) A design principle: anchoring continuous-evolution feedback to control-referenced residuals and separation-derived tiers rather than raw task scores, yielding a capability scale that is comparable across tasks and capability tiers. (3) A reproducible calibration protocol and analysis of where the control-vs-re-engineering separation assumption and the perturbation-preserves-task assumption fail, with concrete diagnostics for detecting those failures.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
|------|--------|-----------|
| Dataset | C2A-Kernel-Bench, 115 tasks; first experiment scoped to a stratified 25-task subset (8 low / 8 mid / 9 high by source kernel complexity), full 115-task run pre-registered as follow-up | Real CUDA/Triton-to-Ascend migrations; subset makes the study runnable within normal resources |
| Pilot | 15-task stratified subset (5/5/5) measuring (a) control correctness rate and speed distribution, (b) Spearman correlation between control time and upstream source optimization level, (c) whether perturbed variants preserve optimal kernel structure | Validates the three linking assumptions before scaling |
| Primary metric | Residual-gain capability estimate (tier-weighted, memorization-adjusted) | Isolates re-engineering beyond the translation floor |
| Baseline | Best-of-k syntactic-translation control (k=3: direct syntactic mapping, compiler-only port, naive hand port) | Defines the correctness-valid translation floor distributionally; control-vs-control variance reported as a calibration statistic |
| Baseline | Raw speedup / pass@k scoring | Tests whether calibration adds discriminative power |
| Baseline | Uncalibrated residual gain | Tests tier-weighting and memorization correction |
| Ablation-of-ours | RGC without memorization probe | Isolates the memorization-adjustment contribution |
| Ablation-of-ours | RGC with single control (C1 only) vs. best-of-k floor | Tests whether the distributional floor changes the residual and whether the residual is invariant to control implementation |
| Reference tiers | R_low (open-source agent, no profiling), R_mid (open-source agent, profiling access), R_high (human-written optimized kernel per task) | Cheaper proxy for the three-tier reference curve on the 25-task subset |
| Compute budget | 25 tasks x 3 controls x 3 reference tiers x 2 agents x 2 variants (original + perturbed) = 900 kernel runs; estimated 40-60 GPU-hours on 8x H100 plus Ascend 910B3 access | Concrete resource estimate |

### Why this setup validates the claim

The central claim is that raw benchmark scores conflate architectural re-engineering with porting efficiency, task difficulty, and memorization, and that a calibrated residual isolates the former. The syntactic-translation control is the linchpin: it shares source code, target hardware, and validation harness with the re-engineering condition, so subtracting it removes task-difficulty and harness confounds and leaves only architectural work. Because E1 states that syntactic translation is generally not a valid program on Da Vinci, the control is a best-of-k distributional floor over three documented procedures, with control-vs-control variance reported as a calibration statistic and translation-infeasible tasks kept as a separate stratum rather than discarded. Raw speedup/pass@k scoring is the foil that tests whether calibration actually changes the ranking of agents — if RGC's capability estimate orders agents differently from raw scores, and that ordering tracks the reference tier curve, the calibration is doing real work. The uncalibrated residual baseline tests whether tier-weighting and memorization correction matter beyond a simple control subtraction. The ablation without the memorization probe tests whether the perturbation adjustment is necessary or merely cosmetic. The single-control ablation tests whether the residual is invariant to which control implementation is used. Residual gain is the right metric because it is zero for a correct syntactic port and positive only when an agent exceeds the translation floor, making it directly sensitive to the effect we claim to measure.

### Expected outcome and causal chain

**vs. Best-of-k syntactic-translation control** — On a task where the upstream CUDA kernel relies on NVIDIA's unified SIMT model and the Ascend Da Vinci architecture requires decoupled matrix/vector pipelines with explicit on-chip memory management, the control produces a correct but slow port because it performs only syntactic translation with no algorithmic re-engineering. Our method instead scores the agent's excess over this floor, so the control's own slowness becomes the denominator rather than a confound. We expect the control to sit at residual gain near zero by construction, with agents showing a clear positive spread concentrated on tasks whose separation scores are high. On the pilot we expect control correctness rate to be below 1.0 (E1 implies syntactic translation often fails), which is why the floor is best-of-k and translation-infeasible tasks are retained as a stratum; we expect control-vs-control variance to be non-trivial and to be reported per task.

**vs. Raw speedup / pass@k scoring** — On a task where the upstream source is already well-optimized and the syntactic port is fast, raw speedup rewards an agent that merely ports efficiently, while on a task with a poor translation floor raw speedup is dominated by task difficulty. The baseline produces a ranking that mixes porting efficiency, task difficulty, and memorization because it has no translation control, no tier calibration, and no memorization correction. Our method instead subtracts the per-task translation floor and weights by measured separation, so we expect agent rankings to diverge from raw-score rankings specifically on tasks where the control floor is unusually high or low, and to align more closely with the reference tier curve.

**vs. Uncalibrated residual gain** — On a benchmark where tier bins are unbalanced and some tasks are near-duplicates of public kernels, the uncalibrated residual produces a capability estimate that reflects tier composition and surface memorization because it applies uniform weights and no perturbation probe. Our method instead applies tier weights equalizing difficulty and subtracts a memorization gap measured on perturbed variants. We expect the calibrated estimate to reduce the gap between agents that differ only in memorization exposure, while preserving the ordering of agents that differ in genuine re-engineering capability.

**vs. Single-control RGC (C1 only)** — On tasks where C1 fails correctness, the single-control residual is undefined and the task is discarded, truncating the distribution to the easy subset; on tasks where C1 is unusually slow, the residual is inflated. Our method uses the best-of-k floor and retains translation-infeasible tasks with a reference-agent-derived floor, so we expect the single-control ablation to show a systematically higher residual on the easy subset and a missing stratum, while the best-of-k residual is stable across control implementations (low rank correlation change between C1-only and best-of-k residuals on translation-feasible tasks).

### What would falsify this idea

If the calibrated capability estimate orders agents identically to raw speedup scoring across all tasks, or if the memorization gap is near zero for every agent on every perturbed variant, then the residual calibration is not discriminating anything beyond the raw score and the central claim fails. Likewise, if residual gains are uniform across difficulty tiers rather than concentrated where control-vs-re-engineering separation is high, the separation-based difficulty stratification is not capturing architectural work; and if the pilot shows control correctness rate near zero or control time strongly correlated with upstream optimization level, the translation-floor assumption is falsified and the instrument must be revised before scaling.

## References

1. C2A-Kernel-Bench: Benchmarking Continuous Kernel Evolution for CUDA-to-Ascend Migration
