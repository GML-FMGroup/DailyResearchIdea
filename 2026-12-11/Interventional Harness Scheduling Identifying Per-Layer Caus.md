# Interventional Harness Scheduling: Identifying Per-Layer Causal Effects in Search-Agent Harnesses via Factorial Edit Replay

## Motivation

Across the web-agent literature, harness and scaffold components are treated as engineering knobs whose contribution is read off end-task success, so no method establishes a counterfactual identifiability property for attributing a component edit to answer quality. SearchEvo decomposes the harness into seven layers and orders four Evolvable Execution Layers 'causally', yet its evolution loop applies sequential ledger-guided single-layer edits and diagnoses layers bottom-up from judge-independent execution signals — ranking by correlation, not by identified causal effect. The same structural gap recurs in WebRL (self-evolving curriculum over the whole policy) and AgentOccam (observation/action-space alignment tuned as a monolith): the field's trajectory is toward ever-finer decomposition, but decomposition without interventional sampling leaves the 'causal ordering' stipulated rather than measured.

## Key Insight

Because the four Evolvable Execution Layers are edited through a locked, deterministic evaluation stack (sandbox, zero-cache gateway, judge) that is held fixed during replay, a factorial schedule of layer edits with counterfactual replay of frozen execution traces turns per-layer attribution into an average treatment effect identified by the randomization of the edit schedule rather than by the assumed causal order.

## Method

**FARA (Factorial Attribution of Retrieval-Agent layers)** — an interventional edit-scheduling layer that sits above SearchEvo's seven-layer harness and outputs a per-layer average treatment effect (ATE) table plus a re-ranked edit ledger.

**(A) What it is.** FARA takes as input a frozen SearchEvo harness configuration, a set of practice tasks, and a candidate edit library (one edit per Evolvable Execution Layer: retrieval tools, evidence memory, loop control, research planning); it outputs, for each layer, an estimated ATE on final answer quality together with a variance estimate, plus a repaired ledger ordering that replaces the stipulated causal order.

**(B) How it works.**

```pseudocode
Inputs:
  H            = frozen 7-layer harness (3 Locked Eval Layers + 4 Evolvable Layers)
  T_practice   = practice task set (never the eval set)
  E            = {e_L : L in {retrieval, memory, loop, planning}}  # one candidate edit per layer
  R            = number of randomized schedules (R = 64)
  B            = replay seeds per trace (B = 8)
  seed_base    = fixed integer (e.g., 12345) for reproducible tool-call nondeterminism

Phase 1 — Baseline trace bank (locked eval stack, no edits):
  for t in T_practice:
      tau_t = record_full_trace(H, t, seed=seed_base)   # tool calls, evidence state, loop counters, plan
  Q0 = judge(tau_t) for all t                            # outcome oracle = locked judge layer

Phase 2 — Factorial edit schedule (2^4 full factorial + R-16 randomized replicates):
  S = all 16 subsets of {retrieval, memory, loop, planning}
  S = S + (R - 16) random subsets drawn uniformly
  for s in S:
      H_s = apply_edits(H, {e_L : L in s})     # single-layer edits, no cross-layer rewriting
      for t in T_practice:
          for b in 1..B:
              tau_t^{s,b} = replay(H_s, tau_t, seed=seed_base+b)  # re-execute from edit point forward under fixed seed
          Q_s,t = mean_b judge(tau_t^{s,b})

Phase 3 — Per-layer ATE via schedule randomization:
  for L in {retrieval, memory, loop, planning}:
      ATE_L = mean_{s: L in s} Q_s - mean_{s: L not in s} Q_s
      Var_L = block-bootstrap over tasks (1000 resamples)
  # interaction check: two-way ATE for each pair (L, L') reported alongside

Phase 4 — Ledger repair and acceptance gate:
  rank layers by |ATE_L| / sqrt(Var_L)
  emit repaired_ledger = sorted layers with ATE and CI
  gate: accept an edit e_L only if ATE_L > 0 and 0 not in 95% CI
```

Hyperparameters: R = 64 schedules (16 full factorial + 48 randomized), B = 8 replay seeds per trace to absorb nondeterminism in tool calls, block bootstrap 1000 resamples over the practice-task partition, seed_base = 12345.

**(C) Why this design.** We chose a full 2^4 factorial plus randomized replicates over SearchEvo's sequential ledger-guided single-layer edits because a sequential schedule confounds each layer's effect with the state left by prior edits, so the resulting ledger ranks layers by correlation with cumulative history; the factorial design breaks that confound at the cost of 4× more replay compute per practice task. We chose re-execution from the edit point forward under a fixed random seed over frozen-trace replay because frozen-trace replay conditions on post-treatment state and yields a path-local estimate rather than the layer's total effect; re-execution holds the task and the locked evaluation stack fixed while allowing the edit to propagate through later tool calls, accepting that re-execution cannot capture edits that change the trace's branching structure before the edit point (e.g., a retrieval edit that would have opened a different query path) — this is why we restrict re-execution to single-layer edits and report a two-way interaction ATE as a diagnostic. We chose the locked judge as the outcome oracle rather than as a gate because the gate role discards the magnitude of quality change and only admits/rejects, whereas an ATE needs a continuous outcome; the cost is that judge noise now enters the estimator directly, which we absorb via block bootstrap and the B-seed re-execution. A domain expert would not describe FARA as a variant of VinePPO, Process Reward Models, or SCST/SeqGAN: those methods estimate per-step credit from Monte-Carlo rollouts of a policy, whereas FARA's unit of intervention is a harness layer and its estimator is a schedule-randomized ATE over re-executed trajectories, not a prefix-reward estimator.

**(D) Why it measures what we claim.** The schedule-randomized difference `mean_{s: L in s} Q_s - mean_{s: L not in s} Q_s` measures the causal effect of a layer edit on answer quality because uniform randomization of the edit schedule makes the layer indicator independent of all other layers and of the task, so the difference identifies the ATE under the assumption that the locked evaluation stack is invariant to which layers are edited; this assumption fails when an edit in one layer changes the judge's input distribution in a way the judge was not calibrated for (e.g., a planning edit that produces much longer evidence chains), in which case ATE_L reflects judge-distribution shift rather than layer quality. The re-execution `replay(H_s, tau_t, seed=seed_base+b)` measures the layer's effect on the execution path because re-executing from the edit point forward under a fixed seed makes the edit the sole difference between `tau_t^{s,b}` and `tau_t`; this assumption fails when the edit would have changed an earlier tool call that determines later trace content, in which case re-execution measures a local perturbation rather than the layer's full effect. The block-bootstrap variance `Var_L` measures the sampling uncertainty of the ATE because resampling over the practice-task partition preserves within-task correlation; this assumption fails when practice tasks are not exchangeable with eval tasks (domain shift), in which case `Var_L` understates the true uncertainty on the target distribution.

**(E) Load-bearing assumption (explicit).** FARA's causal claim rests on the assumption that re-executing from the edit point forward under a fixed random seed and a locked tool-cache keyed by (query, timestamp) is a valid substitute for the interventional distribution that would arise from re-executing the agent under that edit, i.e., the layer edit's effect on the execution path is confined to the suffix of the trace after the edit point and does not alter earlier tool calls, query formulation, or branching structure. This is the 'no feedback / no interference' assumption of sequential g-estimation and marginal structural models (Robins 1986; Robins, Hernán & Brumback 2000), and it is known to fail precisely when the treatment affects time-varying confounders that in turn affect later treatment and outcome. In a search agent the harness layers are exactly such time-varying confounders: a retrieval-tool edit changes which documents enter evidence memory, which changes the loop-control decision to continue or stop, which changes the research plan — so re-execution from the edit point forward conditions on post-treatment state and yields a biased, path-local estimate rather than the layer's total effect. The factorial randomization of the edit schedule does not repair this: randomization identifies the ATE only if the outcome under each schedule is well-defined, and re-execution defines a different (truncated) outcome than the true intervention. We therefore restrict the causal claim to 'suffix-local effect of a layer edit conditional on the pre-edit trace' and rename the estimand accordingly (a conditional, not average, treatment effect), and we add a branching-sensitivity diagnostic (Phase 5) that flags layers whose ATE is replay-underestimated.

**(F) Branching-sensitivity diagnostic (Phase 5).** For each layer L, we compute a replay-truncation score:

```pseudocode
Phase 5 — Branching-sensitivity diagnostic:
  for L in {retrieval, memory, loop, planning}:
      # measure how often the edit changes a pre-edit tool call
      delta_L = fraction of tasks t where replay(H_{L}, tau_t, seed=seed_base) 
                diverges from tau_t before the edit point
      # compare suffix-local ATE to full re-execution ATE on a subsample
      ATE_L^full = mean_{s: L in s} Q_s^full - mean_{s: L not in s} Q_s^full
                   where Q_s^full = judge(full_rerun(H_s, t, seed=seed_base))
      truncation_gap_L = ATE_L^full - ATE_L
  flag layers with truncation_gap_L > 0.05 as replay-underestimated
```

We report delta_L and truncation_gap_L alongside the ATE table; layers with delta_L > 0.1 are marked as 'branch-changing' and their ATE is reported as a suffix-local conditional effect, not a total effect.

## Contribution

['FARA, an interventional edit-scheduling layer for search-agent harnesses that replaces sequential ledger-guided edits with a 2^4 factorial-plus-randomized schedule and estimates per-layer average treatment effects via counterfactual replay of frozen traces against a locked evaluation stack.', "A design principle — 'locked eval stack as outcome oracle, randomized edit schedule as identification device' — that converts a stipulated causal ordering among harness layers into a measured ordering with confidence intervals, and a diagnostic two-way interaction ATE that flags when single-layer edits are not separable.", 'A repaired edit ledger format and an open protocol for reporting per-layer ATE tables across the four Evolvable Execution Layers, intended as a reusable attribution artifact for harness-RSI research.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | SearchEvo practice tasks + BrowseComp/WideSearch eval split | Practice/eval separation matches harness-RSI protocol exactly. |
| Primary metric | Answer-quality ATE per layer (judge-scored, continuous) | Magnitude of layer effect, not just accept/reject. |
| Baseline | SearchEvo sequential ledger-guided edits | Tests whether causal ordering beats stipulated order. |
| Baseline | Random-order single-layer edit ledger | Tests whether factorial schedule beats arbitrary ordering. |
| Baseline | Uniform edit-acceptance (no ATE gate) | Tests whether per-layer ATE filtering matters. |
| Ablation-of-ours | FARA without re-execution (frozen-trace replay) | Isolates whether re-execution from edit point is the mechanism. |
| Diagnostic | Branching-sensitivity score delta_L and truncation_gap_L | Quantifies replay truncation per layer. |

### Why this setup validates the claim

The central claim is that SearchEvo's sequential ledger ranks layers by correlation with cumulative edit history, and that a schedule-randomized factorial ATE recovers the causal layer effect instead. The dataset choice matters because FARA's ATE is only meaningful if practice tasks are drawn from the same distribution as the eval tasks; using SearchEvo's own practice set and its BrowseComp/WideSearch eval split preserves exactly the practice/eval boundary the harness-RSI protocol already assumes, so any gain cannot be attributed to task leakage. The primary metric is the per-layer ATE rather than end-task success because the claim is about *magnitude and sign of layer effects*, not aggregate harness quality — a method that reorders the ledger correctly but happens to leave aggregate success flat still validates the causal claim, whereas a method that improves aggregate success without a stable ATE table does not. The three baselines test three distinct sub-claims: SearchEvo's sequential ledger tests the confounding claim directly (if sequential ranking is confounded, its layer ordering should disagree with FARA's ATE ordering on the same layers), the random-order ledger tests whether the ordering itself or the randomization is doing the work, and uniform acceptance tests whether the ATE gate adds anything beyond a reordered ledger. The ablation — frozen-trace replay instead of re-execution from the edit point — is the load-bearing one: it isolates whether the factorial design's gain comes from breaking the sequential confound or merely from more replay compute, since frozen-trace replay with the same 64 schedules shares the compute budget but loses the ability to propagate the edit through later tool calls. The branching-sensitivity diagnostic directly tests the load-bearing assumption by measuring delta_L (fraction of tasks where the edit changes a pre-edit tool call) and truncation_gap_L (difference between full re-execution ATE and suffix-local ATE), flagging layers whose ATE is replay-underestimated.

### Expected outcome and causal chain

**vs. SearchEvo sequential ledger-guided edits** — On a case where the practice task's first edit is a planning edit that happens to inflate evidence-chain length, the baseline's ledger attributes the subsequent retrieval-tool improvement to the planning layer because it only ever observes the post-planning state, so it ranks planning above retrieval. Our method instead randomizes the edit schedule so retrieval is sometimes applied without planning, breaking the state confound, so we expect FARA's ATE ordering to disagree with SearchEvo's ledger ordering on exactly the layers whose edits interact with trace length, with near-parity on single-layer-only tasks.

**vs. Random-order single-layer edit ledger** — On a case where random ordering happens to place the memory edit first for most tasks by chance, the baseline's per-layer estimate is biased toward the memory layer because the schedule is not balanced across subsets, so it over-credits memory. Our method instead uses the full 2^4 factorial plus randomized replicates so each layer appears in exactly half the schedules, making the layer indicator independent of the others, so we expect FARA's ATE estimates to be stable across re-draws of the randomized replicates while the random-order baseline's are not.

**vs. Uniform edit-acceptance (no ATE gate)** — On a case where a loop-control edit has a small positive mean effect but high variance across tasks, the baseline accepts it because its mean is positive, so it commits a noisy edit that degrades some tasks. Our method instead gates on `ATE_L > 0 and 0 not in 95% CI`, so we expect FARA to reject the noisy loop edit and show a gap over the baseline concentrated on the high-variance layer subsets, with parity on layers whose effects are large and stable.

**vs. FARA without re-execution (frozen-trace replay)** — On a case where a retrieval edit would change the branching structure of the trace, the ablation's frozen-trace replay captures only the suffix-local effect and misses downstream path changes, so its ATE estimate is biased toward zero for branch-changing layers. Our method instead re-executes from the edit point forward under a fixed seed, so we expect FARA to produce larger ATE estimates for branch-changing layers, with the branching-sensitivity diagnostic showing delta_L > 0.1 and truncation_gap_L > 0.05 for those layers, confirming that re-execution is necessary for total-effect estimation.

### What would falsify this idea

If FARA's per-layer ATE ordering agrees with SearchEvo's sequential ledger ordering on every layer, the confounding claim is wrong and the factorial schedule adds nothing. If the branching-sensitivity diagnostic shows delta_L ≈ 0 and truncation_gap_L ≈ 0 for all layers, then the load-bearing assumption holds and frozen-trace replay would suffice, undermining the need for re-execution.

## References

1. Rethinking Search Agents Beyond Weights: Harness Evolution via Recursive Self-Improvement
