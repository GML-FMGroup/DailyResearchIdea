# Context-Sufficiency Auditing for History-Removed Repository Benchmarks

## Motivation

Repository-level software engineering benchmarks now assume that the retained source tree supplies enough context for an agent to reconstruct a correct solution, yet none of them test that assumption. MedSWE-Bench (E1) deliberately deletes repository history and withholds governing formulas inside offline containers, and RepoGraph (E4) assumes a static repository-level code graph is sufficient navigation context for SWE-bench-style tasks; both inherit the same unexamined premise that the surviving structure is context-complete. When history removal silently destroys a dependency or formula that the task actually requires, a failed solve is scored as a model-capability gap rather than as a broken benchmark item, so the meta-level defect is that benchmark validity is contingent on an invariant nobody measures.

## Key Insight

A task's solvability under history removal is only meaningful if it equals its solvability under full history; this equality is an empirically checkable invariant, and tasks that violate it are contaminated items rather than hard items.

## Method

## Context-Sufficiency Audit (CSA)

**(A) What it is.** CSA is a pre-deployment audit procedure that takes a history-removed benchmark task (repository snapshot, hidden checks, omitted-formula prompt) and outputs a per-task label `context-sufficient` / `history-dependent` plus the specific removed artifacts responsible. It does not train anything; it intervenes on the repository state and re-solves.

**(B) How it works.**

```pseudocode
INPUT: task t = (repo_snapshot S_off, hidden_checks H, prompt P)
       full_history H_full (available to benchmark authors, not agents)
       reference solver family M_ref = {m1, m2}   # k=2, fixed, non-frontier
       graph extractor G (RepoGraph-style static code graph over S_off)

PHASE 1  context decomposition
  C_graph  <- G(S_off)                      # structure-only context
  C_hist   <- H_full \ S_off                 # removed history delta
  C_full   <- S_off + C_hist

PHASE 2  reference solves (each solver, each context, n=3 seeds, temp=0.2)
  for ctx in {C_graph, S_off, C_full}:
     for m in M_ref:
        r[m,ctx] <- solve(m, P, ctx, H)     # pass@1 on hidden checks
  p_graph <- mean_m r[m,C_graph]
  p_off   <- mean_m r[m,S_off]
  p_full  <- mean_m r[m,C_full]

PHASE 3  sufficiency test (paired, same tasks, same solvers)
  delta_hist <- p_full - p_off              # history contribution
  delta_str  <- p_off  - p_graph            # structure contribution
  if p_off >= tau_abs (tau_abs=0.6) and |delta_hist| <= tau_hist (tau_hist=0.10):
        label <- context-sufficient
  elif delta_hist > tau_hist:
        label <- history-dependent      # solvability depends on removed history
  else:
        label <- under-determined       # structure insufficient, history unhelpful

PHASE 4  localization of the responsible removed artifact
  for each removed artifact a in C_hist (ranked by graph-distance to files
      touched by H, restricted to top-5 nearest):
        re-solve m1 with S_off + {a} only, n=3
        if pass rate rises by >= tau_attr (0.15): record a as causal artifact
  OUTPUT: label, delta_hist, delta_str, ranked causal artifacts
```

**(C) Why this design.** We chose an intervention-based re-solve over a static heuristic such as "does the prompt mention a formula?" because the quantity that matters is whether the missing artifact changes solvability, not whether it is textually absent, accepting the cost that every task must be solved three times per solver in three contexts. We chose a fixed non-frontier reference solver family over the frontier models MedSWE-Bench evaluates because frontier models may reconstruct removed context from parametric memory, which would mask a history dependence and inflate the sufficiency estimate, accepting the cost that our deltas are measured on weaker solvers than the benchmark targets. We chose the graph-only context arm C_graph over simply comparing full versus removed history because it isolates the RepoGraph-style assumption that structure alone carries context, accepting the cost that the graph extractor's own recall becomes a confound we must report. We chose a thresholded paired comparison over a learned classifier over task features because a classifier would reproduce the descriptor-plus-nearest-neighbor retrieval shape and would not establish the counterfactual; the paired intervention is what a retrieval baseline cannot produce. A domain expert would not describe CSA as a variant of RepoGraph: RepoGraph adds navigation context to improve solving, whereas CSA removes and restores context to test whether solving is even well-posed.

**(D) Why it measures what we claim.** `delta_hist = p_full - p_off` measures history dependence of solvability because the only difference between the two arms is the removed history, under the assumption that the reference solver family is deterministic enough across seeds that the paired difference is not seed noise; this assumption fails when a solver is near its capability floor on a task, in which case delta_hist reflects floor effects rather than history dependence. `delta_str = p_off - p_graph` measures whether retained repository structure is context-sufficient because the graph arm removes prose and non-structural files while keeping the code graph, under the assumption that the graph extractor faithfully represents the structure an agent would navigate; this assumption fails when the extractor misses cross-language or generated-code edges, in which case delta_str reflects extractor recall rather than structural sufficiency. The per-artifact attribution rise in pass rate measures causal responsibility of a removed artifact because restoring exactly one artifact holds all else fixed, under the assumption that artifacts are separable; this assumption fails when two removed artifacts are jointly necessary, in which case attribution underestimates each and the task is flagged under-determined rather than history-dependent.

**(D′) Load-bearing assumption and its calibration.** The load-bearing assumption is that the paired difference `delta_hist = p_full - p_off`, measured with the fixed non-frontier reference solver family M_ref, isolates the causal contribution of removed history rather than reflecting the reference solvers' capability floor, so that a near-zero `delta_hist` can be read as evidence that the retained context is sufficient. To bound this assumption we run a memorization probe: for each task, we ask each reference solver to reproduce the removed artifacts in `C_hist` from parametric memory alone (no repository context, prompt: "Reproduce the following removed artifact from memory: <artifact identifier>"), and we compute `p_mem` = fraction of artifacts reproduced exactly or with correct governing formula. We require `p_mem <= 0.10` for the reference family to be considered non-memorizing; if `p_mem > 0.10` for a task, we flag that task's `delta_hist` as potentially masked by memorization and report it separately. Additionally, we calibrate the capability floor by measuring each reference solver's pass rate on a set of 20 held-out trivial tasks (single-line edits with full context) and require `p_floor >= 0.80`; if a solver falls below this floor on a task, we exclude that solver's contribution to `delta_hist` for that task and note the exclusion. These probes are run once per task and do not alter the main solve grid.

## Contribution

(1) A context-sufficiency invariant and an intervention-based audit procedure (CSA) that labels history-removed benchmark tasks as context-sufficient, history-dependent, or under-determined by comparing paired reference solves across graph-only, structure-only, and full-history contexts. (2) A design principle for history-removed repository benchmarks: offline-container tasks must satisfy a measured sufficiency threshold before their solve rates can be interpreted as capability, with per-artifact attribution identifying which removed history is load-bearing. (3) A reusable audit harness and reporting schema (per-task labels, delta_hist, delta_str, ranked causal artifacts) applicable to MedSWE-Bench and other repository-level benchmarks.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | MedSWE-Bench history-removed tasks (81) | Tasks already strip history and governing formulas. |
| Primary metric | Per-task CSA label agreement with held-out re-solve outcome | Labels must predict actual solvability shifts. |
| Baseline | Static prompt-absence heuristic | Tests whether textual absence alone suffices. |
| Baseline | Frontier-model solve rate (GPT-6.2 Sol, Claude Fable 5) | Tests whether parametric memory masks history dependence. |
| Baseline | RepoGraph-style graph-only solving | Tests whether structure alone carries context. |
| Ablation-of-ours | CSA without Phase-4 artifact attribution | Isolates value of causal localization. |
| Validation solver family | Independent non-frontier family M_val = {m3, m4} (different from M_ref) | Breaks circularity: labels from M_ref, validation from M_val. |
| Validation context | Disjoint seed set (seeds 100-102) and independently constructed C_full/C_off arms | Ensures held-out outcome is not generated by same contexts. |
| Memorization probe | Reference solvers reproduce removed artifacts from memory alone | Bounds the load-bearing assumption that M_ref does not memorize. |
| Capability floor calibration | 20 trivial tasks with full context | Excludes floor effects from delta_hist. |

### Why this setup validates the claim

The central claim is that a history-removed benchmark task can be mislabeled solvable when its solvability actually depends on removed artifacts, and that only an intervention-based re-solve can detect this. The static prompt-absence heuristic tests the sub-claim that textual absence is not the right signal: if it matched CSA labels, the intervention would be unnecessary. The frontier-model baseline tests the sub-claim that parametric memory masks history dependence: if frontier solve rates already track CSA's history-dependent labels, the masking concern is unfounded. The graph-only baseline tests the RepoGraph-style assumption that structure suffices. The ablation tests whether Phase-4 localization adds diagnostic value beyond the binary label. The primary metric — agreement between CSA labels and an independent held-out re-solve outcome on the same tasks — is the right one because it directly asks whether the audit's counterfactual prediction holds, which a static descriptor cannot produce. To avoid circularity, the held-out re-solve outcome is generated by an independent solver family M_val (m3, m4) using disjoint seeds (100-102) and independently constructed context arms, so that agreement is not trivially high due to shared solvers or contexts. The memorization probe and capability floor calibration directly bound the load-bearing assumption that delta_hist isolates history dependence rather than memorization or floor effects.

### Expected outcome and causal chain

**vs. Static prompt-absence heuristic** — On a case where the omitted formula is absent from the prompt but reconstructible from retained docstrings or type signatures, the heuristic flags the task as history-dependent because it only checks textual presence. Our method instead re-solves with and without the removed artifact and finds delta_hist near zero because the solver recovers the formula from structure, so we expect a noticeable disagreement between the heuristic and CSA labels concentrated on tasks with residual structural cues, and near-parity on tasks where the formula is truly unrecoverable.

**vs. Frontier-model solve rate** — On a case where a governing formula was removed but appears in pretraining data, a frontier model solves the task at a rate comparable to the full-history arm because its parametric memory substitutes for the removed artifact. Our method instead uses a fixed non-frontier reference family whose solve rate drops sharply when history is removed, so we expect frontier solve rates to sit well above CSA's p_off on history-dependent tasks, producing a visible gap between frontier accuracy and the CSA sufficiency estimate specifically on the subset CSA labels history-dependent.

**vs. RepoGraph-style graph-only solving** — On a case where the required change spans generated code or cross-language edges the extractor misses, the graph-only arm underperforms not because structure is insufficient but because extractor recall fails. Our method instead reports delta_str alongside extractor recall diagnostics, so we expect CSA to attribute low graph-arm performance to extractor recall rather than to structural insufficiency on those tasks, yielding a distinguishable pattern where delta_str is large but the causal artifacts are structural rather than historical.

### What would falsify this idea

If CSA labels fail to predict held-out re-solve outcomes better than the static prompt-absence heuristic — i.e., if label agreement is uniform across history-dependent and context-sufficient subsets rather than concentrated where the predicted failure mode occurs — then the intervention adds no diagnostic value over a cheap descriptor. Similarly, if frontier solve rates track CSA's p_off closely on tasks CSA labels history-dependent, the masking premise is wrong and the audit's central motivation collapses.

## References

1. MedSWE-Bench: A Benchmark for Biomedical Software Engineering Agents
