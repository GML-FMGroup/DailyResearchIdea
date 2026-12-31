# Gate-Failure Attribution and Step Re-entry for Long-Horizon Multimodal Agent Evaluation

## Motivation

Existing multimodal agent benchmarks grade trajectories only at terminal deliverables, so a failed gate or missing artifact collapses an entire long-horizon run into an undifferentiated zero. This structural property recurs across Omni Agents' Last Exam, where 70.5% of zero scores come from missing deliverables or failed verification gates, and across VideoWebArena, AgentStudio, and VisualAgentBench, which likewise report terminal success while decomposing abilities only through separate auxiliary datasets or post-hoc analyses. Because the verifier emits no dependency-linked attribution, the benchmark cannot distinguish an early asset or tool-invocation error from a late packaging error, and agents cannot re-enter at the failing step.

## Key Insight

A gate failure is attributable to a unique earliest upstream decision only if the verifier's checks are expressed as monotone Boolean predicates over a recorded dependency graph, so that the first unsatisfied predicate defines a stable repair frontier and all downstream failures are consequences rather than independent causes.

## Method

**What it is.** GateTrace is a host-side diagnostic and repair contract layered on OmniALE's existing verifier suite. Its inputs are the recorded agent trajectory (ordered tool invocations, intermediate assets with content hashes, and project-state snapshots) plus the verifier's gate outcomes; its outputs are a structured failure attribution naming the earliest causal decision, asset, or tool invocation for each failed gate, a per-step diagnostic score, and an actionable repair signal that lets the agent resume from the attributed step instead of restarting the episode.

**Load-bearing assumption (stated explicitly).** GateTrace assumes that each OmniALE gate's checks can be expressed as monotone Boolean predicates over a recorded, acyclic, complete dependency graph of trajectory steps, so that the earliest unsatisfied predicate (or earliest hash mismatch) is a unique, stable causal attribution of the gate failure and re-executing from that step restores all downstream gates. This assumption is not guaranteed by OmniALE's hybrid verifier (integrity checks, project re-rendering, deterministic metrics, multimodal judging) and is expected to fail when a downstream step compensates for an upstream defect (e.g., a re-render that repairs a malformed asset) or when unrecorded external state (GPU-side caches, specialist-model nondeterminism) influences downstream gates. GateTrace therefore treats attribution as a hypothesis to be calibrated, not a theorem: Phase 1 records the dependency map and predicate order, Phase 2 records the first unsatisfied predicate, and a calibration audit (Phase 0 below) measures how often that first-unsatisfied-predicate step is in fact the step whose repair flips the gate.

**How it works.**

```pseudocode
Input: trajectory T = [(step_i, action_i, tool_i, asset_hashes_i, state_i)]_{i=1..N}
       gate suite G = {g_1..g_M}  (integrity, re-render, deterministic metric, multimodal judge)
       dependency map D: each gate g -> set of trajectory steps it reads
       gate_type(g) in {deterministic, multimodal_judge}

Phase 0  Calibration audit (precondition, run once before the main experiment)
  Sample S = 40 OmniALE zero-score episodes, stratified by gate type
    (20 deterministic-gate failures, 20 multimodal-judge failures)
  For each episode and each failed gate g:
    Manually author D[g] and the ordered checker predicates p_{g,j}
    Record whether a locatable first-unsatisfied predicate exists
  Report coverage_rate = fraction of failed gates with a locatable predicate,
    separately for deterministic and multimodal_judge gates
  Report authoring cost = person-hours per gate type per task
  Gate the main experiment on coverage_rate(deterministic) >= 0.70;
    multimodal_judge gates are marked non-attributable and excluded from
    Phase 3 attribution (they still contribute to terminal score)

Phase 1  Dependency-graph construction (per task, host-side, once)
  For each gate g in G:
    D[g] = { steps whose produced assets/state are read by g's checks }
    Order D[g] by step index; record the checker predicate p_{g,j} at each step
    Record gate_type(g); if multimodal_judge, mark g as non-attributable

Phase 2  Gate evaluation and predicate trace
  For each g in G:
    Evaluate g on final deliverables -> pass/fail
    If fail and gate_type(g) == deterministic:
      Replay g's checker predicates along D[g] in step order
      Record first step j* where p_{g,j} = false  (monotone predicate)
      Store (g, j*, failed_predicate, observed_vs_expected)
    If fail and gate_type(g) == multimodal_judge:
      Store (g, non_attributable, judge_rationale)

Phase 3  Failure attribution
  Build failure set F = {(g, j*)} from Phase 2 (deterministic gates only)
  For each (g, j*):
    upstream(g, j*) = steps in D[g] with index < j* that produced inputs consumed at j*
    attribute(g) = argmin_{s in upstream(g,j*)} step_index(s) whose asset hash
                   differs from the reference-valid hash recorded by the checker
    if no hash mismatch: attribute(g) = j*  (decision-level failure)
  Deduplicate: if multiple gates attribute to the same step s, merge into one
  attribution record with the union of failed predicates

Phase 4  Structured failure record and repair signal
  For each attribution record a = (step s, action a_s, tool t_s, failed_predicates P):
    emit {
      step_index: s,
      failing_component: (asset_hash | tool_invocation | decision),
      failed_predicates: P,
      observed: values at s,
      expected: reference-valid values from checker,
      repair_signal: {
        reentry_point: s,
        required_asset_contract: schema + hash constraints for outputs of s,
        blocked_downstream_gates: gates whose D[g] contains s,
        suggested_tool: t_s if tool_invocation failure else null
      }
    }

Phase 5  Step-level diagnostic scoring
  For each step s:
    n_gates(s) = |{g : s in D[g] and gate_type(g) == deterministic}|
    n_attributed(s) = |{a : a.step == s}|
    step_score(s) = 1 - n_attributed(s) / max(1, n_gates(s))
  episode_diagnostic_score = mean_s step_score(s)
  terminal_score = existing OmniALE 100-point verifier score (unchanged)
  Report both; diagnostic score is not substituted for terminal score

Phase 6  Re-entry loop (evaluation mode)
  Agent receives failure record a, resumes at reentry_point s with
  required_asset_contract, re-executes steps s..N, host re-runs Phases 2-5
  Max 3 repair rounds per episode (budget matched to OmniALE's three rounds)
```

**Why this design.** We chose to express every deterministic gate as a monotone Boolean predicate over a recorded dependency graph rather than as a free-form LLM critique of the trajectory, because free-form critique cannot guarantee a unique earliest failing step and would reintroduce the attribution ambiguity the method is meant to remove; the cost is that gates must be authored with explicit dependency maps, which is laborious for the multimodal-judge gates — hence Phase 0 measures authoring cost and Phase 2 marks multimodal-judge gates non-attributable rather than forcing them into the predicate trace. We chose hash-based asset matching over semantic similarity to identify upstream causes, because professional audio-visual pipelines propagate exact artifacts and semantic similarity would conflate an intentionally altered asset with an erroneous one; the cost is that legitimate nondeterministic renders must be canonicalized before hashing. We chose to keep OmniALE's 100-point terminal score unchanged and report the diagnostic score alongside it rather than replacing it, because terminal production readiness remains the benchmark's target construct and replacing it would make results incomparable to the 17 published configurations; the cost is two numbers per episode. This is not a Process Reward Model or a VinePPO-style Monte-Carlo prefix value: those estimate expected future success from a prefix, whereas GateTrace deterministically localizes a realized gate failure to the earliest violated predicate in a known dependency graph and emits a re-entry contract, so a domain expert would not describe it as a variant of step-value estimation.

**Why it measures what we claim.** The quantity `attribute(g) = argmin step_index with hash mismatch` measures causal responsibility for gate g because the assumption that a gate's checker predicates are monotone in step order and read only assets in D[g] makes the earliest unsatisfied predicate a necessary condition for the failure; this assumption fails when a downstream step can compensate for an upstream defect (e.g., a re-render that fixes a malformed asset), in which case the attributed step reflects the last uncorrected defect rather than the original cause — Phase 0's coverage audit and the defect-injection experiment measure how often this holds. The quantity `step_score(s) = 1 - n_attributed(s)/n_gates(s)` measures per-step diagnostic reliability because the assumption that gates are conditionally independent given the trajectory makes the fraction of gates attributed to s an unbiased estimate of s's failure contribution; this assumption fails when many gates read the same asset, in which case step_score reflects gate redundancy rather than step quality. The `repair_signal.reentry_point` measures recoverability because the assumption that re-executing from s with the asset contract restores all downstream gates holds only if the dependency graph is acyclic and complete; this assumption fails when an unrecorded external state (e.g., a GPU-side cache) influences downstream gates, in which case re-entry reflects a partial repair. The `episode_diagnostic_score` measures failure-attributable progress because the assumption that attribution records cover all gate failures makes the mean step score track how much of the pipeline is gate-consistent; this assumption fails when a gate fails without a locatable predicate, in which case the score reflects verifier coverage rather than agent progress.

## Contribution

(1) GateTrace, a host-side diagnostic and repair contract that converts terminal gate failures into dependency-linked, step-level attributions with re-entry repair signals, extending OmniALE's verifier without altering its terminal scoring. (2) The design principle that monotone Boolean gate predicates over a recorded dependency graph yield a unique earliest causal step, enabling recoverable evaluation loops and per-step diagnostic scoring alongside terminal outcome scores. (3) A structured failure-record schema and repair-signal protocol reusable across long-horizon multimodal agent benchmarks that share terminal-outcome verification.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | OmniALE 88-task suite | Same benchmark, same 100-point verifier, comparable to 17 configs |
| Primary metric | Terminal score gain under repair budget | Terminal readiness is the target construct, not diagnostics |
| Baseline | OmniALE three-round resubmission | Tests whether attribution beats blind retry |
| Baseline | Free-form LLM critique repair | Tests whether deterministic localization beats critique |
| Baseline | No-repair single pass | Tests whether re-entry itself matters |
| Baseline | Spectrum-based fault localization (SBFL) on same dependency graph | Tests what monotone-predicate attribution adds beyond generic localization |
| Ablation-of-ours | GateTrace without hash attribution | Tests whether earliest-hash localization is the active ingredient |
| Ablation-of-ours | GateTrace with multimodal-judge gates forced into predicate trace | Tests whether excluding non-attributable gates matters |
| Calibration | Phase 0 audit on 40 stratified zero-score episodes | Measures locatable-predicate coverage before main run |
| Calibration | Defect-injection study: 30 tasks × 3 injected upstream defects | Measures attribution accuracy against ground truth |

### Why this setup validates the claim

The central claim is that deterministic, dependency-graph failure attribution plus a re-entry contract converts OmniALE's 70.5% zero-score mass into recovered terminal score, and that this gain is specifically attributable to localization rather than to extra attempts. OmniALE's own three-round resubmission baseline isolates the value of *more tries*; a free-form LLM-critique repair baseline isolates the value of *localized attribution* over unstructured feedback; the no-repair baseline fixes the floor. The SBFL baseline — Ochiai-style suspiciousness scoring over the same dependency graph, ranking steps by gate-failure co-occurrence — isolates what the monotone-predicate earliest-defect formulation adds beyond generic fault localization. The ablation — GateTrace with attribution disabled, keeping only the gate-failure record and re-entry point — is the decisive control: if it matches full GateTrace, the hash-based earliest-defect localization is not doing the work and the claim collapses to "more repair rounds help." Terminal score is the right primary metric because the idea explicitly refuses to substitute the diagnostic score for the benchmark's target construct; a gain on step_score alone with no terminal movement would be a diagnostic curiosity, not a benchmark improvement. Because all arms run on the identical 88 tasks, identical unified GPU environment, and identical 100-point verifier, any terminal-score difference is attributable to the repair signal rather than to task or grader differences. The Phase 0 audit and defect-injection study are preconditions: if locatable-predicate coverage on deterministic gates is below 0.70, or if injected-defect attribution accuracy is near chance, the expected gain is not supported and the main run is reported as a negative result.

### Expected outcome and causal chain

**vs. OmniALE three-round resubmission** — On a case where the first round fails a re-render gate because an intermediate audio asset was written with the wrong sample rate and the agent's blind retry re-runs the whole pipeline from a fresh state, the baseline resubmits a full episode and frequently reproduces the same defect because nothing tells it which step to change. Our method instead traces the checker predicates along the gate's dependency map, attributes the failure to the asset-producing step, and hands back a re-entry point plus a schema-and-hash contract for that asset, so the retry edits one step rather than replaying the episode. We expect a noticeable terminal-score gain concentrated on tasks whose zero scores stem from missing deliverables or failed verification gates — the 70.5% mass — with rough parity on tasks that already pass, and a modest gap on perception-limited tasks where the defect is a judgment error rather than an asset contract violation.

**vs. Free-form LLM critique repair** — On a case where several gates fail simultaneously and share an upstream asset, the critique baseline returns a prose diagnosis that names symptoms ("final render does not match the brief") without a unique earliest failing step, so the agent either restarts the episode or patches a downstream artifact. Our method instead merges the multi-gate failure set into one attribution record keyed to the earliest hash mismatch in the union of dependency maps, giving a single re-entry point and the union of failed predicates. We expect the gap to be largest on multi-gate failure episodes and to shrink toward parity on single-gate failures, where even a prose critique points at the right step; the observable signal is a subset interaction, not a uniform lift.

**vs. No-repair single pass** — On a case where the agent's first pass produces a structurally valid but contract-violating asset, the single-pass baseline stops at the failed gate with no signal to act on, so the episode terminates at a zero or partial score. Our method's contribution here is purely the re-entry contract: the agent resumes at the attributed step with the required asset schema and hash constraints rather than restarting. We expect the no-repair arm to sit at the published frontier range (top configuration near 62/100) while GateTrace moves upward only on episodes where the first-pass defect is a locatable predicate violation; episodes failing on unlocatable multimodal-judge gates should show little movement, which is the coverage boundary we predict rather than a uniform improvement.

**vs. SBFL on same dependency graph** — On a case where a single upstream asset defect causes three downstream gates to fail, SBFL ranks steps by failure co-occurrence and can nominate a step that is merely correlated with failures (e.g., a late packaging step that reads the defective asset) rather than the step that produced it. Our method instead uses the ordered predicate trace to pick the earliest unsatisfied predicate and the hash mismatch to pick the producing step, so the re-entry point is the producer rather than a consumer. We expect GateTrace to beat SBFL on multi-gate episodes with a shared upstream cause and to match SBFL on single-gate episodes, where co-occurrence and predicate order agree; the observable signal is again a subset interaction.

### What would falsify this idea

If the ablation without hash attribution matches full GateTrace on terminal score, or if the gain over blind resubmission is uniform across single-gate and multi-gate failures rather than concentrated on multi-gate and asset-contract episodes, then the claimed mechanism — earliest-defect localization — is not what produces the improvement and the idea is wrong. Likewise, if terminal score rises while the fraction of zero scores from missing deliverables or failed verification gates does not fall, the repair signal is not reaching the failure mode it targets; and if the Phase 0 audit shows locatable-predicate coverage below 0.70 on deterministic gates or the defect-injection study shows attribution accuracy near chance, the load-bearing monotonicity assumption is empirically false and the method's expected gain is unsupported.

## References

1. Omni Agents' Last Exam
