# Invertible Execution Contracts for Localized Repair in Video Production Agents

## Motivation

Approval-Bound Execution in UniVA-Skill gates each media call on a single human-approved plan version, so an observed output failure cannot be traced back to the plan element that caused it; the abstract reports exactly such a failure at 12.75 s in the chase film without any mechanism to localize or repair it. The same structural gap recurs across the field: persistent world models such as Learning 3D Persistent Embodied World Models diagnose compounding errors and insufficient memory, and Deep Video Discovery searches and plans over long video, but neither maintains an invertible map from generated output back to the responsible planning decision. Because the plan-to-execution relation is one-way and non-invertible, repair can only be done by re-planning and re-approving the whole film, which destroys the accountability and editability that UniVA-Skill's own motivation names.

## Key Insight

Every media call and state transition is recorded with the exact plan-node version and frozen prompt that produced it, so an output check violation can be inverted along that provenance map to a unique responsible plan element, and re-freezing only that sub-plan yields a new plan version that is provably identical to the approved version on every unaffected shot.

## Method

**What it is.** Repair-Closed Execution Contracts (RCEC) extend UniVA-Skill's Skill-to-Workflow Planning and Approval-Bound Execution with a provenance map from plan nodes to media calls and state transitions, a failure-inversion operator, and a sub-plan re-approval path. Inputs: the approved execution contract (plan version `v`, frozen prompts, output checks), the state ledger of media calls and state transitions, and an output-check or state-ledger violation report. Outputs: a localized failure attribution (a set of plan nodes, not necessarily a singleton), a new plan version `v'` differing from `v` only on the affected sub-plan, and a re-execution record for the affected sub-plan that preserves `v` for all unaffected shots.

**Load-bearing assumption (stated explicitly).** RCEC assumes that the plan-to-execution relation is a deterministic, invertible function: each generated output is produced solely by its recorded plan-node version and frozen prompt hash, so the ledger interval containing the violation timestamp uniquely identifies the responsible plan element, and prompt-hash backward reachability captures the complete set of cross-shot dependencies. This assumption is known to be false for video diffusion outputs, which are conditioned on prior frames, latent state, and shared conditioning, so the 'latest writer' is not the cause. RCEC therefore does not rely on a singleton inversion: it inverts to the full backward-reachable dependency closure over the ledger (including `state_before`/`state_after` references and shared conditioning handles, not just prompt hashes) and re-freezes that closure as one atomic sub-plan. Cross-shot continuity violations will localize to multi-node sets rather than a unique node. A tool-capability check is run before re-freezing so that violations attributable to the media tool are routed to a tool-failure branch instead of being 'repaired' by prompt revision. The claim of provable identity on unaffected shots is dropped in favor of an empirically verified non-regression check.

**How it works.**

```pseudocode
# Inputs: contract v (nodes N, frozen prompts P, checks C, conditioning handles H),
#         ledger L
# Each ledger entry: (call_id, node_id, node_version, prompt_hash, cond_handles,
#                     state_before, state_after, output_ref)
# cond_handles = set of shared conditioning handles (character/style/latent refs)
#                referenced by the call, recorded at execution time

1. DETECT violation r = (check c, time t, output_ref o)
   # e.g. output check 'pursuit persists across cuts' fails at t = 12.75 s

2. INVERT r -> responsible plan element set
   candidates = { entry e in L : o in e.output_ref and c applies to e.node_id }
   if |candidates| == 1: node = candidates[0].node_id
   else: node = argmax_{e in candidates} ( t in [e.state_before.t, e.state_after.t] )
   # tie-break: the latest state transition whose interval contains t
   # NOTE: `node` is the seed of the closure, not the final attribution

3. LOCALIZE sub-plan S(node) as the backward-reachable dependency closure
   S = node plus every node reachable by backward traversal over:
       (a) prompt-hash references in the contract,
       (b) state_before/state_after references in L,
       (c) shared cond_handles recorded on any ledger entry for a node in S
   # S is a set; cross-shot continuity violations yield |S| > 1
   # unaffected nodes U = N \ S keep plan version v

4. TOOL-CAPABILITY CHECK before re-freezing
   if violation r is attributable to a media-tool limitation
      (e.g. the tool cannot render the required action/framing at any prompt):
       route r to tool-failure branch; do NOT revise P(n) for n in S
   else: proceed to step 5

5. RE-FREEZE S only
   for each n in S:
       P'(n) = revise(P(n), violation=r, attribution=S)   # planner revision
       C'(n) = tighten_or_add_check(C(n), r)
   v' = v with S replaced by (P', C'); version tag v' = v + 1

6. APPROVAL-BOUND EXECUTION on v'
   for each n in S: require human approval signature on v' before media call
   for each n in U: reuse approval signature on v (hash of P(n) unchanged)
   re-run media calls for S; append to ledger L with node_version = v'

7. VERIFY closure
   re-run all checks C on affected outputs; if pass, mark r resolved
   else return to step 2 with the new violation (bounded to 3 iterations)
   # non-regression check: re-run checks C on unaffected outputs U and record
   # whether any previously passing check now fails (empirical, not provable)
```

**Why this design.** We chose a recorded provenance map over post-hoc attribution by a learned classifier because the plan-to-call relation is deterministic at execution time—each media call is issued from exactly one plan node version—so inversion is exact rather than probabilistic, accepting the cost that provenance must be logged at every call and that the ledger becomes a hard dependency. We chose sub-plan re-freezing with version-hash preservation over full re-planning because it keeps unaffected shots' approvals valid, accepting the cost that the dependency set S must be computed conservatively and may over-include nodes when prompts share references. We chose human approval on the re-frozen sub-plan over automatic re-execution because the original contract's accountability guarantee is that a person approved every frozen prompt, accepting the cost of an extra approval round-trip per repair. This is not a variant of retrieval-augmented generation (as in the VRAG mechanism of Learning World Models for Interactive Video Generation) or of agentic search (as in Deep Video Discovery): those retrieve or search over content, whereas RCEC inverts an execution ledger to a plan element and re-freezes a versioned sub-plan, a structural operation those systems do not perform.

**Why it measures what we claim.** The provenance-map inversion `node = argmax_{e in candidates}(t in interval(e))` measures failure attribution correctness because the assumption that each media call's output is produced solely by its recorded node version and prompt hash makes the interval containing t the causal origin of the violation; this assumption fails when a downstream node reuses or blends an upstream output, in which case the metric reflects the latest writer rather than the true cause. The sub-plan dependency set `S` measures repair locality because the assumption that prompt-hash backward reachability captures all cross-shot dependencies makes `S` the minimal re-freeze set; this assumption fails when two shots share a latent style or character reference not expressed in prompt hashes, in which case `S` under-covers and unaffected shots silently change. The closure iteration count measures repair completeness because the assumption that a re-frozen prompt can satisfy the tightened check makes convergence a signal of correct localization; this assumption fails when the violation is caused by a media-tool limitation rather than the plan, in which case the count reflects tool capability rather than plan quality. The brief-criteria pass rate measures 'repair restores approved intent' because the assumption that the 16 criteria are a complete and stable operationalization of intent and that re-rolling variance is controlled makes a criterion-level pass pattern attributable to localization; this assumption fails when criteria are under-specified or stochastic generation causes pass-rate noise unrelated to localization, in which case the pass rate reflects re-roll variance rather than repair quality.

## Contribution

(1) Repair-Closed Execution Contracts (RCEC), a provenance-map and sub-plan re-freezing mechanism that makes Approval-Bound Execution invertible from output-check and state-ledger violations back to responsible plan elements while preserving approved plan versions for unaffected shots. (2) A design principle for accountable generative production agents: repair locality is achieved by version-hash preservation on unaffected nodes plus conservative dependency-set computation, rather than by full re-planning. (3) An attribution-and-closure evaluation protocol over paired planned-versus-direct generation examples that reports localized failure attribution and repair iteration counts.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Paired Seedance 2.5 briefs with 16 criteria | Matches UniVA-Skill's reported comparison setting |
| Dataset (fallback) | Open-source video model + simulated approval oracle (LLM-as-approver with human spot-checks) | Runnable without proprietary Seedance access |
| Primary metric | Brief-criteria pass rate after repair | Measures whether repair restores approved intent |
| Secondary metric | Unaffected-shot non-regression rate | Measures locality of sub-plan re-freezing |
| Secondary metric | Attribution set size |S| and closure iteration count | Measures localization and repair completeness |
| Variance control | 5 seeds per condition, paired statistical test (Wilcoxon signed-rank) | Isolates localization effect from re-roll noise |
| Baseline | Direct Seedance 2.5 generation | Tests value of planned, versioned contracts |
| Baseline | Full re-planning on violation | Tests value of localized sub-plan re-freezing |
| Baseline | Automatic re-execution without re-approval | Tests value of approval-bound repair |
| Ablation-of-ours | RCEC without provenance-map inversion | Tests necessity of deterministic attribution |
| Ablation-of-ours | RCEC with singleton inversion (argmax only, no closure) | Tests necessity of set-valued dependency closure |

### Why this setup validates the claim

The design is falsifiable because the paired briefs let the same creative requirement be tested under direct generation, full re-planning, and automatic re-execution, while the 16 brief criteria give a single outcome that is sensitive to whether a repair actually preserves the approved intent. Direct generation tests the sub-claim that an approved, versioned contract is needed at all; full re-planning tests the sub-claim that locality matters, since it should repair the failing shot but disturb unrelated approvals; automatic re-execution tests the sub-claim that human re-approval is part of the guarantee, not overhead. The ablation removes the provenance map, so any gain that disappears without it can be attributed to deterministic failure inversion rather than to generic re-prompting. The singleton-inversion ablation isolates the contribution of the set-valued dependency closure: if closure is necessary, the singleton variant should fail on cross-shot continuity violations where the responsible set has size > 1. The pass-rate metric is the right detector because the predicted effect is a repair that closes the violated criterion without reopening unaffected ones, which shows up as a criterion-level pass pattern rather than a stylistic preference. Five seeds per condition with a paired Wilcoxon signed-rank test control for re-roll variance, so a pass-rate difference cannot be attributed to stochastic generation noise. The fallback setting with an open-source video model and a simulated approval oracle makes the experiment runnable without proprietary Seedance access, and both settings are reported.

### Expected outcome and causal chain

**vs. Direct Seedance 2.5 generation** — On a case where the brief requires pursuit to persist across cuts and the camera to enter a specific location, direct generation produces shots that satisfy most criteria but drop the cross-cut pursuit because no frozen prompt or output check carries that requirement between calls. Our method instead detects the failed cross-cut check, inverts the ledger entry to the responsible node, re-freezes only that sub-plan with a tightened check, and re-executes under approval. We expect a noticeable pass-rate gap on cross-shot continuity criteria, with parity on single-shot criteria.

**vs. Full re-planning on violation** — On a case where one shot at 12.75 s violates a continuity check, full re-planning regenerates prompts and approvals for the whole film, so unrelated shots are re-rolled and previously satisfied criteria can regress. Our method instead localizes the affected sub-plan via prompt-hash backward reachability, keeps plan version v for unaffected nodes, and re-freezes only the affected nodes. We expect full re-planning to fix the violated criterion but lose several previously passing criteria, while our method fixes the violation with little or no regression on unaffected shots.

**vs. Automatic re-execution without re-approval** — On a case where the planner's revised prompt changes the intended action or framing, automatic re-execution accepts the new prompt without a person checking it against the brief, so the repaired film can satisfy the check while violating the original intent. Our method instead requires an approval signature on the new plan version before any media call in the affected sub-plan. We expect automatic re-execution to show higher check-pass rates but lower brief-criteria pass rates and more intent drift, while our method trades a small approval delay for preserved brief compliance.

**vs. RCEC without provenance-map inversion** — Without the provenance map, the violation cannot be inverted to a plan element, so repair falls back to re-prompting the whole film or guessing a node. We expect this ablation to show lower attribution correctness and higher unaffected-shot regression, confirming that deterministic ledger inversion drives the gain.

**vs. RCEC with singleton inversion (argmax only, no closure)** — On cross-shot continuity violations such as the 12.75 s pursuit-across-cuts failure, singleton inversion attributes the violation to the latest writer and re-freezes only that node, leaving the shared conditioning that caused the violation untouched. We expect the singleton variant to fail closure on multi-node violations (|S| > 1) while the full closure variant succeeds, isolating the contribution of set-valued dependency closure.

### What would falsify this idea

If RCEC's gain over full re-planning is uniform across all criteria rather than concentrated on cross-shot continuity and unaffected-shot preservation, or if removing the provenance map leaves repair performance unchanged, then the central claim that deterministic ledger inversion and localized re-freezing drive the improvement would be wrong. If the singleton-inversion ablation matches the full closure variant on cross-shot continuity violations, then the set-valued dependency closure is not necessary and the load-bearing assumption of unique attribution would be vindicated rather than refuted.

## References

1. UniVA-Skill: A Full-Stack Agent Harness for Video Production Automation
