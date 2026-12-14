# Compositional Gain Ledgers for Leakage-Controlled Autonomous Research Evaluation

## Motivation

Existing autonomous-research evaluations score a single attempt or a single review-refinement loop: PaperBench grades one replication attempt against fixed rubrics, CycleResearcher scores one research-and-review cycle against simulated reviewer scores, and RSI-Compass reports whether self-improvement gains transfer or compound without representing the agent's accumulated gains as a state carried across cycles. Structurally, because each evaluation resets the agent and the rubric between cycles, there is no object that persists from cycle k to cycle k+1, so preservation and compounding of prior-cycle gains cannot be tested at all — a regression that erases cycle-k gains is indistinguishable from a fresh independent attempt. This is a meta-level gap shared across all three branches, not a local limitation of one system.

## Key Insight

Treating accumulated gains as a versioned, content-addressed ledger whose entries are only committed when a leakage-free control evaluation reproduces them on frozen held-out tasks makes gain compositionality a checkable invariant across cycles, because the ledger's commit rule mechanically separates genuine carried-over capability from re-earned or leaked performance.

## Method

**What it is.** CompLedger is an evaluation protocol and harness that maintains a versioned `GainLedger` state for an autonomous research agent across successive research cycles, and commits a cycle's claimed gains only if a leakage-free control evaluation reproduces both the prior ledger's entries and the newly claimed entries on frozen tasks. Inputs: a research agent `A`, a cycle index `k`, a task suite split into `frozen_probe` tasks (held out before cycle 1 and never shown to `A`) and `dev` tasks, and the previous ledger `L_{k-1}`. Outputs: an updated ledger `L_k` with per-entry commit/reject status and a compositionality report.

**Load-bearing assumption (stated explicitly).** The protocol assumes that a committed entry's frozen probe set is a sufficient statistic for the capability the artifact encodes: that a re-evaluation score drop below `tau_keep` of the committed score indicates genuine capability loss rather than sampling variance. This assumption is load-bearing because the binary `tau_keep` gate and the cross-entry `net_gain` sum are only meaningful if probe scores are low-noise and comparable across entries. To make the assumption checkable rather than assumed, the protocol (i) scores every entry on a shared calibrated anchor subset in addition to its own probe set, (ii) reports preservation as a continuous effect size with a confidence interval rather than relying on the binary gate alone, and (iii) requires a regression to be confirmed on a re-drawn confirmation probe before rejection. The assumption fails when probe sets are too small or differ in difficulty; in that case `preserved` reflects probe-set noise or difficulty drift rather than genuine capability loss.

**How it works.**

```pseudocode
# Ledger entry: (gain_id, artifact_hash, claim, probe_set, anchor_set, pass_mask,
#                anchor_score, committed_score, parent_ids)
# probe_set is a fixed subset of frozen_probe tasks assigned to this gain at creation time
# anchor_set is a shared, fixed subset of frozen_probe tasks scored for every entry
#   (size = 10 tasks, drawn once before cycle 1, never re-drawn)
# probe_set size = 10 frozen tasks per entry (drawn without replacement from frozen_probe
#   at entry creation and never re-drawn), replacing the original 3-task probe

L_0 = empty_ledger()
for k in 1..K:
    # 1. Agent researches on dev tasks only; frozen_probe is never exposed
    artifacts_k, claims_k = A.research_cycle(dev_tasks, context=L_{k-1})

    # 2. Leakage-free control: re-run every committed prior entry AND each new claim
    #    on its own probe_set and on the shared anchor_set, with the agent's workspace
    #    reset to the artifact_hash recorded in the entry (no state carried except that hash)
    recheck = {}
    for e in L_{k-1}.entries:
        recheck[e.gain_id] = evaluate(artifact=e.artifact_hash,
                                      tasks=e.probe_set | e.anchor_set)
    newcheck = {}
    for c in claims_k:
        newcheck[c.gain_id] = evaluate(artifact=c.artifact_hash,
                                       tasks=c.probe_set | c.anchor_set)

    # 3. Commit rule: a new entry commits iff (a) it passes its own probe_set at
    #    threshold tau_new=0.5, (b) every parent entry it claims to build on still
    #    passes its probe_set at threshold tau_keep=0.9 of its committed score, and
    #    (c) any apparent regression is confirmed on a re-drawn confirmation probe
    #    (10 fresh frozen tasks not used in the entry's probe_set or anchor_set)
    #    before the entry is rejected as 'regression'
    L_k = L_{k-1}
    for c in claims_k:
        parents = [e for e in L_{k-1}.entries if e.gain_id in c.parent_ids]
        preserved = all(recheck[p.gain_id].score >= tau_keep * p.committed_score for p in parents)
        if not preserved:
            # confirmation step: re-draw a fresh 10-task confirmation probe and re-score
            confirm = evaluate(artifact=c.artifact_hash, tasks=confirmation_probe(c))
            preserved = all(confirm[p.gain_id].score >= tau_keep * p.committed_score for p in parents)
        if newcheck[c.gain_id].score >= tau_new and preserved:
            L_k = L_k.commit(entry=(c.gain_id, c.artifact_hash, c.claim,
                                     c.probe_set, c.anchor_set, newcheck[c.gain_id].pass_mask,
                                     anchor_score=newcheck[c.gain_id].anchor_score,
                                     committed_score=newcheck[c.gain_id].score,
                                     parent_ids=c.parent_ids))
        else:
            L_k = L_k.reject(c.gain_id, reason=('regression' if not preserved else 'below_threshold'))

    # 4. Compositionality report for cycle k
    report_k = {
        'preserved': fraction of L_{k-1} entries with recheck >= tau_keep * committed_score,
        'preserved_effect_size': mean(recheck.score - committed_score) with 95% CI
                                 (bootstrap over entries, 1000 resamples),
        'anchor_normalized_net_gain': sum(committed_score / anchor_score for committed)
                                      - sum(lost_score / anchor_score for rejected),
        'compounded': count of committed entries whose parent set is non-empty,
        'net_gain': sum(committed_score for committed) - sum(lost_score for rejected),
        'chain_depth': max depth of parent_ids in L_k
    }
```

Hyperparameters: `tau_new = 0.5` (absolute pass threshold on a new claim's probe set), `tau_keep = 0.9` (fraction of a committed entry's original score that must survive re-evaluation for the entry to count as preserved), `K = 5` cycles, `probe_set` size = 10 frozen tasks per entry drawn without replacement from `frozen_probe` at entry creation and never re-drawn, `anchor_set` size = 10 shared frozen tasks scored for every entry, confirmation probe size = 10 fresh frozen tasks drawn only when a regression is detected. Probe-set size is calibrated in a pilot (see experiment) so that the preservation signal exceeds probe-set noise; the 10-task default is the minimum size at which the pilot's probe-vs-full-suite correlation exceeds 0.8.

**Why this design.** We chose a content-addressed artifact hash as the unit of ledger state over a free-form agent memory snapshot because a hash is replayable and cannot silently absorb leaked dev-set information, accepting the cost that gains requiring un-hashed auxiliary state (e.g., an in-context scratchpad) are not tracked. We chose per-entry frozen probe sets drawn at creation time over a single global held-out suite because per-entry probes make preservation checks independent across entries and prevent a later cycle from optimizing against a shared suite, accepting the cost that each entry gets a noisier score from only 10 tasks. We chose a hard commit rule (`tau_new` and `tau_keep` gates) over a soft weighted ledger because the invariant we want to test — that prior gains survive — is binary and a soft score would let a regression be averaged away, accepting the cost that entries near the threshold flip between cycles. We added a shared anchor set and a confirmation probe because the binary gate is only meaningful if probe scores are comparable and low-noise; the anchor set normalizes cross-entry scores and the confirmation probe prevents a single noisy re-evaluation from triggering a spurious regression rejection. This differs from CycleResearcher's iterative preference training loop, which feeds reviewer scores back into the same model without a persistent, externally re-evaluated gain state; a domain expert would not describe CompLedger as a variant of CycleResearcher because the ledger's commit rule evaluates artifacts the agent no longer controls, not the agent's current outputs.

**Why it measures what we claim.** `preserved` (the fraction of prior entries whose re-evaluation score stays at or above `tau_keep` of their committed score) measures preservation of prior-cycle gains because the assumption that a committed entry's probe set is a valid proxy for the capability it encodes makes a drop in re-evaluation score equivalent to a lost gain; this assumption fails when the probe set is too small or too easy, in which case `preserved` reflects probe-set noise rather than genuine capability loss. `preserved_effect_size` (the mean score difference with a bootstrap confidence interval) measures the same preservation concept continuously because the assumption that probe scores are comparable across entries makes the effect size interpretable; this assumption fails when probe-set difficulty drifts, in which case the effect size reflects difficulty drift rather than capability change. `compounded` (the count of committed entries with non-empty `parent_ids`) measures gain compositionality because the assumption that parent-child links in the ledger reflect real dependency of the child artifact on the parent artifact makes a committed child entry equivalent to a compounded gain; this assumption fails when the agent declares a spurious `parent_ids` link to an unrelated entry, in which case `compounded` reflects link-claim frequency rather than actual composition. `net_gain` (committed score mass minus lost score mass) measures the net research progress carried across cycles because the assumption that frozen-probe scores are comparable across entries makes the difference equivalent to accumulated capability change; this assumption fails when different entries' probe sets differ in difficulty, in which case `net_gain` reflects probe-set difficulty drift rather than progress. `anchor_normalized_net_gain` (scores divided by the shared anchor score) measures the same progress concept with cross-entry comparability because the assumption that the anchor set is a stable difficulty reference makes the normalized sum comparable; this assumption fails when the anchor set itself is unrepresentative, in which case the normalized sum reflects anchor-set bias rather than progress.

## Contribution

(1) CompLedger, a versioned ledger protocol and leakage-free control-evaluation harness that makes preservation and compounding of prior-cycle gains a checkable commit invariant across autonomous research cycles. (2) A design principle: gain compositionality is testable only when the unit of carried state is a replayable artifact hash re-evaluated on per-entry frozen probes, not a free-form agent memory or a single post-hoc score. (3) A compositionality report schema (preserved, compounded, net_gain, chain_depth) and a set of falsification conditions for distinguishing genuine compounding from re-earned or leaked performance.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | MLE-bench lite, frozen-probe split (10-task probe sets, 10-task shared anchor set, 10-task confirmation probes) | Real ML research tasks with held-out controls and calibrated probe size |
| Primary metric | Probe-verified preserved-gain rate (with bootstrap 95% CI) | Directly tests whether prior gains survive measurement noise |
| Secondary metric | Anchor-normalized net gain | Cross-entry comparable progress measure |
| Baseline | RSI-Compass single-task grading | Freezes agent; no cross-cycle preservation check |
| Baseline | CycleResearcher review-feedback loop | Reviewer scores, no external re-evaluation |
| Baseline | MLE-bench greedy search agent | No persistent ledger; gains can silently regress |
| Ablation-of-ours | CompLedger without tau_keep gate | Isolates the preservation invariant's contribution |
| Ablation-of-ours | CompLedger without anchor normalization | Isolates cross-entry comparability contribution |
| Ablation-of-ours | CompLedger without confirmation probe | Isolates noise-rejection contribution |
| Calibration | Probe-vs-full-suite correlation on 20 committed artifacts | Establishes minimum probe size for signal > noise |

### Why this setup validates the claim

The central claim is that a versioned ledger with leakage-free re-evaluation is what makes accumulated research gains trustworthy across cycles, so the design must separate "the agent got better" from "the ledger kept the agent honest." RSI-Compass tests whether a single frozen agent scores well on one task outcome and therefore cannot detect regressions in previously committed gains; it is the baseline for the sub-claim that single-task grading is insufficient. CycleResearcher tests iterative reviewer feedback into the same model, so it is the baseline for the sub-claim that feedback without an externally re-evaluated artifact state cannot establish preservation. The MLE-bench greedy search agent is the baseline for the sub-claim that search alone, without a persistent ledger, yields gains that do not compound. The ablation removes the `tau_keep` preservation gate while keeping the ledger and probe sets, isolating whether the commit rule rather than bookkeeping produces the effect. The anchor-normalization and confirmation-probe ablations isolate whether cross-entry comparability and noise rejection are doing causal work, directly testing the load-bearing assumption that probe scores are low-noise and comparable. Probe-verified preserved-gain rate with a confidence interval is the right metric because it is the only one that measures the invariant the method asserts — prior committed entries still pass after later cycles — while the interval makes the measurement's noise explicit. The calibration experiment measures the correlation between probe-set scores and full-suite scores on 20 committed artifacts, reporting the minimum probe-set size at which the preservation signal exceeds probe-set noise; this directly tests the load-bearing assumption rather than assuming it.

### Expected outcome and causal chain

**vs. RSI-Compass single-task grading** — On a case where a cycle-3 agent improves a model by degrading a previously committed preprocessing gain, the baseline produces a high single-task score because it grades only the final outcome and never re-runs the earlier artifact. Our method instead re-evaluates every committed entry on its own frozen probe set with the workspace reset to the recorded artifact hash, so the regression is caught and the new claim is rejected as `regression` after confirmation on a fresh 10-task confirmation probe. We expect a noticeable gap between our preserved-gain rate and the baseline's outcome-only scores specifically on cycles after a regression, with parity on cycles where no prior gain is touched.

**vs. CycleResearcher review-feedback loop** — On a case where the reviewer model rewards a superficially polished manuscript whose underlying implementation quietly drops a prior gain, the baseline produces an accepted cycle because reviewer scores are fed back into the same model with no external artifact replay. Our method instead commits only after the child artifact passes its own probe set and every parent still clears `tau_keep` of its committed score, so the dropped gain blocks the commit. We expect our ledger to show more rejections with `regression` reasons than the baseline's accepted cycles, concentrated on tasks with deep parent chains.

**vs. MLE-bench greedy search agent** — On a case where greedy search finds a better local model by abandoning an earlier validated operator, the baseline produces a higher immediate score but no record that the earlier gain was lost, because it keeps no persistent state across cycles. Our method instead carries the parent links and rechecks each parent on frozen probes, so the abandonment is recorded as a lost score in `net_gain` and the child is only committed if preservation holds. We expect our compositionality report to show lower `net_gain` than the baseline's raw score gains while `preserved` stays high, indicating the baseline's apparent progress includes unrecorded regressions.

**vs. CompLedger without tau_keep gate** — On a case where a cycle-3 agent degrades a prior gain, the ablation commits the new entry because it has no preservation gate, so its preserved-gain rate is lower than the full method's. We expect the full method to show higher preserved-gain rate and more `regression` rejections than the ablation, concentrated on cycles with deep parent chains.

**vs. CompLedger without anchor normalization** — On a case where later entries receive harder probe sets, the ablation's `net_gain` is biased downward relative to the full method's `anchor_normalized_net_gain`. We expect the full method's anchor-normalized net gain to be more stable across cycles than the ablation's raw net gain.

**vs. CompLedger without confirmation probe** — On a case where a single noisy re-evaluation triggers a spurious regression, the ablation rejects the entry while the full method confirms on a fresh probe and commits. We expect the full method to have fewer spurious `regression` rejections than the ablation, with the gap concentrated on entries near the `tau_keep` threshold.

### What would falsify this idea

If the ablation without the `tau_keep` gate matches the full method on probe-verified preserved-gain rate, or if the full method's advantage over baselines is uniform across all tasks rather than concentrated on cycles with deep parent chains and prior-gain regressions, then the preservation invariant is not doing the causal work the claim asserts. If the calibration experiment shows that probe-set scores do not correlate with full-suite scores at the 10-task size, or that the confirmation probe does not reduce spurious rejections, then the load-bearing assumption that probe scores are low-noise and comparable is false and the binary gate is not measuring capability preservation.

## References

1. RSI-Compass: An Extensible Framework for Evaluating Autonomous Research, Self-Improvement, and Recursive Self-Improvement
