# Monotone Proxy Consistency Testing for Multi-Level Previsualization Benchmarks

## Motivation

Multi-level benchmarks such as PrevisWorld (E1) stratify evaluation by proxy detail (L1 spatial blockouts, L2 articulated actions, L3 detailed geometry) but never constrain the resulting per-component diagnostic scores to form an ordered family, so a component's rank can invert as proxy detail increases without the benchmark flagging the inversion. This is a structural gap: because PrevisWorld holds each task's creative goal fixed while varying only proxy granularity (E1, E6), the three score vectors are theoretically comparable, yet no invariant is imposed or tested, meaning reported component rankings may be artifacts of proxy level rather than genuine capability differences. Video-Bench (E4, E8) offers level-invariant human-aligned dimensions but no ordering machinery, so the field lacks any benchmark that treats multi-granularity scores as a constrained family rather than independent strata.

## Key Insight

When a benchmark holds the creative goal fixed and varies only proxy detail, component diagnostic scores across L1/L2/L3 must obey a monotone ordering constraint under the benchmark's own stratification design; any rank inversion is therefore a detectable coherence failure of the evaluation, not a valid result.

## Method

**What it is.** We introduce MPC (Monotone Proxy Consistency), an evaluation layer that sits on top of PrevisWorld's evidence-grounded scoring and takes as input a matrix S ∈ R^{C×3} of per-component (C pipeline components: code agent, execution harness, prompt engineering, generative backend) scores at the three proxy levels L1, L2, L3, plus the benchmark's task-level creative-goal labels. It outputs a per-component monotonicity verdict, a rank-inversion report, and a corrected component ranking that is invariant to proxy level.

**Load-bearing assumption (stated explicitly).** MPC assumes that, because PrevisWorld holds each task's creative goal fixed while varying only proxy detail across L1/L2/L3, a component's score/rank change across levels is attributable to proxy detail alone, so any rank inversion is a detectable coherence failure of the evaluation rather than a legitimate capability difference. This assumption is load-bearing and is not verified by the PrevisWorld abstract (E1/E6), which states only that the creative goal is fixed, not that component capability is level-invariant; indeed E1 states the benchmark is designed to 'systematically evaluate component capabilities and failure modes across proxy levels,' implying components are expected to differ by level. To avoid misclassifying genuine capability degradation as incoherence, MPC does not assume zero change is correct: it estimates each component's expected level-sensitivity from a held-out calibration set (or from PrevisWorld's own reported per-level component baselines) and tests whether observed rank changes exceed that expected level effect. The output is reframed from 'INCOHERENT = failure' to 'level-sensitive component', and only inversions that are inconsistent with the component's calibrated level-response curve are flagged. This is the same structural error as assuming a model's accuracy must be monotone in task difficulty; the 'Learning World Models for Interactive Video Generation' result (E3/E7) shows compounding error is 'inherently irreducible in autoregressive video generation,' i.e., quality legitimately degrades with horizon/detail, so a monotone-consistency test without calibration would misclassify irreducible degradation as incoherence.

**How it works.**

```pseudocode
INPUT: S[c, l] for c in components, l in {L1, L2, L3}
INPUT: task partition T (creative-goal-fixed groups from PrevisWorld)
INPUT: calibration set K (held-out creative-goal-fixed groups, |K| = 20 groups)
INPUT: tolerance tau = 0.05 (score-scale units), bootstrap B = 1000

# Step 1: per-task, per-level component scores from PrevisWorld protocol
S = aggregate_over_tasks(PrevisWorld_scores, by=(component, level))

# Step 2: bootstrap confidence intervals per (component, level)
for c, l in S:
    CI[c, l] = bootstrap_percentile(S[c, l], B, alpha=0.05)

# Step 3: calibrate expected level-sensitivity per component on held-out set K
for c in components:
    # expected rank change from level l to l_next, estimated on K
    delta_expected[c, (l, l_next)] = median_over_groups_in_K( rank_of(c, l_next) - rank_of(c, l) )
    # 95% interval of expected rank change
    delta_CI[c, (l, l_next)] = bootstrap_percentile( delta_expected[c, (l, l_next)], B, alpha=0.05 )

# Step 4: monotone-consistency test per component (calibrated)
for c in components:
    violations[c] = []
    for (l, l_next) in [(L1,L2), (L2,L3)]:
        rank_l      = rank_of(c, level=l, scores=S)
        rank_l_next = rank_of(c, level=l_next, scores=S)
        observed_delta = rank_l_next - rank_l
        # flag only if observed rank change exceeds calibrated expected change
        if observed_delta > delta_expected[c, (l, l_next)] + tau:
            gap = S[c, l] - S[c, l_next]
            if CI_overlap(gap, 0) is False and gap > tau:
                violations[c].append((l, l_next, rank_l, rank_l_next, gap, observed_delta, delta_expected[c, (l, l_next)]))

# Step 5: coherence verdict (reframed)
for c in components:
    if violations[c] is empty:
        verdict[c] = COHERENT
    else:
        verdict[c] = LEVEL_SENSITIVE(report=violations[c])

# Step 6: corrected ranking via level-invariant rank aggregation (only over COHERENT components)
# Use Borda count across levels: sum of ranks at each level, lower is better
for c in components where verdict[c]==COHERENT:
    borda[c] = rank_of(c, L1) + rank_of(c, L2) + rank_of(c, L3)
corrected_rank = sort(components, key=lambda c: borda[c] if verdict[c]==COHERENT else +inf)

OUTPUT: verdict[c], violations[c], corrected_rank, CI table, calibration table
```

**Why this design.** We chose a rank-based inversion test over a raw score-gap test because PrevisWorld's component scores are on heterogeneous scales (code-execution success vs. visual fidelity), and ranks are the only cross-component comparable quantity; the cost is that rank inversions can be noisy when components are close, which we absorb via bootstrap CIs. We chose a fixed tolerance tau=0.05 over a learned threshold because a learned threshold would itself need validation data the benchmark does not provide, accepting that tau must be re-tuned per score scale. We chose to restrict the corrected ranking to COHERENT components rather than impute missing scores, because imputation would manufacture the very ordering the test is meant to verify, accepting that incoherent components are reported as failures rather than ranked. We chose a calibrated level-sensitivity model (Step 3) over a zero-change assumption because PrevisWorld's own design expects components to differ by level (E1), and a zero-change assumption would flag genuine capability degradation as incoherence; the cost is that calibration requires held-out creative-goal-fixed groups, which we take from PrevisWorld's 205 tasks (20 groups held out). We chose Borda count rank aggregation (Step 6) over L3-median corrected ranking because L3-median reintroduces level dependence, contradicting the stated goal of level invariance; the cost is that Borda count assumes ranks are comparable across levels, which holds under the creative-goal-fixed partition. A domain expert would not describe this as a variant of Video-Bench (E4) or MJ-Video (E2): those methods score individual videos or preferences at a single granularity, whereas MPC operates on the cross-level score matrix that PrevisWorld's stratification design uniquely produces, and its output is a coherence verdict on the evaluation itself, not a quality score on a video.

**Why it measures what we claim.** The calibrated rank-inversion count measures cross-level coherence because the benchmark fixes each task's creative goal across L1/L2/L3 (E1) and the calibration set estimates each component's expected level-sensitivity, so any rank change exceeding the calibrated expectation is attributable to evaluation incoherence rather than proxy detail; this assumption fails when the creative-goal-fixed partition is imperfect (e.g., an L3 task accidentally admits a different solution family) or when the calibration set is not representative, in which case the inversion reflects task heterogeneity or calibration bias rather than evaluation incoherence. The bootstrap CI on the score gap measures statistical reliability of the inversion because resampling over the 205 tasks approximates the sampling distribution of the component score; this assumption fails when task scores are heavy-tailed or correlated within a creative-goal group, in which case the CI under-covers and false violations are reported. The tolerance tau measures practical significance because score differences below 0.05 are within PrevisWorld's reported inter-annotator range; this assumption fails when the score scale changes across components, in which case tau must be rescaled per component. The Borda count aggregation measures level-invariant component ranking because it sums ranks across all three levels, so no single level dominates; this assumption fails when ranks are not comparable across levels (e.g., different numbers of components per level), in which case the aggregation reintroduces level dependence.

## Contribution

["A monotone-consistency evaluation layer (MPC) that treats PrevisWorld's L1/L2/L3 component scores as an ordered family and flags rank inversions as coherence failures, producing a per-component verdict and a proxy-level-invariant corrected ranking.", 'A design principle: multi-level benchmarks that hold creative goals fixed across proxy detail admit an ordering invariant that single-level benchmarks such as Video-Bench and MJ-Video cannot express, making cross-level coherence a first-class evaluation target rather than an unstated assumption.', 'A rank-inversion report format and bootstrap-CI protocol for distinguishing statistically reliable inversions from noise, applicable to any benchmark with stratified granularity.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | PrevisWorld 205-task L1/L2/L3 matrix | Only source with creative-goal-fixed cross-level component scores |
| Calibration set | 20 held-out creative-goal-fixed groups from PrevisWorld | Estimates expected level-sensitivity per component (Step 3) |
| Primary metric | Calibrated rank-inversion rate per component | Cross-component comparable, level-invariant diagnostic |
| Baseline | Raw PrevisWorld L3-only ranking | Tests whether level-agnostic ranking is already stable |
| Baseline | Video-Bench MLLM scoring (E4) | Tests single-granularity quality scoring against cross-level coherence |
| Baseline | MJ-Video reward ranking (E2) | Tests preference-reward ordering against component coherence |
| Ablation-of-ours | MPC without bootstrap CIs (point-gap test) | Isolates whether CI filtering removes noise-driven violations |
| Ablation-of-ours | MPC without calibration (zero-change assumption) | Isolates whether calibration prevents flagging genuine capability degradation |
| Ablation-of-ours | MPC with L3-median corrected ranking | Tests whether Borda count rank aggregation is necessary for level invariance |

### Why this setup validates the claim

The central claim is that component rankings in agentic video pipelines are proxy-level-dependent, and that a calibrated monotone-consistency test over PrevisWorld's creative-goal-fixed stratification can detect and correct this without misclassifying genuine capability degradation. PrevisWorld is the only dataset that fixes each task's creative goal while varying proxy detail across L1/L2/L3, so it is the only place where a rank change for a component is attributable to proxy detail rather than task difficulty. The calibration set of 20 held-out creative-goal-fixed groups provides the expected level-sensitivity per component, so the test flags only inversions that exceed the component's calibrated level-response curve, addressing the load-bearing assumption that components may legitimately degrade at higher proxy detail. The L3-only baseline tests the sub-claim that single-level ranking is already unstable; if L3-only ranking matches MPC's corrected ranking, the level-invariance problem is illusory and MPC adds nothing. Video-Bench and MJ-Video test the sub-claim that single-granularity scorers cannot see cross-level incoherence: they score individual videos or preferences, so they should be blind to a component whose rank flips between L1 and L3. The no-CI ablation tests whether the bootstrap machinery is doing real work or merely suppressing violations that a point-gap test would also catch. The no-calibration ablation tests whether the calibration step prevents flagging genuine capability degradation as incoherence. The L3-median ablation tests whether Borda count rank aggregation is necessary for level invariance. Calibrated rank-inversion rate is the right primary metric because it is the only cross-component comparable quantity when scores are on heterogeneous scales (code-execution success vs. visual fidelity), and it directly operationalizes the coherence verdict the method outputs.

### Expected outcome and causal chain

**vs. Raw PrevisWorld L3-only ranking** — On a case where the generative backend scores high at L3 but the code agent degrades at L1 because blockout geometry is coarse, the L3-only baseline produces a stable-looking ranking that hides the code agent's level sensitivity, because it never observes L1 or L2 scores. Our method instead compares the code agent's rank across L1 and L2 and L3 within each creative-goal-fixed group, because the fixed goal makes the rank change attributable to proxy detail, and the calibration set estimates the code agent's expected level-sensitivity, so we expect a noticeable inversion signal concentrated on the code agent and execution harness and near-parity on the generative backend, with the no-calibration ablation flagging more components (including genuine capability degradation) than the calibrated method.

**vs. Video-Bench MLLM scoring (E4)** — On a case where a component's output quality is judged by an MLLM at a single granularity, Video-Bench produces a high human-aligned quality score that is identical in kind across proxy levels, because its few-shot chain-of-query protocol has no representation of cross-level rank structure. Our method instead consumes the per-level score matrix and tests calibrated monotone consistency, because the inversion test operates on ranks rather than absolute quality, so we expect Video-Bench to show no detectable gap between coherent and level-sensitive components while MPC separates them sharply.

**vs. MJ-Video reward ranking (E2)** — On a case where a preference reward model ranks a backend highly for fine-grained alignment but the same backend's rank drops at L3 due to compounding detail errors, MJ-Video produces a single-granularity preference ordering that cannot express the drop, because its MoE reward experts judge text-video pairs without any proxy-level stratification. Our method instead flags the backend as LEVEL_SENSITIVE with a rank-inversion report, because the bootstrap CI on the L2-to-L3 gap excludes zero and the observed rank change exceeds the calibrated expected change plus tau, so we expect MJ-Video's ordering to correlate with MPC's corrected ranking on coherent components but diverge precisely on level-sensitive ones.

### What would falsify this idea

If MPC's detected violations are uniformly distributed across components and creative-goal groups rather than concentrated on the components and levels where the predicted proxy-detail sensitivity lives, the calibrated rank-inversion signal is noise rather than evaluation incoherence and the central claim fails. Equivalently, if the no-CI ablation produces the same verdicts as the full method, the bootstrap machinery is not filtering real noise and the coherence test reduces to a raw score-gap threshold; or if the no-calibration ablation produces the same verdicts as the full method, the calibration step is not preventing misclassification of genuine capability degradation.

## References

1. PrevisWorld: Benchmarking Agentic Video Creation through Multi-Level 3D Previsualization
