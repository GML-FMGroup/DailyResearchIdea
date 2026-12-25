# Transfer-Gated Harness Revision for Self-Improving Language Agents

## Motivation

Existing self-improvement loops accept a self-generated modification whenever it improves performance on the tasks used to generate it: RSIBench replaces a Pi harness revision if it raises training-task score and only measures held-out performance at the end, while WebRL's self-evolving curriculum likewise generates and admits new tasks from unsuccessful training attempts. Structurally, this makes the acceptance rule blind to the exact quantity the loop claims to improve, because a revision can exploit training-specific artifacts—memorized task phrasings, overfit tool-call templates, or benchmark-specific heuristics—and still pass the gate, so training-time gains and unseen-task transfer are never causally coupled during selection.

## Key Insight

An accepted self-modification is only a genuine capability improvement if it survives an invariance check across counterfactual perturbations of the training suite, because a revision that exploits task-specific surface regularities will lose its advantage under semantics-preserving shifts while a revision that captures transferable harness logic will retain it.

## Method

## What it is
**TGHR (Transfer-Gated Harness Revision)** takes as input an initial Pi harness, a pool of training tasks with trajectories, and a set of semantics-preserving task perturbations, and outputs a sequence of harness revisions in which every accepted revision has been certified to improve both training performance and shift-invariant performance before it can replace the current harness.

**Load-bearing assumption (stated explicitly):** TGHR assumes that the pre-registered perturbation operators (entity renaming, constraint reordering, instruction paraphrasing, tool-argument permutation) preserve task difficulty and semantics, and that the probe subset is representative of the held-out shift distribution, so that a paired change in perturbed-probe success is a valid per-round certificate of transferable harness improvement rather than a measurement of perturbation artifacts or probe-specific overfitting. This assumption is not taken on faith: it is calibrated before the loop and monitored during it (see "Calibration and verification of the gate" below).

## How it works

```pseudocode
Input: harness H0, training tasks T_train, perturbation operators P = {p1..pK},
       budget B rounds, acceptance margins (m_train, m_inv), probe size n_probe = 20,
       probe pool T_pool (held out from the proposer's trajectory pool),
       max probe reuse R_max = 2 rounds per probe instance,
       operator-bias calibration set T_cal (n_cal = 50 tasks, disjoint from T_pool)

# 0. Pre-loop calibration of perturbation operators (prerequisite, not post hoc)
#    For each operator pk, estimate its difficulty bias on the initial harness H0
#    and on a frozen reference harness H_ref (same base model, unrevised):
#      bias[pk] <- mean_{t in T_cal} [ success(H0, pk(t)) - success(H0, t) ]
#    Pre-register a rejection criterion: drop pk if |bias[pk]| > tau_bias (tau_bias = 0.10
#    absolute success-rate change) on either H0 or H_ref, or if a human spot-check of
#    10 perturbed instances finds a semantic change in >1 instance.
#    Retain only operators passing calibration: P_cal <- {pk : passes}.

H <- H0
probe_usage <- {}   # count of rounds each probe instance has been used
for round r = 1..B:
    # 1. Rollout and candidate proposal (unchanged from RSIBench)
    trajectories <- run(H, T_train)
    H_cand <- propose_revision(H, trajectories)      # LLM rewrites harness code/prompts

    # 2. Training gate (retained from RSIBench)
    s_train(H_cand) <- success_rate(H_cand, T_train)
    if s_train(H_cand) < s_train(H) + m_train: reject; continue

    # 3. Invariance gate: rotating, stratified counterfactual perturbation probe
    #    Draw a fresh probe subset T_probe (n_probe = 20 tasks) each round from T_pool,
    #    stratified by task domain (Terminal / SE / Science) and by difficulty tercile,
    #    excluding any probe instance already used R_max = 2 times.
    T_probe <- stratified_sample(T_pool, n_probe, strata=(domain, difficulty), exclude=probe_usage>=R_max)
    for each task t in T_probe:
        for each perturbation pk in P_cal:
            t' <- pk(t)          # semantics-preserving: renamed entities,
                                 # reordered constraints, paraphrased instructions
    #    Per-operator, bias-corrected paired deltas:
    for each pk in P_cal:
        delta[pk] <- mean_{t in T_probe} [ success(H_cand, pk(t)) - success(H, pk(t)) ] - bias[pk]
    #    Majority-of-families acceptance signal (not the mean across operators):
    n_pass <- |{ pk in P_cal : delta[pk] >= -m_inv }|

    # 4. Structural acceptance rule: BOTH gates must pass
    if n_pass >= ceil(|P_cal| / 2):
        H <- H_cand
        for t in T_probe: probe_usage[t] += 1
    else:
        reject H_cand

    # 5. Probe-overfitting monitor (tracked every round, reported as a prerequisite)
    #    On a held-out validation slice T_val (disjoint from T_pool and T_train),
    #    compute s_val(H) and record the gap g_r <- s_inv(H) - s_val(H).
    #    If g_r grows monotonically over 3 consecutive rounds beyond tau_gap = 0.05,
    #    flag probe overfitting and halt the loop for inspection.

return H
```

The perturbation operators are a fixed, pre-registered set of semantics-preserving rewrites applied to the probe subset: entity renaming, constraint reordering, instruction paraphrasing, and tool-argument permutation. Each operator is calibrated on a 50-task calibration set before the loop starts, and operators whose difficulty bias exceeds 0.10 absolute success-rate change (or that fail a 10-instance human semantic check) are dropped from `P_cal`. The probe subset is drawn fresh each round from a held-out-from-proposer pool, stratified by domain and difficulty, with each probe instance capped at `R_max = 2` rounds of influence, so the invariance gate compares paired quantities across rounds without letting any single probe instance become an optimization target. A revision that improves training score but fails the majority-of-families bias-corrected invariance check is rejected even if its training gain is large.

## Why this design
We chose a rotating, stratified probe drawn fresh each round from a held-out-from-proposer pool over a single fixed probe subset because a fixed probe reused for B rounds is itself an optimization target: the loop can accept revisions that raise `s_inv` by exploiting the probe's fixed surface family, relocating the same overfitting pathology the paper diagnoses in RSIBench's training gate one level up. We chose a per-operator bias-corrected delta and a majority-of-families rule over a raw mean `s_inv` comparison because semantics-preserving surface rewrites routinely shift LLM accuracy by tens of points in ways uncorrelated with genuine capability, so an uncalibrated mean can be dominated by perturbation-induced difficulty changes; the majority rule requires the candidate to beat the incumbent on most perturbation families rather than on their average. We chose semantics-preserving perturbations over a genuinely held-out task split because a held-out split measures generalization only once and cannot be used as a per-round selection signal without leaking it into the loop, accepting the cost that perturbations test robustness to surface shift rather than to novel task structure. We chose a conjunctive acceptance rule (training AND invariance) over a weighted composite score because a composite lets a large training gain mask an invariance loss, accepting the cost that some revisions with genuine transfer gains but noisy probe estimates are rejected. This differs from RSIBench, whose acceptance rule is training-score-only with held-out evaluation performed post hoc, and from WebRL, whose curriculum admits tasks by training success; neither enforces any invariance condition at the moment of acceptance.

## Why it measures what we claim
`delta[pk]`, the bias-corrected paired change in success on perturbed probe tasks for operator `pk`, measures **shift-invariant capability improvement** because the perturbation operators are calibrated to preserve task difficulty and semantics while altering only surface form, so any residual performance change under perturbation must come from harness logic rather than task-specific memorization; this assumption fails when a perturbation inadvertently changes task difficulty (e.g., paraphrasing that removes a necessary constraint), in which case `delta[pk]` reflects perturbation artifact rather than invariance—which is why operators with |bias| > 0.10 are pre-registered as rejected and why the majority-of-families rule is used instead of a mean. The conjunctive acceptance rule measures **causal coupling between training gain and transfer** because it requires both quantities to move together at the moment of acceptance rather than separately at the end; this assumption fails when the probe subset is unrepresentative of the held-out distribution, in which case the gate certifies invariance to the probe's shift family rather than to the held-out tasks—which is why the probe is stratified by domain and difficulty and why the gap `g_r = s_inv(H) - s_val(H)` is tracked every round as a probe-overfitting monitor. The rotating, capped-reuse probe measures **stable comparability across rounds** because pairing removes between-round task-sampling variance while `R_max = 2` prevents any single instance from dominating selection; this assumption fails when the harness revision changes the task distribution the agent effectively sees, in which case the paired comparison reflects distribution drift rather than revision quality—which is why the gap monitor halts the loop if `g_r` grows monotonically beyond 0.05 over three consecutive rounds.

## Contribution

(1) TGHR, a harness-revision loop whose acceptance rule is a conjunctive training-plus-invariance gate using a fixed paired perturbation probe, turning held-out generalization from a post-hoc measurement into a structural selection condition. (2) The design principle that semantics-preserving perturbation probes provide a low-variance, per-round usable proxy for transfer that a held-out split cannot supply without leaking into the loop. (3) A reusable perturbation-operator suite and probe protocol for harness-level self-improvement benchmarks.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | RSIBench tasks (Terminal, SE, Science), 100 tasks | Direct comparison to harness self-improvement setting |
| Primary metric | Held-out RSI lift | Measures genuine transfer beyond training tasks |
| Secondary metric | Probe-overfitting gap `g_r = s_inv(H) - s_val(H)` per round | Operationalizes probe overfitting as a tracked quantity |
| Secondary metric | Per-operator success-rate delta on held-out set | Validates operators are difficulty-preserving |
| Baseline | RSIBench training-only acceptance | Isolates value of invariance gate |
| Baseline | WebRL curriculum acceptance | Tests gate against task-admission mechanism |
| Baseline | No-revision initial harness | Establishes zero-improvement reference |
| Ablation-of-ours | TGHR with invariance gate removed | Isolates contribution of perturbation gate |
| Ablation-of-ours | TGHR with fixed reused probe (original design) | Isolates contribution of rotating probe |
| Ablation-of-ours | TGHR with uncalibrated mean `s_inv` (no bias correction, no majority rule) | Isolates contribution of calibration |

### Why this setup validates the claim

The central claim is that conjunctive training-and-invariance acceptance yields harness revisions that transfer better than training-only acceptance. RSIBench's training-only acceptance is the critical baseline: it is the exact mechanism TGHR modifies, so any held-out RSI lift gap between the two isolates the invariance gate's contribution rather than confounding it with a different search procedure or model. WebRL's curriculum acceptance tests whether the gate adds value beyond an alternative task-admission mechanism, while the no-revision harness anchors the scale. The ablation—TGHR with the invariance gate removed—is the sharpest test: if removing the gate reproduces RSIBench-like behavior, the gate is doing the causal work. The two additional ablations directly test the load-bearing assumption: the fixed-reused-probe ablation tests whether rotating the probe prevents probe overfitting, and the uncalibrated-mean ablation tests whether per-operator bias correction and the majority-of-families rule matter. Held-out RSI lift is the right metric because it is the only quantity that detects whether accepted revisions generalize; training score is by construction satisfied by every accepted revision, so it cannot discriminate. The probe-overfitting gap `g_r` is reported every round as a prerequisite, not a post hoc check: if `g_r` grows monotonically beyond 0.05 over three consecutive rounds, the loop halts and the gate is flagged as overfitting the probe. Per-operator deltas on the held-out set are reported to confirm that retained operators preserve difficulty (|delta| ≤ 0.10) and that dropped operators would have violated that threshold. A gate that merely slows revision without improving held-out lift would show up as ablation parity, falsifying the claim.

### Expected outcome and causal chain

**vs. RSIBench training-only acceptance** — On a case where the agent overfits a harness revision to surface features of training trajectories (e.g., a prompt rewrite that hardcodes a tool-argument ordering seen in training), the baseline accepts it because training score rises, then scores poorly on held-out tasks with different argument orderings. Our method instead rejects that revision because the bias-corrected per-operator delta drops under tool-argument permutation, so the accepted harness retains order-agnostic logic. We expect a noticeable held-out RSI lift gap over RSIBench, concentrated on tasks whose surface form differs from training, with parity on tasks matching training surface form.

**vs. WebRL curriculum acceptance** — On a case where the curriculum admits a task the agent can already solve, the baseline's acceptance signal rewards task difficulty rather than harness quality, so revisions that exploit curriculum-specific shortcuts survive without any invariance check. Our method instead gates every revision on paired, bias-corrected perturbed-probe performance across a majority of perturbation families, so shortcuts that break under entity renaming or paraphrasing are rejected before replacing the harness. We expect TGHR to show higher held-out lift on shift-heavy subsets and comparable performance on unperturbed subsets, with the gap widening as rounds accumulate.

**vs. No-revision initial harness** — On a case where the initial harness fails due to brittle prompt structure, the baseline produces no improvement because it never revises. Our method instead proposes and accepts revisions that improve both training and perturbed-probe scores, so we expect a positive held-out RSI lift over the initial harness, confirming the loop actually improves rather than merely preserving performance.

**vs. TGHR with invariance gate removed** — On the same overfitting case, the gate-removed ablation accepts the surface-exploiting revision exactly as RSIBench does. We expect the gate-removed ablation to track RSIBench's held-out lift closely, while full TGHR exceeds it; parity between the two would falsify the gate's causal role.

**vs. TGHR with fixed reused probe** — On a case where the loop has many rounds (B ≥ 10), the fixed-probe ablation can raise `s_inv` by exploiting the probe's fixed surface family, so its probe-overfitting gap `g_r` grows across rounds while its held-out lift stalls. We expect full TGHR's rotating probe to keep `g_r` bounded (≤ 0.05) and to show higher held-out lift than the fixed-probe ablation, with the gap widening as B increases.

**vs. TGHR with uncalibrated mean `s_inv`** — On a case where one perturbation operator (e.g., paraphrasing) changes task difficulty by more than 0.10, the uncalibrated-mean ablation's `s_inv` is dominated by that operator's difficulty bias, so it accepts or rejects revisions for the wrong reason. We expect full TGHR's per-operator bias correction and majority-of-families rule to yield higher held-out lift than the uncalibrated-mean ablation, and to show lower variance in acceptance decisions across seeds.

### What would falsify this idea

If TGHR's held-out RSI lift is statistically indistinguishable from the invariance-gate-removed ablation across rounds, or if its gains are uniform across perturbed and unperturbed subsets rather than concentrated where surface-shift failure modes occur, then the invariance gate is not causally responsible for transfer and the central claim is wrong. Additionally, if the probe-overfitting gap `g_r` grows beyond 0.05 over three consecutive rounds, or if retained operators show held-out difficulty deltas exceeding 0.10, then the load-bearing assumption that the gate certifies transferable capability is false.

## References

1. RSIBench: Can AI Agents Improve Their Own Harnesses?
