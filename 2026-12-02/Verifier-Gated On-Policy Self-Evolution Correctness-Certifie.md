# Verifier-Gated On-Policy Self-Evolution: Correctness-Certified Divergence Rewards for Zero-Data Self-Distillation

## Motivation

Across the self-distillation lineage, the reward signal that drives learning is a divergence/likelihood-agreement quantity that is never paired with an independent correctness property: OPSE (arXiv:2612.00577) gates its GRPO divergence reward only on majority-answer preservation, and cross-tokenizer distillation (E1) optimizes approximate likelihood matching without any correctness certification. The structural root cause is that majority-answer preservation is a consistency statistic over the model's own samples — it is invariant to a confident-but-wrong consensus — so the self-distillation reward can be monotonically reduced while the intended learning signal (answer correctness) is unchanged or degraded. The meta-level gap is that divergence reduction and correctness have no shared identifiability anchor anywhere in this lineage.

## Key Insight

An independent verifier-oracle applied to the hint-preserving majority answer converts the divergence reward from a self-consistency statistic into a monotone function of externally certified correctness, because the verifier's accept event is a sufficient statistic for the reward's sign that the model's own samples cannot forge.

## Method

## Verifier-Gated On-Policy Self-Evolution (VG-OPSE)

**(A) What it is.** VG-OPSE extends OPSE's zero-data self-evolution loop by inserting an independent verifier oracle between the synthesizer's problem-hint generation and the GRPO divergence reward. Inputs: a base model M (synthesizer + student), a verifier oracle V (symbolic/executable checker for math, held-out reference solver otherwise), and a verifier-reliability calibration set C_cal of 512 problems with ground-truth answers (held out from all training and evaluation). Outputs: a set of verifier-certified problem-hint pairs used for on-policy self-distillation, and an updated student.

**(B) How it works.**

```pseudocode
# Round r, model M_r acts as synthesizer and teacher; student = M_r
# Precompute verifier calibration on C_cal (once, before round 1):
#   For each (p, y*) in C_cal, compute a_maj via M_0's majority over K=8 samples.
#   Run V(p, a_maj) with the disjoint answer extractor (see Phase 3).
#   Estimate false-accept rate FAR = #(V accepts AND a_maj != y*) / #(V accepts)
#   Estimate false-reject rate FRR = #(V rejects AND a_maj == y*) / #(V rejects)
#   Set calibrated gate threshold tau = 1 - FAR  (so gate is monotone in P(correct | V accepts))
#   Report FAR, FRR, and gate-vs-ground-truth agreement as first-class measured quantities.

for round r in 1..R:
    # Phase 1: synthesize candidate problem-hint pairs
    P = []
    for i in 1..N_synth:                      # N_synth = 128 per round (power analysis in experiment)
        problem p ~ M_r(prompt="write a solvable problem")
        hint h   ~ M_r(prompt=p, "write a strategy hint only teacher sees")
        P.append((p, h))

    # Phase 2: sample student rollouts, compute majority answer
    for (p, h) in P:
        rollouts = [M_r(p) for _ in 1..K]      # K = 8 samples, no hint
        a_maj = majority(extract_answer(rollouts))   # extract_answer is a fixed regex/parser DISJOINT from M_r
        share_completed = fraction(rollouts with parseable answer)

    # Phase 3: VERIFIER GATE (the new bridge), with calibrated soft gate
    for (p, h) in P:
        v_ok = V(p, a_maj)                      # independent correctness check
        # V is a symbolic/executable checker for math;
        # for non-math, a held-out reference solver with fixed weights.
        # Soft calibrated gate: gate = 1 if v_ok else 0, then multiply by (1 - FAR)
        # to account for verifier false-accepts; if V abstains (undecidable), gate = 0.
        gate = (1 - FAR) if v_ok else 0.0

    # Phase 4: GRPO reward for synthesizer, gated on verifier
    for (p, h) in P:
        D = KL( M_r(.|p,h) || M_r(.|p) )        # hint-induced teacher-student divergence
        reward = gate * ( D * share_completed )  # divergence only counts if certified
        # GRPO advantage over the group of N_synth pairs
    update synthesizer via GRPO with {reward}

    # Phase 5: select pairs with lowest divergence early in student responses
    #         among VERIFIED pairs only (gate > 0)
    S = top_k( {(p,h) : gate > 0}, key=early_divergence, k=64 )
    # Phase 6: on-policy self-distillation of student on S
    student = M_r; train student on S via on-policy distillation
    M_{r+1} = student
```

**(C) Why this design.** We chose a *gated multiplicative* reward over an additive correctness bonus because a bonus lets high-divergence-but-wrong pairs still contribute gradient (the exact failure OPSE exhibits), accepting the cost that unverified pairs yield zero signal and N_synth must be large enough to keep the verified set non-empty. We chose a *symbolic/executable verifier* over a learned reward model because a learned verifier inherits the same self-consistency bias that OPSE already has (it would be trained on the same distribution), accepting the cost that VG-OPSE is restricted to domains where an executable checker exists. We chose to *filter the distillation set by gate > 0* rather than reweighting all pairs because distillation on wrong-but-consistent pairs is the precise mechanism that reinforces confident errors, accepting the cost of discarding potentially useful hard negatives. A domain expert would not describe this as 'OPSE + a verifier' because the gate changes the *sign structure* of the reward landscape — the optimizable region is now the intersection of high-divergence and verifier-accepted, which is not reachable by any additive composition of OPSE's reward and a correctness term. The verifier-reliability calibration (FAR, FRR, and the (1 - FAR) scaling) makes the load-bearing assumption explicit: we assume V is sound and complete, and we measure its deviation from that assumption on a held-out certified set rather than asserting it.

**(D) Why it measures what we claim.** The computational quantity `gate = (1 - FAR) if V(p, a_maj) else 0` measures *answer correctness of the hint-preserving majority answer* because the named assumption is that V is a sound and complete decision procedure for the problem domain (e.g., a symbolic solver that exactly decides whether a_maj satisfies p); this assumption fails when V is a reference solver whose own errors correlate with M_r's errors (e.g., both share a tokenizer-level bias), in which case `gate` reflects *agreement with a correlated reference* rather than ground-truth correctness. The calibration set C_cal and the reported FAR/FRR quantify this failure mode directly. The quantity `reward = gate * D * share_completed` measures *the learning value of a problem-hint pair for correctness-improving distillation* because the named assumption is that hint-induced divergence on a verifier-certified pair is monotone in the information the hint carries about the correct reasoning path; this assumption fails when the hint increases divergence via stylistic rather than reasoning-path variation, in which case the reward reflects *surface-form divergence* rather than reasoning gain. The quantity `early_divergence` in the selection step measures *where in the response the hint's effect concentrates* because the named assumption is that early-token divergence localizes the strategy-level signal; this fails when the strategy is expressed late in the chain-of-thought, in which case selection reflects *early-token noise* rather than strategic signal.

## Contribution

(1) A verifier-gated reward mechanism for zero-data on-policy self-distillation in which the GRPO divergence reward is multiplicatively gated on an independent oracle's certification of the hint-preserving majority answer, making the optimizable region the intersection of high hint-induced divergence and verified correctness. (2) A design principle for self-distillation reward calibration: correctness certification must be applied to the *majority answer that the hint preserves*, not to individual rollouts, so that the gate is a property of the pair rather than of a sample, and this placement is what prevents confident-consensus reinforcement. (3) A verified-pair selection rule that restricts the distillation set to oracle-certified pairs before divergence-based ranking, isolating the distillation signal from self-consistency artifacts.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | Two competition math benchmarks (MATH and GSM8K) | Matches OPSE; symbolic verifier is exact here; reduced from four to two per feasibility review |
| Primary metric | Average accuracy on held-out problems | Directly measures correctness-improving distillation |
| Secondary metric | Accuracy on the confidently-wrong subset (majority answer wrong with sample agreement ≥ 0.75) | Operationalizes the mechanism claim; subset construction pre-registered |
| Secondary metric | Verifier false-accept rate (FAR) and false-reject rate (FRR) on C_cal | Measures the load-bearing assumption directly |
| Baseline | OPSE (ungated divergence reward) | Tests whether the verifier gate removes consistent-error reinforcement |
| Baseline | OPSD on curated data | Tests whether zero-data gating beats curated supervision |
| Baseline | GRPO on curated data | Tests whether self-evolution loop adds value beyond RL |
| Ablation-of-ours | VG-OPSE without gate filter (additive bonus: reward = D*share + λ·gate, λ tuned on C_cal) | Tests multiplicative sign-structure claim |
| Ablation-of-ours | VG-OPSE with hard gate (gate = 1 if v_ok else 0, no (1 - FAR) scaling) | Tests whether calibration matters |

### Why this setup validates the claim

The central claim is that the verifier gate changes the sign structure of the reward landscape, so that distillation only reinforces hint-induced divergence on pairs whose majority answer is actually correct. Competition math benchmarks are the right testbed because a symbolic checker can exactly decide correctness, letting the gate measure ground truth rather than agreement with a correlated reference. OPSE is the decisive baseline: it shares our zero-data synthesizer/student loop but rewards divergence without certification, so any gap between OPSE and VG-OPSE isolates the gate's contribution rather than confounding it with loop design. OPSD-on-curated-data and GRPO-on-curated-data test the secondary sub-claim that a gated self-evolution loop beats externally supervised training at equal or lower data cost. The additive-bonus ablation directly tests the mechanism claim: if additive composition were sufficient, the ablation would match ours; if the gate's sign structure matters, the ablation should sit between OPSE and VG-OPSE. The hard-gate ablation tests whether the (1 - FAR) calibration is necessary or whether the raw accept bit suffices. Accuracy is the right primary metric because the predicted effect is concentrated on problems where the model is confidently wrong, and accuracy on those subsets is what a correctness-improving distillation method should move. The confidently-wrong subset is pre-registered as: problems where the majority answer over K=8 samples is wrong (verified by V) and the sample agreement (fraction of rollouts matching the majority) is ≥ 0.75. The verifier calibration set C_cal (512 problems) is held out from all training and evaluation, and FAR/FRR are reported as first-class quantities so the gate's independence from M_r is measured, not assumed.

### Expected outcome and causal chain

**vs. OPSE** — On a case where the synthesizer writes a problem whose majority answer is confidently wrong but internally consistent, OPSE's ungated divergence reward still credits the hint because divergence and completion share are high, so distillation reinforces the wrong reasoning path. Our method instead zeroes that pair's reward via the verifier gate and drops it from the distillation set, so the student never sees the confident-error pair. We expect a noticeable accuracy gap concentrated on the confidently-wrong subset, with near-parity on problems the base model already solves.

**vs. OPSD on curated data** — On a case where curated data is scarce or off-distribution relative to the model's own failure modes, OPSD supervises on problems that do not target the model's actual confident errors, so gains saturate quickly. Our method instead synthesizes problems around the model's own strategies and certifies them, so the distillation signal is on-policy and correctness-verified. We expect our method to match or exceed OPSD's one-round gain and to widen the gap in later rounds as curated data cannot adapt to the evolving student.

**vs. GRPO on curated data** — On a case where curated RL data rewards a correct final answer reached by a shortcut, GRPO reinforces the shortcut because its reward is outcome-only and not tied to hint-induced reasoning divergence. Our method instead only distills pairs where the hint's divergence is certified against the majority answer, so the shortcut is not preferentially reinforced. We expect a modest but consistent edge on multi-step problems where shortcut answers are common, and parity on single-step problems.

**vs. VG-OPSE without gate filter (additive bonus)** — On a case where a high-divergence pair is wrong but the additive correctness bonus is small relative to the divergence term, the ablation still admits the pair into the gradient, so confident errors leak through. Our method instead multiplies the reward by the gate, so wrong pairs contribute exactly zero regardless of divergence magnitude. We expect the ablation to land between OPSE and VG-OPSE, with its residual gap concentrated on the confidently-wrong subset.

**vs. VG-OPSE with hard gate** — On a case where the verifier has a non-negligible false-accept rate (FAR > 0), the hard gate admits confident-error pairs that the calibrated gate downweights by (1 - FAR). We expect the hard-gate ablation to show a small but measurable degradation relative to the calibrated gate, concentrated on pairs where V's accept bit disagrees with ground truth in C_cal.

### What would falsify this idea

If VG-OPSE's gain over OPSE is uniform across all problem subsets rather than concentrated on the confidently-wrong subset the gate is designed to filter, the mechanism claim is wrong and the gain is attributable to something other than the verifier gate. Likewise, if the additive-bonus ablation matches VG-OPSE, the claimed sign-structure advantage of multiplicative gating is falsified. If the calibrated gate does not outperform the hard gate, the (1 - FAR) scaling is unnecessary and the load-bearing assumption is not mitigated by calibration.

## References

1. Zero-Data On-Policy Self-Evolution of Large Language Models
