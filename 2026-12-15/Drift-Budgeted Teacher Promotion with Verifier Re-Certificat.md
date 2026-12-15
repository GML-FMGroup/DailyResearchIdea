# Drift-Budgeted Teacher Promotion with Verifier Re-Certification for Self-Evolving LLMs

## Motivation

Self-evolving pipelines such as SENS promote each round's student copy to the next teacher using only divergence-selected synthesis and a verifiable accuracy gate, so nothing certifies that successive teachers remain within a bounded distance of the cold-start policy or that the verifier still ranks candidate solutions correctly as the policy moves; across nine self-generated rounds these two omissions compound, allowing silent policy drift and reward hacking against a stale verifier. The root cause is structural: the promotion decision is a point-in-time accuracy check on the new policy alone, with no invariant tying the successor teacher jointly to the reference policy and to a re-audited verifier, so neither drift nor verifier staleness has any mechanism that can veto a round.

## Key Insight

Promotion is made a joint certificate over a policy-verifier pair rather than an accuracy threshold on the policy alone, so a successor teacher is admitted only when its token-level divergence from the frozen cold-start reference stays inside a round-indexed budget and the verifier's pairwise ranking agreement on a fixed re-scored audit set has not degraded, which makes compounding drift and verifier staleness observable and blockable at the exact round they occur.

## Method

## DBTP: Drift-Budgeted Teacher Promotion

### (A) What it is
DBTP wraps the SENS self-evolution loop with a promotion certificate. Inputs: the frozen cold-start reference policy $\pi_{\text{ref}}$, the current teacher $\pi_t$, the candidate successor $\pi_{t+1}$ produced by OPD + GRPO, the verifier $V_t$ (the finite-integer interpreter plus its answer-extraction/ranking rule), and a per-round audit set $\mathcal{A}_t$ of $N=512$ problems with gold answers resampled each round from the current synthesizer's problem distribution (never used for training). Outputs: a binary promotion decision, a per-round drift ledger entry, and (on rejection) a rollback target and a tightened next-round synthesis budget.

**Load-bearing assumption (stated explicitly):** the certificate's two vetoes are causally attributable to policy drift and verifier degradation only if (i) the audit prompts are drawn from the distribution the policy is actually being trained on, so reference-anchored KL on $\mathcal{A}_t$ tracks drift on synthesized problems, and (ii) the verifier-agreement comparison is difficulty-matched, so a drop in agreement cannot be explained by candidate samples being easier or harder than reference samples. Both assumptions are made testable by the calibration procedure in (B) and the calibration experiment in the evaluation.

### (B) How it works

```pseudocode
# One self-evolution round t -> t+1 (SENS synthesis/OPD/GRPO unchanged)
# Freeze once before round 0:
pi_ref   = cold_start_teacher            # frozen weights, never updated
B_0      = 0.35                          # initial KL budget (nats/token), calibrated by sweep
beta     = 0.15                          # per-round budget growth
rho_min  = 0.90                          # min difficulty-matched ranking agreement, calibrated by sweep
N_audit  = 512                           # audit problems per round
k        = 8                             # samples per audit problem per policy

# --- Calibration (run once before round 0, on a disjoint 256-problem held-out set) ---
# Sweep B_0 in {0.15, 0.25, 0.35, 0.50} and rho_min in {0.80, 0.85, 0.90, 0.95};
# select the pair maximizing held-out accuracy after 3 pilot rounds subject to
# rejection rate <= 0.25 (so the gate is not dominated by sampling noise).
# Also record the empirical correlation between d_t and drift on synthesized problems,
# and between rho_t and verifier error rate on gold-labeled held-out problems.

for t in 0 .. T-1:
    # --- SENS inner loop (inherited, unchanged) ---
    D_t      = synth_problems(pi_t, pi_student_t)        # divergence-amplified
    pi_s     = OPD(pi_t, pi_student_t, D_t)
    pi_cand  = GRPO(pi_s, reselect(D_t, divergence, verifiable_acc))

    # --- DBTP certificate (new) ---
    # 0. Resample audit set from the CURRENT synthesizer's problem distribution
    #    (same fixed finite-integer interpreter; gold answers computed by it)
    A_t = sample_audit(synth_problems(pi_t, pi_student_t), N_audit)

    # 1. Drift measurement on A_t only (no training data reuse)
    d_t = mean_{x in A_t} KL( pi_cand(.|x) || pi_ref(.|x) ) / |x|   # per-token nats
    B_t = B_0 + beta * t

    # 2. Verifier re-certification on the SAME audit set, difficulty-matched
    #    Sample k solutions from pi_cand and k from pi_ref on each x in A_t;
    #    bin samples by verifier confidence (5 equal-mass bins); within each bin,
    #    form all cross-policy pairs and compute Kendall-tau between V_t ranking
    #    and gold ranking; average tau over bins weighted by bin size.
    S_cand = sample_k(pi_cand, A_t, k)                  # 8 samples / problem
    S_ref  = sample_k(pi_ref,  A_t, k)                  # 8 samples / problem
    agree_now = matched_pairwise_agreement(V_t, gold, S_cand, S_ref, bins=5)
    agree_ref = stored_round0_agreement                # computed once on pi_ref with same binning
    rho_t     = agree_now / max(agree_ref, 1e-6)

    # 3. Existing SENS gate retained verbatim
    acc_gate   = verifiable_accuracy(pi_cand, D_t) >= verifiable_accuracy(pi_t, D_t)

    # 4. Joint promotion rule (conjunctive, no learned controller)
    promote = (d_t <= B_t) and (rho_t >= rho_min) and acc_gate

    if promote:
        pi_t = pi_cand
        ledger.append(t, d_t, B_t, rho_t, "ACCEPT")
    else:
        # Roll back to pi_t; tighten the next round's synthesis divergence target
        ledger.append(t, d_t, B_t, rho_t, "REJECT")
        synth_divergence_target *= 0.8
        if d_t > B_t:  B_0 = max(B_0 * 0.9, 0.10)   # shrink budget if drift-caused
```

### (C) Why this design
We chose a **conjunctive, closed-form promotion rule** over a learned controller or a weighted score because the two failure modes (policy drift, verifier staleness) are logically independent veto conditions, and a learned gate would reintroduce the exact unobservable decision surface that SENS's accuracy gate already suffers from; the cost is that a round can be rejected even when it would have improved accuracy, trading some sample efficiency for an auditable invariant. We chose to measure drift as **per-token KL against the frozen cold-start reference on a per-round resampled audit set** rather than as teacher-student divergence (which SENS already computes for synthesis) because teacher-student divergence is zero when both drift together, whereas reference-anchored KL is the only quantity that detects compounding drift; resampling the audit set from the current synthesizer's distribution keeps the measurement on the distribution actually being trained on, at the cost of recomputing gold answers each round. We chose **difficulty-matched pairwise ranking agreement on re-scored audit samples** rather than accuracy of the verifier because accuracy is a coarse pass/fail that saturates near the top of the range and cannot detect a verifier that has started preferring confidently wrong solutions, and matching on verifier confidence prevents a drop from being explained by candidate samples being easier or harder; the cost is $k=8$ samples per audit problem per policy per round. We chose **rollback plus synthesis-target tightening** over simply discarding the round because a rejected round still carries information about which divergence direction caused the violation; the cost is an extra hyperparameter ($0.8$ shrink factor). Crucially, a domain expert would not describe DBTP as a variant of standard KL-regularized RLHF or of SENS: those regularize the *training objective* and never gate the *promotion event*, and they never re-certify the verifier, so the structural property DBTP establishes — a round-indexed certificate over the (policy, verifier) pair — is absent from both.

### (D) Why it measures what we claim
`d_t`, the reference-anchored per-token KL on the per-round audit set $\mathcal{A}_t$, measures **compounding policy drift** because the frozen cold-start reference is a fixed anchor and KL is zero if and only if the successor's audit-set distribution equals the reference's; this assumption fails when the audit set is not representative of the synthesis distribution, in which case `d_t` reflects drift on the audit prompts only and can under-report drift on synthesized problems — which is why $\mathcal{A}_t$ is resampled from the current synthesizer's distribution each round. `rho_t`, the ratio of current to round-0 difficulty-matched verifier pairwise ranking agreement on re-scored candidate samples, measures **verifier staleness** because the verifier is re-applied to samples drawn from the *current* policy while gold labels are fixed and samples are matched on verifier confidence, so any drop in agreement must come from the verifier's ranking rule no longer matching gold on the new policy's output distribution; this assumption fails when the candidate samples are too easy or too hard for the verifier to discriminate, in which case `rho_t` reflects sampling difficulty rather than verifier degradation — which is why the comparison is binned by verifier confidence. The `acc_gate`, retained from SENS, measures **task-level improvement** because it compares verifiable accuracy of candidate and current teacher on the same synthesized problems; this assumption fails when those problems are themselves generated by a drifting synthesizer, in which case `acc_gate` reflects improvement on a shifting difficulty distribution rather than genuine capability gain.

## Contribution

(1) A joint policy-verifier promotion certificate (DBTP) that makes each self-evolution round's acceptance conditional on a reference-anchored drift budget and a re-audited verifier ranking-agreement floor, with a rollback-and-tighten response on rejection. (2) A per-round drift-and-staleness ledger that turns SENS's previously uncharacterized nine-round trajectory into an auditable sequence of accepted and rejected promotions. (3) A fixed held-out audit protocol with gold answers, reused across rounds, that decouples drift measurement and verifier re-certification from the self-generated synthesis stream.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Six-benchmark math suite (AIME2024 included) | Matches SENS evaluation, verifiable gold answers |
| Primary metric | Held-out math accuracy after nine self-evolution rounds | Detects compounding drift, not per-round gain |
| Baseline | Cold-start teacher | Isolates total self-evolution gain |
| Baseline | Uncertified SENS loop | Tests whether the certificate itself matters |
| Baseline | Accuracy-gate-only SENS | Tests the verifier re-certification sub-claim |
| Ablation-of-ours | DBTP with fixed budget, no verifier re-certification | Isolates drift vs. staleness vetoes |
| Calibration experiment | 256-problem held-out set; sweep B_0 ∈ {0.15,0.25,0.35,0.50}, rho_min ∈ {0.80,0.85,0.90,0.95} | Grounds thresholds and proxy correlations |
| Reduced-scale pilot | 3 rounds, 128 audit problems, Qwen3-4B | Feasibility within grad-student compute |

### Why this setup validates the claim

The central claim is that a round-indexed certificate over the (policy, verifier) pair prevents compounding drift and verifier staleness that an accuracy gate alone cannot see. The uncertified SENS loop tests whether any promotion gate is needed at all; the accuracy-gate-only variant tests the narrower sub-claim that re-certifying the verifier adds value beyond a task-level accuracy check; the cold-start teacher anchors how much of SENS's reported gain survives certification. The ablation with a fixed budget and no re-certification isolates which of DBTP's two vetoes produces any observed difference. The calibration experiment is load-bearing: it measures the correlation between audit-set KL and drift on synthesized problems, and between difficulty-matched pairwise agreement and verifier error rate on gold-labeled held-out problems, so the proxies are empirically grounded rather than assumed. Held-out accuracy after nine rounds is the right metric because both failure modes are compounding: a drifted policy or a stale verifier should produce a gap that widens with round index rather than a constant offset, and a per-round training-problem accuracy would be contaminated by the drifting synthesizer that DBTP is meant to catch. The reduced-scale pilot (3 rounds, 128 audit problems) checks that the certificate runs within a typical grad-student resource envelope before the full nine-round run.

### Expected outcome and causal chain

**vs. Cold-start teacher** — On problems requiring multi-step integer reasoning, the cold-start teacher fails because it never received targeted synthesis on its own capability gaps. Uncertified SENS closes much of that gap, but DBTP will accept a slightly smaller fraction of rounds because some candidates exceed the drift budget or degrade verifier agreement. We expect DBTP to retain most of SENS's gain over the cold-start teacher, with the shortfall concentrated in late rounds where drift accumulates, so the observable signal is a large gap versus cold-start that narrows only modestly relative to uncertified SENS.

**vs. Uncertified SENS loop** — On a late round where the synthesizer has drifted toward a narrow problem family, uncertified SENS promotes a teacher whose accuracy on that family rises while its distribution moves away from the frozen reference; the accuracy gate cannot see this because it scores only the drifting synthesizer's own problems. DBTP instead measures reference-anchored KL on the per-round resampled audit set and rejects that round, rolling back and tightening the synthesis divergence target. We expect uncertified SENS to show a late-round dip on benchmarks outside the drifted family, while DBTP holds those benchmarks roughly flat, producing a visible gap that grows with round index.

**vs. Accuracy-gate-only SENS** — On a round where the verifier's ranking rule begins preferring confidently wrong solutions, the accuracy gate still passes because the synthesized problems are ones the verifier scores favorably; the model is promoted with a stale verifier and later rounds inherit its misranked preferences. DBTP re-scores audit samples under the candidate and compares difficulty-matched pairwise agreement against the round-0 reference, so the staleness veto fires before promotion. We expect the accuracy-gate-only variant to degrade on verifier-sensitive subsets in later rounds while DBTP stays near its round-0 agreement level, with the divergence concentrated after the round where verifier agreement first drops.

### What would falsify this idea

If DBTP's advantage over uncertified SENS is uniform across early and late rounds and across benchmark subsets rather than concentrated in the late-round, out-of-drift-family cases where the predicted failure mode occurs, the certificate is not doing the causal work claimed. Equally, if the accuracy-gate-only variant matches DBTP on verifier-sensitive subsets, the verifier re-certification sub-claim is unsupported; and if the calibration experiment finds near-zero correlation between audit-set KL and synthesized-problem drift, or between difficulty-matched agreement and verifier error rate, the proxies are not measuring what they claim.

## References

1. SENS: Self-Evolving LLM via OPD for Needs-Driven Synthesis
