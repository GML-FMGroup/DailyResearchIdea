# Drift-Gated Co-Evolution Calibration for Self-Evolving Language Model Training

## Motivation

Self-evolving training architectures such as Sage Evolve pair an optimization loop with an independently evolving evaluator (Sage Atlas), but they certify evaluation independence only at construction time via fixed anchors and versioned archival, not during co-evolution. Meanwhile, Mind the Gap formalizes the generation-verification gap as a static model property measured against a stable oracle, so it cannot speak to a setting where both the policy and the verifier drift across rounds. The structural root cause is that the two loops are coupled through the item bank and policy updates yet gated only by per-round data-quality checks, so a verifier that silently drifts with the policy can keep passing local checks while the generation-verification gap collapses — making curriculum gains and benchmark gains indistinguishable from verifier-policy co-adaptation.

## Key Insight

Because the generation-verification gap is only meaningful relative to a fixed reference, coupling policy and verifier drift can be certified by a monotone consistency functional computed on immutable versioned anchor items whose reference labels never enter either loop, so any non-monotone movement of that functional is attributable to co-drift rather than to genuine capability change.

## Method

**What it is.** Drift-Gated Co-Evolution Calibration (DGCC) is a controller that wraps Sage Evolve's dual-loop architecture. Its inputs are the current policy checkpoint π_t, the current Sage Atlas item bank B_t, the versioned anchor set A (immutable, never used for training or item generation), and the previous round's certificate state (g_{t-1}, C_{t-1}). Its outputs are a scalar coupling gap g_t, a monotone consistency certificate C_t ∈ {PASS, DEGRADED, FAIL}, and a gate decision that admits, rolls back, or freezes the round's policy update and item-bank mutation.

**Load-bearing assumption (stated explicitly).** DGCC assumes that the immutable anchor set A is drawn from the same capability distribution as the evolving curriculum and that its frozen reference labels remain a valid, difficulty-invariant oracle, so that any non-monotone movement in g_t = gap_policy_t + gap_verifier_t is attributable to policy-verifier co-drift rather than to curriculum reallocation or anchor out-of-distribution coverage. This assumption is load-bearing and is not verified by the certificate itself; the method therefore (i) reports the two terms of g_t separately in the ledger so a curriculum shift that moves both terms together is visible, (ii) re-draws anchors from a frozen pool stratified by the current curriculum's capability region so A tracks coverage rather than assuming it, and (iii) re-estimates anchor difficulty each round against an external, non-evolving reference (held-out human or oracle labels on a rotating, never-trained-on pool) so that a difficulty shift is not read as co-drift. Where these checks fail, g_t reflects anchor out-of-distribution coverage rather than coupling drift, and the certificate is reported as DEGRADED rather than PASS.

**How it works.**

```pseudocode
# Anchors A: fixed items with frozen reference labels, black-box isolated
# from both the optimization loop and Sage Atlas item generation.
# A is drawn from a frozen pool P stratified by the current curriculum's
# capability region (strata re-drawn each round from P, never from B_t).
# Round t of Sage Evolve produces candidate policy π_t (from π_{t-1})
# and candidate item bank B_t (from B_{t-1}).

1. ANCHOR PROBE (both loops, same A):
     for each anchor a in A:
         r_pi(a)  = π_t(a)                      # policy response
         v_atlas(a) = Atlas_t.verify(a, r_pi(a)) # verifier judgment
         s_ref(a)   = frozen reference score(a)  # never updated
     gap_policy_t   = mean_a [ s_ref(a) - score(r_pi(a)) ]
     gap_verifier_t = mean_a [ s_ref(a) - v_atlas(a) ]
     g_t = gap_policy_t + gap_verifier_t        # coupling gap
     # difficulty re-estimation against external non-evolving reference:
     d_t(a) = external_ref_score(a) - s_ref(a)   # per-anchor difficulty shift
     # strata re-draw: A_t = stratified_sample(P, capability_region(B_t), |A|)

2. CAUSAL CONSISTENCY CHECK (intervention on anchors only):
     for each anchor a and each of K=5 counterfactual edits e(a)
         that preserve the reference label:
         delta_v(a,e) = v_atlas(e(a)) - v_atlas(a)
     causal_drift_t = mean_{a,e} |delta_v(a,e)| / (|A|*K)
     # large delta_v on label-preserving edits => verifier drifted
     # edit-operator validation: on a held-out anchor subset A_val
     # (never used by the gate), check that |score(e(a)) - score(a)| <= eps
     # for eps = 0.05; edits failing this are dropped from the probe.

3. MONOTONE CERTIFICATE UPDATE:
     C_t = PASS      if g_t <= g_{t-1} + tau_g  and causal_drift_t <= tau_c
         = DEGRADED if g_t <= g_{t-1} + 2*tau_g and causal_drift_t <= 2*tau_c
         = FAIL      otherwise
     # tau_g, tau_c calibrated on round 0 anchors via bootstrap (95th pct,
     # 1000 resamples); thresholds re-calibrated whenever |A| changes.
     # If |gap_verifier_t - gap_policy_t| <= tau_g while g_t rises, the
     # certificate is reported DEGRADED (curriculum reallocation, not co-drift).

4. GATE DECISION (closed-form, no learned router):
     if C_t == PASS:
         commit π_t and B_t; append (g_t, C_t) to certificate ledger
     elif C_t == DEGRADED:
         commit π_t only; freeze B_t (item bank mutation blocked)
         re-run step 1-2 with 2x anchor subsample next round
     else: # FAIL
         rollback to π_{t-1}, B_{t-1}; increase anchor set by 25%
         (drawn from frozen pool P, never from B_t)

5. LEDGER: store (t, g_t, gap_policy_t, gap_verifier_t,
     causal_drift_t, d_t, C_t, anchor_hash) in versioned archival.
```

**Why this design.** We chose a closed-form threshold gate on the anchor-measured coupling gap over a learned gating head because the gate must be auditable and cannot itself drift with the policy it is meant to constrain, accepting the cost that fixed thresholds may be conservative early in training; thresholds are instead re-calibrated by bootstrap on round-0 anchors. We chose immutable anchor items with frozen reference labels over reusing Sage Atlas's dynamic item bank as the reference because Atlas is itself evolving, so measuring the verifier against its own bank would make the consistency functional self-referential — unlike Sage Evolve's fixed anchors, which are used for anti-gaming but not to define a monotone certificate, and unlike Mind the Gap's static oracle, which assumes the verifier does not move. We chose counterfactual label-preserving edits as the causal consistency probe over held-out accuracy alone because accuracy conflates policy improvement with verifier drift, accepting the cost of needing a label-preserving edit operator per anchor type. We chose a three-level gate that freezes the item bank before rolling back the policy because item-bank drift is the more common and cheaper-to-revert failure mode, accepting the cost that a genuinely useful bank update may be delayed by one round. This is not a variant of Sage Evolve: Sage Evolve's anchors are static anti-gaming checks, whereas DGCC turns anchor probes into a monotone temporal certificate whose violation triggers rollback — a coupling invariant Sage Evolve does not define.

**Why it measures what we claim.** The scalar g_t measures policy-verifier coupling drift because the assumption that anchors A are drawn from the same capability distribution as the training rounds and that reference labels are fixed makes any residual movement in g_t attributable to co-drift rather than task change; this assumption fails when the training curriculum shifts to a capability region not represented in A, in which case g_t reflects out-of-distribution anchor coverage rather than coupling drift. The quantity causal_drift_t measures verifier drift because the assumption that label-preserving counterfactual edits should not change verifier judgments holds when the verifier is a faithful function of the reference label; this assumption fails when the edit operator accidentally changes task difficulty, in which case causal_drift_t reflects edit sensitivity rather than verifier drift. The certificate C_t measures the monotone consistency invariant because the assumption that a genuine capability improvement cannot increase the anchor gap makes g_t non-increasing under honest co-evolution; this assumption fails when a round legitimately trades anchor performance for a new capability, in which case C_t reflects curriculum reallocation rather than inconsistency. The gate decision measures coupling-invariant enforcement because the assumption that rollback restores the last certified joint state makes the ledger a valid reference; this assumption fails when the policy and item bank are checkpointed asynchronously, in which case the gate reflects checkpoint staleness rather than invariant violation.

## Contribution

(1) A drift-gated co-evolution calibration controller (DGCC) that operationalizes a monotone consistency certificate over a shared immutable anchor set, turning the generation-verification gap from a static diagnostic into a round-by-round gating signal for both policy and item-bank updates. (2) A causal consistency probe using label-preserving counterfactual edits on anchors that separates verifier drift from policy improvement, a distinction prior self-improvement and curriculum-RL frameworks do not make. (3) A versioned certificate ledger and three-level gate (admit / freeze-bank / rollback) that provides an auditable record of coupling-invariant satisfaction across training rounds.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | Sage Evolve round stream on 35B MoE | Matches the dual-loop setting DGCC wraps |
| Dataset (feasibility) | 7B model with synthetic dual-loop (small verifier trained alongside policy) | Validates gate mechanics before 35B runs |
| Primary metric | Certified-round rate at fixed gap, computed on a held-out anchor set A_val not used by the gate | Breaks circularity between gate and metric |
| Secondary metric | False-positive rate of the certificate on injected-drift vs no-drift rounds | Validates thresholds tau_g, tau_c |
| Baseline | Sage Evolve (ungated) | Tests whether gating prevents co-drift |
| Baseline | Static-anchor anti-gaming only | Tests whether monotone certificate adds value |
| Baseline | Mind-the-Gap oracle-verifier | Tests whether moving-verifier assumption matters |
| Baseline | Learned gating head (2-layer MLP, hidden=256, GeLU, trained on round-0 anchor features) | Tests whether closed-form certificate is necessary |
| Ablation-of-ours | DGCC without counterfactual probe | Isolates causal probe's contribution |
| Ablation-of-ours | DGCC with g_t = gap_policy_t + gap_verifier_t vs gated on |gap_verifier_t - gap_policy_t| | Isolates the drift-attribution term |

### Why this setup validates the claim

The central claim is that a monotone anchor certificate plus a closed-form gate keeps policy and verifier coupled where an ungated dual loop cannot. Sage Evolve (ungated) tests the core sub-claim: if co-drift is real, its rounds should show rising anchor gap with no mechanism to stop it. Static-anchor anti-gaming tests whether the added monotone temporal structure—not merely having anchors—is what yields rollback decisions. Mind-the-Gap's oracle-verifier baseline tests the assumption that the verifier moves; if that baseline matches DGCC, the coupling problem is not being exercised. The learned gating head baseline tests whether the closed-form certificate is necessary rather than merely convenient: if a learned head matches DGCC, the auditability argument is not load-bearing. The ablation removes the counterfactual probe, so any gap between it and full DGCC is attributable to causal consistency checking rather than to gating per se. Certified-round rate at a fixed gap threshold is computed on a held-out anchor set A_val that the gate never sees, so a method cannot improve it by simply scoring higher on public benchmarks or by tuning the gate to its own anchors; it must keep the gap bounded across rounds on anchors it did not select. The calibration experiment injects known verifier perturbations (label-flip noise at rates 0.05, 0.10, 0.20) and known no-drift policy-only improvements, and reports the empirical distribution of g_t and causal_drift_t under both conditions to validate tau_g and tau_c. The 7B synthetic dual-loop feasibility study reports compute cost per round for the anchor probe and counterfactual edits before committing to 35B MoE runs.

### Expected outcome and causal chain

**vs. Sage Evolve (ungated)** — On a case where the item bank mutates toward a capability region absent from the anchors, the ungated baseline commits both π_t and B_t because it has no temporal invariant to violate, so the anchor gap drifts upward round over round and the verifier's judgments silently decouple from the reference labels. Our method instead computes g_t and causal_drift_t on the same anchors each round and freezes the bank when the certificate degrades, because the monotone threshold is defined against g_{t-1} rather than an absolute level. We expect a clear divergence in certified-round rate after the first curriculum shift: near-parity on early rounds, then a widening gap on rounds following bank mutations.

**vs. Static-anchor anti-gaming only** — On a case where a label-preserving edit exposes verifier sensitivity, the static-anchor baseline sees unchanged anchor accuracy and commits the round, because anchors used only as anti-gaming checks are evaluated pointwise and carry no temporal or counterfactual structure. Our method instead runs the K counterfactual edits and flags causal_drift_t above tau_c, because the probe is designed to move only what a faithful verifier should ignore. We expect the baseline to look equivalent on ordinary rounds but to accumulate degraded certificates specifically on rounds where the edit operator is active, giving a concentrated rather than uniform separation.

**vs. Mind-the-Gap oracle-verifier** — On a case where the verifier itself drifts while the policy improves, the oracle-verifier baseline attributes the change to genuine capability gain and distills it, because its formulation assumes a stationary verifier and a static oracle. Our method instead separates gap_policy_t from gap_verifier_t on the same anchors, so verifier movement is visible as its own term rather than folded into policy improvement. We expect our method to match the oracle baseline when the verifier is stable and to diverge sharply once verifier drift is injected, with the gap concentrated in the verifier term of the ledger.

**vs. Learned gating head** — On a case where the learned head is trained on round-0 anchor features and the curriculum later shifts, the learned head's decision boundary is fixed at round 0 and cannot track the new capability region, so it should commit rounds that DGCC flags. We expect DGCC to match the learned head on early rounds and to outperform it after the first curriculum shift, with the difference concentrated in rounds where the anchor strata are re-drawn.

**vs. DGCC without counterfactual probe** — On a case where the verifier drifts but the policy term is unchanged, the no-probe ablation sees g_t rise only through gap_verifier_t and may still flag, but it cannot distinguish verifier drift from edit sensitivity. We expect the no-probe ablation to match DGCC on policy-driven rounds and to underperform on verifier-injected rounds, isolating the causal probe's contribution.

### What would falsify this idea

If DGCC's certified-round advantage over the ungated baseline is uniform across all rounds rather than concentrated in rounds following item-bank mutations or verifier-sensitive edits, the gate is not detecting co-drift and the central claim is wrong. Likewise, if removing the counterfactual probe leaves certified-round rate unchanged, or if the held-out A_val certified-round rate does not track the gate's own certificate, the causal consistency component or the certificate is not doing the work we attribute to it.

## References

1. Sage Evolve: A Self-Evolving Framework Driven by Blackbox Dynamic Observation
