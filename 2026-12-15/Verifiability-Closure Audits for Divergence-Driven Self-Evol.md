# Verifiability-Closure Audits for Divergence-Driven Self-Evolution Beyond Programmatic Oracles

## Motivation

Self-evolution loops that synthesize their own training problems, such as SENS (arXiv:2612.20551), currently rely on a fixed finite-integer interpreter that makes every synthesized problem exactly checkable, so the reported gains cannot distinguish a property of the loop from a property of the oracle; SERS (venue:neurips:2025:4d1db0144627) similarly assumes that task-similarity regularization is sufficient to preserve knowledge without any condition on how new tasks are verified. The structural gap is that no existing self-evolving LLM work states what must be true of a verifier—soundness, coverage, and monotone acceptance under policy shift—for divergence-targeted synthesis plus OPD/GRPO reselection to remain certified when the oracle is learned, noisy, or applied to non-programmatically-checkable domains, so correctness is tied to a clean interpreter rather than to a general property of the loop.

## Key Insight

Certified self-evolution requires a verifiability-closure invariant: the accepted-synthesis set must be a monotone, coverage-bounded subset of the true-correct set whose coverage does not shrink faster than the teacher-student divergence it is used to select on, and this invariant can be measured directly from paired oracle disagreement rather than assumed from the presence of an interpreter.

## Method

## VCA-SE: Verifiability-Closure Audited Self-Evolution

**(A) What it is.** VCA-SE takes a forked student/teacher LLM pair, a target domain with an imperfect verifier V (either a learned reward model or a noisy checker), and a small gold audit set G of human-verified items; it outputs a sequence of updated teachers together with a per-round closure certificate (three scalar audit statistics, a matched-audit joint-risk lower bound, a gold-vs-synthesized drift statistic, and an accept/reject decision) that states whether this round's divergence-targeted synthesis and OPD/GRPO reselection may be trusted to have produced certified improvement.

**Load-bearing assumption (stated explicitly).** The certificate's audit statistics are computed on a per-round audit sample drawn from the current round's synthesized set Q_k (a divergence-stratified subsample, human-verified), so they estimate verifier coverage/soundness on the distribution actually being trained on. The fixed gold set G is retained only as a drift anchor: the assumption is that G remains exchangeable with Q_k, and this assumption is not assumed but measured each round as the gold-vs-synthesized discrepancy statistic `drift_k`; when `drift_k` exceeds its threshold the certificate is flagged as gold-set-representativeness-limited rather than true coverage.

**(B) How it works.**

```pseudocode
# Inputs: base model M0 -> forked (student S0, teacher T0)
#         verifier V (learned RM or noisy checker), gold audit set G (n=200, stratified)
#         external cold-start bank B (1024 items, used once)
# Hyperparameters: K=9 rounds, tau=0.05 (coverage-drop budget),
#                  eps=0.02 (soundness slack), m=64 (audit draws/round),
#                  n_audit=200 (matched audit sample per round, human-verified),
#                  rho=0.5 (divergence weight in reselection), lr=1e-5,
#                  drift_thresh=0.35 (cosine distance between G and Q_k embeddings),
#                  alpha=0.05 (one-sided confidence level for joint-risk LCB)

T = cold_start_GRPO(T0, S0, B)                    # one external update, as in SENS
for k in 1..K:
    # 1. divergence-targeted synthesis (inherited from SENS)
    D_k = token_KL(T, S)                           # per-token KL, teacher vs student
    Q_k = synthesize(T, D_k, n=2048)               # problems amplifying D_k

    # 2. oracle labelling + acceptance (the closure gate)
    for q in Q_k:
        y_hat(q) = V(q, T(q))                      # verifier judgement
        a(q)     = 1[ y_hat(q) == 1 ]              # accept iff V accepts
    A_k = { q in Q_k : a(q)=1 }

    # 3. verifiability-closure audit on a distribution-matched sample
    #    draw n_audit=200 items from Q_k stratified by D_k decile, human-verify them
    M_k = stratified_sample(Q_k, by=D_k, n=n_audit)   # matched audit sample
    #    soundness  = P(V accepts | gold-correct)
    #    coverage   = P(V accepts | gold-correct) / P(gold-correct)  (recall)
    #    monotonicity = Spearman( V-score, gold-correct ) over M_k
    snd_k  = mean_{q in M_k}[ a(q) ]
    cov_k  = mean_{q in M_k}[ a(q) * c(q) ] / mean_{q in M_k}[ c(q) ]
    mono_k = spearman( V-score(q), c(q) )
    #    joint-risk lower confidence bound: P(V accepts and item is correct)
    #    computed on M_k via bootstrap (1000 resamples) at level alpha=0.05
    lcb_k  = bootstrap_lcb( mean_{q in M_k}[ a(q) * c(q) ], alpha=0.05 )
    #    gold-vs-synthesized drift diagnostic (embedding cosine distance)
    drift_k = 1 - cosine( mean_embed(G), mean_embed(Q_k) )
    # closure condition: coverage must not drop faster than divergence gain,
    # and the joint-risk LCB must clear the previous round's LCB
    closure_k = (cov_k >= cov_{k-1} - tau) and (snd_k >= snd_{k-1} - eps) \
                and (mono_k >= 0.6) and (lcb_k >= lcb_{k-1} - eps) \
                and (drift_k <= drift_thresh)

    if not closure_k:
        # fallback: freeze synthesis, keep only gold-anchored items
        A_k = G_correct ; closure_k = False

    # 4. reselection + OPD/GRPO update (inherited from SENS, gated by closure)
    R_k = select(A_k, score = rho*D_k + (1-rho)*verifiable_advantage(V))
    T   = OPD(T, S, R_k)                            # preference transfer
    S   = GRPO(S, R_k)                              # student update
    T   = EMA(T, S, 0.5)                            # next teacher
    emit certificate (k, snd_k, cov_k, mono_k, lcb_k, drift_k, closure_k)
```

**(C) Why this design.** We chose a gold-anchored audit over trusting the verifier's own accept rate because a learned verifier's self-reported accuracy is not identifiable from the loop's own outputs, accepting the cost of a small human-verified set (n=200, stratified) that must be refreshed per domain. We chose a monotone-acceptance check (Spearman on the matched audit sample) over a single soundness threshold because policy shift changes the verifier's operating point, accepting the cost that rank correlation is coarser than a calibrated probability and can miss localized miscalibration. We chose to gate the OPD/GRPO step on the closure certificate rather than to reweight losses by verifier confidence, because confidence-weighted training is a known-fragile calibration proxy (cf. Kadavath/Tian/Mielke negative results) and gating gives an explicit falsifiable stop rule, accepting the cost that a false closure rejection wastes a round. We chose to inherit SENS's divergence-targeted synthesis and OPD/GRPO reselection unchanged so that any change in outcome is attributable to the closure audit rather than to a different optimizer; a domain expert would not describe VCA-SE as a variant of SENS because SENS's correctness argument is entirely delegated to the fixed finite-integer interpreter, whereas VCA-SE replaces that delegation with a measured, per-round invariant on the verifier itself—the interpreter is no longer the object being trusted, the closure certificate is. We chose to draw the audit sample from Q_k rather than from G because SENS deliberately synthesizes off-distribution relative to any static set, so a gold-only recall estimate would measure gold-set representativeness rather than true coverage; G is retained only as a drift anchor and the discrepancy is reported as a first-class certificate statistic.

**(D) Why it measures what we claim.** `cov_k` (verifier acceptance restricted to gold-correct items in the matched audit sample M_k) measures verifiability coverage because the assumption that M_k is drawn from the same divergence-stratified distribution as Q_k makes recall on M_k an unbiased estimate of the fraction of true-correct synthesized problems the oracle will accept; this assumption fails when the human verification of M_k is itself biased toward easy items, in which case `cov_k` reflects audit-sample representativeness rather than true coverage of the evolving problem space. `snd_k` (acceptance rate on gold-correct items in M_k) measures oracle soundness because the assumption that V's accept decision on M_k is drawn from the same noise process as on Q_k makes the audit a valid estimate of false-accept risk; this assumption fails when the learned verifier is adversarially overfit to the teacher's style, in which case `snd_k` reflects stylistic familiarity rather than logical soundness. `mono_k` (Spearman between V-score and gold correctness on M_k) measures monotone acceptance under policy shift because the assumption that rank order is preserved across the teacher-student divergence makes rank correlation a sufficient statistic for the oracle's ordering behavior; this assumption fails when the verifier's score scale is non-monotone in correctness at the tails, in which case `mono_k` reflects mid-range ordering only. `lcb_k` (bootstrap lower confidence bound on P(V accepts and item is correct) over M_k) measures the joint risk of accepting a wrong item because the assumption that the bootstrap resamples approximate the sampling distribution of the matched audit makes the LCB a conservative bound; this assumption fails when M_k is too small or too correlated, in which case `lcb_k` reflects resampling noise rather than true joint risk. `drift_k` (embedding cosine distance between G and Q_k) measures the exchangeability assumption between the fixed gold set and the evolving synthesized distribution because the assumption that embedding distance tracks distributional shift makes it a valid diagnostic; this assumption fails when the embedding model is insensitive to the relevant semantic shift, in which case `drift_k` reflects surface lexical distance rather than true distributional drift. Finally, `closure_k` (the conjunction of these thresholds) measures the motivation-level concept of verifiability closure because the assumption that coverage drop, soundness drop, monotonicity, joint-risk LCB, and drift jointly bound certified-improvement loss makes the conjunction a conservative sufficient condition; this assumption fails when the terms trade off (high coverage, low soundness), in which case `closure_k` reflects a conjunctive proxy rather than the true joint risk.

## Contribution

(1) VCA-SE, a self-evolution framework that replaces SENS's implicit reliance on a fixed finite-integer interpreter with an explicit per-round verifiability-closure certificate (soundness, coverage, monotone-acceptance audit statistics) that gates the OPD/GRPO update. (2) A concrete closure-audit protocol and a set of verifiability-closure conditions (soundness slack, coverage-drop budget, rank-monotonicity floor) that empirically predict whether divergence-targeted synthesis transfers to a learned or noisy verifier and to a non-programmatically-checkable domain. (3) A diagnostic dataset pairing gold-audited items with synthesized items across programmatically-checkable and non-checkable domains, enabling measurement of oracle drift under policy shift.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | Math self-evolution rounds on Qwen3-4B | Matches SENS setting and verifiable answers |
| Dataset | Non-programmatic domain: open-ended instruction following with a learned reward model | Tests closure where the oracle problem actually bites |
| Dataset | Noisy-checker stress test: math with verifier corrupted at controlled rates (5%, 10%, 20%) | Tests closure under imperfect oracles |
| Primary metric | Six-benchmark math average | Same outcome scale as SENS baseline |
| Secondary metric | Gold-vs-synthesized drift `drift_k` and matched-audit `lcb_k` per round | Directly measures the load-bearing assumption |
| Baseline | SENS | Tests whether closure audit adds value |
| Baseline | SENS with fixed verifier confidence weighting | Tests gating versus confidence reweighting |
| Baseline | SENS without gold audit, verifier accept rate only | Tests whether gold anchoring prevents drift |
| Baseline | SENS with static gold-only audit (no matched sample) | Tests whether distribution-matched audit matters |
| Ablation-of-ours | VCA-SE without closure gate | Isolates the closure certificate's contribution |
| Ablation-of-ours | VCA-SE with gold-only audit (no matched M_k) | Isolates the matched-audit repair |

### Why this setup validates the claim

The design pits VCA-SE against four baselines that isolate distinct sub-claims. SENS is the direct predecessor; comparing against it tests whether the closure certificate adds anything beyond the inherited divergence-targeted synthesis and OPD/GRPO loop. The confidence-weighted variant tests the specific design choice that gating is preferable to reweighting by verifier confidence. The no-gold-audit variant tests whether the gold-anchored audit is what prevents verifier self-confirmation. The static gold-only audit variant tests whether the distribution-matched audit sample M_k is what makes the certificate valid under synthesis drift. The ablation without the closure gate isolates the gate itself. The six-benchmark math average is the right primary metric because it is the same outcome SENS reports, so any gap is attributable to the closure audit rather than a changed evaluator. The non-programmatic instruction-following domain and the noisy-checker stress test extend the claim beyond the math setting where SENS's fixed interpreter already guarantees correctness. A falsifiable test requires that VCA-SE's advantage concentrate in rounds where the verifier's operating point shifts, not appear uniformly.

### Expected outcome and causal chain

**vs. SENS** — On a case where the verifier's acceptance behavior drifts after several self-synthesis rounds, SENS continues accepting synthesized problems whose labels are increasingly verifier-confirmed but logically wrong, because its correctness argument delegates to the fixed interpreter and never measures the verifier itself. Our method instead computes soundness, coverage, monotonicity, joint-risk LCB, and drift on the matched audit sample each round and freezes synthesis to gold-anchored items when closure fails, so we expect a noticeable gap in later rounds and parity in early rounds.

**vs. SENS with fixed verifier confidence weighting** — On a case where the verifier is overconfident on teacher-styled problems, confidence weighting upweights exactly the mislabeled items because confidence is a calibration proxy that fails under policy shift. Our method instead gates the entire OPD/GRPO step on the closure certificate, refusing to train on a round whose matched-audit soundness has dropped, so we expect fewer late-round regressions and a smaller variance across rounds.

**vs. SENS without gold audit, verifier accept rate only** — On a case where the verifier's self-reported accept rate stays high while its true recall on gold-correct items falls, the accept-rate baseline sees no warning because it has no external anchor. Our method instead detects the coverage drop on the matched audit sample and emits a rejection certificate, so we expect our advantage to appear specifically on rounds where the accept-rate baseline's own statistic is flat but matched-audit coverage is declining.

**vs. SENS with static gold-only audit (no matched sample)** — On a case where synthesis drifts off the gold distribution, the static gold-only audit reports stable coverage because it measures gold-set representativeness rather than true coverage of Q_k. Our method instead draws the audit sample from Q_k and reports `drift_k` as a first-class statistic, so we expect the static-audit baseline to miss late-round verifier failures that VCA-SE detects.

### What would falsify this idea

If VCA-SE's gain over SENS is uniform across all rounds and all benchmark subsets rather than concentrated in late rounds and in subsets where verifier operating-point shift is predicted, then the closure audit is not the causal mechanism and the central claim is wrong. Likewise, if the no-closure-gate ablation matches VCA-SE on every round, or if the static gold-only audit matches VCA-SE on the drift-heavy rounds, the certificate or the matched-audit repair adds nothing.

## References

1. SENS: Self-Evolving LLM via OPD for Needs-Driven Synthesis
