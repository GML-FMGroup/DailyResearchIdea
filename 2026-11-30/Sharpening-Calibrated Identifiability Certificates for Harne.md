# Sharpening-Calibrated Identifiability Certificates for Harness Weight Internalization

## Motivation

Recursive self-improvement methods such as BaseRSI (arXiv:2611.24578) write harness-induced activation deltas into a base model's key-value neurons via ReGap/ReKey, but the regression target is a per-block activation difference that is never checked against whether the harness's gain was genuine capability or a harness-specific activation artifact — the sharpening-to-internalization mapping is asserted, not verified. The structural root cause is that the edit signal and the evaluation surface are the same self-generated responses, so any activation delta the harness induces is trivially reproducible in weights regardless of whether it encodes transferable capability. Existing sharpening theory (ICLR 2025, 'Self-Improvement in Language Models: The Sharpening Mechanism') gives a verifier-reweighted ceiling on what self-improvement can extract from a base policy's own support, but no method uses that ceiling as a per-round falsification baseline for weight-level internalization.

## Key Insight

Because the sharpening ceiling is computable from the base policy's verifier-reweighted support alone — independent of any weight edit — the fraction of a ReKey round's held-out gain that exceeds that ceiling is a quantity that harness artifacts cannot inflate, so requiring it to be positive with statistical confidence makes each accepted edit round carry capability information the base policy's support could not already supply.

## Method

**What it is.** SCIC (Sharpening-Calibrated Identifiability Certificate) wraps each BaseRSI/ReKey edit round with an accept/reject test: it estimates the sharpening-only ceiling on a held-out capability probe, measures the post-edit gain on that same probe, and commits the weight edit only if the gain exceeds the ceiling by a margin that is statistically significant at a pre-registered confidence level. The load-bearing assumption is that the sharpening-only ceiling computed by verifier-reweighted resampling of the base policy's own samples on the held-out probe is a valid, tight upper bound on what verifier-filtering alone can achieve, so that any probe gain exceeding it can be attributed to the weight edit rather than to sharpening. To make this assumption explicit and testable, we replace the single verifier-reweighted plug-in ceiling with a paired, edit-blind control arm: for each round, we run an identical number of verifier-filtered SFT/RLHF sharpening steps on a frozen copy of M_{r-1} (no ReKey edit) and use that arm's held-out probe gain as the null, then require the ReKey arm to beat the sharpening arm by delta with a paired bootstrap. This makes the comparison an empirical A/B against the actual sharpening procedure rather than an unverified analytic ceiling, and it survives even if the sharpening ceiling is not a valid upper bound.

**How it works.**

```pseudocode
Input: base model M_0, harness H, probe set P (held out, never used in ReGap/ReKey),
       verifier V, rounds R, confidence alpha=0.05, margin delta=0.01, bootstrap B=1000,
       sharpening steps K=100, sharpening learning rate eta=1e-5, batch size 32

for r in 1..R:
    # (1) Edit-blind sharpening control arm: frozen copy of M_{r-1}, no ReKey edit
    M_sharp = copy(M_{r-1})
    for k in 1..K:
        S_k = { (x, y) : x in P, y ~ M_sharp(.|x), V(x,y)=1 }      # accept self-samples
        M_sharp = SFT(M_sharp, S_k, lr=eta, batch=32)              # verifier-filtered SFT
    ceiling_r = accuracy(M_sharp, P)                               # sharpening-only gain on P

    # (2) ReGap/ReKey edit round (unchanged from BaseRSI)
    D_r = { (x, a_H(x), a_M(x)) : x in self-generated responses }  # harness vs base activations
    edit_r = ReKey( regress a_H - a_M onto KV neurons, low-dim subspace )
    M_r' = apply(M_{r-1}, edit_r)

    # (3) Held-out probe gain, paired bootstrap over P
    gain_r = accuracy(M_r', P) - accuracy(M_{r-1}, P)
    gain_ci = bootstrap_CI(gain_r, P, B, alpha)

    # (4) Identifiability certificate: accept iff gain beats sharpening control
    if lower(gain_ci) > ceiling_r + delta:
        M_r = M_r'                                                 # commit
        log certificate (gain_r, ceiling_r, delta)
    else:
        M_r = M_{r-1}                                              # reject, no commit
```

**Why this design.** We chose a held-out probe disjoint from the ReGap/ReKey regression set over reusing self-generated responses as the evaluation surface, because the regression target and evaluation must not share a sampling distribution or the certificate is circular; the cost is that the probe consumes labeled capability data the base model may not have. We chose a paired, edit-blind sharpening control arm over a raw pre/post comparison because the sharpening framework predicts a nonzero gain from verifier filtering alone, and without subtracting that baseline every round would pass; the cost is that the control arm requires additional compute (K=100 SFT steps per round) and may be conservative if the sharpening procedure is weak. We chose a hard accept/reject gate with a pre-registered margin delta over a soft weighting of edits, because soft weighting lets artifact-laden rounds leak into the weights and destroys the per-round audit trail; the cost is that some beneficial rounds are discarded. We chose to leave ReGap/ReKey itself untouched, rather than redesigning the edit, so the certificate is a falsification wrapper on BaseRSI rather than a variant of it — an expert would not describe SCIC as a BaseRSI variant because the load-bearing mechanism is the sharpening-control subtraction, not the activation regression.

**Why it measures what we claim.** The paired bootstrap lower bound on probe gain measures genuine capability gain because it is computed on samples the edit never saw, under the assumption that the probe distribution is exchangeable with the target deployment distribution; this assumption fails when the probe is easier than deployment, in which case the certificate reflects in-distribution memorization rather than transferable capability. The edit-blind sharpening control arm measures the sharpening-only performance attainable from the base policy's own support because it runs verifier-filtered SFT on a frozen copy of M_{r-1} without any ReKey edit, under the assumption that the verifier is a valid quality oracle on the probe; this assumption fails when the verifier is systematically miscalibrated on probe items, in which case the control arm's gain is biased and the certificate reflects verifier error rather than sharpening headroom. The margin delta measures the minimum effect size worth committing because it is fixed before any round is observed, under the assumption that edit-round gains are comparable across rounds; this assumption fails when capability gains are nonstationary, in which case a fixed delta over- or under-rejects late rounds.

## Contribution

["A per-round identifiability certificate that couples a sharpening-only verifier-reweighted ceiling with a held-out probe gain test, turning BaseRSI's unverified activation-regression edits into auditable accept/reject decisions.", 'A design principle — that the evaluation surface for weight-level internalization must be disjoint from the regression target and must subtract the sharpening ceiling — which yields a concrete falsification criterion for recursive self-improvement rounds.', 'An open-source reference implementation of the certificate wrapper around ReGap/ReKey with configurable confidence and margin, enabling per-round audit logs of accepted versus rejected edits.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Length-generalization arithmetic + maze probe suite | Matches BaseRSI-style self-generated task distribution with held-out probes |
| Primary metric | Certified commit rate vs. uncertified capability gain | Directly tests whether gate admits genuine gains, rejects artifacts |
| Baseline | BaseRSI/ReKey (ungated) | Tests whether certificate filters artifact-laden rounds |
| Baseline | Verifier-only sharpening (no weight edit) | Tests whether gains exceed sharpening-only ceiling |
| Baseline | Random-gate commit (matched commit budget) | Controls for benefit of committing fewer rounds |
| Ablation-of-ours | SCIC without ceiling subtraction | Isolates sharpening-ceiling as load-bearing mechanism |
| Ablation-of-ours | SCIC with plug-in ceiling (no control arm) | Tests whether empirical A/B control arm is necessary |

### Why this setup validates the claim

The central claim is that SCIC's certificate admits only edits whose probe gain exceeds the sharpening-only ceiling, so committed rounds yield transferable capability rather than verifier-amplified artifacts. The ungated BaseRSI/ReKey baseline tests whether gating matters at all: if ungated commits accumulate artifact-driven gains, its held-out probe trajectory should diverge from its self-generated-response accuracy, while SCIC's should track. The verifier-only sharpening baseline tests the ceiling's validity: if SCIC's committed gains are indistinguishable from sharpening-only gains, the certificate is subtracting nothing real. The random-gate baseline controls for the trivial explanation that committing fewer rounds helps by avoiding noise, by matching SCIC's commit count while randomizing which rounds pass. The ablation without ceiling subtraction isolates the load-bearing mechanism: if removing the ceiling produces the same accept/reject pattern, the sharpening framework is not doing the work we claim. The ablation with plug-in ceiling (no control arm) tests whether the empirical A/B control arm is necessary: if the plug-in ceiling yields the same decisions as the control arm, the additional compute of the control arm is unjustified. The primary metric — certified commit rate alongside held-out capability gain — is right because it simultaneously detects over-acceptance (artifact leakage) and over-rejection (discarded genuine gains), which a raw accuracy curve cannot separate.

### Expected outcome and causal chain

**vs. BaseRSI/ReKey (ungated)** — On a case where the harness adds a shortcut that the verifier rewards but the probe does not test, the ungated baseline commits the edit because ReGap/ReKey regression sees only activation differences, not whether those differences transfer. Our method instead computes the sharpening-control gain on the held-out probe and rejects the round when probe gain fails to clear it, because the certificate treats verifier-rewarded self-samples as the null. We expect a visible divergence: ungated probe accuracy rises then plateaus or degrades on harder probe subsets while SCIC's probe accuracy rises monotonically, with the gap concentrated on rounds where harness shortcuts are strongest.

**vs. Verifier-only sharpening (no weight edit)** — On a case where the base policy already places mass on correct sequences and the verifier merely selects them, the verifier-only baseline captures most of the achievable gain, so an ungated edit looks impressive without adding capability. Our method instead subtracts this control arm before committing, because the edit-blind sharpening arm estimates exactly what sharpening alone delivers. We expect SCIC's committed gains to exceed the verifier-only curve by a small but persistent margin on probe subsets where the base policy lacks coverage, and to show near-parity where it does — a pattern verifier-only sharpening cannot produce.

**vs. Random-gate commit (matched budget)** — On a case where a genuine but small edit arrives late in training, a random gate discards it with probability proportional to rejection rate, so its probe gain lags despite the same commit count. Our method instead accepts it because the paired bootstrap lower bound clears the control arm, because the certificate is selective rather than budget-limited. We expect random-gate to match SCIC on early high-margin rounds but fall behind on later rounds, producing a widening gap in cumulative probe accuracy at fixed commit budget.

**vs. SCIC without ceiling subtraction** — On a case where the verifier is miscalibrated on probe items, the no-ceiling ablation accepts rounds that merely amplify verifier error, because it lacks the sharpening-control baseline. Our method instead rejects such rounds because the control arm also suffers the same verifier miscalibration, so the difference gain−ceiling remains near zero. We expect the no-ceiling ablation to show higher commit rate but lower held-out probe accuracy on miscalibrated-verifier subsets, while SCIC maintains a conservative commit rate and stable probe accuracy.

**vs. SCIC with plug-in ceiling (no control arm)** — On a case where the base policy lacks coverage on hard probes, the plug-in ceiling underestimates the sharpening-only gain because it reweights the same M_{r-1} without exploration, leading to over-acceptance of ReKey edits that do not transfer. Our method instead uses the empirical control arm that includes verifier-filtered SFT, which can explore beyond the base support, so the ceiling is higher and the certificate is more conservative. We expect the plug-in variant to commit more rounds but achieve lower probe accuracy on hard subsets, while SCIC's control arm yields fewer commits but higher accuracy per commit.

### What would falsify this idea

The idea is falsified if SCIC's committed rounds show probe gains indistinguishable from verifier-only sharpening on every probe subset, or if the no-ceiling ablation produces the same accept/reject decisions as full SCIC — either pattern would mean the sharpening-ceiling subtraction, the load-bearing mechanism, is not actually distinguishing transferable capability from verifier-amplified artifacts.

## References

1. BaseRSI: Recursive Self-Improvement of a Base Vision-Language Model via Training-Free Harness Internalization
