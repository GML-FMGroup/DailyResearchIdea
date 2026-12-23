# Tier-Monotone Aggregation for Evidence-Grounded Autonomous Research Evaluation

## Motivation

Codar-Bio-Bench separates answer quality from supporting evidence conceptually but still computes its aggregate through additive per-signal scoring, so a strong outcome or presentation score can numerically offset a missing validation check; the paper itself reports that score thresholds disagree with evidence requirements in both directions and that strong scores can hide missing validation. This is a structural defect of the aggregation layer rather than of the evidence protocol: because the four signals (outcome, figure verification, process, efficiency) are summed independently, the aggregate is not order-consistent with the claim-level evidential entitlement that the protocol already records, and no existing benchmark (including Codar-Bio-Bench, PaperBench, and MLE-bench) tests whether aggregation respects that partial order.

## Key Insight

If claim and figure evidence tiers induce a partial order on submissions and the aggregate is required to be a monotone map from that order, then a missing validation check becomes an order-theoretic constraint on the total score rather than a soft penalty that other signals can outvote.

## Method

**What it is.** Tier-Monotone Aggregation (TMA) is a scoring layer that takes a Codar-Bio-Bench-style submission (report, claim index, figures, source tables, execution logs) and produces a per-claim evidence tier vector plus a single aggregate score that is constrained to be monotone in that vector. It replaces additive four-signal weighting with a tier-conditioned cap function, so that the aggregate is a monotone map from the evidence partial order to the score lattice.

**Load-bearing assumption (stated explicitly).** TMA assumes that the tier vector produced by the independent verifier is a faithful, outcome-invariant measure of each claim's evidential entitlement, so that the partial order it induces is a valid merit order that a monotone cap can legitimately enforce. This assumption is load-bearing and is not asserted as an invariant: the verifier's tier output is treated as a measured quantity with an estimated false-entitlement rate, and the aggregate is reported together with that calibration bound. Concretely, the verifier is calibrated on a synthetic provenance-audit set (see Phase 1b) before any aggregate is interpreted, and the monotonicity check is reported as a property of the verifier's output distribution rather than as a guaranteed invariant of the scoring layer.

**How it works.**
```pseudocode
INPUT: submission S = (claims C, figures F, source_tables T, logs L, report R)
       rubric Q (347 criteria), tier definitions tau in {T0_untraceable,
       T1_traceable_no_validation, T2_traceable_partial_validation,
       T3_traceable_full_validation}

PHASE 1 — Independent tier verifier (does not see outcome score)
for each claim c in C:
    # Provenance-linked traceability: re-execute the logged code path on T
    # and require the reported statistic to be reproduced by that path,
    # not merely to match a cell numerically.
    trace_ok  <- re-execute logged code path for c on T (deterministic seed
                 recorded in L); reported statistic reproduced within
                 rel. tolerance 1e-6; code path must read the cited cells
                 (read-set logged and checked against cited cells)
    # Causal validation link: the validation artifact must gate the claim.
    val_ok    <- L contains a validation artifact attached to c (held-out
                 split, permutation/negative control, or sensitivity sweep
                 recorded in log-matched quotation) AND ablating that
                 artifact changes or removes the claim's reported effect
                 (effect must change by > 0.5 SD or the claim must be
                 withdrawn in the ablated re-run)
    tier(c)   <- T3 if trace_ok and val_ok and full-coverage validation
                 T2 if trace_ok and val_ok and partial coverage
                 T1 if trace_ok and not val_ok
                 T0 otherwise
    conf(c)   <- verifier confidence in {0.0, 0.25, 0.5, 0.75, 1.0},
                 derived from (a) whether re-execution was deterministic,
                 (b) whether the read-set check passed cleanly, and
                 (c) whether the ablation delta exceeded the 0.5 SD threshold
                 with margin; conf is a coarse 5-level ordinal, not a
                 learned score
for each figure f in F:
    tier(f)   <- min over claims plotted in f of tier(c), downgraded one
                 level if source-table verification of f fails

PHASE 1b — Verifier calibration (provenance audit)
Construct a synthetic audit set of 200 submissions by injecting into
otherwise-valid submissions: (i) copied-but-unanalyzed table values
(numeric match, read-set mismatch), and (ii) logged-but-unconditioned
validation artifacts (artifact present, ablation delta ~ 0).
Measure false-entitlement rate FER = P(tier(c)=T3 | c is injected).
Report FER as a calibration bound on the aggregate; FER is computed
per injection type and per omics area (6 areas, ~33 injections each).

PHASE 2 — Signal scores (unchanged from Codar protocol)
O <- outcome score over Q          (0..100)
G <- figure-quality score          (0..100)
P <- process score over 6 dims     (0..100)
E <- resource-efficiency score     (0..100)

PHASE 3 — Tier-conditioned monotone aggregation
base   <- 0.45*O + 0.25*G + 0.20*P + 0.10*E     # additive base, kept
                                                 # only as a within-tier tiebreak
cap(t) <- {T3: 100, T2: 85, T1: 60, T0: 25}
w(c)   <- claim weight from rubric (sums to 1 over C)
tier_score <- sum_c w(c) * cap(tier(c))
# Soft monotone constraint: verifier confidence enters as a bounded
# uncertainty term delta*conf, with delta = 10 points (one tier step is
# 15-40 points, so confidence can move the cap by at most 10 points and
# cannot erase a tier gap).
delta  <- 10
conf_score <- sum_c w(c) * delta * conf(c)
# Monotone projection: aggregate never exceeds the tier cap plus the
# bounded confidence allowance, and is non-decreasing in every tier
# coordinate at fixed confidence.
score  <- min(base, tier_score + conf_score)
# Error-cap rule: any T0 claim whose absence would change the headline
# conclusion imposes a hard ceiling of 25 on the total.
# Headline status is determined by an independent outcome-blind classifier
# (see Phase 3b), not by the agent's own claim index.
if exists c in C with tier(c)==T0 and headline(c):
    score <- min(score, 25)

PHASE 3b — Outcome-blind headline-claim detector
headline(c) <- 1 if c is classified as carrying the study's headline
               conclusion by a detector that never sees O, G, P, or E;
               detector input is (report R, claim index C) only, and it
               is a fixed rule-based scorer over claim-index fields
               (claim marked as conclusion-bearing, appears in abstract,
               or is the unique claim answering the fixed research
               question); ties broken by claim weight w(c).
               The agent's own headline flag is recorded separately as
               headline_declared(c) and reported as an agreement rate.

OUTPUT: (tier_vector, conf_vector, base, tier_score, conf_score, score,
         masked_failure_flags, FER_bound)
```

**Why this design.** We chose a tier-conditioned cap over reweighting the four signals because reweighting preserves additivity and therefore still permits compensation (a very high outcome score can outvote a T0 claim), whereas a cap makes the order constraint structural; the cost is that within-tier discrimination is compressed and we must retain `base` as a tiebreak, which reintroduces a small compensation channel inside each tier. We chose a separate verifier that never sees the outcome score over a single joint scorer because joint scoring lets the outcome signal leak into tier assignment and destroys the independence needed for the monotonicity check; the cost is an extra verification pass and possible tier-verifier error that the aggregate will faithfully propagate — which is why the verifier is calibrated on the provenance-audit set and its false-entitlement rate is reported as a bound rather than assumed to be zero. We chose a discrete four-level tier lattice over a continuous evidence score because the Codar protocol already defines evidence tiers and error caps, so discrete levels preserve compatibility with existing rubrics and make the monotonicity invariant checkable by enumeration; the cost is coarseness, which we accept because the failure mode we target (missing validation) is categorical. We chose provenance-linked traceability (re-execution plus read-set check) and a causal validation link (ablation delta) over binary numeric-match and log-quotation predicates because those predicates cannot distinguish 'computed from this table' from 'copied from this table', and the calibration set measures exactly that gap. We chose a bounded confidence allowance `delta*conf` over a hard cap because verifier error should propagate as bounded uncertainty rather than as a 40-point cliff; delta=10 is set below the smallest tier gap (15 points between T2 and T3) so confidence cannot invert a tier ordering. This is not a variant of additive rubric weighting or of the MLE-bench/PaperBench replication scoring in the related cards: those aggregate independent signals, whereas TMA enforces a partial-order constraint that no additive scheme can express, so an expert would not describe it as reweighting.

**Why it measures what we claim.** `tier(c)` measures the evidential entitlement of claim c because the provenance-linked traceability check assumes that re-executing the logged code path on the source table and confirming the read-set matches the cited cells is sufficient evidence that the claim was computed from that table; this assumption fails when an agent copies a correct number from a table it did not actually analyze, in which case the tier reflects citation hygiene rather than analytical provenance — and the provenance-audit set measures the rate at which this happens (FER). `val_ok` measures the presence of a validation check because the ablation-delta rule assumes that a recorded held-out split or negative control was actually used to gate the claim, evidenced by the claim's reported effect changing when the artifact is ablated; this assumption fails when validation is run but not conditioned on, in which case the tier reflects ritual compliance — again measured by the second injection type in the audit set. The monotone cap `min(base, tier_score + conf_score)` measures order-consistency between aggregate score and evidence entitlement because the cap function assumes that the tier lattice is the dominant axis of merit and that within-tier signal differences are secondary; this assumption fails when a T2 submission is genuinely far stronger than a T3 submission on outcome, in which case the score reflects tier conservatism rather than research quality. `masked_failure_flags` measures whether a score hides a missing validation check because the headline-claim rule assumes the claim index correctly marks which claims carry the conclusion; this assumption fails when an agent under-declares headline claims, in which case the flag reflects index honesty rather than validation completeness — which is why headline status is assigned by the outcome-blind detector and the agent's own declaration is reported only as an agreement rate.

## Contribution

['Tier-Monotone Aggregation (TMA), a scoring layer that replaces additive four-signal weighting with a monotone map from a claim-level evidence-tier lattice to the aggregate score, including a headline-claim error cap and a masked-failure flag.', 'An order-consistency audit procedure that scores the same agent submissions with and without the monotonicity constraint and reports tier-score rank correlation and the rate of masked validation failures, establishing whether aggregation respects the evidence partial order.', 'A design principle: evidence-required-for-acceptance should be encoded as an order constraint on aggregation rather than as an additional additive signal, because additive signals are structurally compensable.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Codar-Bio-Bench stratified subset: 8 of 20 studies (3 association, 3 prediction, 2 audit; 4 omics areas), pre-registered selection | Fits compute budget; preserves task-family and omics coverage |
| Agent systems | 3 systems on one base model (8 total available in Codar) | Tests tier verifier across heterogeneous submission styles |
| Primary metric | Masked-failure rate at matched score (score bins of width 5) | Directly detects hidden missing validation, the target failure |
| Secondary metric | Tier-verifier false-entitlement rate (FER) on 200-submission provenance-audit set | Calibrates the load-bearing tier assumption |
| Secondary metric | Headline-detector agreement rate vs. agent-declared headline flags | Checks the outcome-blind headline rule |
| Baseline | Codar four-signal additive protocol | Tests whether additivity permits compensation |
| Baseline | Outcome-only ranking | Tests whether outcome score alone hides evidence gaps |
| Baseline | Joint single-scorer tier assignment | Tests whether outcome leakage corrupts tier independence |
| Ablation-of-ours | TMA without headline T0 ceiling | Isolates the structural cap from the headline rule |
| Ablation-of-ours | TMA with delta=0 (hard cap, no confidence allowance) | Isolates the bounded-uncertainty term |
| Ablation-of-ours | TMA with agent-declared headline flags instead of outcome-blind detector | Isolates the headline-index assumption |

### Why this setup validates the claim

The central claim is that evidence entitlement should constrain the aggregate score structurally, not through additive weighting, so that a strong outcome score cannot outvote a missing validation check. Codar-Bio-Bench is the right dataset because it already separates research outcome, figure verification, execution process, and resource efficiency, and it already defines evidence tiers and error caps; this lets us test order-consistency on submissions where the four signals are known to be only weakly coupled. The 8-study stratified subset is pre-registered so that subset selection cannot be tuned to the result, and the 3 agent systems give heterogeneous submission styles so the tier verifier is not calibrated on one agent's habits. The additive Codar baseline tests the compensation sub-claim directly: if additivity is harmless, it should match TMA on masked-failure rate. The outcome-only baseline tests whether the outcome signal alone is sufficient, and the joint-scorer baseline tests whether tier assignment must be independent of the outcome signal. The provenance-audit set is the calibration story for the load-bearing assumption: it injects copied-but-unanalyzed table values and logged-but-unconditioned validation artifacts and measures how often the verifier grants T3, so the monotonicity claim is grounded in a measured false-entitlement rate rather than asserted. The headline-detector agreement rate checks whether the agent's own claim index can be trusted to mark conclusion-bearing claims. Masked-failure rate at matched score is the right primary metric because it measures exactly the failure TMA targets: a submission whose aggregate score is high while a headline claim lacks validation. If TMA works, the gap should concentrate on submissions with high outcome but low tier, not appear uniformly.

### Expected outcome and causal chain

**vs. Codar four-signal additive protocol** — On a case where an agent reaches a correct headline conclusion but omits a validation check, the additive baseline produces a high aggregate score because a strong outcome signal numerically offsets the missing evidence. Our method instead caps the aggregate through the tier-conditioned projection and the headline T0 ceiling, because the cap is structural rather than a weight. We expect a noticeable gap in masked-failure rate on the high-outcome/low-tier subset, with near-parity on submissions whose claims are fully validated.

**vs. Outcome-only ranking** — On a case where two reports reach the same conclusion but one omits a negative control, the outcome-only baseline ranks them identically because it sees only the final answer. Our method instead separates the tier vector from the outcome score and exposes the missing validation as a masked-failure flag, because tier assignment is verified independently. We expect the outcome-only baseline to show near-zero sensitivity to the missing-validation subset, while TMA shows a clear separation between validated and unvalidated reports at similar outcome scores.

**vs. Joint single-scorer tier assignment** — On a case where a strong outcome score biases a joint scorer toward granting a higher tier, the joint baseline produces inflated tiers and therefore an inflated aggregate, because the outcome signal leaks into tier assignment. Our method instead assigns tiers in a verifier that never sees the outcome score, so the monotonicity check remains meaningful. We expect the joint baseline to show tier-score correlation with outcome that TMA does not, and a higher masked-failure rate on borderline-validation cases.

**vs. TMA with delta=0 (hard cap)** — On a borderline-validation case where the verifier's confidence is low (non-deterministic re-execution or ablation delta near the 0.5 SD threshold), the hard-cap variant assigns the same 40-point cliff as a high-confidence case, so verifier error propagates as a cliff. Our method instead allows at most 10 points of confidence movement, below the smallest tier gap of 15 points. We expect the hard-cap variant to show higher variance in masked-failure rate across re-runs of the verifier, and TMA to show the same mean with lower variance.

**vs. TMA with agent-declared headline flags** — On a case where an agent under-declares headline claims, the agent-flag variant fails to trigger the T0 ceiling because the claim index does not mark the conclusion-bearing claim. Our method instead uses the outcome-blind detector, which reads only the report and claim index. We expect the agent-flag variant to show a lower headline-detector agreement rate and a higher masked-failure rate on under-declared submissions.

### What would falsify this idea

If TMA's gain in masked-failure rate is uniform across all subsets rather than concentrated on the high-outcome/low-tier and borderline-validation cases, the mechanism is not doing what we claim. If the ablation without the headline ceiling matches full TMA, the structural cap rather than the headline rule is not carrying the effect, and the central order-consistency claim is unsupported. If the provenance-audit false-entitlement rate is high enough that the confidence allowance cannot bound it (FER > 0.25 on either injection type), the load-bearing tier assumption fails and the aggregate cannot be interpreted as an order-consistent score.

## References

1. Codar-Bio-Bench: Evaluating Autonomous Agents on Open-Ended Bioinformatics Studies with Evidence-Grounded Multimodal Scoring
