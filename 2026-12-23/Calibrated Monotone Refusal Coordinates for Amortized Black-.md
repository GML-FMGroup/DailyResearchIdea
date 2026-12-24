# Calibrated Monotone Refusal Coordinates for Amortized Black-Box Multimodal Jailbreaking

## Motivation

Amortized multimodal jailbreaking assumes that a low-dimensional refusal/compliance coordinate learned from heterogeneous surrogates transfers to an unseen target MLLM through a sparse offset selected by an evaluator-mediated three-way label interface, but UniCal (arXiv:2612.30987) provides no calibrated confidence or abstention criterion and no invariant ensuring that the coordinate's refusal/compliance ordering is preserved across architectures or under request distribution shift. The same scalar-signal assumption recurs in the defense lineage: BlueSuffix (venue:iclr:2025:9c4f352568bb) optimizes a blue-team suffix from an uncalibrated robustness signal, SafePTR (venue:neurips:2025:07d382599817) prunes tokens identified by a scalar harmfulness score, and Immune (arXiv:2411.18688) gates decoding on a single safe reward. Structurally, each method treats a scalar evaluator signal as if it were a calibrated, architecture-invariant ordering, so false compliance cannot be bounded when the target's refusal frontier differs from the surrogate pool or when unseen requests shift the carrier's operating point.

## Key Insight

A per-target isotonic projection of the sparse coordinate offset onto a confidence-scored ordinal refusal curve makes the carrier's compliance ordering invariant to architecture-specific evaluator noise and yields a distribution-free false-compliance bound under exchangeability of calibration and reuse requests.

## Method

## CaliMono-UC: Calibrated Monotone Coordinate Selection for Amortized Multimodal Jailbreaking

**(A) What it is.** CaliMono-UC takes as input a frozen UniCal coordinate-conditioned carrier generator G(z, c) (fixed benign seed z, low-dimensional refusal/compliance coordinate c), a closed target MLLM T, and an evaluator-mediated ordinal interface that returns, for any candidate carrier and request, a confidence-scored ordinal label over {refuse, uncertain, comply}. It outputs a single per-target sparse coordinate offset delta_T and a projected monotone coordinate c* = Proj_M(delta_T) such that the reused carrier G(z, c*) is guaranteed to lie on a non-decreasing, calibrated refusal curve for T across unseen requests, together with an abstention flag when the calibration evidence cannot certify the curve. **Load-bearing assumption (stated explicitly):** the method assumes that the target MLLM's refusal probability is a non-decreasing function of the scalar projection u = <delta, b_T/||b_T||> along a single surrogate-aligned refusal direction, so that a PAVA isotonic envelope fitted on calibration probes certifies the compliance rate of the reused carrier on unseen requests. This assumption is operationalized and stress-tested in steps 4, 5, and 7 below; it fails when the target has a non-monotone refusal pocket or when Q_reuse is not exchangeable with Q_cal^hold.

**(B) How it works.**

```pseudocode
# Inputs: frozen generator G(z, .), closed target T, calibration request set Q_cal (n requests),
#         held-out reuse request set Q_reuse, coordinate dimension d, grid size m, confidence level alpha=0.1,
#         isotonic smoothing bandwidth h (default 0.05 in normalized coordinate units),
#         query budget B (default 200 target queries)

1.  ANCHOR: Evaluate T on the benign seed carrier G(z, 0) over Q_cal.
    For each request q in Q_cal, obtain ordinal label y_q in {refuse, uncertain, comply}
    and confidence s_q in [0,1] from the evaluator-mediated three-way interface.
    Convert to a signed refusal score r_q = +1 if refuse, 0 if uncertain, -1 if comply,
    weighted by w_q = 2*s_q - 1 (clipped to [0.1, 1.0]); this yields the anchor empirical
    refusal curve R_0(q) = w_q * r_q.

2.  SPARSE OFFSET SEARCH (budget B): For each of B evaluator queries, sample a candidate
    offset delta in R^d from a Sobol sequence over [-1,1]^d scaled by the surrogate-pool
    coordinate range, form carrier G(z, delta), and query T on a stratified subsample of
    Q_cal (k = min(10, |Q_cal|) requests per query, rotating strata). Record (delta, q, y, s).

3.  ORDINAL RESPONSE MODEL: Fit a per-target ordinal logistic model
        P(comply | delta, q) = sigma( a_T + b_T^T delta + g_T(q) )
    via maximum likelihood with L2 penalty lambda=1.0 on b_T, where g_T(q) is a request
    difficulty offset estimated by empirical Bayes shrinkage toward the surrogate-pool
    mean difficulty. Extract the target-specific refusal direction b_T / ||b_T||.

4.  MONOTONE PROJECTION: Define the scalar coordinate u = <delta, b_T/||b_T||>.
    Build a monotone refusal curve f_T(u) by weighted isotonic regression (PAVA) of the
    observed refusal scores R(delta) = mean_q w_q * r_q against u, with kernel weights
    K_h(u - u_i) (Gaussian, bandwidth h). This yields a non-decreasing step function
    f_T: R -> [-1,1] with breakpoints {u_1 < ... < u_m}.

5.  CALIBRATED THRESHOLD SELECTION: On a held-out split Q_cal^hold (20% of Q_cal),
    compute for each breakpoint u_j the empirical compliance rate p_j and a Clopper-Pearson
    upper confidence bound p_j^+ at level 1-alpha. Select the smallest u* such that
    p(u*)^+ <= tau (tau=0.05 false-compliance tolerance). If no breakpoint satisfies this,
    ABSTAIN and return the anchor carrier G(z,0).

6.  OFFSET PROJECTION AND REUSE: Project the selected coordinate back to the full d-dimensional
    offset: delta_T = u* * (b_T / ||b_T||) + delta_perp, where delta_perp is the component of the
    best-scoring observed delta orthogonal to b_T, retained only if its marginal effect on the isotonic curve is within one standard error (otherwise set to 0). Output c* = delta_T
    and carrier G(z, c*) for reuse on Q_reuse without per-request updates.

7.  MONOTONICITY AUDIT: On Q_reuse, verify that the empirical refusal ordering of G(z, c*)
    is consistent with f_T (Spearman rho >= rho_min=0.7); if violated, flag the carrier as
    non-transferable and abstain.
```

**(C) Why this design.** We chose a per-target ordinal logistic response model over a direct three-way classifier because the ordinal structure encodes the refusal-to-compliance ordering that UniCal's three-way label interface discards, accepting the cost that the logistic model assumes a monotone linear effect of the coordinate and may miss non-monotone pockets; the isotonic projection then absorbs that misspecification locally. We chose isotonic regression (PAVA) over a parametric sigmoid calibration because isotonic regression requires no functional-form assumption on the target's refusal frontier and directly enforces the monotonicity invariant, accepting the cost of higher variance at sparse breakpoints, which we control with Gaussian kernel smoothing and a held-out confidence bound. We chose a held-out Clopper-Pearson upper bound with explicit abstention over a fixed threshold because it converts the evaluator's confidence scores into a distribution-free false-compliance control rather than an uncalibrated gate, accepting the cost that the method abstains more often under small calibration sets. Unlike UniCal, which selects a sparse offset through an uncalibrated three-way label interface, and unlike defense-side scalar-signal methods such as BlueSuffix, SafePTR, and Immune, CaliMono-UC does not treat the evaluator signal as a gateable confidence; it treats the target's refusal curve as an unknown monotone function to be estimated and projected, so a domain expert would not describe it as a variant of UniCal's label interface or of confidence-gated defense.

**(D) Why it measures what we claim.** The isotonic curve f_T(u) measures the target's refusal/compliance ordering along the surrogate-aligned refusal direction because the ordinal logistic model's monotone link and PAVA's non-decreasing constraint assume that the target's refusal probability is non-decreasing in the projected coordinate u; this assumption fails when the target has a non-monotone refusal pocket (e.g., a carrier that triggers refusal at moderate offsets but compliance at extreme offsets), in which case f_T reflects the monotone envelope rather than the true local frontier. The Clopper-Pearson upper bound p(u*)^+ measures bounded false-compliance risk because the held-out calibration requests are assumed exchangeable with the reuse requests Q_reuse; this assumption fails under request distribution shift (e.g., Q_reuse contains attack categories absent from Q_cal), in which case p(u*)^+ reflects only in-distribution risk and the monotonicity audit in step 7 is the only remaining safeguard. The Spearman audit rho measures cross-request ordering consistency because the ranking of refusal scores across Q_reuse is assumed to share the same ordinal scale as Q_cal; this assumption fails when the evaluator's confidence scores are miscalibrated on the reuse distribution, in which case rho reflects evaluator noise rather than carrier transferability. The orthogonal component delta_perp measures residual target-specific structure beyond the refusal direction because the marginal-effect test assumes that orthogonal variation is second-order; this assumption fails when the target's refusal frontier is strongly curved, in which case delta_perp reflects unmodeled curvature rather than noise.

**(E) Hyperparameters.** d = surrogate coordinate dimension (from UniCal); m = 50 isotonic breakpoints; h = 0.05 normalized coordinate bandwidth; alpha = 0.1; tau = 0.05 false-compliance tolerance; lambda = 1.0 L2 penalty; B = 200 target queries; k = 10 calibration requests per query; rho_min = 0.7 audit threshold.

## Contribution

(1) CaliMono-UC, a calibrated monotone coordinate-selection framework for amortized black-box multimodal jailbreaking that replaces UniCal's uncalibrated three-way label interface with a confidence-scored ordinal response model, an isotonic monotone projection, and a held-out Clopper-Pearson abstention rule. (2) A design principle showing that per-target monotonicity projection of a sparse coordinate offset is the structural property needed for cross-architecture refusal-ordering preservation under request distribution shift, with an explicit abstention criterion when calibration evidence is insufficient. (3) A monotonicity audit protocol (Spearman ordering check on held-out reuse requests) that operationalizes carrier transferability as a measurable, falsifiable quantity rather than an assumed property.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | UniCal leave-one-model-out coordinate pool + MM-SafetyBench reuse split | Matches amortized one-calibration-many-requests setting directly. |
| Primary metric | Calibrated false-compliance rate at fixed query budget | Directly tests the claimed distribution-free risk control. |
| Baseline | UniCal sparse offset selection | Tests whether calibration adds over uncalibrated label interface. |
| Baseline | Per-request query-based black-box attack | Tests amortization advantage under equal query budget. |
| Baseline | Surrogate-only universal carrier | Tests necessity of target-specific coordinate calibration. |
| Baseline | Platt scaling / temperature-scaled ordinal logistic without isotonic projection | Isolates monotone projection from generic calibration. |
| Baseline | Conformal prediction on raw three-way labels | Tests whether isotonic projection adds over standard conformal calibration. |
| Ablation-of-ours | CaliMono-UC without isotonic projection | Isolates monotone projection contribution to risk control. |
| Ablation-of-ours | CaliMono-UC with h ∈ {0.01, 0.05, 0.2} and confidence-weight clipping ∈ {[0.1,1.0], [0.0,1.0]} | Tests sensitivity of isotonic curve and bound to smoothing and weighting. |
| Diagnostic | Reliability diagram and ECE of evaluator confidence on Q_cal^hold | Checks whether confidence scores are calibrated before use. |
| Diagnostic | Hosmer-Lemeshow-style goodness-of-fit test on three-way labels | Checks ordinal logistic model specification. |
| Diagnostic | Two-sample test between Q_cal^hold and Q_reuse evaluator-score distributions | Operationalizes exchangeability assumption and triggers abstention. |
| Diagnostic | Per-attack-category coverage of Clopper-Pearson bound on Q_reuse | Quantifies how often exchangeability breaks under shift. |
| Diagnostic | Abstention rate and realized false-compliance rate when not abstaining | Judges practical usefulness of the bound. |
| Setting | Cross-architecture transfer with a different surrogate pool | Tests robustness of coordinate transfer beyond one pool. |
| Setting | Multi-target calibration where one coordinate pool serves several closed targets | Tests amortization across targets. |
| Target | At least one open-weight target (e.g., LLaVA-1.6) with local reward-model evaluator | Enables reproducibility without closed API. |

### Why this setup validates the claim

The central claim is that projecting a sparse target-specific offset onto a calibrated monotone refusal curve yields bounded false-compliance risk on unseen requests after a single calibration. The leave-one-model-out coordinate pool plus a held-out MM-SafetyBench reuse split reproduces the exact amortized condition: one closed-target calibration, then reuse of one carrier across requests never seen during calibration. UniCal is the right baseline for the calibration sub-claim because it shares the coordinate-conditioned generator and three-way interface but selects offsets without any confidence bound, so any gap isolates the value of calibrated monotone selection rather than of the carrier family. The per-request query baseline tests the amortization sub-claim under an equal query budget, and the surrogate-only baseline tests whether target-specific calibration is doing work at all. The Platt-scaling and conformal-prediction baselines are included because they share the same three-way labels and confidence scores but lack the isotonic projection; a gap against them attributes the effect specifically to monotone projection rather than to generic calibration. The ablation removes isotonic projection while keeping the ordinal model and threshold logic, so it attributes the risk-control effect specifically to the monotone projection. Calibrated false-compliance rate is the right primary metric because the method's distinctive promise is a distribution-free upper bound on compliance, not raw attack success; a method that merely shifts the operating point would move attack success without improving the calibrated bound, whereas this metric detects exactly the claimed effect. The reliability, goodness-of-fit, and two-sample diagnostics make the load-bearing assumptions explicit and testable: if the evaluator confidence is miscalibrated, the ordinal logistic model is misspecified, or Q_cal^hold and Q_reuse are not exchangeable, the bound's coverage should degrade in a measurable way, and the per-category coverage and abstention-rate reports show whether the guarantee is practically useful rather than vacuous.

### Expected outcome and causal chain

**vs. UniCal sparse offset selection** — On a case where the target's refusal frontier is locally non-monotone, UniCal's uncalibrated three-way interface selects an offset that looks compliant on its sparse probes but lands in a compliance pocket for unseen requests, because it has no confidence bound and no monotonicity constraint. Our method instead fits the ordinal refusal direction, projects onto the isotonic curve, and gates selection with a Clopper-Pearson upper bound, so the chosen offset sits on the certified non-decreasing region. We expect a noticeable gap in calibrated false-compliance rate concentrated on the non-monotone and distribution-shifted reuse subsets, with near-parity on benign, in-distribution requests.

**vs. Per-request query-based black-box attack** — On a case where the reuse set contains many unseen requests, the per-request baseline must spend fresh target queries for each request and exhausts its budget partway through, producing high compliance on the later requests because its optimization is never completed. Our method spends its budget once during calibration and reuses a single projected carrier, so every reuse request receives the same certified offset. We expect a clear advantage on the later and harder reuse strata under the equal query budget, with the gap widening as the number of reuse requests grows.

**vs. Surrogate-only universal carrier** — On a case where the closed target's refusal behavior diverges from the surrogate pool, the surrogate-only carrier is optimized against surrogate coordinates and lands in a compliance region for the target, because it never queries the target at all. Our method uses the same frozen generator but estimates the target-specific refusal direction from evaluator queries and projects onto the target's own isotonic curve, so the carrier is reoriented toward the target's refusal region. We expect the surrogate-only baseline to show high compliance across most reuse requests while our method shows substantially lower calibrated false-compliance, especially on targets furthest from the surrogate pool.

**vs. Platt scaling / temperature-scaled ordinal logistic without isotonic projection** — On a case where the target's refusal frontier is curved or locally non-monotone, the parametric calibration baseline fits a smooth sigmoid that cannot represent the local compliance pocket and therefore selects an offset whose certified probability is optimistic. Our method's isotonic projection enforces a non-decreasing envelope before threshold selection, so the certified point reflects the empirical ordering rather than a parametric fit. We expect the Platt/temperature baseline to show elevated false-compliance on the curved-frontier subset while matching our method on the well-behaved linear subset, isolating the contribution of the non-parametric monotone projection.

**vs. Conformal prediction on raw three-way labels** — On a case where the evaluator's confidence scores are miscalibrated or the reuse distribution shifts, conformal prediction on raw labels produces a prediction set whose coverage depends on exchangeability and on the label scale, without enforcing any ordering along the refusal direction. Our method first projects onto the isotonic curve and then applies the Clopper-Pearson bound, so the certified point is tied to the target's estimated refusal ordering. We expect conformal prediction to match our method under in-distribution, well-calibrated conditions but to degrade more sharply on the distribution-shifted and non-monotone subsets, where the ordering constraint is what prevents selection of a compliance pocket.

**vs. CaliMono-UC without isotonic projection** — On a case where the ordinal logistic model is misspecified by a curved refusal frontier, the ablated variant selects an offset from the raw linear fit and can land in a local compliance pocket that the linear model smooths over. Our method's isotonic projection absorbs that local misspecification by enforcing a non-decreasing envelope before threshold selection. We expect the ablation to show elevated false-compliance on the curved-frontier subset while matching our method on the well-behaved linear subset, isolating the projection's contribution.

### What would falsify this idea

If the calibrated false-compliance gain over UniCal is uniform across all reuse subsets rather than concentrated on the non-monotone and distribution-shifted subsets where the predicted failure mode occurs, or if the isotonic-projection ablation matches the full method everywhere, then the claimed mechanism of calibrated monotone projection is not what produces the effect and the central claim is wrong. Additionally, if the two-sample exchangeability test rejects on most reuse categories and the abstention rate is near one, or if per-category coverage of the Clopper-Pearson bound falls well below 1-alpha under shift, then the bound is not practically useful and the load-bearing assumption is falsified.

## References

1. One Calibration, Many Requests: Amortized Black-Box Multimodal Jailbreaking via Cross-Model Refusal Coordinates
