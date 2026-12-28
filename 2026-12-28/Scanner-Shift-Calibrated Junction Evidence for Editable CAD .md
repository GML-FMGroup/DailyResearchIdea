# Scanner-Shift-Calibrated Junction Evidence for Editable CAD Reconstruction

## Motivation

Junction-level CAD reconstruction agents such as JunctionAgent compare candidate junctions against scans using a verdict function calibrated only on a virtual scanner and thin-walled synthetic parts, while the same scan-to-CAD assumption recurs in MiCADangelo's scan-derived sketch constraints and CADCrafter's unconstrained-image-to-parametric pipeline; none of these branches establishes that junction verdicts remain valid under real-scanner distribution shift. The root cause is structural: the verdict is a thresholded geometric discrepancy whose decision boundary is tied to one scanner's noise, sampling, and occlusion statistics, so a verdict that is reliable on virtual scans can silently flip on real scans without the agent knowing.

## Key Insight

Junction evidence is trustworthy only when the comparator's decision boundary is conditioned on an estimated scanner-noise regime and emits a calibrated abstention region, so that a verdict's reliability is a property of the joint (candidate-junction, scan-noise) distribution rather than of the candidate alone.

## Method

## SJ-CAL (Scanner-Shift-Calibrated Junction Evidence Layer)

**(A) What it is.** SJ-CAL is a drop-in replacement for the junction verdict function used by CAD reconstruction agents. It takes a candidate editable CAD model, its source scan (mesh or point cloud), the candidate's junction set, and a small scanner-characterization set, and returns for each junction a three-way verdict (correct / error / abstain) with a calibrated error probability and a suggested local repair (rib extension, fillet insertion, or gusset placement).

**Load-bearing assumption (stated explicitly).** SJ-CAL assumes that the scanner-noise model `M_hat` fit on the characterization set `K` (m = 5–10 scans of 3–5 known parts from the same scanner) is a sufficient statistic for the test scanner's junction-level discrepancy distribution, so that bootstrapping verdicts under `M_hat` and conformal-calibrating on a held-out split of `K` yields valid error probabilities and abstention coverage on the test scan. This assumption is unverified and is expected to fail when the test scanner has a noise mode absent from `K` (e.g., specular thin-wall dropout). SJ-CAL therefore treats the assumption as a testable condition rather than a guarantee: it computes a scanner-shift statistic and forces ABSTAIN whenever the test scanner is not statistically consistent with `K`, and it stratifies conformal calibration by junction type and part topology so that exchangeability failure is measured per stratum rather than assumed.

**(B) How it works.**

```pseudocode
INPUT: candidate CAD C (parametric, editable), scan S, junctions J = {j_1..j_n},
       scanner characterization set K (m = 5–10 scans of 3–5 known parts from same scanner)
HYPERPARAMS: K_sections=9, r_probe=2.0mm, alpha=0.10, tau_lo=0.15, tau_hi=0.85,
             N_boot=200, lambda_shift=0.5, shift_test_alpha=0.05, min_stratum_n=30

# Phase 1: per-junction geometric evidence (inherited seam-cut probe)
for j in J:
    P_j = seam_cut_probe(C, j, K_sections, r_probe)   # 9 profile pairs across seam, 2.0mm probe radius
    d_j = discrepancy_vector(P_j, S)                    # signed offsets, gap, fillet radius, rib reach

# Phase 2: scanner-noise regime estimation (new)
for k in K:
    d_k = discrepancy_vector(seam_cut_probe(C_k, j_k, K_sections, r_probe), S_k)
    fit noise_model M_k: d ~ StudentT(nu_k, sigma_k) per junction type (rib-wall, boss-wall, gusset)
M_hat = mixture over K weighted by part-similarity to C (top-3 nearest by coarse shape descriptor)

# Phase 2b: scanner-shift consistency check (operationalizes the load-bearing assumption)
# Two-sample test between the test scan's discrepancy distribution and the K-fitted M_hat,
# plus a per-junction residual-vs-model likelihood ratio.
for j in J:
    LR_j = log p(d_j | M_hat, junction_type(j)) - log p(d_j | empirical_K, junction_type(j))
    # empirical_K = pooled K discrepancies for the same junction type
shift_stat = two_sample_test({d_j : j in J}, {d_k : k in K}, alpha=shift_test_alpha)
# shift_stat is a permutation test (10,000 permutations) on the pooled discrepancy vectors;
# reject consistency when p < shift_test_alpha.

# Phase 3: shift-aware calibrated comparator (new)
for j in J:
    # bootstrap the verdict under the estimated scanner noise
    V_j = []
    for b in 1..N_boot:
        d_j^(b) = d_j + sample(M_hat, junction_type(j))
        V_j.append(threshold_verdict(d_j^(b), tau_lo, tau_hi))
    p_err_j = mean(V_j == ERROR)
    p_abs_j = mean(V_j == ABSTAIN)
    # conformal calibration on held-out scanner set K (split into calib/val),
    # stratified by junction type and part topology stratum
    stratum_j = (junction_type(j), topology_stratum(C))
    q_j = conformal_quantile(p_err_j, calib_scores[stratum_j], alpha)
    if shift_stat.p < shift_test_alpha or LR_j > lambda_shift:
        verdict_j = ABSTAIN          # force abstention when test scanner is inconsistent with K
    else:
        verdict_j = ERROR if p_err_j > q_j else (ABSTAIN if p_abs_j > 0.5 else CORRECT)
    repair_j = local_repair_suggestion(C, j, d_j, verdict_j)

# Phase 4: coupling to parametric sketch-constraint pipeline
for j with verdict_j == ERROR:
    emit constraint_patch = (junction j, repair_j, confidence 1 - p_err_j)
    apply patch to C's sketch constraints (extension length, fillet radius, gusset sketch)
    re-run seam_cut_probe on patched C; accept patch if p_err_j decreases
OUTPUT: per-junction {verdict, p_err, repair, patch_accepted}, patched editable CAD C'
```

**(C) Why this design.** We chose a bootstrap-over-estimated-noise-model comparator rather than a learned classifier over raw discrepancy vectors because the failure mode we target is distribution shift in the *decision boundary*, not in the feature representation; a generative noise model lets the boundary move explicitly with the estimated scanner regime, accepting the cost that the noise model must be fit per scanner from a small characterization set (m≈5–10 scans). We chose a three-way verdict with an explicit abstention band over a binary correct/error verdict because JunctionAgent already reports where the scan cannot decide, and forcing a binary call under high noise would manufacture false corrections; the cost is that abstained junctions are left unpatched and must be flagged to the user. We chose conformal quantiles on a held-out scanner split over raw bootstrap probabilities because bootstrap probabilities are only calibrated if the noise model is correct, whereas conformal calibration gives finite-sample coverage under exchangeability, accepting the cost that coverage can degrade when the test scanner is outside the characterization distribution. We chose to couple verdicts to sketch-constraint patches rather than to free-form mesh edits because MiCADangelo and the parametric pipelines require editable outputs, accepting the cost that some junction errors are not expressible as a single sketch-constraint patch and remain abstained. A domain expert would not describe SJ-CAL as a variant of JunctionAgent: JunctionAgent's verdict function is fixed and scanner-agnostic, whereas SJ-CAL's verdict is a function of an estimated noise regime and a conformal calibration set, so the same candidate junction can receive different verdicts on different scanners by construction.

**(D) Why it measures what we claim.** The quantity `p_err_j` (bootstrap error probability under the estimated scanner noise model) measures *junction-error reliability under scanner shift* because the assumption that the characterization-set noise model `M_hat` is a sufficient statistic for the test scanner's noise distribution makes the bootstrap distribution of verdicts equal to the test-time verdict distribution; this assumption fails when the test scanner has a noise mode absent from K (e.g., specular thin-wall dropout), in which case `p_err_j` reflects the characterization scanner's error rate rather than the test scanner's. The quantity `q_j` (conformal quantile on the held-out scanner split) measures *calibrated abstention* because the assumption that calibration and test junctions are exchangeable given the estimated regime makes the conformal coverage guarantee apply; this assumption fails when the test part topology is outside the calibration topology strata (e.g., non-thin-walled parts with deep internal ribs), in which case `q_j` reflects the calibration strata's error distribution rather than the test junction's. The quantity `patch_accepted` (whether a sketch-constraint patch reduces `p_err_j` on re-probe) measures *editable-output correctness* because the assumption that the seam-cut probe discrepancy is monotone in true junction error makes a decrease in `p_err_j` equivalent to a reduction in true junction error; this assumption fails when the scan is locally occluded at the junction, in which case the probe discrepancy reflects occlusion geometry rather than junction correctness. The quantity `shift_stat` (two-sample test between the test scan's discrepancy distribution and the K-fitted `M_hat`) measures *whether the sufficiency assumption holds for this scanner* because the assumption that the test scan's junction discrepancies are drawn from the same distribution as `K` makes the test statistic null-distributed; this assumption fails when the test scanner has a novel noise mode, in which case `shift_stat` rejects and the verdict is forced to ABSTAIN rather than trusting `p_err_j`.

## Contribution

(1) SJ-CAL, a scanner-shift-calibrated junction evidence layer that replaces a fixed virtual-scanner verdict function with a noise-regime-conditioned, conformally calibrated three-way comparator emitting per-junction error probabilities and abstentions. (2) A design principle that junction verdict reliability must be conditioned on an estimated scanner-noise regime and validated on a held-out scanner split, rather than assumed transferable from virtual-scanner calibration. (3) A topology-stratified calibration protocol and a scanner-characterization set construction procedure for coupling junction verdicts to parametric sketch-constraint patches in editable CAD reconstruction.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | TWJ thin-walled scan benchmark | Ground-truth junctions with virtual scanner control |
| Dataset | TWJ with synthetically injected scanner shift (noise, sampling density, occlusion) | Tests the core claim without multiple physical scanners |
| Dataset | Real-scanner thin-walled parts (structured-light and photogrammetry scans of 3–5 physical parts) | Tests calibration coverage under real scanner shift |
| Primary metric | Share of models with zero junction error | Directly captures the failure JunctionAgent targets |
| Secondary metric | Conformal coverage per junction-type × topology stratum; abstention rate | Measures whether exchangeability failure is detected |
| Secondary metric | Scanner-shift rejection rate (fraction of shifted scans where `shift_stat` rejects) | Directly tests the sufficiency assumption |
| Secondary metric | Manual edits saved (count of junction errors corrected per part) | Quantifies downstream user impact |
| Baseline | JunctionAgent | Scanner-agnostic fixed verdict function |
| Baseline | Frontier coding agent | Uncalibrated agent without junction evidence |
| Baseline | Existing reconstruction methods | Reference floor near 1% on junction metric |
| Ablation-of-ours | SJ-CAL without conformal calibration | Isolates the calibration contribution |
| Ablation-of-ours | SJ-CAL without the scanner-shift consistency check (Phase 2b) | Isolates the sufficiency-assumption test |
| Ablation-of-ours | SJ-CAL with `M_hat` fit on a scanner with a held-out novel noise mode | Directly tests whether `M_hat` predicts observed verdict-flip rate |
| Diagnostic | Controlled junction-error injection (known magnitude) and rank correlation with `d_j` | Tests probe-discrepancy monotonicity assumption |

### Why this setup validates the claim

This design tests the central claim that scanner-shift-aware, conformally calibrated junction verdicts improve editable CAD reconstruction over scanner-agnostic verdicts. The TWJ benchmark is the right dataset because it supplies ground-truth junctions and a virtual scanner, so junction errors can be attributed to the verdict function rather than to scan quality. The synthetically shifted TWJ variant is the right stress test because it lets us vary noise, sampling density, and occlusion independently while holding part topology fixed, so any gain over JunctionAgent can be attributed to the shift-aware comparator rather than to part differences. The real-scanner subset is the right external check because it tests whether the characterization-set noise model transfers to physical scanners with noise modes absent from the virtual scanner. JunctionAgent tests the sub-claim that a fixed, scanner-agnostic verdict function is insufficient when scanner noise shifts the decision boundary; the frontier coding agent tests whether uncalibrated agent reasoning without junction evidence is adequate; existing reconstruction methods establish the floor. The ablation without conformal calibration isolates whether coverage under scanner shift, rather than the noise model alone, drives the gain; the ablation without the shift consistency check isolates whether the sufficiency-assumption test is doing the work; the held-out-novel-noise-mode ablation directly tests whether `M_hat` predicts the observed verdict-flip rate. The primary metric—share of models with zero junction error—is the right one because junction errors are sparse and localized, so aggregate IoU or Chamfer would dilute exactly the effect we predict. The per-stratum coverage and abstention metrics are the right secondary metrics because they measure whether the exchangeability assumption is violated in the strata where we expect it to fail.

### Expected outcome and causal chain

**vs. JunctionAgent** — On a case where the test scanner introduces a noise mode absent from the characterization set, such as specular thin-wall dropout at a rib-wall junction, JunctionAgent produces a confident wrong verdict because its verdict function is fixed and scanner-agnostic. Our method instead estimates the scanner noise regime from the characterization set, computes `shift_stat` against the K-fitted `M_hat`, and forces ABSTAIN when the test scanner is inconsistent with K, so we expect a noticeable gap on the shifted-scanner subset while reaching parity on in-distribution scanners. We also expect the shift rejection rate to be high on the shifted subset and low on the in-distribution subset, which is the direct test of the sufficiency assumption.

**vs. Frontier coding agent** — On a case where a rib stops short of its wall but the overall shape is correct, the frontier coding agent produces a model with the junction error intact because it reviews the model globally and lacks per-junction seam evidence. Our method instead cuts each junction across its seam, compares against the scan, and emits a local rib-extension patch, so we expect a concentrated reduction in junction errors on thin-walled parts with parity on non-junction geometry.

**vs. Existing reconstruction methods** — On a case where walls, ribs, and bosses meet, existing reconstruction methods produce sharp fillets and missing gussets because they optimize global shape similarity and never represent junction structure. Our method instead generates junction-level verdicts and constraint patches, so we expect a large gap on the zero-junction-error share, concentrated where junction density is highest.

**vs. SJ-CAL without conformal calibration** — On a case where the test scanner is in-distribution but the calibration strata are imbalanced, the uncalibrated variant produces `p_err_j` values that are not coverage-valid, so we expect the full method to show higher per-stratum coverage and a lower false-correction rate while matching on the primary metric.

**vs. SJ-CAL without the shift consistency check** — On a case where the test scanner has a novel noise mode, the variant without Phase 2b trusts `p_err_j` and produces confident wrong verdicts, so we expect the full method to show a higher abstention rate on the shifted subset and a higher zero-junction-error share on the shifted subset, with parity on the in-distribution subset.

**vs. SJ-CAL with `M_hat` fit on a held-out novel noise mode** — On a case where the characterization set contains a scanner with a known novel noise mode, we expect the estimated `M_hat` to predict the observed verdict-flip rate on that scanner; if it does not, the sufficiency assumption is empirically refuted and the shift consistency check is the only safeguard.

### What would falsify this idea

If the gain over JunctionAgent is uniform across scanner regimes rather than concentrated on the shifted-scanner subset, then the scanner-shift calibration claim is wrong and the improvement comes from something else. If the ablation without conformal calibration matches the full method, then conformal calibration is not doing the work we claim. If the shift consistency check rejects at the same rate on in-distribution and shifted scanners, then the sufficiency assumption is not being tested and the abstention mechanism is not doing the work we claim. If the controlled junction-error injection shows low rank correlation between injected error magnitude and `d_j`, then the probe-discrepancy monotonicity assumption is refuted and `patch_accepted` does not measure editable-output correctness.

## References

1. Where Ribs Meet Walls: Junction Evidence for CAD Agents on Partially Scanned Thin-Walled Parts
