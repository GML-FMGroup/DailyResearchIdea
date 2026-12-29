# Externally Calibrated Sufficiency Thresholds for Multi-Fidelity Personal File Retrieval

## Motivation

Personal information retrieval systems increasingly rely on automatic reference signals such as simulator-generated question-answer pairs and VLM captions to decide when retrieved evidence is sufficient, but these proxies are not independently verified against the source. FileMem's claim-eligibility and content-support checks, for example, use an uncalibrated sufficiency threshold and therefore cannot establish that re-inspecting source regions actually reduces unsupported claims rather than merely shifting errors. The structural root cause is that evidence sufficiency is treated as a property of the observation alone, without any external correctness criterion tying the threshold to verified labels, so the field lacks a monotone relationship between additional inspection and claim correctness across claim types.

## Key Insight

A sufficiency threshold calibrated on independently verified evidence labels makes the re-inspection decision a monotone function of external correctness risk, so that spending additional inspection budget on unmet thresholds can only weakly decrease the unsupported-claim rate rather than trading one unsupported claim type for another.

## Method

## Externally Calibrated Sufficiency Thresholds (ECST)

**(A) What it is.** ECST is a calibration layer that replaces FileMem's fixed evidence-sufficiency threshold with a threshold learned from independently verified evidence labels, and uses it to decide when a claim-level observation is sufficient or must trigger source-region re-inspection under a cost budget. Its inputs are multi-fidelity observations, required claims with claim types, a calibration set of independently verified evidence labels, and a cost budget; its outputs are per-claim sufficiency decisions, re-inspection triggers, and retained reusable observations.

**Load-bearing assumption (stated explicitly).** ECST assumes that the per-claim-type logistic scorer fit on the static, independently verified calibration set D yields support probabilities that remain calibrated on the online personal-file observation distribution, including observations produced by `extract_observation(r_j, fidelity=high)` during re-inspection, so that `p_j >= tau_t` is a valid external correctness criterion and re-inspection triggered by `p_j < tau_t` weakly reduces unsupported claims. This is a covariate-shift calibration assumption: it holds when online observations are exchangeable with D (same modalities, same claim-type base rates, same extraction pipeline) and fails when the online distribution drifts from D (e.g., a new file modality not represented in D, or high-fidelity re-inspected observations whose feature distribution was never seen in D). ECST therefore reports, per claim type, the expected calibration error (ECE) of `s_t` on a held-out online audit sample and treats a large ECE as evidence that the threshold is no longer tied to verified correctness.

**(B) How it works.**

```pseudocode
PHASE 1 — Calibration (offline, once per evidence domain)
  Input: calibration set D = {(observation o_i, claim c_i, claim_type t_i, verified_label y_i)}
         where y_i in {supported, unsupported} is human-audited or source-grounded
  Label acquisition: source-grounded automatic verification (exact span matching of the
    claim's required evidence against the source region) for the bulk of D; human audit
    of a stratified 10% sample (stratified by claim type and fidelity level); report
    automatic-vs-human agreement rate and threshold sensitivity to the audited subset.
  Target size: |D| = 2,000 verified pairs per evidence domain (>= 400 per claim type
    for the three types factual, temporal, entity-attribute).
  For each claim type t:
    Fit a logistic scorer s_t(o, c) -> p(supported | o, c, t)
      using features: claim-type eligibility flag, content-support score,
      observation fidelity level, source-region overlap, and retrieval score
      (5 features; L2-regularized logistic regression, C=1.0, fit by L-BFGS)
    Choose threshold tau_t by minimizing the empirical unsupported-claim rate
      subject to a target false-rejection rate alpha = 0.10 on verified-supported
      pairs (grid search over tau in [0.05, 0.95], step 0.01)
  Store calibrated thresholds {tau_t} and scorer {s_t}
  Report per-type ECE of s_t on a held-out 20% split of D (10 equal-width bins)

PHASE 2 — Claim-level sufficiency test (online, per query)
  Input: query q, required claims {c_j} with types {t_j}, observation cache O,
         source regions R, cost budget B
  Initialize unsupported_risk = 0, spent = 0
  For each claim c_j of type t_j:
    Select best eligible observation o_j from O for (c_j, t_j)
    p_j = s_{t_j}(o_j, c_j)                      # calibrated support probability
    if p_j >= tau_{t_j}:
        mark c_j sufficient; retain o_j for reuse
    else:
        if spent < B:
            inspect source region r_j = locate(c_j, R)
            spent += cost(r_j)
            o_j' = extract_observation(r_j, fidelity=high)
            p_j' = s_{t_j}(o_j', c_j)
            if p_j' >= tau_{t_j}:
                mark c_j sufficient; cache o_j' for reuse
            else:
                mark c_j unsupported; unsupported_risk += (1 - p_j')
        else:
            mark c_j unsupported; unsupported_risk += (1 - p_j)
  Return sufficiency decisions and unsupported_risk
```

**(C) Why this design.** We chose a per-claim-type logistic scorer calibrated on independently verified labels over a single global threshold because claim types (factual, temporal, entity-attribute) have different base rates of unsupported evidence, and a shared threshold would let one type's errors mask another's, accepting the cost of fitting and maintaining a scorer per type. We chose a constrained threshold search that minimizes unsupported-claim rate subject to a false-rejection budget rather than an unconstrained accuracy-maximizing threshold because the deployment objective is to limit unsupported claims without discarding genuinely supported evidence, accepting the cost that some borderline-supported claims will trigger extra inspection. We chose source-region re-inspection as the only fallback rather than re-querying the language model because re-querying cannot add evidence that is absent from the observation, accepting the cost of higher inspection latency when the budget is tight. Unlike FileMem's fixed sufficiency check or MemSim's simulator-generated QA reference signals, ECST's threshold is tied to an external correctness criterion, so a domain expert would not describe it as a variant of either: the decision rule itself changes from an observation-intrinsic score cutoff to a calibrated risk cutoff.

**(D) Why it measures what we claim.** The calibrated support probability p_j = s_{t_j}(o_j, c_j) measures evidence sufficiency for claim c_j because the logistic scorer is fit on independently verified labels and the threshold tau_{t_j} is chosen so that p_j >= tau_{t_j} corresponds to a bounded empirical unsupported rate on held-out verified pairs; this assumption fails when the online observation distribution drifts from the calibration set (e.g., a new file modality not represented in D, or high-fidelity re-inspected observations whose feature distribution was never seen in D), in which case p_j reflects similarity to calibration features rather than verified correctness. The re-inspection trigger (p_j < tau_{t_j}) measures unmet external sufficiency because the threshold is defined on the verified-label scale rather than on the model's own confidence; this assumption fails when the source region itself is incomplete or unreadable, in which case the trigger fires but re-inspection cannot raise p_j'. The unsupported_risk accumulator measures the residual unsupported-claim rate because each unsupported decision contributes its calibrated non-support probability; this assumption fails when claim types are correlated within a query, in which case the sum overclaims the independent risk and reflects a conservative upper estimate rather than an exact rate. The cost budget B measures the inspection constraint because spent tracks actual source-region access cost; this assumption fails when cost(r_j) is misestimated, in which case the budget reflects nominal rather than realized inspection effort.

## Contribution

(1) ECST, a calibration layer that replaces FileMem's fixed claim-level sufficiency threshold with per-claim-type thresholds fit on independently verified evidence labels and constrained by a false-rejection budget. (2) A design principle that tying the re-inspection trigger to an external correctness criterion yields a monotone relationship between inspection budget and unsupported-claim rate across claim types, unlike simulator- or caption-derived proxy signals. (3) A calibration protocol and evaluation harness for measuring unsupported-claim rate under cost budgets on personal-file collections with human-audited evidence labels.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | HippoCamp | Matches FileMem's multi-fidelity personal-file evidence setting |
| Primary metric | Unsupported-claim rate at fixed answer accuracy | Directly indexes the sufficiency-decision error we target |
| Baseline 1 | FileMem fixed threshold | Tests whether external calibration beats intrinsic cutoff |
| Baseline 2 | MemSim-generated QA reference | Tests whether verified labels beat simulated signals |
| Baseline 3 | Memory baseline | Tests whether re-inspection fallback adds value |
| Ablation-of-ours | ECST with single global threshold | Isolates per-claim-type calibration contribution |
| Calibration-drift check | Per-type ECE of s_t on held-out online queries | Tests the exchangeability assumption directly |

### Why this setup validates the claim

The design isolates the central claim—that tying the sufficiency cutoff to externally verified labels reduces unsupported claims without discarding supported evidence—by holding the dataset and the underlying observation pipeline constant while varying only the decision rule. FileMem's fixed threshold tests the sub-claim that an observation-intrinsic cutoff is miscalibrated across claim types; MemSim's simulator-generated reference signals test whether the gain comes from external verification rather than from any learned cutoff; the memory baseline tests whether the re-inspection fallback, not the scorer alone, drives the improvement. The ablation with a single global threshold tests whether per-claim-type calibration is doing real work. Unsupported-claim rate at matched answer accuracy is the right primary metric because it directly measures the residual risk the threshold is supposed to bound; a method that lowered unsupported claims only by rejecting more supported evidence would show up as an accuracy drop, so the pair of metrics makes the trade-off falsifiable rather than confounded. The calibration-drift check (per-type ECE on held-out online queries) makes the load-bearing exchangeability assumption testable: if ECE is low, the calibrated probability is a valid external correctness criterion; if ECE is high, the threshold is no longer tied to verified correctness and the unsupported-claim reduction cannot be attributed to external calibration.

### Expected outcome and causal chain

**vs. FileMem fixed threshold** — On a case where a temporal claim is supported by a low-fidelity observation whose intrinsic score sits just below the global cutoff, the baseline triggers unnecessary re-inspection or marks the claim unsupported because its single threshold ignores that temporal claims have a different base rate of unsupported evidence. Our method instead applies the temporal-type calibrated threshold, which was fit on verified labels for that type, so the same observation is accepted. We expect a noticeable unsupported-claim reduction concentrated on claim types whose base rates diverge most from the global average, with near-parity on the dominant factual type.

**vs. MemSim-generated QA reference** — On a case where the simulator's generated QA is internally consistent but its reference answer is not source-grounded, the baseline's threshold reflects simulator artifacts rather than verified correctness, so it accepts an observation that a human audit would call unsupported. Our method instead calibrates on independently verified labels, so the same observation's calibrated probability falls below the type threshold and triggers source-region re-inspection. We expect the gap to appear specifically on claims where simulator references and verified labels disagree, and to shrink toward parity on claims where they agree.

**vs. Memory baseline** — On a case where the cached observation omits the detail needed to answer a claim, the baseline returns the cached observation as sufficient because it has no trigger to escalate, producing an unsupported claim. Our method instead fires the calibrated re-inspection trigger and extracts a high-fidelity observation from the source region, raising the probability above threshold. We expect the unsupported-claim rate to drop most on claims requiring detail beyond the cached fidelity, while observation-reuse savings remain close to the baseline on claims already well covered.

### What would falsify this idea

If the unsupported-claim reduction is uniform across claim types rather than concentrated on the types whose base rates diverge from the global threshold, or if ECST's gain over FileMem disappears once answer accuracy is held fixed, then the central claim that external per-type calibration drives the improvement is wrong. Additionally, if per-type ECE on held-out online queries is high (the exchangeability assumption fails), the calibrated probability is not a valid external correctness criterion and the claimed mechanism is unsupported.

## References

1. FileMem: Remembering Personal Files at the Right Level of Detail
