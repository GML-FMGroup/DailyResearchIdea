# Claim-Type-Indexed Reuse Contracts for Multi-Fidelity Personal File Memory

## Motivation

Current personal-information memory systems treat reuse of an observation as safe once the observation passes a claim-type eligibility and content-support check, as in FileMem's per-claim test, while parameter-level personalization methods such as regularized low-rank adaptation assume that separately learned personal concepts can simply be added together. Both designs implicitly assume that an evidence unit's validity is invariant under a change of claim type and that reused units interfere only additively, so a fact-level observation reused to support a temporal or cross-modal claim can silently lose validity without any check detecting the transfer failure. The structural cause is that reuse is indexed only by the claim currently being answered, never by the pair of source and target claim types, so no condition exists that certifies validity transfer or bounds interference before reuse is accepted.

## Key Insight

Reuse safety across a claim-type shift is a pairwise property of the source and target claim types rather than a property of the observation alone, so a claim-type-indexed contract that certifies validity transfer and bounds interference makes cross-type reuse decidable before an observation is accepted.

## Method

## CTIRC: Claim-Type-Indexed Reuse Contracts

**What it is.** CTIRC is a reuse-admission layer for multi-fidelity personal-file memory. Its inputs are a stored observation `o` at fidelity `f`, the claim type `t_src` for which `o` was originally admitted, the claim type `t_tgt` of the new required claim, the source region `R(o)` of the underlying file, and a per-query inspection budget `B`. Its output is a reuse decision `ACCEPT | INSPECT | REJECT` together with, when accepted, a transferred observation and an interference bound `I(o, t_src -> t_tgt)`.

**Load-bearing assumption (stated explicitly).** CTIRC assumes that the claim-type schema's required residual descriptors are a complete and sufficient certificate of validity transfer, so that an empty `missing` set plus a claim-type-conditioned support score is equivalent to the observation being semantically valid for the target claim type. This assumption is not taken on faith: Phase 0 below calibrates each ordered pair `(t_src, t_tgt)` on held-out cross-type reuse cases where transfer is known to succeed or fail, and any pair whose schema-derived residuals fail to separate successful from failed transfers is marked uncalibrated and falls back to INSPECT/REJECT. The assumption can still fail when a temporal claim requires ordering information never captured at the stored fidelity (descriptor coverage is a syntactic proxy for semantic validity), in which case `transfer_ok` reflects descriptor coverage rather than true semantic validity.

**How it works.**

```pseudocode
# Claim types: FACT, TEMPORAL, CROSS_MODAL
# Each observation carries: fidelity f, source region R(o), admitted type t_src,
#   support evidence S(o), and a set of typed residual descriptors D(o).
# Residual descriptor vocabulary (schema-derived, 6 typed descriptors):
#   timestamp, ordering, modality_binding, entity_anchor, source_locator, provenance
# Contract table: 3 x 3 ordered pairs; each entry is
#   (required_residuals, max_interference, min_support, calibrated_flag)

PHASE 0 -- Contract calibration (offline, per (t_src, t_tgt) pair)
  # Held-out calibration set: 200 cross-type reuse cases per ordered pair
  #   (9 pairs x 200 = 1,800 cases), each labeled transfer_success in {0,1}
  #   by two annotators with adjudication on disagreement.
  # For each pair, estimate required_residuals as the minimal descriptor subset
  #   whose presence separates transfer_success=1 from transfer_success=0
  #   (greedy forward selection, stop when held-out F1 gain < 0.02).
  # Estimate max_interference as the 90th percentile of I over successful cases.
  # Estimate min_support as the 10th percentile of SUPPORT(o, t_tgt) over
  #   successful cases.
  # calibrated_flag = 1 iff the selected residual subset achieves held-out
  #   separation AUC >= 0.70 on that pair's 200 cases; otherwise 0.
  # Uncalibrated pairs (calibrated_flag = 0) are forced to INSPECT/REJECT.

PHASE 1 -- Contract lookup (per (t_src, t_tgt) pair, 3 x 3 table)
  contract = CONTRACTS[t_src][t_tgt]
  # contract = (required_residuals, max_interference, min_support, calibrated_flag)
  # e.g. FACT->TEMPORAL requires {timestamp, ordering}; FACT->CROSS_MODAL
  # requires {modality_binding, entity_anchor}
  if contract.calibrated_flag == 0:
      return INSPECT_OR_REJECT(o, reason = uncalibrated_pair)

PHASE 2 -- Validity-transfer certification
  missing = contract.required_residuals - D(o)
  transfer_ok = (missing is empty)
             and SUPPORT(o, t_tgt) >= contract.min_support
  # SUPPORT(o, t_tgt) is the claim-type-conditioned support score produced by
  # the same eligibility/support assessor FileMem already runs per claim.

PHASE 3 -- Interference bound
  I = INTERFERENCE(o, t_src, t_tgt)
  # I = 1 - |S(o) ∩ S_tgt(R(o))| / |S_tgt(R(o))|, where S_tgt(R(o)) is the set
  # of target-type claims extractable from the same source region R(o).
  # S_tgt(R(o)) is computed by running the target-type claim extractor over
  # the text/transcript of R(o) (same extractor used for SUPPORT), capped at
  # the 20 highest-confidence claims per region.
  # This is a set-overlap quantity, not a learned score.
  interference_ok = (I <= contract.max_interference)

PHASE 4 -- Decision + budgeted repair
  if transfer_ok and interference_ok:
      return ACCEPT(o_transferred = TRANSFER(o, t_src -> t_tgt), I)
  if not transfer_ok and missing is nonempty and B > 0:
      # inspect only the source region R(o), not the whole file
      r = INSPECT(R(o), budget=min(B, contract.repair_cost))
      o' = AUGMENT(o, r, missing)
      B -= cost(r)
      return CTIRC(o', t_src, t_tgt, B)   # one re-check, no recursion beyond depth 1
  return REJECT(o, reason = missing or I)
```

**Why this design.** We chose a pairwise `(t_src, t_tgt)` contract table over a per-observation eligibility flag because validity transfer is a relation between claim types, not a unary property; the cost is that the table must be populated for all nine ordered pairs, which we handle by deriving required residual descriptors from the claim-type schema and then calibrating each pair on 200 held-out cross-type reuse cases rather than trusting the schema enumeration. We chose a set-overlap interference quantity `I` over a learned interference predictor because overlap between the source region's target-type claim set and the observation's support set is directly computable and auditable, accepting the cost that it is conservative when the target claim set is itself uncertain. We chose to scope repair inspection to `R(o)` under a shared budget `B` rather than re-reading the whole file because FileMem's cost-budgeted inspection already localizes evidence to a region, accepting the cost that a genuinely cross-region temporal or cross-modal claim will be rejected rather than repaired. This differs from regularized low-rank parameter addition, which assumes separately learned personal concepts compose additively and therefore has no notion of a source/target claim-type pair or of interference between them; a domain expert would not describe CTIRC as a variant of low-rank adaptation because CTIRC never combines parameters and instead certifies a relation between two claim types before reuse.

**Why it measures what we claim.** The quantity `transfer_ok` measures validity transfer because the assumption that the required residual descriptors of `t_tgt` are a superset of the descriptors needed to reinterpret `o` makes an empty `missing` set equivalent to transferable validity; this assumption fails when a temporal claim requires ordering information that was never captured at the stored fidelity, in which case `transfer_ok` reflects descriptor coverage rather than true semantic validity. The quantity `I` measures interference because the assumption that the target-type claims extractable from `R(o)` are the relevant competing interpretations makes set overlap equivalent to reuse interference; this assumption fails when two target claims share surface tokens but are semantically distinct, in which case `I` overstates interference and triggers unnecessary rejection. The quantity `SUPPORT(o, t_tgt)` measures content support because the assumption that the claim-type-conditioned assessor is calibrated for `t_tgt` makes its score equivalent to support; this assumption fails when `t_tgt` is cross-modal and the assessor was only calibrated on text, in which case the score reflects text-only support. The Phase 0 calibration gate directly tests the first assumption per pair: a pair whose schema-derived residuals fail to separate successful from failed transfers (held-out AUC < 0.70) is marked uncalibrated and cannot ACCEPT, so the syntactic checklist is falsifiable rather than silently trusted.

## Contribution

(1) The claim-type-indexed reuse contract, a pairwise `(t_src, t_tgt)` admission mechanism that replaces FileMem's per-claim eligibility check with an explicit validity-transfer and interference condition. (2) A set-overlap interference quantity computed over the source region's target-type claim set, which makes cross-type reuse interference auditable rather than implicit. (3) A budgeted, region-scoped repair procedure that augments an observation only when the missing residual descriptors are localized to its source region.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | HippoCamp | Personal-file retrieval and factual-retention tasks with region evidence |
| Dataset | MemDaily | Second personal-assistant memory benchmark for cross-domain check |
| Dataset | DeepFashion2 | Third benchmark for cross-domain check of contract table |
| Primary metric | Answer accuracy under fixed inspection budget | Tests reuse benefit versus unsupported claims |
| Secondary metric | Unsupported-claim rate | Detects silent invalid transfers admitted by ACCEPT |
| Secondary metric | Cross-type vs same-type accuracy split | Isolates where the contract table acts |
| Baseline | FileMem | Existing multi-fidelity, budgeted inspection memory system |
| Baseline | Memory baseline | Tests whether reuse contracts add value beyond plain memory |
| Baseline | ChatGPT Desktop (GPT-5.2) | Tests against a strong closed-source file assistant |
| Baseline | Learned transfer predictor | Tests whether pairwise contracts beat a learned transfer classifier |
| Ablation-of-ours | CTIRC without interference bound | Isolates whether overlap filtering prevents bad reuse |
| Ablation-of-ours | CTIRC with schema-only contracts (no Phase 0 calibration) | Isolates whether calibration gate is load-bearing |
| Ablation-of-ours | CTIRC with uncalibrated pairs forced to ACCEPT | Tests the failure mode the calibration gate prevents |

### Why this setup validates the claim

The central claim is that reuse admission should be conditioned on the source and target claim types, not on a single eligibility flag, so that a stored observation is transferred only when its residual descriptors and support make the new claim type valid. HippoCamp is the right primary dataset because its file retrieval and factual-retention tasks require locating evidence across personal files and answering questions from it, which is exactly the regime where observations are reused across claim types. MemDaily and DeepFashion2 are added as cross-domain checks: MemDaily exercises daily-life personal-assistant memory with generated QAs, and DeepFashion2 exercises personalized image retrieval with natural-language queries, so the contract table is tested on both text-memory and vision-language personal retrieval rather than one domain. The primary metric, answer accuracy under a fixed inspection budget, directly detects the predicted effect: if CTIRC admits only valid transfers, answer accuracy should rise without spending more inspection budget, whereas a method that admits invalid transfers will either answer incorrectly or consume budget repairing them. The unsupported-claim rate and the cross-type vs same-type accuracy split are the two quantities that make the causal claim falsifiable: the contract table should act on cross-type cases and leave same-type cases near parity. FileMem tests the sub-claim that claim-type-indexed contracts improve on FileMem's existing per-claim eligibility and support assessment. The memory baseline tests whether the contract layer adds anything beyond storing and retrieving observations. ChatGPT Desktop tests whether the gain is merely from a stronger backbone. The learned transfer predictor tests whether the pairwise formulation is more than a hand-coded lookup: it is trained on the same 1,800 held-out calibration cases and predicts transfer_success from the same residual descriptors, so if CTIRC's calibrated contract table matches or beats it, the pairwise formulation is doing real work. The ablation without the interference bound isolates whether the set-overlap interference quantity is doing real work or whether descriptor coverage alone explains any improvement. The schema-only ablation isolates whether the Phase 0 calibration gate is load-bearing, and the uncalibrated-ACCEPT ablation reproduces the failure mode the gate is designed to prevent.

### Expected outcome and causal chain

**vs. FileMem** — On a case where a FACT observation was stored at low fidelity and is later reused for a TEMPORAL claim, FileMem may accept the observation because its eligibility check is claim-local and does not require timestamp or ordering residuals, producing an answer that states the fact but misorders or misdates it. Our method instead looks up the FACT-to-TEMPORAL contract, finds the missing residual descriptors, and either inspects the source region under budget or rejects the reuse. We expect a noticeable accuracy gap concentrated on cross-claim-type reuse cases, with near parity on same-type FACT-to-FACT cases where both methods admit the observation.

**vs. Memory baseline** — On a case where a stored observation supports a FACT but the new query requires a CROSS_MODAL claim about the same entity, the memory baseline reuses the observation unconditionally because it has no notion of a source/target claim-type pair, producing an answer that ignores the modality binding. Our method instead requires the modality-binding and entity-anchor residuals in the FACT-to-CROSS_MODAL contract and inspects the region when they are missing. We expect a clear gap on cross-modal queries and little difference on purely textual factual queries, where the baseline's unconditional reuse is already adequate.

**vs. ChatGPT Desktop (GPT-5.2)** — On a case where two target-type claims share surface tokens but are semantically distinct, a strong model that reuses observations without an auditable interference bound can conflate them and emit an answer that is fluent but unsupported. Our method instead computes the set-overlap interference quantity and rejects or inspects when overlap exceeds the contract threshold, trading some recall for fewer unsupported answers. We expect CTIRC to match or slightly trail on easy single-claim queries but to reduce unsupported-claim rate on ambiguous cross-type queries, with the gap appearing specifically where the interference bound triggers.

**vs. Learned transfer predictor** — On a held-out cross-type reuse case, the learned predictor is trained on the same 1,800 calibration cases and predicts transfer_success from the same six residual descriptors; it can fit pair-specific patterns but has no explicit contract table and no per-pair calibration gate. We expect CTIRC's calibrated contract table to match the learned predictor on pairs with calibrated_flag = 1 and to be more conservative (more INSPECT/REJECT, fewer unsupported claims) on pairs with calibrated_flag = 0, where the learned predictor would still emit ACCEPT. The gap should appear on the uncalibrated pairs and on the unsupported-claim rate rather than on raw accuracy.

**vs. CTIRC without interference bound** — On an ambiguous cross-type query where two target claims share surface tokens but are semantically distinct, the ablated variant admits the observation because descriptor coverage alone is satisfied, producing an unsupported answer. We expect the full method to reduce the unsupported-claim rate on these cases while leaving accuracy on unambiguous cases unchanged.

**vs. CTIRC with schema-only contracts (no Phase 0 calibration)** — On a pair where the schema-derived residuals do not separate successful from failed transfers (held-out AUC < 0.70), the schema-only variant still ACCEPTs because it trusts the schema enumeration, whereas the calibrated variant marks the pair uncalibrated and falls back to INSPECT/REJECT. We expect the calibrated variant to reduce unsupported claims on uncalibrated pairs at a small accuracy cost on those pairs, and to be identical on calibrated pairs.

**vs. CTIRC with uncalibrated pairs forced to ACCEPT** — This ablation reproduces the failure mode the calibration gate prevents: on uncalibrated pairs, the forced-ACCEPT variant admits observations whose schema residuals are present but whose semantic validity is not established, producing unsupported answers. We expect the unsupported-claim rate to rise specifically on uncalibrated pairs, confirming that the calibration gate is load-bearing.

### What would falsify this idea

If CTIRC's gain over FileMem is uniform across same-type and cross-type reuse cases rather than concentrated on the cross-claim-type subsets where the contract table is supposed to act, then the claim that claim-type-indexed reuse contracts are the causal mechanism is wrong. Likewise, if removing the interference bound produces no increase in unsupported claims on ambiguous cross-type queries, then the interference quantity is not measuring what we claim; and if the schema-only ablation matches the calibrated variant on uncalibrated pairs, then the Phase 0 calibration gate is not load-bearing and the load-bearing assumption remains unverified.

## References

1. FileMem: Remembering Personal Files at the Right Level of Detail
