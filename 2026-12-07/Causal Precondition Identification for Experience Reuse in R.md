# Causal Precondition Identification for Experience Reuse in Robot Manipulation

## Motivation

Experience-reuse frameworks such as SnowBall (arxiv:2612.05284) distill past robot executions into conditional cases with applicability conditions, but the memory agent extracts those conditions heuristically; no identifiability guarantee links a stated precondition to the scene features that actually determine whether the case transfers. This is a structural gap across the experience-reuse literature (also visible in PPL's arxiv:2504.00420 skill-prompt reuse and EgoBridge's domain-alignment transfer), because none of these methods intervene on their own execution records to test whether a candidate condition is causally necessary for success rather than merely correlated with it in the observed episodes. The frozen VLM therefore receives applicability conditions that may encode spurious scene features, and the held-out transfer rate silently degrades when the spurious feature is absent.

## Key Insight

A scene feature is a valid applicability condition for a case exactly when intervening to toggle that feature—holding the rest of the scene fixed—flips the case's success outcome, so paired success/failure execution records that differ on a single feature provide the interventional contrast needed to identify the condition rather than merely correlate it.

## Method

```pseudocode
# CIPER: Causal Identification of Preconditions for Experience Reuse
# Inputs: execution records R = {(s_i, a_i, o_i, r_i)} from robot rollouts (o_i = success/fail)
#         scene-feature extractor F (frozen, off-the-shelf VLM scene parser -> binary feature vector f in {0,1}^d)
#         continuous state extractor G (frozen, non-VLM: object 6-DoF pose, gripper-relative geometry, contact/proximity)
#         frozen VLM policy pi_VLM, held-out task distribution D_held
# Outputs: case library C = {(k, A_k, E_k)} where A_k is the identified precondition set

Phase 1 — Case construction from records
  Group R into cases by task-cluster key (same instruction + same object category)
  For each case k: store supporting evidence E_k = {(s_i, a_i, o_i)} and candidate feature pool P_k = union of F(s_i)

Phase 2 — Interventional contrast mining (the identification step)
  For each case k, for each candidate feature phi in P_k:
    Partition E_k into S_k^+ = {records with phi=1, success} and S_k^- = {records with phi=0, failure}
    # matched-pair contrast: require the two records to agree on all other features in P_k \ {phi}
    # AND agree within tolerance on continuous state G (pose/geometry/contact)
    M_k(phi) = { (e+, e-) in S_k^+ x S_k^- :
                 F(s_{e+}) restricted to P_k\{phi} == F(s_{e-}) restricted to P_k\{phi}
                 AND ||G(s_{e+}) - G(s_{e-})||_inf <= eps_G (eps_G = 0.05 normalized units) }
    if |M_k(phi)| >= n_min (n_min = 3):
      score_k(phi) = 1 - (1/|M_k(phi)|) * sum over pairs of [ 1{o_{e+}=success and o_{e-}=fail} ]
      # score near 0 means phi perfectly separates success from failure under matched context
      if score_k(phi) <= tau (tau = 0.1): mark phi as causally necessary for k
  A_k = { phi : phi marked causally necessary for k }
  # If no feature passes, case k keeps A_k = empty and is flagged 'unidentified' (not silently given a heuristic condition)

Phase 3 — Held-out identifiability check (falsification gate)
  For each case k with A_k != empty:
    Sample held-out episodes from D_held matching k's task cluster
    For each held-out episode, evaluate pi_VLM with case k retrieved iff F(s) satisfies A_k (i.e., all phi in A_k present)
    Record transfer success rate T_k^on (A_k satisfied) and T_k^off (A_k violated)
    Identifiability margin Delta_k = T_k^on - T_k^off
  Cases with Delta_k <= delta_min (delta_min = 0.15) are demoted: A_k is replaced by the empty set and the case is marked 'condition not identifiable'

Phase 4 — Frozen-VLM execution with identified preconditions
  At deployment on scene s:
    f = F(s)
    Retrieve all cases k with A_k subseteq f and A_k != empty
    Supply pi_VLM with retrieved cases, their A_k, and evidence E_k
    pi_VLM selects/adapts action, may request new measurements (as in SnowBall)
    Action feedback r is appended to R and Phase 2-3 are re-run periodically (every 50 new records)
```

**What it is.** CIPER (Causal Identification of Preconditions for Experience Reuse) is a memory-agent replacement for SnowBall that takes raw execution records, a frozen VLM scene parser F, and a frozen non-VLM continuous state extractor G as input and outputs a case library whose applicability conditions are identified by matched-pair interventional contrasts that require agreement on both the categorical F-vector and the continuous G-state, then validated by a held-out identifiability margin; the frozen VLM consumes only conditions that pass both stages.

**Why this design.** We chose matched-pair interventional contrast mining over the heuristic condition extraction used in SnowBall (arxiv:2612.05284) because the heuristic cannot distinguish a feature that is merely co-present in successful episodes from one that is causally necessary, accepting the cost that matched pairs may be rare and many cases will be flagged 'unidentified' rather than given a plausible-looking condition. We added the continuous-state agreement requirement on G because the frozen VLM parser F is not a sufficient statistic for manipulation success—it is insensitive to object pose, grasp geometry, and contact configuration—so matched pairs that agree only on F-vectors would attribute outcome flips to parsed features that co-vary with unparsed pose differences; requiring G-agreement within eps_G=0.05 ensures the paired records are genuinely matched on the action-relevant continuous state. We chose a hard identifiability gate (Delta_k > delta_min on held-out episodes) over reporting the mined conditions directly because the contrast score is computed on the same records used to build the case and is therefore vulnerable to selection effects, accepting the cost of a second evaluation pass and the risk that genuinely useful but low-frequency conditions are demoted. We chose to retain the frozen VLM policy rather than fine-tune it because the contribution is about the memory representation, not the policy, accepting the cost that the VLM's interpretation of A_k is itself a source of error that the identifiability check partially but not fully absorbs. A domain expert would not describe this as a variant of SnowBall's memory agent, because SnowBall's agent *writes* conditions from execution traces while CIPER *tests* candidate conditions against interventional contrasts and discards those that fail a held-out falsification gate—the operation is identification, not extraction.

**Why it measures what we claim.** The matched-pair contrast score score_k(phi) measures causal necessity of feature phi for case k because the matched-pair construction holds all other features in P_k fixed and additionally requires continuous state G to agree within eps_G=0.05, so under the assumption that the pair (F, G) is a sufficient statistic for the scene (i.e., two scenes with identical F-vectors and G-states within eps_G are interchangeable for the policy), the only remaining difference between the paired records is phi; this assumption fails when F and G together still collapse distinct scenes onto the same representation (e.g., two different contact dynamics parsed as the same pose and category), in which case score_k(phi) reflects a confound between phi and the unparsed difference rather than phi's causal effect. The identifiability margin Delta_k measures whether the stated precondition predicts transfer success because the held-out episodes are drawn from D_held independently of the case-construction records, so under the assumption that D_held is exchangeable with the deployment distribution, Delta_k > 0 means A_k is predictive of transfer; this assumption fails under distribution shift between D_held and deployment (e.g., new object instances), in which case Delta_k reflects in-distribution transfer only. The flag 'unidentified' measures the absence of an identifiable precondition because it is triggered exactly when no feature passes the contrast threshold, under the assumption that the candidate pool P_k contains the true determining feature; this assumption fails when the determining feature is not in F's vocabulary or not captured by G, in which case the case is marked unidentified even though a condition exists outside the parser's representational capacity.

## Contribution

['A causal precondition identification procedure for experience-reuse memory that replaces heuristic condition extraction with matched-pair interventional contrast mining over execution records, producing applicability conditions that are tested for causal necessity rather than co-occurrence.', 'A held-out identifiability gate that demotes cases whose stated preconditions fail to predict transfer success, converting the previously implicit assumption that extracted conditions are valid into an explicit, falsifiable per-case flag.', "An analysis of when frozen-VLM scene parsers are sufficient statistics for causal precondition identification, including the failure modes (parser collapse and vocabulary mismatch) under which the procedure reports 'unidentified' rather than a spurious condition."]

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | RoboDojo simulation plus real-robot held-out tasks | Matches SnowBall's evaluation surface for direct comparison |
| Primary metric | Transfer success rate on held-out episodes | Directly measures whether identified preconditions predict transfer |
| Baseline | SnowBall heuristic memory agent | Tests whether identification beats heuristic condition extraction |
| Baseline | Fixed library (no applicability conditions) | Tests whether conditional retrieval matters at all |
| Baseline | Frequency-mined conditions (no matched pairs) | Tests whether interventional contrast beats co-occurrence |
| Ablation-of-ours | CIPER without Phase-3 identifiability gate | Isolates the falsification gate's contribution |
| Ablation-of-ours | CIPER without continuous-state G matching (F-only matched pairs) | Isolates the contribution of confound control via G |
| Diagnostic | F-collision rate on RoboDojo: fraction of scene pairs with identical F-vectors but differing G-states | Quantifies parser insufficiency directly |

### Why this setup validates the claim

The central claim is that CIPER's preconditions are causally identified rather than heuristically extracted, and that this identification is what produces transferable reuse. The design makes that claim falsifiable by pitting CIPER against baselines that differ only in how conditions are produced. SnowBall's heuristic agent tests whether the *identification step* matters when both systems have the same records and the same frozen VLM. The fixed library tests whether *any* conditional structure matters, establishing a floor. The frequency-mined baseline is the sharpest test: it uses the same candidate features and the same records but replaces matched-pair contrasts with raw co-occurrence, so any gap between it and CIPER isolates the causal-identification mechanism itself rather than data or parser differences. The no-gate ablation isolates the held-out falsification stage, testing whether the gate genuinely filters spurious conditions or merely discards useful ones. The F-only ablation isolates the continuous-state confound control: if CIPER's gain over F-only matching is concentrated on cases where F-collisions are frequent, that confirms the G-agreement requirement is doing the claimed work. The F-collision diagnostic directly measures the load-bearing assumption that F is a sufficient statistic; a high collision rate would falsify that assumption and justify the G-augmentation. Transfer success rate on held-out episodes is the right metric because the claim is specifically about predicting transfer: a condition that is causally necessary should produce a positive on/off margin on held-out episodes, whereas a heuristic or co-occurrence condition should show inflated on-rates with weak off-rates. If CIPER's advantage is real, the gain should be concentrated on cases where the baselines' conditions are confounded, not spread uniformly.

### Expected outcome and causal chain

**vs. SnowBall heuristic memory agent** — On a case where a distractor object co-occurs with success in every recorded episode, SnowBall's heuristic writes that object into the applicability condition because it appears in successful traces. At deployment on a scene lacking the distractor but otherwise identical, the condition fails to match, the case is not retrieved, and the VLM starts over, losing the reusable strategy. CIPER's matched-pair contrast finds no record pair that differs only on the distractor while flipping outcome, so the feature never passes the necessity threshold and is excluded, letting the case retrieve on the genuinely determining feature. We expect a noticeable gap on confounded-condition subsets and near-parity on clean subsets.

**vs. Fixed library (no applicability conditions)** — On a case where a strategy that succeeded on a large object is retrieved for a small fragile object, the fixed library supplies the strategy unconditionally, and the VLM applies an over-forceful action that fails. The baseline's mechanism gap is the absence of any applicability condition, so retrieval cannot discriminate. CIPER retrieves only when the identified precondition set is satisfied, so the fragile-object scene does not match the large-object case and the VLM receives either no case or a correctly conditioned one. We expect the fixed library to show uniformly depressed success with the largest deficits on scenes that differ from recorded scenes in exactly the features CIPER identifies as necessary.

**vs. Frequency-mined conditions (no matched pairs)** — On a case where a feature is present in most successes simply because it is common in the scene distribution, frequency mining marks it necessary and over-conditions the case. At deployment on a valid scene lacking that common feature, the case is suppressed and transfer fails despite the true precondition being satisfied. CIPER's matched-pair construction holds other features fixed and requires continuous-state agreement, so a merely frequent feature cannot separate success from failure pairs and is not marked necessary. We expect CIPER to show higher on-condition transfer and a larger identifiability margin, with the gap concentrated on cases whose frequency-mined conditions include high-prevalence distractor features.

**vs. CIPER without continuous-state G matching (F-only matched pairs)** — On a case where two records share the same F-vector but differ in object pose (e.g., one graspable, one not), F-only matching treats them as a valid pair and attributes the outcome flip to whichever parsed feature co-varies with pose. CIPER's G-agreement requirement rejects such pairs, so the confounded feature is not marked necessary. We expect the F-only ablation to show inflated on-rates but weak off-rates (low Delta_k) on cases with high F-collision rates, and CIPER to show a larger identifiability margin concentrated on those cases.

### What would falsify this idea

If CIPER's gain over frequency-mined conditions is uniform across all case subsets rather than concentrated on cases where the frequency baseline's conditions are confounded, then the matched-pair identification is not doing the causal work claimed. Likewise, if the no-gate ablation matches CIPER's held-out transfer, the falsification gate adds nothing and the central mechanism claim collapses. If the F-collision diagnostic shows that F-vectors are almost never identical across differing G-states (collision rate near zero), then the G-agreement requirement is unnecessary and the simpler F-only matching suffices.

## References

1. Robots Should Not Start Over
