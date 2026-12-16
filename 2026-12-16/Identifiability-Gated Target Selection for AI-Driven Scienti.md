# Identifiability-Gated Target Selection for AI-Driven Scientific Opportunity Discovery

## Motivation

AI Science Navigator maps literature-evidence features to a single ranked research opportunity, but the mapping is not shown to be injective or stable under alternative evidence sets: two distinct scientific targets can produce indistinguishable evidence profiles while the pipeline reports the top-ranked target as uniquely determined. The root cause is structural — the pipeline treats literature evidence as a sufficient, unambiguous signal for target selection and therefore never represents the latent target as an explicit variable or tests whether competing evidence sets separate it. This ambiguity-preserving failure recurs across evidence-informed discovery pipelines, not only in the 24-field AI Science Navigator study, because evidence assembly is added as a ranking aid rather than as an identification procedure.

## Key Insight

A candidate scientific opportunity is uniquely determined only when its latent target is separated from every competing target by at least one literature-evidence feature that flips under a counterfactual evidence perturbation, so identifiability must be tested as a separation invariant over equivalence classes rather than inferred from a ranking score.

## Method

**What it is.** IG-TSN (Identifiability-Gated Target Selection Network) takes a candidate opportunity record, its assembled literature-evidence set, and a bank of competing target hypotheses, and returns either a uniquely identified target with its separating evidence witnesses or an explicit equivalence class of targets that the current evidence cannot distinguish. It replaces deterministic top-1 candidate ranking with ambiguity-preserving target identification.

**Load-bearing assumption (stated explicitly).** IG-TSN assumes that deleting a literature-grounded evidence span from E_o produces a measurable change in the LLM scorer's relative support for two latent targets (delta_ij(e) > tau_sep) if and only if that span genuinely distinguishes the targets — i.e., that single-span counterfactual deletion is a faithful, non-degenerate probe of target identifiability. This assumption is verified, not presumed, by the calibration step in block 3a; when it fails (flat or saturated span-level support profiles, or distributed span interactions), the method reports a low continuous identifiability score with a confidence interval rather than a hard singleton/class gate, so degeneracy manifests as low confidence rather than universal abstention.

**How it works.**

```pseudocode
INPUT: opportunity o, evidence set E_o (cited spans + retrieval features),
       competing target bank T = {t_1..t_K}, LLM evidence-profile scorer f_theta
OUTPUT: identified target t* OR equivalence class [t] with witness set W,
        plus continuous identifiability score I(o) in [0,1] with 95% CI

1. TARGET REPRESENTATION
   For each t in T, build structured latent target variable
   z_t = (scientific_goal, required_condition, validation_regime, subgoal_scope)
   extracted from the target's source question record.

2. PROFILE CONSTRUCTION
   For each t in T, compute evidence profile
   p_t = f_theta(E_o ; z_t) in R^d
   (f_theta scores each evidence span's support for z_t; profile is the
   span-level support vector, not a scalar rank.)

3. SEPARATION TEST (counterfactual evidence perturbation)
   3a. CALIBRATION OF THE DELETION-SENSITIVITY FLOOR
       Construct N_null = 512 synthetic span pairs known to be
       non-discriminative (same z_t, spans drawn from unrelated records).
       For each pair compute delta_ij(e) under single-span deletion.
       Set tau_sep per domain as the 95th percentile of this null
       distribution (replacing the fixed 0.15).
       Report the scorer's deletion-sensitivity floor:
         floor = median_e delta_ij(e) over the null set.
       If floor < 0.01, flag the scorer as flat-profile and route to
       the continuous-score fallback in step 5.

   3b. PAIRWISE SEPARATION
       For each pair (t_i, t_j) and each evidence span e in E_o:
         E_o^{-e} = E_o \ {e}
         delta_ij(e) = || f_theta(E_o^{-e}; z_i) - f_theta(E_o^{-e}; z_j) ||_1
       separation s_ij = max_e delta_ij(e) - tau_sep
       A pair is separated iff s_ij > 0 AND the argmax span e* is
       literature-grounded (retrieved span, not model-generated).

   3c. MINIMAL SUFFICIENT EVIDENCE SUBSETS (distributed-interaction probe)
       For each separated pair, run greedy forward selection over span
       groups (group size 2-4) to find the minimal subset S_ij with
       delta_ij(S_ij) >= tau_sep. Record S_ij as the witness set for
       that pair; the single-span argmax e* is retained only as a
       diagnostic. If no subset of size <= 4 reaches tau_sep, mark the
       pair as non-separated and record the distributed-interaction flag.

4. EQUIVALENCE-CLASS REPORTING
   Build graph G on T with edge (i,j) iff s_ij <= 0.
   Connected components of G are equivalence classes.
   If the component containing the top-ranked target is a singleton:
     return t* with witnesses W = {S_ij for all j}
   Else:
     return equivalence class C and the minimal evidence set
     whose addition would separate members (computed by greedy
     max-coverage over candidate retrieval queries).

5. GATED SELECTION
   Compute continuous identifiability score
     I(o) = min_{j != t*} s_{t*j} / (1 + min_{j != t*} s_{t*j})
   with 95% CI from 200 bootstrap resamples of E_o.
   Only if singleton AND I(o) > 0.5: emit t* as uniquely determined.
   Otherwise emit C with ambiguity flag, required-evidence query,
   and the continuous I(o) with CI. If the flat-profile flag from 3a
   is set, emit I(o) with CI and the ambiguity flag but suppress the
   singleton/class decision.
```

**Why this design.** We chose an explicit structured latent target variable over a free-text opportunity string because identifiability is only definable over a fixed variable surface, accepting the cost that target extraction errors propagate into the separation test. We chose counterfactual span deletion over a learned independence or disentanglement head because the evidence spans are the actual intervention surface — deleting a span is a real perturbation of the input, whereas an independence head would assert a statistical property the data does not contain and would fail exactly where two targets share the same evidence; this is also why a domain expert would not describe IG-TSN as a variant of retrieval-based candidate ranking (e.g., AI Science Navigator's evidence assembly) or of Toolformer/Gorilla-style descriptor matching: those methods score or retrieve candidates, while IG-TSN intervenes on the evidence set and tests a separation invariant that retrieval cannot compute. We chose equivalence-class reporting over forced top-1 selection because the motivation is ambiguity preservation, accepting the cost that some opportunities are returned unresolved and require additional retrieval. We chose a per-domain calibrated threshold tau_sep (95th percentile of a 512-pair null distribution) over a fixed 0.15 or a learned gate because a learned gate on LLM scores would collapse onto the uncalibrated-confidence anti-pattern, accepting the cost that the null calibration set must be constructed per domain. We chose minimal sufficient span subsets (size 2-4) over single-span argmax because distributed span interactions are the admitted failure mode of single-span deletion, accepting the cost of a greedy search over span groups.

**Why it measures what we claim.** The pairwise separation statistic s_ij measures target identifiability because, under the assumption that a literature-grounded evidence span whose deletion changes the relative support of two targets is a necessary witness for distinguishing them, s_ij > 0 is equivalent to the two targets being distinguishable by the assembled evidence; this assumption fails when the LLM scorer f_theta is insensitive to span deletion (flat support profiles), in which case s_ij reflects scorer insensitivity rather than genuine target ambiguity — which is why block 3a measures the deletion-sensitivity floor and block 5 reports a continuous I(o) with CI instead of a hard gate. The equivalence-class graph G measures ambiguity because, under the assumption that non-separation is transitive over the evidence set (i.e., if i~j and j~k then i~k under the same E_o), connected components equal the set of targets the evidence cannot distinguish; this assumption fails when separation is non-transitive due to context-dependent span effects, in which case components over-merge and the reported class is larger than the true ambiguity set — which is why the experiment checks connected components against pairwise separation on held-out triples. The witness set W measures evidential grounding because, under the assumption that the minimal sufficient subset S_ij is the span group actually used by f_theta, W names the evidence responsible for separation; this assumption fails when f_theta uses distributed span interactions, in which case W reflects a single-span proxy rather than the true separating evidence — which is why block 3c searches span groups of size 2-4 and flags pairs that no group separates.

## Contribution

(1) IG-TSN, an identifiability-gated target-selection layer that represents the latent scientific target as a structured variable and enforces a counterfactual evidence-separation invariant before a candidate opportunity is treated as uniquely determined. (2) A design principle for evidence-informed discovery pipelines: ambiguity-preserving equivalence-class reporting with minimal separating-evidence queries replaces deterministic top-1 ranking. (3) An identifiability audit protocol over the AI Science Navigator question-record setting, reporting per-field separation rates and unresolved equivalence classes.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | AI Science Navigator opportunity records (24,349 question records, 24 fields) | Real target-selection records with literature evidence. |
| Dataset | Gravity-Bench-v1 task records | Second evidence-informed discovery pipeline for prevalence check. |
| Dataset | ScienceAgentBench task records (102 tasks, 44 publications) | Third pipeline; tests non-identifiable pair prevalence. |
| Primary metric | Ambiguity-conditional target-identification accuracy | Measures correct gating and class recovery. |
| Secondary metric | Separation-test FPR/FNR on synthetic known-witness pairs | Calibrates the deletion probe against ground truth. |
| Secondary metric | Transitivity check: component vs pairwise agreement on held-out triples | Tests the equivalence-class graph assumption. |
| Baseline | Evidence-assembled ranking | Tests whether evidence alone resolves targets. |
| Baseline | LLM top-1 target selection | Tests value of ambiguity-preserving identification. |
| Baseline | Self-consistency confidence gate | Tests whether confidence detects non-identifiability. |
| Ablation-of-ours | IG-TSN without deletion test | Isolates the separation test's contribution. |
| Ablation-of-ours | IG-TSN with fixed tau_sep=0.15 (no null calibration) | Isolates the calibration step's contribution. |
| Ablation-of-ours | IG-TSN with single-span argmax only (no span-group search) | Isolates the distributed-interaction probe. |

**Ground-truth labeling protocol.** Two annotators per ambiguous case, adjudication by a third; target ~200 cases across the three datasets; pilot on 50 cases to estimate annotation cost and inter-annotator agreement (report Cohen's kappa) before scaling. Synthetic known-witness pairs: 512 pairs constructed so that exactly one span is the unique witness, used to measure separation-test FPR/FNR.

### Why this setup validates the claim

The central claim is that a target is identifiable only when literature-grounded evidence separates it from competing targets, and that reporting equivalence classes is better than forcing a top-1 answer. The AI Science Navigator records provide real opportunity–evidence–target triples where this distinction matters; Gravity-Bench-v1 and ScienceAgentBench task records test whether non-identifiable target pairs are a cross-pipeline phenomenon rather than a single-dataset artifact. Evidence-assembled ranking tests whether stronger evidence assembly alone resolves ambiguity; LLM top-1 selection tests the forced-choice failure; self-consistency confidence tests whether model confidence is a valid substitute for an evidence-based separation test. The deletion ablation removes the counterfactual deletion test while keeping the same representation and scoring, isolating whether separation itself drives the predicted gains; the fixed-threshold ablation isolates the null calibration; the single-span ablation isolates the span-group search. Ambiguity-conditional target-identification accuracy is the right metric because it rewards returning a correct singleton only when the evidence truly separates it and rewards returning the correct equivalence class when it does not, so a method cannot win by always guessing or always abstaining. The FPR/FNR and transitivity checks directly test the two assumptions stated in the method's 'Why it measures what we claim' paragraph.

### Expected outcome and causal chain

**vs. Evidence-assembled ranking** — On a case where two targets share the same literature evidence and differ only in required condition or validation regime, the baseline produces a confident top-1 target because its mechanism scores candidates but never intervenes on the evidence set. Our method instead deletes each evidence span and finds that no deletion changes the relative support of the two targets, so it returns an equivalence class with a required-evidence query. We expect a noticeable accuracy gap on the ambiguous subset but parity on clearly separated targets.

**vs. LLM top-1 target selection** — On a case where the opportunity record is underspecified and the model's prior favors one target, the baseline produces a forced top-1 answer because it has no explicit non-identifiability output. Our method instead tests pairwise separation under span deletion and gates selection on singleton components, returning the class when separation fails. We expect the baseline to be wrong on most ambiguous cases while our method recovers the correct class, with the gain concentrated where competing targets share evidence.

**vs. Self-consistency confidence gate** — On a case where the scorer is confidently wrong because two targets share the same evidence, the baseline produces a high-confidence top-1 answer because confidence reflects model agreement, not evidence separation. Our method instead computes delta_ij(e) from counterfactual deletions and reports ambiguity when the maximum deletion effect is below the calibrated threshold. We expect confidence gating to fail on shared-evidence cases while IG-TSN flags them, producing a clear gap on the ambiguous subset and parity on unambiguous ones.

### What would falsify this idea

If IG-TSN's gain over the baselines is uniform across clearly separated and shared-evidence subsets rather than concentrated on the ambiguous subset, or if the deletion ablation performs as well as the full method, then the central claim that counterfactual evidence separation is what enables identifiability-gated target selection is wrong. Additionally, if the separation-test FPR/FNR on synthetic known-witness pairs is high or the transitivity check shows components systematically over-merge, the stated assumptions of the separation statistic and equivalence-class graph are falsified.

## References

1. Finding scientific opportunities for artificial intelligence
