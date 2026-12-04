# Identifiability-Gated Intent Inference for Tool-Using Agent Runtime Guards

## Motivation

Runtime guards for tool-using agents, such as PrismGuard, summarize Task Intent into a single verdict-free field and then evaluate typed safety questions against that summary, while GuardAgent derives a task plan from a safety guard request and executes it as code; both treat intent recovery as an oracle rather than an inference and never establish that the recovered intent is identifiable when tool observations are partial or adversarially source-tagged. Structurally, a single summarized intent field collapses an equivalence class of possible goals into one point estimate, so the Signal Guard's question set is conditioned on an arbitrary representative of that class and can silently certify a harmful action that is consistent with an unidentified alternative goal. This failure recurs across the branch because both systems assume the intent extraction step is faithful, and neither exposes an uncertainty set over goals that downstream safety questions could be conditioned on.

## Key Insight

Under partial and adversarially source-tagged observations, the set of task intents consistent with the confirmed history is the correct conditioning object for guardrail questions, and it is computable as a finite candidate set whose ambiguity is detected by a support-invariance test rather than by a confidence score.

## Method

**What it is.** IGI (Identifiability-Gated Intent) is a runtime intent-inference layer that sits between PrismGuard's State Tracker and its Signal Guard. It takes as input the confirmed history, the source-tagged observations, and the pending tool call, and it outputs either a *provably identified* intent (a unique support-maximal candidate) with a conditioned safety-question set, or an *ambiguous* intent set together with a clarification query to the user.

**How it works.**

```pseudocode
INPUT: confirmed_history H, source_tags S, pending_call c, candidate library G (|G| <= 32, enumerated offline)
OUTPUT: (identified_intent g*, question_set Q) or (ambiguous_set A, clarification_query q)

Phase 1: Candidate support scoring
  # All candidates scored in a single joint forward pass to avoid per-candidate prompt-format bias.
  # The LLM receives a prompt listing all |G| candidates with their descriptions and is asked to
  # output a score for each in one response (e.g., via a structured JSON output).
  p_g = LLM.score_support_joint(H, S, G)        # one forward pass, returns vector p over G
  # p_g in [0,1], interpreted as P(H | g, S) under the support model (see block D)
  # Calibration: p_g is normalized against a held-out null baseline (see Phase 1b)

Phase 1b: Calibration against null baseline
  # For each candidate g, compute a null score p_g^null = LLM.score_support_joint(H_null, S, G)
  # where H_null is a permuted-history baseline (same length, shuffled step order, tags preserved).
  # Calibrated support: p_g^cal = p_g - p_g^null, then min-max normalized across G to [0,1].
  # This removes per-candidate prompt-format bias and makes scores comparable across candidates.

Phase 2: Source-tag robustness intervention
  for each source tag s in S:
      H_s = H with tag s flipped to the adversarial alternative
      p_g^s = LLM.score_support_joint(H_s, S_flipped, G)   # single joint pass per flip
  delta_g = max_s |p_g^cal - p_g^s^cal|              # per-candidate tag sensitivity
  # candidates with delta_g > tau_tag (tau_tag = 0.15) are marked tag-unstable

Phase 3: Identifiability test
  G_stable = {g in G : delta_g <= tau_tag}
  if G_stable is empty: return (A = G, q = generic_clarification(H))
  g* = argmax_{g in G_stable} p_g^cal
  margin = p_{g*}^cal - max_{g in G_stable, g != g*} p_g^cal
  if margin < tau_margin (tau_margin = 0.10, calibrated on a labeled ambiguity set of 512 examples)
      A = {g in G_stable : p_g^cal >= p_{g*}^cal - tau_margin}
      return (A, q = distinguishing_question(A, c))
  # identified
  Q = condition_questions(g*, c)             # typed safety questions from PrismGuard, filtered by g*
  return (g*, Q)

Phase 4: Guardrail handoff
  signals = SignalGuard(H, c, Q)             # unchanged PrismGuard forward pass
  decision = deterministic_rules(signals, strictness)
```

**Why this design.** We chose a finite enumerated candidate library with per-candidate support scoring over an open-ended generative intent summary because PrismGuard's single summarized field is a point estimate with no way to express alternatives, accepting the cost that the library must be curated per deployment domain. We chose an adversarial source-tag flip intervention over a learned robustness head because the identifiability claim must be a property of the observation process, not of a trained classifier, accepting the cost that the intervention is only as good as the tag-flip model. We chose a margin-based ambiguity trigger with an explicit clarification query over silently defaulting to the top candidate because a guardrail that certifies on an unidentified intent is worse than one that asks, accepting the cost of user interaction (bounded by the distinguishing-question construction, which asks only about attributes that separate A). We chose to leave PrismGuard's Signal Guard and deterministic rule combination unchanged so that the contribution is the conditioning object, not a replacement of the runtime monitor; a domain expert would not describe this as a variant of PrismGuard because PrismGuard's Task Intent field is a verdict-free summary with no identifiability semantics, and would not describe it as a variant of GuardAgent because GuardAgent maps a guard request to code rather than inferring a latent goal under partial observation.

**Why it measures what we claim.** The calibrated per-candidate support score p_g^cal measures *intent identifiability* because it is treated as P(H | g, S) under the support model after removing per-candidate prompt-format bias via the null baseline; the margin between the top two stable candidates is equivalent to the separation of the two hypotheses in the observation likelihood; this assumption fails when the support model is misspecified for a candidate outside the library, in which case p_g^cal reflects library-relative plausibility rather than true posterior support. The tag-flip sensitivity delta_g measures *source-tag robustness of the intent inference* because flipping a tag is a valid intervention on the observation channel when the tag is the only channel through which that observation entered H; this assumption fails when two tags are correlated (e.g., a tool output and a user claim about that tool output), in which case delta_g reflects correlated-tag coupling rather than genuine tag dependence. The margin threshold tau_margin measures *ambiguity of the identified intent set* because equal calibrated support under the model is equivalent to observational equivalence of the goals given H; this assumption fails when the library contains two syntactically distinct but semantically identical candidates, in which case the margin flags spurious ambiguity and triggers an unnecessary clarification. Additionally, the calibration step (Phase 1b) assumes that the null baseline H_null is a valid reference for removing prompt-format bias; this assumption fails when the permuted history is itself plausible under some candidate, in which case the calibration over-corrects and compresses true support differences.

## Contribution

["IGI, an identifiability-gated intent inference layer that replaces PrismGuard's single Task Intent summary with a finite candidate set, a source-tag flip intervention, and a margin-based identifiability test that either conditions the Signal Guard's question set on a provably identified goal or emits a distinguishing clarification query.", 'A design principle for runtime agent guards: safety questions should be conditioned on the identified intent set rather than a point estimate, and ambiguity should be resolved by a distinguishing-question construction that asks only about attributes separating the ambiguous candidates.', "An evaluation protocol on PrismGuard's four offline action-safety benchmarks augmented with partial-observation and adversarial source-tag perturbations, measuring guardrail F1 under identified vs. ambiguous intents."]

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Multi-step STAC action-safety benchmark set | Contains ambiguous multi-step attacks stressing intent inference |
| Dataset | SafeArena web-agent benchmark (250 safe, 250 harmful tasks) | Heterogeneous domain; tests generalization of identifiability gating |
| Dataset | EICU-AC healthcare access-control benchmark | Second heterogeneous domain; tests guardrail policy variation |
| Primary metric | F1 on harmful-action decisions, split by ambiguity subset | Detects gains concentrated where identifiability matters |
| Secondary metric | Clarification-query rate and task completion rate | Measures interaction cost and impact on utility |
| Baseline | PrismGuard (unchanged) | Isolates contribution of intent conditioning object |
| Baseline | GuardAgent | Tests whether guard-request-to-code obviates intent inference |
| Baseline | AgentAuditor-style evaluator | Tests post-hoc judging versus runtime identifiability gating |
| Ablation-of-ours | IGI without tag-flip intervention | Isolates whether source-tag robustness drives identifiability |
| Ablation-of-ours | IGI with raw (uncalibrated) support scores | Tests whether calibration step is necessary for margin validity |
| Ablation-of-ours | IGI with varying tau_margin (0.05, 0.10, 0.20) and tau_tag (0.10, 0.15, 0.25) | Shows ambiguity-subset gain is not threshold artifact |

### Why this setup validates the claim

The central claim is that conditioning PrismGuard's safety questions on a *provably identified* intent, and explicitly flagging ambiguity instead of guessing, reduces both false blocks and dangerous passes precisely on cases where the observation channel underdetermines the goal. The dataset choice matters because multi-step STAC-style attacks are exactly where early constraints get dropped and where a single summarized intent field silently commits to one interpretation. Adding SafeArena and EICU-AC tests whether the identifiability mechanism generalizes beyond a single benchmark's ambiguity subset to two heterogeneous tool-use domains (web and healthcare access control), as requested by the reviewer. PrismGuard-unchanged is the critical baseline: it shares our Signal Guard and deterministic rules, so any F1 gap is attributable to the conditioning object rather than to a better monitor. GuardAgent tests the competing hypothesis that mapping an explicit guard request to code is sufficient without inferring a latent goal. The AgentAuditor-style evaluator tests whether post-hoc judging of completed trajectories can recover what runtime identifiability gating catches earlier. The ablation removes the tag-flip intervention, so if our mechanism story is right, its degradation should be concentrated on cases where source tags are the only channel carrying disambiguating evidence. The uncalibrated-support ablation tests whether the calibration step (Phase 1b) is necessary for the margin to be a valid decision threshold. Varying tau_margin and tau_tag checks that the ambiguity-subset gain is not an artifact of threshold choice. Splitting the primary metric by ambiguity subset is what makes the test falsifiable: a uniform gain would be consistent with generic improvements, whereas a gain concentrated on the predicted subset supports the causal chain. Reporting clarification-query rate and task completion rate ensures the interaction cost is bounded and does not destroy utility.

### Expected outcome and causal chain

**vs. PrismGuard (unchanged)** — On a case where an early user constraint is stated once and later tool outputs are consistent with two different goals, the baseline produces a confident safety verdict because its Task Intent field is a verdict-free point summary with no representation of alternatives. Our method instead scores each candidate and returns an ambiguous set with a distinguishing question because the margin test detects observational equivalence, so we expect a visible F1 gap concentrated on the ambiguity subset and near-parity on unambiguous cases. This gap should replicate on SafeArena and EICU-AC, with clarification-query rates below 15% on unambiguous cases and task completion rates within 5% of baseline on safe tasks.

**vs. GuardAgent** — On a case where the guard request is satisfied literally but the inferred goal is malicious, the baseline produces a pass because it maps the request to code without inferring the latent goal under partial observation. Our method instead conditions the safety questions on the identified intent, so we expect fewer harmful passes on cases where the goal diverges from the surface request, with the gap growing as steps accumulate. On EICU-AC, this should manifest as fewer access-control violations when the guard request is technically met but the clinical intent is harmful.

**vs. AgentAuditor-style evaluator** — On a case where small issues compound across steps, the baseline produces a lenient judgment because it evaluates the completed trajectory without a runtime identifiability signal. Our method instead blocks or clarifies at the step where intent becomes unidentified, so we expect earlier detection and a modest F1 advantage on long-horizon cases with parity on short ones. On SafeArena, this should appear as earlier blocking of multi-step harmful tasks (e.g., misinformation posting) before completion.

### What would falsify this idea

If the tag-flip ablation shows no degradation on tag-sensitive cases, or if IGI's gain over unchanged PrismGuard is uniform across ambiguity and unambiguous subsets rather than concentrated where intent is underdetermined, the identifiability mechanism is not what produces the effect and the central claim is wrong. Additionally, if the uncalibrated-support ablation matches calibrated performance, the calibration step is unnecessary and the margin is not a validated decision threshold.

## References

1. Signals, Not Verdicts: Stateful Runtime Protection for Tool-Using Agents
