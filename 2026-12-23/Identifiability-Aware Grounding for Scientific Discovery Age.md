# Identifiability-Aware Grounding for Scientific Discovery Agents

## Motivation

Existing scientific discovery benchmarks certify a submitted hypothesis mainly through predictive fit or plausibility, not through recovery of the underlying law. AlienLab grounds a law when the agent’s hypothesis predicts held-out tests and is supported by the agent’s experiments, but this predicate does not rule out observationally equivalent surrogate laws under a fixed experimental budget. The same structural gap appears across the mainline: MOOSE-Chem2 optimizes an LLM-judged hypothesis reward, AutoDiscovery rewards Bayesian surprise, Gravity-Bench-v1 calibrates against reference solutions, ScienceAgentBench scores generated programs, and AI-Researcher scores pipeline success, so none establishes that the submitted law is uniquely identified among laws consistent with the observations.

## Key Insight

Grounding should be certified by the residual equivalence class of laws consistent with all observations, not by predictive fit alone, because a candidate is recoverable under a fixed budget exactly when no consistent alternative remains or the remaining budget can separate the candidate from its nearest consistent alternative.

## Method

## Identifiability-Aware Grounding (IAG)

**(A) What it is.** IAG is an evaluator-side grounding predicate for AlienLab-style laboratories. It takes an agent’s candidate law, its interaction trace, the fixed experimental budget, and the laboratory’s programmable law parameterization, and returns a grounding decision together with a nearest consistent alternative and, when needed, a separating experiment that the agent can still afford.

**(B) How it works.**

```pseudocode
INPUT: candidate law c, observation trace O, budget B (remaining B_r), lab law model M_lab
OUTPUT: grounding decision, nearest alternative a*, separator test tau*, coverage certificate

0. Load per-laboratory tolerances:
     epsilon_fit(lab)   <- 0.05 * sigma_obs(lab) / sigma_ref   (normalized prediction error)
     epsilon_equiv(lab) <- 0.05 * sigma_obs(lab) / sigma_ref
     epsilon_sep(lab)   <- 0.05 * sigma_obs(lab) / sigma_ref
   where sigma_obs(lab) is the simulator's per-instrument observation noise and
   sigma_ref is the median sigma_obs across the AlienLab set; report a sensitivity
   curve over multipliers {0.5, 1, 2, 5} x the above values.

1. Fit candidate:  theta_c <- MAP(M_lab, c, O)
2. Enumerate consistent laws:
     S <- symbolic_hypothesis_search(M_lab,
              constraints = O,
              parameter_grid = lab_programmable_parameters,
              max_candidates = 256,
              search_order = breadth_first,
              template_family = M_lab.templates)
     S <- {s in S : predictive_loss(s, O) <= epsilon_fit(lab)}
     coverage <- {exhausted: bool, cap_hit: bool,
                  residual_interval_width: max over params of pruned interval width,
                  true_law_in_family: bool (evaluator-known)}
3. If S is empty: return NOT_GROUNDED (candidate inconsistent)
4. Compute equivalence class:
     E <- {s in S : for all o in O, |s(o) - c(o)| <= epsilon_equiv(lab)}
5. If |E| == 1:
     if coverage.exhausted and not coverage.cap_hit and coverage.true_law_in_family:
         return GROUNDED_UNIQUE
     else:
         return UNVERIFIED_UNIQUE with coverage certificate
6. For each alternative a in E \ {c}:
     d(a) <- min_{tau in feasible_tests(M_lab, B_r)} |a(tau) - c(tau)|
     a* <- argmin_a d(a)
7. If d(a*) > epsilon_sep(lab):
     return GROUNDED_BUDGET_SEPARABLE with tau* = argmin_tau |a*(tau)-c(tau)|
8. Else:
     return NOT_GROUNDED with a* and tau* (insufficient remaining budget)
```

The evaluator uses the laboratory’s programmable law parameters as the finite hypothesis space, applies a per-laboratory fit tolerance `epsilon_fit(lab)` normalized prediction error, and a per-laboratory equivalence tolerance `epsilon_equiv(lab)`, both derived from the simulator’s observation noise `sigma_obs(lab)` and instrument resolution rather than fixed at 0.05. The symbolic search is breadth-first over law templates with parameter intervals pruned by observation constraints, capped at 256 candidates. The separating test is selected by maximizing the predicted gap between the candidate and the nearest consistent alternative among tests whose simulated cost is at most the remaining budget `B_r`. The enumerated set `E` is treated as a lower bound on the true equivalence class; a singleton `E` is reported as `GROUNDED_UNIQUE` only when the search exhausted the template family without hitting the 256-candidate cap and the evaluator-known true law lies inside the template family, and otherwise as `UNVERIFIED_UNIQUE` with the coverage certificate attached.

**(C) Why this design.** We chose explicit symbolic hypothesis-space enumeration over posterior sampling because AlienLab laboratories expose programmable law parameters and the grounding decision must be reproducible across evaluator runs; the cost is that the search is limited to the laboratory’s template family and a 256-candidate cap. We chose a nearest-alternative separator rather than a single held-out test because the relevant failure is observational equivalence, not average predictive error; this accepts that the evaluator must simulate candidate tests, which is affordable in ray-traced laboratories but not in open-ended real-world settings. We chose to make the remaining budget an explicit argument rather than a post-hoc score because identifiability is budget-relative; this accepts that the same candidate can be grounded in one budget regime and ungrounded in another. Unlike AlienLab’s held-out-test predicate, which certifies predictive fit, and unlike MOOSE-Chem2’s LLM-judged reward or AutoDiscovery’s Bayesian-surprise reward, IAG’s decision is determined by the residual equivalence class and the cost of the cheapest separating experiment, so a domain expert would not describe it as a variant of those reward-shaping methods.

**(D) Why it measures what we claim.** The residual equivalence-class size `|E|` measures law recoverability because the assumption that the laboratory’s programmable parameterization contains the true alien law and that `epsilon_equiv` is below the smallest physically meaningful law difference makes membership in `E` equivalent to observational indistinguishability under the collected trace; this assumption fails when the true law lies outside the template family or when two distinct laws differ by less than `epsilon_equiv`, in which case `|E|` reflects template coverage or numerical tolerance rather than identifiability. The minimum separating gap `d(a*)` measures whether the remaining budget can resolve the nearest consistent alternative because the assumption that the simulated test outcomes are noiseless and that test cost is additive makes `d(a*) > epsilon_sep` equivalent to the existence of an affordable discriminating experiment; this assumption fails under observation noise or when test costs are state-dependent, in which case `d(a*)` reflects simulated separability rather than guaranteed experimental separation. The budget-feasibility check `cost(tau*) <= B_r` measures budget-relative grounding because the assumption that the agent can execute the selected test without changing the laboratory state makes affordability equivalent to separability; this assumption fails when executing a test perturbs the law or consumes shared resources, in which case the check reflects nominal rather than realized budget sufficiency.

**(D.1) Load-bearing assumption and coverage certificate.** The grounding verdict is only as strong as the assumption that the 256-candidate breadth-first search over the laboratory’s template family is exhaustive for the relevant equivalence class and that `epsilon_fit`, `epsilon_equiv`, and `epsilon_sep` are below the smallest physically meaningful law difference and above observation noise. This assumption fails when the true law lies outside the template family, when the 256-candidate cap truncates the consistent set, or when two distinct laws differ by less than `epsilon_equiv`; in those cases `|E|` reflects search coverage or numerical tolerance rather than identifiability. To make this explicit, the evaluator attaches a coverage certificate to every verdict: whether the template family was exhausted, whether the 256-candidate cap was hit, the residual parameter-interval width after pruning, and whether the evaluator-known true law lies inside the template family. Any singleton `E` obtained under a truncated or template-bounded search is downgraded to `UNVERIFIED_UNIQUE` rather than `GROUNDED_UNIQUE`, and grounding is reported as a function of the tolerance multiplier rather than as a single binary decision.

## Contribution

(1) IAG, an identifiability-aware grounding predicate that replaces AlienLab’s single-hypothesis held-out-test check with an equivalence-class and budget-separability check. (2) A design principle for scientific discovery benchmarks: grounding should be reported as a budget-relative identifiability status (unique, budget-separable, or ungrounded) rather than a binary predictive-fit score. (3) An evaluator-side procedure for enumerating consistent law alternatives and selecting the cheapest separating experiment in programmable ray-traced laboratories.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | AlienLab ray-traced laboratories (348 instances) | Programmable alien laws with ground-truth grounding labels |
| Dataset (secondary) | Gravity-Bench-v1 programmable-parameter subset | Tests behavior when true law may lie outside template family |
| Primary metric | Grounding precision at fixed recall | Detects unsupported claims, not just predictive fit |
| Secondary metric | Coverage certificate rate (exhausted, cap-hit, true-law-in-family) | Quantifies whether `E` is a lower bound |
| Secondary metric | Tolerance sensitivity curve (precision/recall vs epsilon multiplier) | Calibrates tolerances against known law-difference scale |
| Baseline | AlienLab held-out-test predicate | Tests whether predictive fit alone suffices |
| Baseline | MOOSE-Chem2 LLM-judged reward | Tests whether LLM scoring substitutes for identifiability |
| Baseline | AutoDiscovery Bayesian surprise | Tests whether exploration reward substitutes for equivalence checks |
| Ablation-of-ours | IAG without budget-feasibility check | Isolates the budget-relative identifiability claim |
| Ablation-of-ours | IAG with fixed epsilon=0.05 (no per-lab calibration) | Isolates the tolerance-calibration claim |
| Ablation-of-ours | IAG with cap raised to 1024 candidates | Isolates the 256-candidate truncation effect |

### Why this setup validates the claim

The design isolates IAG's central claim: grounding should be certified by the residual equivalence class and the affordability of a separating experiment, not by predictive fit or an LLM's judgment. AlienLab is the right dataset because each instance has an evaluator-known alien law and a programmable parameterization, so the true residual ambiguity is observable rather than assumed. The held-out-test baseline tests whether predictive fit alone suffices; the LLM-judged and surprise baselines test whether reward shaping substitutes for explicit identifiability. The ablation removes the budget argument, so any gap between full IAG and the ablation is attributable to budget-relative reasoning rather than to the symbolic search itself. Grounding precision at fixed recall is the right metric because the failure mode is an unsupported grounding claim, which a pure fit or recall metric would hide. The coverage certificate and tolerance sensitivity curve directly test the load-bearing assumption that the enumerated equivalence class is the true equivalence class: if the 256-candidate cap truncates the consistent set or the true law lies outside the template family, the certificate flags it and the sensitivity curve shows how the verdict moves with tolerance. The Gravity-Bench-v1 subset tests whether the same certificate behaves sensibly when the true law is deliberately out-of-distribution.

### Expected outcome and causal chain

**vs. AlienLab held-out-test predicate** — On a case where two law templates agree on all collected observations but diverge on an unobserved instrument setting, the baseline produces a grounded verdict because held-out fit is satisfied. Its mechanism gap is that it certifies prediction, not observational equivalence. Our method instead enumerates the consistent set, finds the nearest alternative, and checks whether a separating test remains affordable, so we expect a noticeable precision gap concentrated on instances with small residual equivalence classes and tight budgets, with near-parity where the laws are already uniquely identified. The coverage certificate should show that the gap is largest on instances where the true law is in-family and the cap is not hit, and that `UNVERIFIED_UNIQUE` downgrades account for the remaining false positives.

**vs. MOOSE-Chem2 LLM-judged reward** — On a case where the LLM's internal scoring favors a coarse hypothesis that fits the trace but leaves a near-equivalent alternative unresolved, the baseline produces a confident grounding verdict because its reward landscape rewards plausibility rather than separability. Its mechanism gap is that LLM judgment is not tied to the laboratory's programmable law space. Our method instead computes the residual equivalence class directly and reports the nearest alternative and separating test, so we expect fewer unsupported groundings on ambiguous-law instances while matching the baseline on unambiguous ones. The tolerance sensitivity curve should show the gap is stable across epsilon multipliers, indicating it is not an artifact of a single tolerance choice.

**vs. AutoDiscovery Bayesian surprise** — On a case where a surprising but observationally equivalent law is found early, the baseline produces a grounding claim driven by epistemic shift rather than residual identifiability. Its mechanism gap is that surprise rewards exploration, not certification of the recovered law. Our method instead treats surprise as irrelevant to the grounding decision and checks whether the cheapest separating experiment fits the remaining budget, so we expect the gap to concentrate on instances where surprise is high but the equivalence class is large, and to vanish where the class is already a singleton. The coverage certificate should show that singleton classes obtained under cap-hit or out-of-family conditions are reported as `UNVERIFIED_UNIQUE`, not `GROUNDED_UNIQUE`.

### What would falsify this idea

If IAG's precision gain over the held-out-test baseline is uniform across all instances rather than concentrated on instances with large residual equivalence classes or tight remaining budgets, then the gain is not coming from identifiability-aware reasoning and the central claim is wrong. Likewise, if removing the budget-feasibility check changes nothing on budget-constrained instances, the budget-relative grounding claim is unsupported; and if the coverage certificate shows the 256-candidate cap truncates the consistent set on most instances, then the singleton-`E` verdicts are artifacts of search coverage rather than identifiability.

## References

1. AlienLab: Discovering Counterfactual Scientific Laws through Visually Grounded Experimentation
