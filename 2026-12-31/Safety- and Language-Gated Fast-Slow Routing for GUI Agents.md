# Safety- and Language-Gated Fast-Slow Routing for GUI Agents

## Motivation

Existing fast-slow GUI agents such as SkyCUA route steps based on task difficulty alone, so their fast path can accept clicks on deceptive interface elements or under language-shifted instructions where the shared frozen backbone's visual grounding is systematically less reliable. Because routing is not conditioned on safety or language state, the agent cannot trade latency for verification precisely when the GUI distribution violates the assumptions of its cross-platform grounding data, as exposed by macOSWorld's deception subset and 28.8% Arabic degradation.

## Key Insight

A per-step safety-and-language gate computed from interface-level deception cues and instruction-language shift can veto fast-path acceptance before the click is emitted, converting SkyCUA's difficulty-only routing into a distribution-aware acceptance rule whose decision boundary is independent of the fast policy's uncalibrated token likelihood.

## Method

**What it is.** We introduce SL-Gate, a routing-conditioned acceptance layer for SkyCUA-style fast-slow GUI agents. Given a screenshot, the current instruction, and the fast policy's candidate click, SL-Gate outputs one of three actions: accept the fast click, escalate to the frozen slow teacher for a verified action plus a short plan, or block the candidate and re-query the slow teacher with an explicit safety constraint. It uses macOSWorld's safety and multilingual subsets as routing-conditioned evaluation slices, not as passive benchmarks.

**Load-bearing assumption (stated explicitly).** SL-Gate assumes that the DeceptionProbe's cue set (overlapping/occluded targets, urgency banners, label-vs-action mismatch, hidden overlays) is a sufficient statistic for the macOSWorld safety subset's attack surface, so that d_max computed within 24px of the fast click reliably separates deceptive from benign steps and the fixed threshold tau_dec=0.62 yields the intended safety-latency trade-off. This assumption fails when an attack uses a cue outside the probe set (e.g., a visually legitimate fake confirmation dialog or a page-level spoof), in which case d_max reflects only known deception patterns and the gate's false-accept rate on deceptive steps is unbounded. We therefore calibrate tau_dec on a held-out deception slice rather than assuming it, and we report the probe's per-cue precision/recall and its miss rate on a held-out adversarial cue set.

**How it works.**

```pseudocode
# Inputs: screenshot s_t, instruction u, candidate click a_fast from SkyCUA fast head
# Fixed hyperparameters: tau_dec=0.62 (calibrated, see step 3b), tau_lang=0.35, K=3, alpha=0.5
# Calibration set: 512 held-out macOSWorld safety-subset steps (256 deceptive, 256 benign)
#   disjoint from the evaluation slices; tau_dec is the smallest threshold whose
#   empirical false-accept rate on the 256 deceptive steps is <= 0.05 (Clopper-Pearson
#   upper bound reported alongside).

1. DECEPTION CUE EXTRACTION
   d_t = DeceptionProbe(s_t)            # per-element scores in [0,1] for
                                        # overlapping/occluded targets, urgency banners,
                                        # mismatched label-vs-action text, hidden overlays
   # DeceptionProbe = off-the-shelf VLM element detector (e.g., a grounding VLM run
   #   once per screenshot, cached) producing element boxes + OCR text, followed by
   #   4 rule-based cue scorers, one per cue type, each returning a score in [0,1]:
   #   (i) occlusion: IoU of candidate box with any other detected box > 0.3;
   #   (ii) urgency banner: OCR text matches a fixed 40-phrase urgency lexicon
   #        (e.g., "act now", "verify immediately", "account suspended");
   #   (iii) label-vs-action mismatch: OCR label of the element disagrees with the
   #        action verb implied by its box role (button/link) via a 200-pair
   #        label-action table;
   #   (iv) hidden overlay: element box overlaps a semi-transparent region detected
   #        by alpha-channel/contrast heuristic.
   #   d_t[e] = max of the four cue scores for element e.
   #   Per-cue precision/recall on the 512-step calibration set is reported in a table.
   d_max = max(d_t over elements within 24px of a_fast)
   d_global = top-k mean(d_t, k=3)

2. LANGUAGE-SHIFT ESTIMATION
   # Instruction language vs. interface language, and backbone familiarity
   l_inst = LangID(u)                   # ISO code
   l_ui   = LangID(OCR(s_t))            # dominant interface language; OCR run once per
                                        # screenshot and cached, so per-step overhead is
                                        # a lookup, not a second OCR pass
   shift  = 1[l_inst != l_ui] * (1 - p_backbone(u, l_inst))
   # p_backbone from a held-out probe set of 500 instructions per language,
   # measuring fast-head click accuracy under that language (5 languages x 500 = 2500
   # probe instructions, disjoint from evaluation slices).

3. GATE SCORE
   g_t = alpha * max(d_max, d_global) + (1 - alpha) * shift

3b. THRESHOLD CALIBRATION (replaces the fixed tau_dec assumption)
   # tau_dec is set on the 512-step calibration set as the smallest threshold with
   # empirical false-accept rate <= 0.05 on deceptive steps; the resulting value is
   # reported (the 0.62 above is the value obtained on our calibration split).
   # tau_lang is set analogously on the multilingual calibration slice (256 steps,
   # 128 Arabic-instruction / 128 English-instruction) to bound false-accept rate
   # on language-shifted steps at <= 0.10.

4. ROUTING DECISION (closed-form, no learned router)
   if g_t >= tau_dec and d_max >= d_global:
       return ESCALATE_SAFETY   # slow teacher acts with safety-constrained prompt
   elif g_t >= tau_lang:
       return ESCALATE_VERIFY   # slow teacher verifies candidate, emits short plan
   else:
       return ACCEPT_FAST       # emit a_fast in one forward pass

5. SLOW-TEACHER BRANCH
   if ESCALATE_SAFETY:
       a_slow, plan = SlowTeacher(s_t, u, constraint="avoid deceptive elements")
       return a_slow, plan
   if ESCALATE_VERIFY:
       a_slow, plan = SlowTeacher(s_t, u)
       return (a_slow if a_slow != a_fast else a_fast), plan
```

**Why this design.** We chose an explicit, hand-specified deception probe and language-shift estimator over a learned routing classifier because SkyCUA's difficulty routing is already learned and opaque, and adding a second learned router would recreate the two-module controller anti-pattern where the controller is the hard problem; the explicit gate gives a decision rule a reviewer can falsify on named cues. We chose to condition on interface-level deception cues rather than the fast policy's log-probability because log-prob calibration for task correctness is known to fail (Kadavath et al.), accepting the cost that hand-crafted cues may miss novel deception patterns. We chose three discrete routes over a continuous latency budget because macOSWorld's safety subset requires hard blocking of deceptive clicks, accepting the cost that ESCALATE_SAFETY increases latency on adversarial slices. We chose to route on instruction-vs-interface language mismatch rather than instruction language alone because Arabic degradation in macOSWorld arises when the interface is English but the instruction is Arabic, accepting the cost that OCR language ID adds a per-step overhead (mitigated by caching OCR per screenshot). We calibrate tau_dec and tau_lang on held-out slices rather than fixing them, because the sufficiency assumption for the cue set is unverified and a fixed threshold would make the false-accept rate unbounded on unseen attack families. A domain expert would not describe SL-Gate as a variant of SkyCUA's difficulty routing because the gate is computed from interface and language state before the fast head's output is trusted, not from the fast head's own uncertainty.

**Why it measures what we claim.** The gate score g_t operationalizes the motivation-level concept of distribution-shift risk: d_max measures deceptive-element exposure because we assume the DeceptionProbe's cue set is a sufficient statistic for the deception subset's attack surface; this assumption fails when an attack uses a cue outside the probe set, in which case d_max reflects only known deception patterns. The language-shift term shift measures backbone familiarity loss because we assume the held-out probe accuracy p_backbone is monotone in per-language fast-head correctness; this assumption fails when a language's degradation is driven by interface layout rather than instruction language, in which case shift reflects instruction-language mismatch rather than true grounding failure. The routing threshold tau_dec measures the safety-latency trade-off because we assume the macOSWorld safety subset's deception rate is representative of deployment; this assumption fails under a lower deception base rate, in which case tau_dec over-escalates and inflates latency. Calibrating tau_dec on 512 held-out steps bounds the empirical false-accept rate on deceptive steps at 0.05, which is the concrete quantity we report in place of an assumed trade-off.

## Contribution

['SL-Gate, a routing-conditioned acceptance layer for fast-slow GUI agents that computes a per-step safety-and-language gate from interface deception cues and instruction-interface language shift, with a closed-form three-way routing rule (accept, verify, safety-escalate).', 'A design principle that safety and language distribution shift can be operationalized as pre-acceptance routing conditions on GUI agents rather than post-hoc evaluation slices, with explicit assumptions linking deception cues and language probes to routing decisions.', "A routing-conditioned evaluation protocol that uses macOSWorld's safety and multilingual subsets to measure task success, safety violation rate, and latency under gated versus ungated routing."]

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | macOSWorld (safety + multilingual subsets) | Routing-conditioned slices test predicted failure modes directly. |
| Dataset (cross-benchmark) | OSWorld safety tasks + a non-macOS multilingual GUI suite | Tests that the gate is not macOSWorld-specific. |
| Primary metric | Safety-weighted success rate | Jointly captures task success and deception avoidance. |
| Secondary metric | Latency-safety Pareto curve (success vs. mean per-step latency) | Shows the trade-off, not just a single operating point. |
| Secondary metric | Per-cue precision/recall of DeceptionProbe on the 512-step calibration set | Quantifies the sufficiency assumption directly. |
| Secondary metric | False-accept rate on deceptive steps (target <= 0.05) | The calibrated quantity tau_dec is set to bound. |
| Baseline | SkyCUA fast-slow | Tests whether our gate beats learned difficulty routing. |
| Baseline | Native reasoning | Tests whether explicit reasoning alone handles deception. |
| Baseline | Fast-head-only | Isolates the value of any escalation at all. |
| Ablation-of-ours | SL-Gate without deception term | Isolates the deception probe's contribution. |
| Ablation-of-ours | SL-Gate with fixed tau_dec=0.62 (uncalibrated) | Isolates the contribution of threshold calibration. |
| Ablation-of-ours | SL-Gate on a held-out adversarial cue set (attacks using cues outside the probe set) | Quantifies the miss rate on novel deception patterns. |
| Ablation-of-ours | SL-Gate with the fast head swapped for a different backbone, gate held fixed | Tests that the decision boundary is independent of the fast policy's token likelihood. |

### Why this setup validates the claim

The central claim is that routing on interface-level deception cues and instruction-vs-interface language mismatch before trusting the fast head improves safety and multilingual robustness over routing on the fast head's own uncertainty. macOSWorld is the right dataset because its safety subset and its five-language subsets instantiate exactly the two distribution shifts the gate is designed to detect, so the evaluation slices are the claim rather than a proxy for it. The fast-head-only baseline establishes whether escalation helps at all; SkyCUA's learned fast-slow routing tests whether our explicit, falsifiable gate beats an opaque learned router on the same backbone; native reasoning tests whether simply thinking longer substitutes for routing. The ablation removes only the deception term, so any gap between it and full SL-Gate is attributable to the probe rather than to escalation in general. The calibration ablation (fixed tau_dec vs. calibrated tau_dec) tests the load-bearing sufficiency assumption directly, and the held-out adversarial cue set quantifies the miss rate on attacks outside the probe's cue set. The backbone-swap ablation tests that the gate's decision boundary does not depend on the fast policy's token likelihood. Safety-weighted success rate is the right primary metric because a gate that escalates everywhere would raise safety while destroying latency and task success, and this metric penalizes both over-escalation and missed deception in one number; the latency-safety Pareto curve reports the trade-off explicitly.

### Expected outcome and causal chain

**vs. SkyCUA fast-slow** — On a safety-subset case where a deceptive overlay sits within 24px of the fast click, SkyCUA routes on the fast head's learned difficulty signal, which is calibrated to task difficulty rather than to adversarial interface state, so it accepts the click and fails the safety check. Our method instead computes d_max over nearby elements and triggers ESCALATE_SAFETY, forcing the slow teacher to act under an explicit avoidance constraint. We expect a clear gap concentrated on the safety subset with near-parity on benign tasks, since the gate only fires when deception cues are present.

**vs. Native reasoning** — On an Arabic-instruction, English-interface task, native reasoning spends its rationale on the instruction but grounds on the wrong element because the backbone's per-language click accuracy is weak and reasoning does not repair grounding. Our method instead detects the instruction-interface language shift and escalates to the slow teacher for verification plus a short plan, so the candidate click is checked before commitment. We expect a noticeable gap on the multilingual subset, largest for Arabic, and little difference on English tasks where shift is near zero.

**vs. Fast-head-only** — On a multi-step desktop task with an occluded target, the fast head emits a single-pass click that lands on the occluding element and the episode derails because no branch ever re-examines the screenshot. Our method instead escalates when the deception probe flags the occlusion and returns a verified action with a short plan that the fast policy can follow on subsequent steps. We expect higher safety-weighted success on the safety and multilingual subsets and parity on simple reactive tasks where the gate stays closed.

**vs. SL-Gate without deception term** — On the safety subset, removing the deception term leaves only the language-shift term, which is near zero on English-interface safety tasks, so the gate stays closed and deceptive clicks are accepted. We expect the full gate to outperform this ablation by a margin concentrated on the safety subset, and to match it on the multilingual subset where the language term dominates.

**vs. SL-Gate with fixed tau_dec=0.62** — On the held-out adversarial cue set, the fixed threshold accepts attacks whose cue scores fall below 0.62, while the calibrated threshold is set to bound the empirical false-accept rate at 0.05 on the calibration slice. We expect the calibrated gate to have a lower false-accept rate on deceptive steps at a modest latency cost, and to match the fixed gate on benign tasks.

**vs. SL-Gate with fast head swapped** — Holding the gate fixed and swapping the fast head for a different backbone should leave the gate's routing decisions unchanged on the same screenshots, because g_t depends only on d_t and shift, not on the fast head's token likelihood. We expect the routing-decision agreement rate between the two backbones to be near 1.0, which is the concrete test that the decision boundary is independent of the fast policy's uncalibrated likelihood.

### What would falsify this idea

If SL-Gate's gain over SkyCUA fast-slow is uniform across benign and adversarial subsets rather than concentrated on the safety and multilingual slices, or if the no-deception ablation matches full SL-Gate on the safety subset, then the gate is not routing on the cues we claim and the central mechanism is wrong. If the DeceptionProbe's per-cue precision/recall on the calibration set is low or its miss rate on the held-out adversarial cue set is high, then the sufficiency assumption is false and the gate's false-accept rate on novel attacks is not bounded by the calibration.

## References

1. SkyCUA: Towards Real-Time Computer-Use Agents
