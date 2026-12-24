# Adversarially Audited Co-Evolving Validation for Recursive Medical Agent Tool Improvement

## Motivation

Across medical agent tool-improvement work, the correctness signal that decides whether an edit is kept is treated as a fixed, exogenous oracle, so optimization pressure is never checked against the soundness of the oracle itself. In med-e1, a step proposer edits clinical plugins and periodic validation tasks decide keep/rollback, but the abstract gives no mechanism that bounds whether those validation tasks remain faithful as the proposer adapts; the same structural gap appears in AgentMD, where curated RiskCalcs are validated once and then used as a fixed inference-time signal, and in the Darwin Gödel Machine, where self-modifications are accepted by an external evaluator whose behavior under self-modification pressure is not audited. The root cause is structural: a static validation set is a finite sample from a task distribution, and any proposer that repeatedly optimizes against it can fit the sample rather than the clinical task, so the gate silently degrades from measuring clinical correctness to measuring agreement with a memorized validation set.

## Key Insight

A keep/rollback gate is sound only if its acceptance region is invariant under a hidden, rotating validation distribution that the proposer never observes, so the gate must be a coupled pair of an observable original set and an unobservable held-out set whose disagreement is itself tracked as an overfitting diagnostic rather than a fixed score.

## Method

**What it is.** We introduce **AEGIS** (Adversarially Audited Gate for Iterative Self-improvement), a co-evolving acceptance oracle for med-e1-style recursive medical agent tool evolution. AEGIS takes as input the current plugin library, a step proposer's candidate edit, an observable original validation set V_orig, an adversarial validation set V_adv produced by a red-team proposer, and a hidden rotating split V_hidden that the step proposer never reads; it outputs a keep/rollback decision plus a validator-soundness report (overfitting diagnostics) that feeds back into the red-team proposer and the hidden-split rotation schedule.

**Load-bearing assumption (stated explicitly).** AEGIS assumes that every variant admitted to V_adv is *label-invariant*: the correct clinical answer for the perturbed input is identical to the correct answer for the original input. This is not assumed by construction — in clinical risk prediction the label is a deterministic function of the input features, so injecting a comorbidity or reordering history can legitimately change the correct answer. AEGIS therefore does not certify invariance by fiat; it requires a per-variant label-invariance certificate (step 1b) and computes delta_adv and pert_sens only over certified-invariant variants. The rate of non-invariant perturbations is reported separately as a red-team quality metric, not folded into the gate.

**How it works.**

```pseudocode
# AEGIS acceptance loop, run once per med-e1 step-proposer iteration
# Hyperparameters inline: K_adv=4 perturbations/edit, T_gap=0.05, T_pert=0.03,
# R_rot=3 accepted edits, N_hidden=200 tasks, alpha_adv=0.5,
# T_inv=1.0 (exact-match invariance certificate), N_perm=1000 (permutation test)

INPUT: library L_t, candidate edit e_t (from step proposer),
       V_orig (observable, fixed), V_adv (red-team generated),
       V_hidden (unobservable to step proposer, rotated every R_rot accepts)

1. RED-TEAM PROPOSE (adversarial proposer, separate role):
   For each task v in V_orig, generate K_adv=4 perturbed variants:
     - paraphrase (clinical wording rewrite, same ground truth)
     - distractor injection (irrelevant lab values / comorbidities)
     - held-out-style re-instantiation (new patient demographics, same skill)
     - negation/ordering perturbation (reordered history, same diagnosis)

1b. LABEL-INVARIANCE CERTIFICATE (per variant, before admission to V_adv):
   For each variant v' of task v:
     y_orig <- source_grounded_checker(v)      # reference answer from original input
     y_pert <- source_grounded_checker(v')     # reference answer re-derived from perturbed input
     if y_pert == y_orig:  admit v' to V_adv_certified
     else:                 admit v' to V_adv_noninvariant (logged, NOT scored in gate)
   # checker = the same human-supplied reference sources med-e1 uses;
   # a variant whose re-derived answer differs is dropped from the gate and
   # counted in the red-team quality metric noninv_rate = |V_adv_noninvariant| / |V_adv|
   V_adv <- V_adv_certified

2. SCORE candidate edit e_t on all three sets:
   s_orig  <- eval(L_t + e_t, V_orig)
   s_adv   <- eval(L_t + e_t, V_adv)          # certified-invariant variants only
   s_hidden<- eval(L_t + e_t, V_hidden)       # step proposer never sees this
   s_base_orig, s_base_adv, s_base_hidden <- eval(L_t, same sets)

3. GATE (conjunctive, both original and adversarial/held-out must pass):
   delta_orig   <- s_orig  - s_base_orig
   delta_adv    <- s_adv   - s_base_adv       # paired over certified-invariant variants
   delta_hidden <- s_hidden- s_base_hidden
   keep <- (delta_orig >= 0) AND (delta_adv >= 0) AND (delta_hidden >= -T_gap)
   # note: hidden split is only a floor, not a target, to avoid
   #       turning the hidden split into a second observable oracle

4. SOUNDNESS AUDIT (diagnostics, logged every iteration):
   gap       <- delta_orig - delta_hidden          # validation-vs-held-out gap
   pert_sens <- mean over v in V_orig of |score(v) - score(perturb(v))|
                computed only over certified-invariant perturb(v)
   noninv_rate <- |V_adv_noninvariant| / |V_adv|   # red-team quality metric
   if gap > T_gap  -> flag proposer-overfitting on V_orig
   if pert_sens > T_pert -> flag brittle skill (perturbation sensitivity)
   # permutation test on the gap: N_perm=1000 specialty-stratified
   # re-splits of V_orig union V_hidden; report p-value of observed gap

5. ROTATE HIDDEN SPLIT:
   if accepted_count mod R_rot == 0:
       V_hidden <- resample N_hidden=200 tasks from the same specialty-stratified
                   pool, disjoint from V_orig and V_adv, never shown to
                   step proposer; log rotation event

6. FEEDBACK:
   if keep: commit L_t + e_t; append (gap, pert_sens, noninv_rate, delta_*) to audit log
   else:    rollback; pass the failing set (orig/adv/hidden) and diagnostics
            to the step proposer as a structured rejection reason
   red-team proposer updates its perturbation mix using the audit log
   (increase weight on perturbation types that produced high gap and
    low noninv_rate; drop perturbation types whose noninv_rate exceeds 0.2)

OUTPUT: keep/rollback decision, soundness report, updated V_adv, rotated V_hidden
```

**Why this design.** We chose a conjunctive gate over a weighted average of original and adversarial scores because a weighted average lets a large gain on the original set mask a regression on perturbed clinical instances, which is exactly the failure mode the gate exists to catch; the cost is that AEGIS rejects some edits that would have improved overall benchmark accuracy but were brittle to paraphrase. We chose a hidden split that acts only as a floor (`delta_hidden >= -T_gap`) rather than as a target the proposer is scored on, because making the hidden split a target would turn it into a second observable oracle and recreate the same overfitting problem one level up; the cost is weaker statistical power per edit, mitigated by rotation every R_rot accepts. We chose a separate red-team proposer role with its own perturbation mix rather than reusing the step proposer to generate adversarial cases, because the step proposer is the party being audited and self-generated perturbations would be biased toward the edits it already prefers; the cost is doubled inference and role isolation overhead, which med-e1's existing role-isolation design already supports. We chose to feed structured rejection reasons back to the step proposer rather than a scalar score, because the proposer needs to know which validation set failed to make a targeted edit; the cost is that rejection reasons can leak information about V_adv, so V_adv is regenerated per iteration and never persisted across proposer steps. We chose a per-variant label-invariance certificate rather than a blanket 'perturbations preserve ground truth' premise because in clinical risk prediction the label is a deterministic function of the input features, so a distractor comorbidity can legitimately change the correct answer; the cost is one extra source-grounded checker call per variant, and the benefit is that delta_adv and pert_sens measure skill brittleness rather than perturbation-induced label shift. This is not a variant of the Darwin Gödel Machine's external evaluator or of AgentMD's one-time RiskCalcs validation: those treat the acceptance signal as fixed, whereas AEGIS makes the acceptance signal itself an audited, co-evolving object whose disagreement with a hidden split is the primary diagnostic.

**Why it measures what we claim.** The validation-vs-held-out gap `delta_orig - delta_hidden` measures proposer overfitting to the observable validation set because, under the assumption that V_hidden is an i.i.d. draw from the same specialty-stratified clinical task distribution as V_orig and is never observed by the proposer, any systematic excess of delta_orig over delta_hidden can only come from the proposer exploiting V_orig-specific regularities; this assumption fails when V_hidden is drawn from a different specialty mix or when the rotation pool overlaps V_orig, in which case the gap reflects distribution shift rather than overfitting — which is why we report a permutation test over N_perm=1000 specialty-stratified re-splits and a distribution-shift control experiment. The perturbation sensitivity `pert_sens` measures clinical robustness of the edited skill because, under the assumption that the four perturbation types preserve ground-truth label while changing surface clinical presentation — an assumption we do not take on faith but certify per variant via the source-grounded checker re-deriving the reference answer from the perturbed input — a skill that is sensitive to certified-invariant perturbations is relying on spurious surface features; this assumption fails when a perturbation accidentally changes the correct clinical answer (e.g., a distractor comorbidity that genuinely alters the risk score), in which case the variant is excluded from V_adv and counted in noninv_rate, so pert_sens reflects label noise rather than brittleness only if the checker itself is wrong. The conjunctive keep decision measures whether an edit improves clinical task performance under both original and adversarially perturbed conditions because, under the assumption that the source-grounded ground-truth checker is accurate, passing both sets means the edit is not merely fitting the original validation sample; this assumption fails when the checker itself inherits errors from the human-supplied sources, in which case the gate reflects source fidelity rather than clinical correctness. The hidden-split floor `delta_hidden >= -T_gap` measures whether an edit is at least non-harmful on unseen clinical instances because, under the assumption that V_hidden is disjoint from all proposer-visible data, a large negative delta indicates genuine generalization failure; this assumption fails when the rotation pool is small enough that repeated rotations leak coverage, in which case the floor reflects memorized coverage rather than generalization.

## Contribution

(1) AEGIS, a co-evolving acceptance oracle for recursive medical agent tool improvement that couples an observable original validation set, a red-team-generated adversarial set, and a rotating hidden split into a conjunctive keep/rollback gate with logged overfitting diagnostics. (2) A design principle for validator soundness under optimization pressure: the hidden split must be a floor rather than a target, and the red-team proposer must be role-isolated from the step proposer, to prevent the audit mechanism from becoming a second oracle. (3) A structured rejection-reason interface and hidden-split rotation schedule that lets a med-e1-style step proposer make targeted edits while bounding information leakage about the adversarial and hidden sets.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | MedXpertQA + HealthBench Professional | Expert-level and professional medical reasoning targets |
| Primary metric | Perturbation-robust accuracy gap | Directly detects overfitting versus genuine generalization |
| Baseline | med-e1 recursive self-improvement | Tests whether AEGIS gate improves on ungated evolution |
| Baseline | GEPA reflective prompt evolution | Tests whether co-evolving oracle beats reflection-only updates |
| Baseline | Fixed-validator tool-use agent | Tests whether static acceptance signal is insufficient |
| Baseline | med-e1 with matched inference budget | Isolates gate mechanism from compute confound |
| Ablation-of-ours | AEGIS without hidden-split floor | Isolates the hidden-split generalization safeguard |
| Ablation-of-ours | AEGIS without label-invariance certificate | Isolates the per-variant invariance check |
| Calibration | Injected specialty-mix shift (V_orig vs V_hidden) | Separates overfitting signal from distribution shift |

### Why this setup validates the claim

MedXpertQA and HealthBench Professional supply the expert-level clinical reasoning distribution where tool-use edits are most likely to overfit observable validation sets, so measuring perturbation-robust accuracy there directly tests the central claim that a co-evolving acceptance oracle preserves generalization. The med-e1 baseline tests the sub-claim that ungated recursive self-improvement drifts toward validation-specific regularities; the compute-matched med-e1 baseline gives the same inference budget as AEGIS so any advantage is attributable to the gate rather than to extra red-team calls; GEPA tests whether reflective prompt evolution alone can substitute for an adversarial audit; the fixed-validator baseline tests whether a static acceptance signal is insufficient when the proposer adapts to it. The ablation removing the hidden-split floor isolates the unobservable generalization check, and the ablation removing the label-invariance certificate isolates the per-variant invariance check, so neither is confounded with the other. The perturbation-robust accuracy gap is the right primary metric because it is the exact quantity the method claims to control: a gate that works should shrink the gap between original and perturbed performance while preserving or improving expert-level accuracy, whereas a gate that merely inflates benchmark score would leave or widen that gap. The injected specialty-mix shift calibration directly tests the stated assumption that the gap reflects overfitting rather than distribution shift: under a deliberately mismatched specialty mix between V_orig and V_hidden, the gap should move even when no proposer overfitting occurs, and the permutation test over N_perm=1000 specialty-stratified re-splits reports whether the observed gap exceeds what shift alone predicts.

### Expected outcome and causal chain

**vs. med-e1 recursive self-improvement** — On a case where the step proposer repeatedly edits a risk-stratification plugin to match quirks of the observable validation set, the baseline produces high original-set accuracy but drops sharply on paraphrased or re-instantiated clinical presentations because its acceptance signal is fixed and never audits the proposer's fit to V_orig. Our method instead scores each candidate on V_adv and a hidden split before committing, because AEGIS's conjunctive gate rejects edits whose gain is validation-specific, so we expect a noticeable gap between original and perturbed accuracy for the baseline but a substantially compressed gap for AEGIS, with parity on unperturbed expert items.

**vs. GEPA reflective prompt evolution** — On a case where reflection rewrites a tool-selection prompt to exploit frequent answer patterns in the observable validation set, the baseline produces confident but brittle tool choices that fail under distractor injection and negation/ordering perturbations because reflection has no adversarial or held-out signal to penalize surface-feature reliance. Our method instead feeds structured rejection reasons and a perturbation-sensitivity diagnostic back into the proposer, because AEGIS audits both perturbation robustness and hidden-split generalization, so we expect GEPA to show larger degradation on distractor and ordering subsets while AEGIS retains most of its original-set accuracy there.

**vs. fixed-validator tool-use agent** — On a case where the agent's tool library is accepted once against a static validation set and then reused across new patient demographics, the baseline produces stale, overfit tool behavior because its acceptance oracle cannot co-evolve with the proposer and never rotates held-out coverage. Our method instead regenerates V_adv each iteration and rotates V_hidden every few accepts, because AEGIS treats the acceptance signal as an audited, co-evolving object, so we expect the fixed-validator baseline's accuracy to decay across successive evolution rounds while AEGIS maintains stable or improving perturbation-robust accuracy.

**vs. med-e1 with matched inference budget** — On the same evolution rounds, the compute-matched baseline receives the same number of inference calls as AEGIS (red-team generation plus three-set scoring) but spends them on additional step-proposer iterations rather than on adversarial auditing. Because the matched baseline still has no hidden split and no label-invariance certificate, we expect it to match AEGIS on unperturbed accuracy but to show a larger perturbation-robust gap, isolating the gate mechanism from the compute confound.

**Ablation: AEGIS without hidden-split floor** — Removing the `delta_hidden >= -T_gap` condition should leave the perturbation-robust gap on V_adv similar but increase the validation-vs-held-out gap `delta_orig - delta_hidden`, because the proposer can now fit V_orig without any unseen-instance check; we expect this ablation to show a measurable increase in the gap relative to full AEGIS.

**Ablation: AEGIS without label-invariance certificate** — Removing the per-variant certificate should admit non-invariant perturbations into V_adv, raising the noninv_rate and causing the conjunctive gate to reject correct edits; we expect this ablation to show lower accepted-edit quality and a gap confounded with red-team label corruption, confirming that the certificate is what makes delta_adv and pert_sens measure brittleness rather than label shift.

**Calibration: injected specialty-mix shift** — Under a deliberately mismatched specialty mix between V_orig and V_hidden, the gap should increase even with no proposer overfitting; the permutation test over N_perm=1000 specialty-stratified re-splits should report a non-significant p-value for the observed gap under matched mixes and a significant one under mismatched mixes, separating overfitting signal from shift signal.

### What would falsify this idea

If AEGIS's gain over med-e1 is uniform across perturbation types and specialties rather than concentrated on the paraphrase, distractor, and ordering subsets where the predicted overfitting failure mode occurs, or if removing the hidden-split floor produces no measurable increase in the validation-vs-held-out gap, or if the label-invariance certificate does not reduce the noninv_rate relative to an uncertified V_adv, then the central claim that the co-evolving oracle specifically controls proposer overfitting is wrong.

## References

1. med-e1: Towards Building Action Infrastructure for Medical Agents by Recursive Self-Improvement
2. GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning
3. MedXpertQA: Benchmarking Expert-Level Medical Reasoning and Understanding
4. TxAgent: An AI Agent for Therapeutic Reasoning Across a Universe of Tools
5. Darwin Godel Machine: Open-Ended Evolution of Self-Improving Agents
6. AgentMD: Empowering Language Agents for Risk Prediction with Large-Scale Clinical Tool Learning
7. Alita: Generalist Agent Enabling Scalable Agentic Reasoning with Minimal Predefinition and Maximal Self-Evolution
8. CRAFT: Customizing LLMs by Creating and Retrieving from Specialized Toolsets
