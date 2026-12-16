# Counterfactual Identifiability Audits for Self-Evolving Curriculum Gates

## Motivation

Across self-evolving curricula, sparse outcome rewards are treated as sufficient evidence that a prompt exposes a genuine capability gap: Eva's creator-solver self-play and WebRL's outcome-supervised reward model both select tasks by observed reward, and Sage Evolve's strict data gates and experiment-tree memory inherit the same assumption before cross-round skill distillation. This fails structurally because a low or high reward can arise from reward-model artifacts (rubric gaming, length/style bias, stochasticity) rather than task difficulty, and with sparse binary outcomes the two are not separable from a single observed reward. The field therefore needs an identifiability layer that certifies a selected prompt as a real capability gap before it is allowed to steer training.

## Key Insight

A prompt's reward is identifiable as a capability gap only if it is causally sensitive to controlled prompt interventions and stable under reward-model perturbation, so a three-way counterfactual contrast (oracle-invariant paraphrase, capability-matched distractor, and reward-model resampling) yields a signed identifiability margin whose sign, not the raw reward, decides whether the prompt enters skill distillation.

## Method

**What it is.** We introduce **CIDA** (Counterfactual Identifiability Audit), a gate layer inserted between Sage Evolve's experiment-tree memory / strict data gates and cross-round skill distillation. CIDA takes each candidate prompt selected by the curriculum loop and outputs a certification decision (CERTIFY / REJECT / DOWNWEIGHT) together with a signed identifiability margin and a sparse-feedback uncertainty interval.

**Load-bearing assumption (stated explicitly).** CIDA assumes the three counterfactual probes are separable and additive: an oracle-invariant paraphrase isolates reward-model surface bias, a capability-matched distractor isolates the target skill, and reward-model resampling isolates artifact variance, so that `margin_id = delta_causal - |delta_invar| - lambda*delta_rm` has a sign identifiable as 'genuine capability gap' rather than as a confound of the probe operators themselves. This assumption is not free: distractor leakage and paraphrase difficulty shift are nuisance terms that enter `margin_id` with the same sign as the artifact. CIDA therefore estimates both nuisances empirically on anchor-bank items with known ground-truth capability labels and subtracts them as calibrated offsets, rather than assuming them to be zero.

**How it works.**
```pseudocode
INPUT: candidate prompt p, solver policy pi, reward model R (WebRL-style ORM),
       Sage Atlas anchor item bank A (fixed, versioned),
       calibration split A_cal (512 anchor items with ground-truth capability labels),
       distractor generator D, paraphrase operator P (oracle-invariant: preserves gold answer set),
       audit budget B=32 rollouts, reward-model resample count M=8,
       thresholds tau_id, tau_unc, lambda=1.0

# Phase 0: nuisance calibration on A_cal (run once per anchor-bank version)
0a. for each item a in A_cal: run Phase 1 probes -> delta_causal(a), delta_invar(a), delta_rm(a)
0b. leakage_offset   = mean over A_cal of delta_causal(a) on items whose distractor retains the target skill
    # measured by gold-answer-set check: distractor answer set == target answer set
0c. paraphrase_offset = mean over A_cal of |delta_invar(a)| on items where P(a) changes gold answer set
    # measured by gold-answer-set preservation rate; invalid paraphrases flagged and excluded
0d. store (leakage_offset, paraphrase_offset, paraphrase_validity_rate) in versioned audit trace

# Phase 1: counterfactual prompt probes (causal necessity)
1. sample k=8 rollouts of pi on p                     -> base_rewards r0
2. generate 4 oracle-invariant paraphrases P(p)        -> rewards r_P
   # invariance check: paraphrase must not change gold answer set; reject invalid paraphrases
3. generate 4 capability-matched distractors D(p)      -> rewards r_D
   # matched on length, vocabulary, format; different required skill
4. compute reward-model sensitivity: resample R with M=8
   seeds/temperature perturbations on the SAME rollouts -> r_R

# Phase 2: identifiability margin (signed, nuisance-calibrated)
5. delta_causal = mean(r0) - mean(r_D) - leakage_offset      # gap vanishes if artifact
6. delta_invar  = mean(r0) - mean(r_P) - paraphrase_offset   # gap must survive paraphrase
7. delta_rm     = 1 - Spearman_rho(r_R_seed1, r_R_seed2)     # scale-free, mean-independent artifact statistic
   # paired rank correlation on identical rollouts; hard prompts with near-zero mean are not penalized
8. margin_id    = delta_causal - |delta_invar| - lambda * delta_rm
   # lambda=1.0 fixed; margin>0 => reward attributable to capability gap

# Phase 3: sparse-feedback uncertainty
9. Beta posterior on success rate from B=32 binary outcomes
   -> 95% credible interval [lo, hi]
10. certify if margin_id > tau_id AND lo > tau_unc
    else REJECT if margin_id < 0 else DOWNWEIGHT (weight = sigmoid(margin_id))

OUTPUT: decision, margin_id, credible interval, audit trace (versioned, includes calibration offsets)
```

**Why this design.** We chose a signed counterfactual margin over a learned classifier because the decision rule must be auditable and closed-form; a learned gate would reintroduce the same unidentifiability it is meant to remove, accepting the cost that CIDA cannot exploit subtle distributional cues a classifier might learn. We chose oracle-invariant paraphrases over arbitrary rewrites because only paraphrases that provably preserve the gold answer set make reward invariance a valid causal test; arbitrary rewrites would confound capability with surface form, accepting the cost that paraphrase generation itself must be validated against the anchor bank. We chose reward-model resampling over a single reward read because WebRL-style ORMs are stochastic and length-biased; resampling exposes artifact variance directly, accepting the cost of M× compute on the audit path. We chose a Beta credible interval over a point estimate because sparse binary outcomes make single-reward gating anti-conservative, accepting the cost that low-success prompts are often DOWNWEIGHTED rather than certified. We chose nuisance calibration on A_cal over assuming zero leakage and zero paraphrase shift because the additive margin is only interpretable if those offsets are measured, accepting the cost of a one-time 512-item calibration pass per anchor-bank version. This is not a variant of Sage Evolve's strict data gates: those gates filter by observed reward and diagnostics, whereas CIDA intervenes on the prompt to test whether the reward is causally attributable to a capability gap at all.

**Why this measures what we claim.** `delta_causal` measures causal necessity of the prompt's capability demand because the capability-matched distractor holds length/format/vocabulary fixed while removing the target skill; this assumption fails when the distractor accidentally retains the skill, in which case `delta_causal` reflects distractor leakage rather than capability gap — which is why `leakage_offset` is measured on A_cal and subtracted. `delta_invar` measures reward-artifact susceptibility because oracle-invariant paraphrases preserve the gold answer set, so any reward shift is attributable to surface-form bias; this assumption fails when the paraphrase operator is imperfect and changes difficulty, in which case `delta_invar` reflects paraphrase noise rather than artifact — which is why `paraphrase_offset` is measured on A_cal and subtracted, and invalid paraphrases are rejected. `delta_rm` measures reward-model instability because resampling only the reward model on fixed rollouts isolates its variance; this assumption fails when the ORM's instability is correlated with true difficulty, in which case `delta_rm` penalizes genuine hard prompts — which is why the statistic is a scale-free rank correlation rather than a variance-to-mean ratio, so near-zero-mean hard prompts are not automatically penalized. The Beta credible interval measures sparse-feedback uncertainty because binary outcomes are exchangeable under a fixed policy; this assumption fails under policy drift between rounds, in which case the interval reflects stale-policy outcomes rather than current capability.

## Contribution

['A counterfactual identifiability audit layer (CIDA) with a signed, closed-form identifiability margin that gates curriculum-selected prompts before cross-round skill distillation, replacing raw-reward gating with causal sensitivity and reward-model stability checks.', 'A design principle for self-evolving curricula: prompt usefulness should be certified by intervention-based identifiability (paraphrase invariance, capability-matched distractor contrast, reward-model resampling) rather than by observed sparse reward alone.', 'An audit trace format and versioned certification protocol compatible with Sage Atlas anchor banks and experiment-tree memory, enabling rejection of reward-artifact prompts before they enter training.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Sage Atlas anchor item bank (main split: 512 items; calibration split A_cal: 512 items) | Versioned, black-box isolated capability matrix |
| Primary metric | Certified-gate precision at fixed recall | Measures false reward attribution directly |
| Baseline | Sage Evolve strict data gates | Tests whether reward filtering alone suffices |
| Baseline | Static human prompt set (eva-style) | Tests fixed-curriculum failure mode |
| Baseline | Learned gate classifier | Tests closed-form auditability claim |
| Ablation-of-ours | CIDA without counterfactual margin | Isolates causal-probe contribution |
| Ablation-of-ours | CIDA without nuisance calibration (offsets=0) | Isolates leakage/paraphrase-offset contribution |
| Ablation-of-ours | CIDA with variance-to-mean delta_rm | Isolates scale-free rank-correlation contribution |
| Calibration sweep | tau_id ∈ {0.05, 0.1, 0.2}, tau_unc ∈ {0.5, 0.6, 0.7}, lambda ∈ {0.5, 1.0, 2.0} on held-out A_cal split | Reports threshold sensitivity of precision |
| Paraphrase validity check | Gold-answer-set preservation rate on A_cal; reject invalid paraphrases | Validates oracle-invariance assumption |
| Compute-budget ablation | B ∈ {8, 16, 32}, M ∈ {4, 8} | Reports precision-compute trade-off curve |

### Why this setup validates the claim

The central claim is that reward-based curriculum gates admit prompts whose reward is not causally attributable to a capability gap, and that a signed counterfactual margin removes them. Sage Evolve's strict data gates test the sub-claim that observed-reward filtering alone cannot distinguish artifact-driven from capability-driven reward, because they gate on the same quantity CIDA decomposes. The static prompt set tests the sub-claim that adaptive curriculum creation is necessary at all. The learned classifier tests the design claim that a closed-form, auditable rule is sufficient, and would win if distributional cues carry the signal. The ablation removing the counterfactual margin while keeping uncertainty gating isolates whether the causal probes rather than the Beta interval drive certification quality. The ablation removing nuisance calibration isolates whether the measured leakage and paraphrase offsets, rather than the raw probes, drive certification quality. The ablation replacing the scale-free rank-correlation `delta_rm` with the variance-to-mean ratio isolates whether the mean-independence of the artifact statistic matters for hard prompts. The calibration sweep and paraphrase-validity check test whether the closed-form audit is itself an unstated-assumption proxy. Certified-gate precision at fixed recall is the right primary metric because it directly counts how often a CERTIFY decision survives anchor-bank verification; a metric like raw benchmark score would confound gate quality with downstream training dynamics and could not detect false attribution.

### Expected outcome and causal chain

**vs. Sage Evolve strict data gates** — On a case where a prompt's reward is inflated by surface-form bias, such as a verbose format the ORM favors, the baseline certifies it because its gate reads only observed reward and diagnostics. Our method instead computes `delta_invar` across oracle-invariant paraphrases and subtracts it from the causal margin, so the artifact-driven prompt is DOWNWEIGHTED or REJECTED. We expect a noticeable precision gap on the surface-bias subset of the anchor bank, with near-parity on clean capability-gap items.

**vs. Static human prompt set (eva-style)** — On a case where the current policy has already saturated a fixed prompt family, the baseline keeps sampling those prompts and produces near-zero reward variance, giving no curriculum signal. Our method still receives candidate prompts from the evolving loop but rejects those whose `delta_causal` vanishes against capability-matched distractors, redirecting certification toward unsaturated skill regions. We expect faster movement on capability-matrix cells that the static set under-covers, and parity on cells it already covers well.

**vs. Learned gate classifier** — On a case where the classifier overfits to length and vocabulary cues shared between artifact prompts and genuine hard prompts, the baseline certifies artifact prompts at high rate while its decisions cannot be audited. Our method instead applies a closed-form signed margin with an explicit `delta_rm` penalty, so the same artifact prompt fails the margin test and produces a traceable audit record. We expect comparable precision overall but a clear advantage on the artifact subset, plus a decision trace that the classifier cannot supply.

**vs. CIDA without nuisance calibration** — On a case where the distractor generator leaks the target skill, the uncalibrated ablation reads `delta_causal` as a capability gap and certifies the prompt; the calibrated method subtracts `leakage_offset` measured on A_cal and rejects it. We expect the precision gap to concentrate on the distractor-leakage subset, with near-parity on items where leakage is near zero.

**vs. CIDA with variance-to-mean delta_rm** — On a case of a genuinely hard prompt with near-zero mean reward, the variance-to-mean ablation inflates `delta_rm` and DOWNWEIGHTS it; the scale-free rank-correlation statistic does not penalize it. We expect the rank-correlation variant to recover recall on the hard-prompt subset without increasing false certifications on the artifact subset.

### What would falsify this idea

If CIDA's precision gain over Sage Evolve's strict data gates is uniform across all anchor-bank subsets rather than concentrated on the surface-bias and distractor-leakage subsets where the predicted failure mode lives, the causal-attribution story is wrong. Likewise, if the learned classifier matches CIDA on the artifact subset while remaining unauditable, the closed-form design claim fails; and if the nuisance-calibrated variant does not outperform the uncalibrated ablation on the leakage subset, the additive-margin assumption is not supported.

## References

1. Sage Evolve: A Self-Evolving Framework Driven by Blackbox Dynamic Observation
