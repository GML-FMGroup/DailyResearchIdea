# Calibrated Abstention Scoring for Closed-Set Log-Curve Identification

## Motivation

Across multimodal benchmark evaluation, closed candidate-set scoring forces every item to resolve to one enumerated option, so the genuinely unidentifiable case can only appear as a wrong answer rather than as a distinct, rewardable outcome. MediaStormBench-CameraLog (E6) makes this structural gap explicit: its probe deletes the correct Log curve to expose prior-driven guessing, but because the scoring contract still demands a selection from the remaining candidates, a model that correctly detects 'the curve is not determinable from this image' is scored identically to a model that guesses wrong. The root cause is the scoring object itself, not the probe design: without a null class and a proper scoring rule over the full candidate-plus-null set, identifiability is never certified and the benchmark cannot separate evidence-based abstention from prior-driven commitment.

## Key Insight

Replacing forced selection with a proper scoring rule over the augmented candidate set (enumerated curves plus an explicit null class) makes the reward for abstention equal the conditional probability mass the model assigns to the null hypothesis, so a model is only rewarded for abstaining when its evidence genuinely fails to discriminate among the surviving curves.

## Method

**What it is.** We introduce CALI-Log (Calibrated Abstention Log-curve scoring), a scoring contract that replaces CameraLogBench's forced-choice selection with a distribution over the augmented set $\mathcal{C}^+ = \{c_1,\dots,c_K\} \cup \{\varnothing\}$, where $\varnothing$ denotes 'curve undetermined from the image'. The model emits a score vector $s \in \mathbb{R}^{K+1}$; the benchmark converts it to a proper score and decomposes it into an identification term and an abstention term.

**Load-bearing assumption (stated explicitly).** CALI-Log's ABST term is only interpretable as calibrated identifiability under the assumption that the probe condition is a clean identifiability intervention: it removes exactly the curve-discriminating evidence while leaving all other image statistics invariant, so that the Bayes-optimal $p_\varnothing$ equals the posterior probability that the image does not determine the curve. This assumption fails when the model detects the ablation itself (e.g., from candidate-set composition or low-level statistics shift), in which case ABST reflects ablation-detection rather than curve non-identifiability. To make this assumption testable rather than asserted, the scoring contract is evaluated under three matched conditions that hold candidate-set composition fixed while varying only image evidence: (i) the standard condition (true curve present, image discriminative), (ii) the true-removal probe (true curve removed, image unchanged), and (iii) a sham probe (a distractor curve, not the true one, removed, image unchanged). The primary abstention metric is the probe-contrast ABST, $\mathrm{ABST}_{\text{contrast}} = \mathrm{ABST}_{\text{true-removal}} - \mathrm{ABST}_{\text{sham}}$, so the null channel is credited only when the model's null mass tracks evidence removal rather than candidate-set perturbation.

**How it works.**

```pseudocode
Input: image x, candidate curves C = {c_1..c_K} (vendor specs), null symbol ∅
Output: per-item score decomposition (ID, ABST, TOTAL) and probe-contrast ABST

1. Model emits raw scores s ∈ R^{K+1} over C ∪ {∅}
2. Normalize: p = softmax(s / T)   # T = 1.0 default, tuned on a held-out calibration split of 512 items
3. Ground-truth label y ∈ C ∪ {∅} is provided by the condition:
     - standard condition: y = true curve c*
     - true-removal probe (correct option removed): y = ∅
     - sham probe (distractor removed, true curve present): y = c*
4. Proper score (Brier, multi-class):
     TOTAL = Σ_{j∈C∪{∅}} (p_j − 1[y=j])^2
5. Decomposition:
     ABST  = (p_∅ − 1[y=∅])^2                      # abstention channel
     ID    = Σ_{j∈C} (p_j − 1[y=j])^2               # identification channel
     TOTAL = ABST + ID
6. Probe-contrast abstention (per model):
     ABST_contrast = mean ABST on true-removal probe items − mean ABST on sham probe items
     # computed on matched item pairs (same image, same K, only the removed curve differs)
7. Calibration audit (per model, per condition):
     - reliability of p_∅ vs. empirical abstention frequency on held-out probe items
     - ECE over the K+1 simplex (10 equal-mass bins)
8. Report: mean TOTAL (↓), mean ID on standard items (↓), mean ABST on true-removal probe items (↓),
   ABST_contrast (↑), and the abstention-calibration gap Δ = |E[p_∅ | true-removal probe] − 1|
```

**Why this design.** We chose a proper scoring rule (Brier) over accuracy-of-argmax because argmax accuracy collapses the null class back into a forced choice, defeating the point; the cost is that Brier scores are less directly interpretable as 'percent correct', which we mitigate by also reporting the decomposed ID and ABST terms. We chose a single softmax over the augmented set $\mathcal{C}^+$ rather than a two-stage 'identify-then-abstain' pipeline because a two-stage design reintroduces a router whose threshold is the hard problem (the exact anti-pattern of glued sub-systems); the cost is that the model must internally represent the null hypothesis, which some MLLMs may not do well out of the box. We chose the probe condition as the ground-truth source for $y=\varnothing$ rather than asking annotators to judge identifiability per item, because the probe gives a mechanically verifiable null label at zero annotation cost; the cost is that the probe's null is 'correct option removed' rather than 'genuinely ambiguous image', so CALI-Log measures abstention under a specific, stated notion of undeterminability. We chose Brier over log loss because Brier is bounded and decomposes additively across the simplex, making the ID/ABST split exact; the cost is slightly weaker sensitivity to overconfident wrong peaks than log loss, which we accept because the calibration audit (step 7) recovers that sensitivity. We added the sham probe and the probe-contrast ABST because the load-bearing assumption above is otherwise untestable: without a matched control that holds candidate-set composition fixed, a model could score well on ABST by detecting the ablation rather than by certifying non-identifiability. A domain expert would not describe this as a variant of standard selective-prediction or conformal abstention because those methods add a post-hoc threshold to a fixed classifier, whereas CALI-Log changes the label space itself so that abstention is a first-class target the model is trained and scored against.

**Why it measures what we claim.** The ABST term $(p_\varnothing - 1[y=\varnothing])^2$ measures calibrated identifiability because, under the assumption that the probe condition is a valid intervention that removes exactly the evidence needed to discriminate the true curve while leaving all other image evidence intact, the Bayes-optimal $p_\varnothing$ equals the posterior probability that the image does not determine the curve; this assumption fails when the probe's removal also perturbs low-level image statistics (e.g., the model detects the ablation itself), in which case ABST reflects ablation-detection rather than curve non-identifiability. The probe-contrast $\mathrm{ABST}_{\text{contrast}}$ measures evidence-based abstention because, under the assumption that the sham probe removes a non-discriminative distractor and therefore leaves the identifiability of the true curve unchanged, any excess ABST on the true-removal probe over the sham probe is attributable to evidence removal rather than candidate-set perturbation; this assumption fails when the distractor's removal itself changes the model's null mass (e.g., the distractor was the only plausible competitor), in which case $\mathrm{ABST}_{\text{contrast}}$ reflects candidate-set salience rather than identifiability. The ID term $\sum_{j\in\mathcal{C}}(p_j - 1[y=j])^2$ measures evidence-based curve identification because, under the assumption that the enumerated candidates are strictly defined by published vendor specifications (as E6 states), a model that assigns mass to the true curve must have extracted image evidence consistent with that specification rather than relying on a prior over vendors; this assumption fails when vendor curves cluster tightly in code value (E6 notes they do), in which case ID reflects prior-driven near-miss rather than genuine identification. The calibration gap $\Delta$ measures whether the model's abstention is trustworthy because, under the assumption that the held-out probe split is exchangeable with the test probe split, $\mathbb{E}[p_\varnothing]$ should equal the empirical abstention rate of 1; this assumption fails under distribution shift between footage sources, in which case $\Delta$ reflects source shift rather than miscalibration.

## Contribution

['A scoring contract, CALI-Log, that augments the CameraLogBench candidate set with an explicit null class and scores it with a decomposable proper scoring rule (Brier), yielding separate identification and abstention terms.', "A design principle: the probe condition's 'correct option removed' construction is repurposed as a mechanically verifiable null label, turning the probe from a guessing detector into a calibrated identifiability test without additional annotation.", "A calibration audit protocol (reliability of $p_\\varnothing$ and simplex ECE) that reports whether a model's abstention is trustworthy, not merely frequent."]

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | MediaStormBench-CameraLog (standard + true-removal probe + sham probe conditions) | Professionally shot clips with verifiable null and matched control |
| Primary metric | Mean TOTAL Brier score over C ∪ {∅} | Proper, bounded, additively decomposable into ID/ABST |
| Secondary metric | Probe-contrast ABST (true-removal minus sham) | Isolates evidence removal from candidate-set perturbation |
| Baseline | Forced-choice argmax (standard CameraLogBench protocol) | No abstention channel; collapses null into a guess |
| Baseline | Two-stage identify-then-threshold abstention | Router threshold is the hard, uncalibrated problem |
| Baseline | Verbalized-confidence abstention (prompted) | Uncalibrated natural-language confidence, no proper score |
| Ablation-of-ours | CALI-Log without probe-condition null label (annotator nulls) | Tests whether mechanically verified null drives the gain |
| Ablation-of-ours | CALI-Log scored on true-removal probe only (no sham contrast) | Tests whether the sham control is load-bearing |

### Why this setup validates the claim

The central claim is that making abstention a first-class target over the augmented label space C ∪ {∅}, scored by a proper rule, yields better-calibrated identifiability than forcing a choice. Each baseline isolates one sub-claim. Forced-choice argmax tests whether the null channel matters at all: if abstention is merely cosmetic, argmax should match us on probe items. The two-stage pipeline tests whether a single softmax over the augmented set beats a post-hoc router, isolating the mechanism choice from the label-space change. Verbalized confidence tests whether our gain is just 'asking the model to be unsure' rather than a proper scoring contract. The ablation swapping the probe-derived null label for annotator-judged nulls tests whether the mechanically verifiable null is what carries the effect. The second ablation dropping the sham contrast tests whether the load-bearing assumption — that the probe is a clean identifiability intervention rather than a detectable ablation — is doing causal work: if raw ABST on the true-removal probe matches the probe-contrast ABST, the sham control is unnecessary; if they diverge, the contrast is what separates evidence-based abstention from ablation-detection. The Brier-based TOTAL is the right metric because it is the only one that is simultaneously proper (rewards honest distributions, punishes confident wrong peaks) and additively separable into ID and ABST, so a gain can be attributed to the channel the theory predicts rather than to an aggregate shift. If the theory is right, the gain should concentrate on probe items and on tightly-clustered vendor curves, not appear uniformly, and the probe-contrast ABST should be positive and larger than the sham-probe ABST.

### Expected outcome and causal chain

**vs. Forced-choice argmax** — On a true-removal probe item where the true curve is removed and two vendor curves cluster tightly in code value, the baseline must still emit an argmax over the remaining candidates, so it reports a confident wrong curve driven by vendor priors. Our method instead assigns mass to ∅ because the null is an explicit target the softmax can reach, so we expect a large ABST gap on true-removal probe items with near-parity on standard items where the true curve is present and discriminable. On the sham probe, where the true curve is still present, we expect the baseline and our method to be closer, so the probe-contrast ABST should be positive and concentrated on the tightly-clustered-curve subset.

**vs. Two-stage identify-then-threshold abstention** — On a true-removal probe item, the first stage confidently picks a near-miss curve, and the router's fixed threshold fails to fire because the near-miss score is high; the baseline abstains rarely and erratically. Our method couples identification and abstention in one distribution, so the null competes directly against a near-miss and we expect lower ABST and a smaller calibration gap Δ, concentrated exactly on the tightly-clustered-curve subset. Because the two-stage router has no sham control, its ABST on the sham probe should be comparable to its ABST on the true-removal probe, yielding a near-zero probe-contrast ABST, whereas ours should be positive.

**vs. Verbalized-confidence abstention** — On a standard item where the model is right but its stated confidence is miscalibrated, the baseline's verbal confidence drifts from empirical accuracy, so its abstention decisions are untrustworthy even when identification is correct. Our method scores the full distribution with Brier, so overconfidence is penalized in TOTAL and the reliability audit exposes it; we expect our Δ to be markedly smaller while ID stays comparable, showing the gain is calibration, not raw accuracy. On the sham probe, verbalized confidence should not systematically rise, so the baseline's probe-contrast ABST should be near zero, while ours should be positive if the null channel tracks evidence removal.

### What would falsify this idea

If the TOTAL gain over forced-choice argmax were uniform across standard and probe items, or if the ablation using annotator nulls matched the probe-derived null, then the null channel and the mechanically verified label are not doing the causal work and the central claim fails. Likewise, if ABST improved but Δ did not shrink, or if the probe-contrast ABST were near zero (i.e., ABST on the true-removal probe matched ABST on the sham probe), the improvement would reflect ablation-detection or candidate-set perturbation rather than calibrated identifiability.

## References

1. MediaStormBench-CameraLog: Can Multimodal Models Identify a Camera's Log Curve?
