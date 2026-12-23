# Shift- and Noise-Aware Recalibration of Ablation-Guided MLE Refinement

## Motivation

Across the mainline autonomous-MLE literature, refinement and model selection are driven by ablation impact estimates and validation scores computed against a validation signal treated as stationary and clean: MLE-STAR refines code blocks using ablation studies on a fixed validation split, MLE-bench scores agents against fixed Kaggle leaderboard references, and AutoCV-Bench explicitly reports that hidden shifts and noisy labels remain hard even while frontier agents reach human references on average. The root cause is structural rather than a tuning gap: the agent's per-block credit assignment (which feature-engineering or model block helped) is estimated from a validation estimator whose sampling weights and labels are assumed to reflect the deployment distribution, so when the data-generating process shifts or labels are corrupted the ablation signal systematically misattributes credit and the refinement loop optimizes toward the wrong components with no mechanism to detect or correct it.

## Key Insight

Ablation credit is only meaningful relative to the validation distribution it was measured on, so jointly re-estimating the validation estimator's importance weights and label-noise transition matrix from the agent's own accumulated out-of-fold predictions turns the ablation signal into a self-correcting quantity whose sign remains invariant under detected shift and noise, which static-split ablation (MLE-STAR) and fixed-reference benchmarks (MLE-bench, AutoCV-Bench) cannot provide.

## Method

**What it is.** SNARE-MLE (Shift-Noise Aware Recalibrated Engineering) is a refinement loop for an ablation-guided MLE agent that takes as input the agent's current solution code, a pool of labeled validation data, and the stream of out-of-fold predictions produced by every candidate code block during search, and outputs (i) recalibrated per-block ablation impact estimates, (ii) a reweighted/re-split validation set, and (iii) a selected model ensemble, all updated at each refinement round.

**Load-bearing assumption (stated explicitly).** The noise-transition estimate `T` is only identifiable if the consensus used to fit it is a better-than-chance, class-conditional-unbiased proxy for the clean label. We therefore do not fit `T` on the same top-quartile blocks whose `Impact_k` is being ranked: the consensus is formed from a held-out reference set of blocks (the top-quartile blocks by raw ablation impact that are excluded from the ranking set for that round), and `T` is additionally anchored on a small human-verified anchor subset of `D_val` (n_anchor = 50 labels, stratified by class, verified by a human annotator). If the anchor subset is unavailable, the method falls back to identity `T` and reports the fallback. A per-class identifiability diagnostic (agreement between EM-`T` and anchor-`T`, measured as mean diagonal agreement) gates whether recalibration is applied: if agreement < 0.7 on a class, `T` is set to identity for that class and the raw ablation impact is used for blocks touching that class. The same explicit-assumption treatment is applied to `w_i` (the probe batch is assumed representative of deployment; if the probe batch has fewer than 200 samples or the logistic domain classifier's AUC is below 0.6, `w_i` is set to 1 and the shift statistic is reported as undetected) and to `Impact_k` (block effects are assumed additive; if the paired bootstrap std exceeds the mean impact, the block is flagged as interaction-dominated and excluded from the top-m refinement set).

**How it works.**

```pseudocode
# SNARE-MLE refinement round r, given current solution S_r (blocks b_1..b_K)
# and validation pool D_val = {(x_i, y_i_tilde)} with possibly noisy labels

1. OOF prediction bank: for every block b_k and every ablation variant
   S_r^{(-k)} (block k removed/replaced), collect out-of-fold predictions
   p_i^{(k)} on D_val using the agent's existing K-fold harness.
   Store matrix P in R^{N x (K+1)} (baseline + K ablations).
   Split blocks into a reference set R_ref (top-quartile by raw ablation
   impact, excluded from ranking this round) and a ranking set R_rank
   (remaining blocks).

2. Noise-transition estimation (anchor-set EM, fixed to one estimator):
   fit a class-conditional label-noise model T[c, c'] = P(y_tilde=c' | y=c)
   by EM on D_val using the OOF consensus soft-vote of R_ref as the latent
   clean-label posterior; initialize T = I, run 20 EM iterations, floor
   diagonal at 0.5 to avoid degenerate collapse. Anchor the fit on a
   human-verified anchor subset A of D_val (n_anchor = 50, stratified by
   class): the E-step posterior on A is replaced by the verified label.
   Compute per-class identifiability diagnostic d_c = mean_c' T_EM[c,c'] *
   T_anchor[c,c'] / (||T_EM[c,:]|| * ||T_anchor[c,:]||); if d_c < 0.7 set
   T[c,:] = identity row for that class and flag the class as
   non-identifiable. (No LLM confidence is used anywhere in this step.)

3. Shift detection and importance weights (one estimator: exponential-tilted
   density-ratio via a logistic domain classifier, not a Bayesian alternative):
   train a logistic classifier to separate D_val (source) from the agent's
   most recent unlabeled deployment/held-out probe batch D_probe (target);
   if |D_probe| < 200 or classifier AUC < 0.6, set w_i = 1 for all i and
   report Delta_shift = 0 (undetected). Otherwise convert scores to density
   ratios w_i = p_t(x_i)/p_s(x_i), clipped to [0.1, 10] and normalized to
   mean 1. Compute the shift statistic Delta_shift = mean_i |w_i - 1| *
   1[block-affected slice]; if Delta_shift > tau_shift (0.25) trigger
   re-split: stratify D_val by w_i into a recalibrated validation fold and
   a stress fold.

4. Recalibrated ablation impact per block k in R_rank:
   For each i, define noise-corrected correctness
   c_i^{(k)} = sum_c argmax_{c'} T[c,c'] * 1[p_i^{(k)} = c']  (posterior
   probability that the OOF prediction is correct given observed label).
   Impact_k = sum_i w_i * (c_i^{(0)} - c_i^{(k)}) / sum_i w_i
   with a paired bootstrap (B=200) giving std_k. If std_k > |Impact_k|,
   flag block k as interaction-dominated and exclude it from the top-m set.
   Rank remaining blocks by Impact_k / (std_k + eps), eps=1e-3.

5. Targeted refinement: pass the top-m (m=3) blocks by recalibrated impact
   and the bottom-1 block to the agent's existing refinement prompt,
   replacing the raw ablation table with the recalibrated table.

6. Model selection / ensembling: select candidate solutions by the
   recalibrated score S = sum_i w_i * c_i^{(0)} / sum_i w_i, and build the
   ensemble by greedy selection over candidates using S on the stress fold
   (re-split from step 3), stopping when marginal S gain < 0.002.

7. Loop until round budget R (R=5) or no block's recalibrated impact
   changes sign/rank across two consecutive rounds.
```

**Why this design.** We chose to estimate the noise-transition matrix with anchor-set EM over the agent's own out-of-fold consensus rather than with an LLM self-confidence signal, because LLM log-probabilities are not calibrated for task correctness and would re-introduce exactly the unreliable oracle the method is meant to remove, accepting the cost that EM requires enough validation samples per class (we bind this to N>=200 per class and fall back to identity T below that). We chose a logistic density-ratio reweighting over a generative shift model because it needs only the source labels the agent already has and a small unlabeled probe batch, accepting that the ratio is clipped and therefore under-corrects extreme shift. We chose to feed recalibrated rather than raw ablation tables into the existing MLE-STAR-style targeted refinement prompt, so the change is localized to the credit-assignment surface and does not require retraining the agent, accepting that the refinement prompt must be re-templated. A domain expert would not describe this as MLE-STAR plus a reweighting preprocessor: MLE-STAR's ablation loop treats the validation split as a fixed oracle and never re-estimates the distribution or label model from its own OOF bank, whereas SNARE-MLE makes the ablation signal and the validation estimator jointly self-consistent, so the refinement decision rule itself changes when shift or noise is detected. It is also not a generic domain-adaptation wrapper, because the density ratio and noise matrix are estimated from the same OOF prediction matrix that produces the ablation impacts, coupling the two quantities that prior pipelines treat as independent.

**Why it measures what we claim.** The quantity `w_i` (clipped density ratio from the logistic domain classifier) measures distribution shift between validation and deployment because the classifier's log-odds equal the log density ratio under the assumption that the probe batch is drawn from the deployment distribution and is unlabeled but representative; this assumption fails when the probe batch is itself biased or too small, in which case `w_i` reflects probe-sampling artifacts rather than deployment shift. The quantity `T[c,c']` (EM-estimated transition matrix) measures label-noise structure because the OOF consensus of the held-out reference blocks is assumed to be a better-than-chance proxy for the clean label and the anchor subset is assumed to be correctly labeled; this assumption fails when the reference blocks are systematically wrong on a class, in which case `T` absorbs model error as apparent label noise, which is why the per-class identifiability diagnostic gates recalibration. The quantity `Impact_k` (weighted, noise-corrected ablation difference) measures true per-block credit because the paired ablation isolates block k's contribution and the weighting/noise correction aligns the expectation to the deployment distribution under the assumption that block effects are additive across the ablation variants; this assumption fails under strong block interactions, in which case `Impact_k` reflects marginal rather than interventional credit and the block is flagged by the std-vs-mean test. The quantity `S` (recalibrated selection score on the stress fold) measures deployment-relevant model quality because the stress fold is stratified by high `w_i` and corrected by `T`, under the assumption that the stress fold's composition matches deployment; this assumption fails under unobserved shift directions, in which case `S` reflects robustness only to the detected shift mode.

## Contribution

(1) SNARE-MLE, a recalibration loop that jointly estimates a validation importance-weighting and label-noise transition model from the agent's own out-of-fold ablation prediction bank and feeds noise-corrected, shift-weighted per-block ablation impacts back into targeted refinement and model selection. (2) A design principle for ablation-guided MLE agents: ablation credit is distribution-relative, so the validation estimator must be re-estimated from the same prediction bank that produces the credit, with a paired-bootstrap uncertainty term to prevent noisy impacts from steering refinement. (3) A stress-fold re-split protocol that converts detected shift into a held-out selection surface for ensembling without additional labeled data.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Stratified subset of 20 MLE-bench Kaggle competitions (7 clean, 7 noisy-label, 6 shifted) | Real end-to-end MLE tasks with leaderboards; covers all regimes |
| Dataset | Synthetic controlled benchmark with known T* and w* (N=2000, 5 classes, noise rate 0.1-0.4, shift magnitude 0.0-1.0) | Grounds estimator claims against ground truth |
| Primary metric | Medal-rate on shifted, noisy-label splits | Directly detects deployment-relevant engineering quality |
| Secondary metric | Frobenius norm ||T_hat - T*||_F and Pearson correlation corr(w_hat, w*) on synthetic benchmark | Measures estimator accuracy directly |
| Secondary metric | Block-ranking stability (fraction of consecutive rounds with unchanged top-m set) | Tests whether recalibration stabilizes credit assignment |
| Baseline | MLE-STAR ablation loop | Tests whether recalibration improves credit assignment |
| Baseline | AIDE scaffold | Tests whether gains exceed generic agent scaffolding |
| Baseline | Raw-ablation agent | Isolates noise and shift correction from refinement |
| Baseline | Two-stage pipeline (T and w estimated independently from same OOF bank, then applied to MLE-STAR ablation table) | Tests whether joint coupling matters beyond reweighting |
| Baseline | Post-hoc reweighted MLE-STAR ablation table (w applied, no T) | Isolates noise correction from shift correction |
| Ablation-of-ours | SNARE-MLE with identity T and unit w | Removes recalibration while keeping the loop |
| Ablation-of-ours | SNARE-MLE with T fit on ranking blocks (no held-out reference set) | Tests the circularity repair |
| Ablation-of-ours | SNARE-MLE with no anchor subset (EM only) | Tests the identifiability anchor |

### Why this setup validates the claim

The central claim is that jointly recalibrating the ablation signal and validation estimator under label noise and distribution shift improves autonomous MLE decisions. MLE-bench supplies realistic tasks where validation quality and block-level credit assignment actually determine medal outcomes, so medal-rate on deliberately shifted and noisy-label splits is the right primary metric: it measures deployment-relevant engineering quality rather than in-distribution fit. The stratified 20-competition subset keeps compute feasible (reported as GPU-hours per competition per method) while covering clean, noisy-label, and shifted regimes so the mechanism's effect can be localized. The synthetic benchmark with known T* and w* directly grounds the estimator claims: Frobenius error and weight correlation as a function of sample size, noise rate, and shift magnitude expose bias from identity initialization, the diagonal floor, and the anchor subset. MLE-STAR tests whether our recalibrated credit assignment beats the existing targeted-refinement loop; AIDE tests whether any gain is merely better scaffolding; the raw-ablation agent tests whether correction matters beyond the refinement prompt itself. The two-stage and post-hoc-reweighting baselines test whether the joint OOF-bank coupling—not merely the presence of reweighting—produces the difference in block-ranking stability. The identity-T/unit-w ablation is the key falsifier: if removing recalibration does not hurt, the mechanism is not doing the work. The no-anchor and no-held-out-reference ablations test the circularity repair directly. Together these isolate the causal contribution of the noise and shift estimators from the surrounding agent.

### Expected outcome and causal chain

**vs. MLE-STAR ablation loop** — On a competition where validation labels contain class-conditional noise, MLE-STAR ranks blocks using raw ablation differences, so a block that merely fits noisy labels looks highly impactful and receives refinement budget. Our method estimates T from the OOF consensus of held-out reference blocks anchored on the human-verified subset and down-weights spurious correctness, so noisy-label-fitting blocks lose rank and genuinely useful blocks are refined instead. We expect a noticeable medal-rate gap concentrated on noisy-label competitions, with near-parity on clean-label ones.

**vs. AIDE scaffold** — On a task with a deployment shift between validation and test, AIDE optimizes the fixed validation split and selects models that overfit its composition. Our method estimates density ratios from the probe batch, re-splits into a stress fold, and selects on shift-weighted scores, so selected ensembles track deployment rather than validation. We expect AIDE to match us on unshifted tasks but fall behind on shifted tasks, with the gap growing as the shift statistic rises.

**vs. Raw-ablation agent** — On a case where both noise and shift are present, the raw-ablation agent conflates block contribution with label noise and validation composition, producing unstable block rankings across rounds. Our method couples the noise matrix and importance weights to the same OOF bank, so rankings stabilize earlier and refinement targets the right blocks. We expect fewer rank-sign flips across rounds and a higher final score on the stress fold, with the advantage absent when either corruption is removed.

**vs. Two-stage pipeline (independent T and w)** — On a case where noise and shift co-occur, the two-stage pipeline estimates T and w from the same OOF bank but applies them sequentially without joint consistency, so a mis-specified T biases the weighted Impact_k in a self-consistent but wrong direction. Our method's joint coupling and identifiability diagnostic should produce lower block-ranking instability and higher stress-fold scores than the two-stage pipeline, with the gap largest when both corruptions are present.

**vs. Post-hoc reweighted MLE-STAR ablation table** — On a shifted but clean-label task, post-hoc reweighting should recover most of our shift-correction gain, isolating the noise-correction contribution to the noisy-label subset. We expect near-parity on shifted-clean tasks and a clear gap on noisy-label tasks, confirming that T and w contribute separately.

### What would falsify this idea

If the SNARE-MLE gain is uniform across clean and corrupted subsets rather than concentrated where label noise and shift are present, or if the identity-T/unit-w ablation matches full SNARE-MLE, then the recalibration mechanism is not what drives performance and the central claim is wrong. Additionally, if the per-class identifiability diagnostic frequently flags classes as non-identifiable (d_c < 0.7) and the method falls back to identity T, then the noise-correction claim is not supported on those classes.

## References

1. AutoCV-Bench: Can Frontier Models Autonomously Solve Computer Vision Problems?
