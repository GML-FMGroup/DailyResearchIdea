# Commit-Budget Calibration for Block-Diffusion Reasoning Decoders

## Motivation

Basil 1B establishes strong benchmark accuracy and high throughput by committing several tokens per forward pass through self-speculative decoding, but its abstract reports no calibrated uncertainty estimator over the denoising trajectory, so it cannot signal when multi-token commits are unreliable on out-of-domain reasoning tasks. This is a shared residual gap across diffusion-language-model work: Block Diffusion improves inference efficiency and arbitrary-length generation, and Energy-Based Diffusion Language Models improve likelihood and sampling, yet neither exposes a sequence-level confidence signal tied to the actual commit decisions that determine whether a generated answer is trustworthy.

## Key Insight

The commit count along a denoising trajectory is the decoder's own realized budget of irreversible decisions, so calibrating the probability of correctness conditional on that budget and the trajectory statistics yields a gate whose threshold has a direct commit-level interpretation.

## Method

**What it is.** We introduce **Commit-Budget Calibration (CBC)**, a post-hoc trajectory-level calibration layer for Basil 1B's block-diffusion denoiser. CBC consumes the full denoising history for a generated sequence—per-step top-1 logits and entropies, predicted-token agreement between consecutive denoising passes, and the realized commit count—and outputs a sequence-level correctness probability and an abstention trigger that gates self-speculative multi-token commits.

**Load-bearing assumption (stated explicitly).** CBC assumes that the realized commit count c and the 12-dim trajectory summary computed from the frozen Basil 1B denoiser carry a monotone, distribution-robust signal about sequence-level correctness, so that a logistic head fit on in-domain data and isotonic-calibrated on a held-out OOD set yields a q that remains a valid correctness probability on unseen OOD reasoning tasks and can be used to gate commit breadth without changing the denoiser. This is a post-hoc calibration transfer claim; it is tested directly by the diagnostics in the experiment section (nominal-vs-effective budget overwrite rate, entropy-vs-correctness under RL post-training, Spearman rank correlation of q with empirical accuracy across OOD strata, and closed-loop recomputation of q under the gated policy).

**How it works.**

```pseudocode
# Phase 1: trajectory feature extraction (frozen Basil 1B denoiser)
for each generated sequence y from block diffusion (blocks of 32 tokens):
    H = []
    for denoising step t = 1..T:
        logits_t, pred_t = denoiser(y_t, self_conditioning_state)
        H.append({
            entropy_t   = H(pred_t),
            max_logit_t = max(logits_t),
            agree_t     = 1[pred_t == pred_{t-1}],
            commit_t    = number of tokens committed at step t
        })
    c = sum(commit_t)                      # realized commit count
    # trajectory summary features (fixed, 12-dim):
    #   mean/std of entropy_t, mean/std of max_logit_t,
    #   mean/std of agree_t, total commits c,
    #   commit-rate c / len(y), late-window entropy (last 25% steps),
    #   max run of agree_t == 1, first-step entropy
    x = summarize(H, c)

# Phase 2: post-hoc calibration on held-out sets
#   D_in  = held-out in-domain reasoning (math/code/science), n = 2,000 sequences
#   D_ood = held-out out-of-domain reasoning (logic, commonsense, multi-hop), n = 2,000 sequences
#   Labels z = 1[final answer == gold]
fit logistic regression  p_hat = sigmoid(w^T x + b)   on D_in
apply isotonic regression  iso(p_hat) -> q_hat     on D_ood
#   (temperature scaling on the logit w^T x + b before isotonic;
#    fit T by minimizing NLL on D_in, then isotonic on D_ood)
#   Decision-conditioned calibration: D_ood labels are collected under the gated
#   policy itself (and under randomized commit-breadth interventions: all / half / one
#   token, each with probability 1/3) so the calibration distribution matches deployment.
#   Per-branch calibrated risk: fit three separate isotonic maps iso_all, iso_half, iso_one
#   on the corresponding intervention subsets, yielding q_all, q_half, q_one.

# Phase 3: gated decoding at inference
for each block:
    run self-speculative decoder, producing candidate multi-token commit
    x = summarize(current denoising history)
    q_all  = iso_all(sigmoid((w^T x + b) / T))
    q_half = iso_half(sigmoid((w^T x + b) / T))
    q_one  = iso_one(sigmoid((w^T x + b) / T))
    if q_all >= tau_high:      commit all speculative tokens   # fast path
    elif q_half >= tau_low:    commit half the speculative tokens
    else:                      commit one token at a time      # conservative path
    if min(q_all, q_half, q_one) < tau_abstain: emit abstention flag for the sequence
```

Hyperparameters: blocks of 32 tokens (inherited from Basil 1B); 12-dim feature vector; logistic regression with L2 penalty 1e-2; isotonic regression with 5-fold cross-fitting on D_ood; thresholds tau_high = 0.80, tau_low = 0.55, tau_abstain = 0.30 selected by maximizing throughput subject to an abstention-rate budget of 10% on D_in; threshold selection pre-registered on a disjoint validation split (n = 1,000 sequences) not used to fit the logistic head; all reported numbers are means over 3 random seeds with bootstrap 95% confidence intervals (1,000 resamples).

**Why this design.** We chose a 12-dimensional hand-specified trajectory summary over a neural sequence classifier because Basil 1B's denoising history is variable-length and the calibration set is small (held-out reasoning splits, n = 2,000), so a low-capacity logistic head avoids overfitting the calibration signal while preserving the exact commit-count statistic that the gate acts on, accepting the cost that cross-step interactions beyond the summary are discarded. We chose isotonic regression on out-of-domain data over Platt scaling because isotonic regression is monotone non-parametric and therefore cannot invert the ranking of commit-count-conditional risk that the gate relies on, accepting the cost of piecewise-constant outputs and a larger sample requirement. We chose to gate commit breadth (all / half / one token) rather than to rerun the denoiser or to abstain outright because the commit count is the quantity the calibrated score was conditioned on, so the gate changes the very budget it predicts; this is not a variant of Energy-Based Diffusion Language Models (which reweights the denoising distribution with a full-sequence energy model) nor of Block Diffusion (which changes the noise schedule and block structure), because CBC leaves the denoiser and its objective untouched and acts only on the realized commit trajectory. We chose decision-conditioned calibration (labels collected under the gated policy and randomized commit-breadth interventions, with per-branch isotonic maps) over a single static isotonic map because the gate is applied to the very statistic it conditions on, so the calibration set's (x, z) distribution must match the deployment distribution; this accepts the cost of three isotonic maps and a larger calibration set.

**Why it measures what we claim.** The realized commit count c measures the decoder's irreversible decision budget because each committed token is removed from the denoising state and cannot be revised in later passes under the block-diffusion forward process; this assumption fails when self-conditioning allows a later block to overwrite an earlier commitment, in which case c reflects nominal rather than effective budget. Per-step entropy and max-logit measure local denoising ambiguity because the uniform-state diffusion objective makes the denoiser's categorical distribution an estimate of the clean-token posterior at that step; this assumption fails when RL post-training sharpens logits without improving correctness, in which case entropy reflects policy confidence rather than epistemic uncertainty. Predicted-token agreement across consecutive passes measures trajectory stability because a token that survives self-conditioning across passes has been re-evaluated under a more informed state; this assumption fails when the denoiser is systematically miscalibrated in the same direction across passes, in which case agreement reflects consistent bias rather than convergence. The isotonic-calibrated output q measures sequence-level correctness probability because isotonic regression fitted on held-out out-of-domain labels enforces monotonicity between the score and empirical accuracy; this assumption fails under distribution shift beyond the held-out OOD set, in which case q reflects the calibration-set accuracy curve rather than the test-time correctness probability. The per-branch calibrated risks q_all, q_half, q_one measure correctness probability conditional on the commit-breadth action because the isotonic maps are fitted on labels collected under randomized commit-breadth interventions; this assumption fails when the gated policy shifts the trajectory feature distribution (conservative gating produces shorter, lower-entropy trajectories that push q upward and cause the gate to re-open prematurely), in which case q reflects the intervention-policy accuracy curve rather than the deployment-policy correctness probability.

## Contribution

['Commit-Budget Calibration (CBC), a post-hoc trajectory-level calibration layer that conditions sequence-level correctness probability on the realized commit count and denoising-history statistics of a block-diffusion decoder, producing an abstention trigger and a commit-breadth gate.', "A calibration protocol that separates in-domain temperature scaling from out-of-domain isotonic regression so that the gate's threshold retains a commit-level interpretation under distribution shift.", 'A gated self-speculative decoding procedure that maps calibrated confidence to three commit-breadth regimes (full, half, single-token) without modifying the frozen denoiser.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | Held-out math/code/science plus OOD logic/commonsense reasoning | Matches Basil domains; OOD tests calibration transfer |
| Primary metric | Accuracy-at-fixed-throughput under 10% abstention budget | Directly tests calibration-gated commit control |
| Baseline | Basil 1B unmodified self-speculative decoder | Isolates value of trajectory gating |
| Baseline | Energy-Based Diffusion Language Model (EDLM) | Tests whether energy reweighting substitutes for commit calibration |
| Baseline | Block Diffusion (BD3-LMs) | Tests whether block/schedule changes substitute for post-hoc gating |
| Baseline | DiffuLLaMA-style adapted block-diffusion decoder | Tests whether commit-budget statistic transfers across decoders |
| Ablation-of-ours | CBC with commit-count feature removed | Tests whether realized budget carries calibration signal |
| Ablation-of-ours | CBC with static isotonic map (no decision-conditioned calibration) | Tests whether decision-conditioned calibration is necessary |
| Diagnostic | Nominal-vs-effective commit overwrite rate | Quantifies the self-conditioning overwrite failure mode |
| Diagnostic | Entropy-vs-correctness before/after RL post-training | Tests the policy-confidence confound |
| Diagnostic | Spearman rank correlation of q with empirical accuracy across OOD strata | Verifies monotonicity claim rather than asserting it |
| Diagnostic | Closed-loop recomputation of q under the gated policy | Tests the stationarity assumption (gating does not shift features) |

### Why this setup validates the claim

The central claim is that a post-hoc, trajectory-level correctness score can gate multi-token commits so that accuracy is preserved while throughput rises, and that this gain comes from conditioning on the realized commit budget rather than from changing the denoiser. The unmodified Basil decoder baseline tests whether gating adds anything at all; EDLM tests whether an energy-based reweighting of the denoising distribution already captures the same signal; Block Diffusion tests whether structural changes to noise schedule and block length dominate; the DiffuLLaMA-style adapted decoder tests whether the commit-budget statistic transfers beyond a single model. The commit-count-removed ablation is the falsification probe: if CBC's advantage survives without the statistic the gate is supposed to act on, the mechanism story is wrong. The static-isotonic ablation tests whether decision-conditioned calibration is necessary given that the gate changes the statistic it conditions on. The four diagnostics directly test each named assumption: overwrite rate tests nominal-vs-effective budget, entropy-vs-correctness tests the RL policy-confidence confound, Spearman rank correlation tests monotonicity, and closed-loop recomputation tests the stationarity assumption that gating does not shift the feature distribution. Accuracy at a fixed abstention budget is the right primary metric because it forces the comparison onto the trade-off the method actually claims to improve, rather than rewarding raw generation speed or raw perplexity separately. All numbers are means over 3 random seeds with bootstrap 95% confidence intervals (1,000 resamples), and threshold selection is pre-registered on a disjoint validation split (n = 1,000) not used to fit the logistic head.

### Expected outcome and causal chain

**vs. Basil 1B unmodified self-speculative decoder** — On a hard math item where early denoising passes are high-entropy and self-conditioning later flips several tokens, the unmodified decoder commits a full speculative block because it has no sequence-level risk estimate, producing a wrong final answer at high speed. Our method instead reads the entropy/agreement trajectory and realized commit count, sees a low calibrated q, and falls back to one-token commits or abstains, so we expect a clear accuracy gain concentrated on high-commit-count, high-entropy items, with near-parity on easy items and higher throughput on the confident fast path.

**vs. Energy-Based Diffusion Language Model (EDLM)** — On a sequence where the denoiser is confidently wrong in a consistent direction across passes, EDLM's full-sequence energy still reweights toward a locally plausible but globally incorrect mode, so it spends sampling steps without correcting the commitment. Our method instead detects the low agreement and high late-window entropy that accompany that consistent bias and throttles commit breadth, so we expect CBC to match or beat EDLM on accuracy while showing its advantage specifically on items where agreement is low despite high max-logit, and to reach that accuracy at fewer denoising passes.

**vs. Block Diffusion (BD3-LMs)** — On an out-of-domain multi-hop logic item, BD3-LMs' fixed block structure and noise schedule commit tokens at a rate tuned for in-domain fluency, so a single bad block commitment propagates and the model produces a fluent but wrong chain. Our method instead leaves the denoiser and schedule untouched and gates only the realized commit count using an isotonic-calibrated score, so we expect CBC to preserve BD3-LMs' throughput on confident in-domain items while recovering accuracy on OOD items where the calibrated q drops below the conservative threshold, yielding a visible OOD accuracy gap with in-domain parity.

**vs. DiffuLLaMA-style adapted block-diffusion decoder** — On an adapted decoder whose denoising history has different entropy and agreement statistics than Basil 1B, a calibration layer tuned to Basil's trajectory distribution may not transfer. We expect the commit-budget statistic to remain informative across decoders (positive Spearman rank correlation of q with empirical accuracy on OOD strata) but with a measurable calibration gap, so we report whether the statistic transfers and quantify the gap rather than claiming universal transfer.

### What would falsify this idea

If the commit-count-removed ablation matches full CBC across both in-domain and OOD subsets, or if CBC's accuracy gain over the unmodified Basil decoder is uniform across entropy and agreement strata rather than concentrated on high-commit-count, high-entropy items, then the claimed causal chain from realized commit budget to calibrated gating is not supported and the idea is wrong. Additionally, if the closed-loop recomputation shows q rising under conservative gating enough to re-open the gate prematurely, or if the nominal-vs-effective overwrite rate is high enough that c does not reflect effective budget, the load-bearing assumption is falsified.

## References

1. Basil 1B: Building a Reasoning Diffusion Language Model with Resource-Efficient Training
