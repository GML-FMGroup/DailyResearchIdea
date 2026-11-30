# Monotone Credit Calibration for Privileged On-Policy Distillation in Retrieval-Augmented Generation

## Motivation

Across the distillation-for-RAG literature, supervision quality is assumed to be a teacher-side information problem: give the teacher more gold evidence and the student should improve. The privileged OPD analysis (arxiv:2611.36826) falsifies this at the meta level — a more informed teacher can produce less useful supervision (F1 drop of 2.05 on HotpotQA), and gradient-coherence between OPD and supervised fine-tuning is only a correlational diagnostic (93.8–99.3% gap contraction when answer sequences are matched), not a designed invariant. The structural root cause is that the teacher-to-student credit operator is uncalibrated: teacher credit is computed in the teacher's belief space but applied to the student's sampled-token answer space, so belief refinement does not monotonically improve the credit signal. Domain-specific RAG distillation (e2d81c0afa147b59df37413b71a6c576c762419f) inherits the same uncalibrated teacher-student transfer when a large LLM teacher distills re-ranking knowledge into a BERT student.

## Key Insight

Privileged supervision is only monotone in belief refinement if the teacher's added-evidence credit is first projected into the student's sampled-answer space and then admitted only when a held-out consistency probe certifies that the projected credit agrees in sign with the student's own improvement — turning credit compatibility from an observed correlation into a designed, gated invariant.

## Method

**What it is.** We introduce MCC-OPD (Monotone Credit Calibration for On-Policy Distillation), a credit-assignment operator for privileged OPD in RAG. Inputs: a student policy π_s, a privileged teacher π_t with gold evidence e, a set of on-policy student samples y ~ π_s(·|q, R) over retrieved context R, and a small held-out consistency probe set D_c. Output: a per-token calibrated credit vector c_t that replaces the fixed OPD reward, plus a binary admission mask.

**Load-bearing assumption (stated explicitly).** The mechanism rests on the assumption that the privileged teacher's added-evidence log-prob shift delta[k] can be mapped to a student-usable credit direction by a projection fitted on a calibration split, and that the resulting projected credit is stable enough to be re-estimated every 200 steps. We do not assume this mapping is linear; instead, we fit a token-conditional, sequence-level projection (defined in Phase 2) and treat the coherence gate (Phase 3) as the primary admission mechanism, with projection serving as an optional preconditioner. The validity of the projection is measured empirically via the R² of the fit and residual analysis on evidence-conflict vs. consistent cases (reported in the experiment).

**How it works.**

```pseudocode
# Phase 1: on-policy sampling
for each query q with retrieved context R and gold evidence e:
    y ~ pi_s(. | q, R)                      # student's own sampled answer

# Phase 2: answer-space projection of privileged credit
# Teacher scores the student's tokens with and without gold evidence.
# Project the *difference* (the privileged credit) onto the student's answer space.
for token position k in y:
    s_with[k]  = log pi_t(y_k | q, R, e, y_<k)      # privileged teacher
    s_without[k]= log pi_t(y_k | q, R,    y_<k)      # unprivileged teacher
    delta[k]   = s_with[k] - s_without[k]            # raw privileged credit
# Projection layer P: a token-conditional, sequence-level linear map
# conditioned on the sampled prefix y_<k. For each position k, P_k is a
# low-rank matrix of rank r=8 (chosen by 5-fold CV on the calibration split)
# that regresses delta[k] onto the student's own log-prob shift under e:
#   P_k = U_k V_k^T, where U_k (d x r) and V_k (r x d) are fit by ridge
#   least squares (lambda = 1e-3) on 2,048 calibration queries, with the
#   prefix y_<k encoded as a fixed 64-dim feature (mean of token embeddings
#   in y_<k) that gates the low-rank factors via a 2-layer MLP (hidden=128,
#   GeLU) producing the r-dimensional coefficients.
    delta_proj[k] = P_k @ delta[k]                   # answer-space projected credit

# Phase 3: compatibility gate from layer-wise gradient coherence
# On the held-out probe D_c, compute layer-wise gradient coherence between
# the projected-credit gradient and the student's held-out improvement gradient.
# D_c is a stratified probe set of fixed size 512 (stratified by single-hop,
# multi-hop, and evidence-conflict subsets). Coherence is computed on a fixed
# random subset of 4 layers (out of L) to reduce cost; the sensitivity of
# coh_bar to probe size is reported in the experiment.
for each probe (q, R, e) in D_c:
    g_credit[l] = grad_l( -sum_k delta_proj[k] * log pi_s(y_k) )   # per layer l in L_sub
    g_held[l]   = grad_l( CE(pi_s, y*) )                            # held-out target
    coh[l]      = cos(g_credit[l], g_held[l])
coh_bar = mean_{l in L_sub} coh[l]                      # scalar coherence estimate
# Gate: admit projected credit only if coherence exceeds a threshold tau.
# tau = 0.15, set by 5-fold cross-validation on the calibration split;
# the tau grid {0.05, 0.10, 0.15, 0.20, 0.25} is pre-registered.
if coh_bar >= tau:
    c_t[k] = delta_proj[k]                               # admit
    mask   = 1
else:
    c_t[k] = 0                                           # reject
    mask   = 0

# Phase 4: calibrated OPD update
loss = - sum_k mask * c_t[k] * log pi_s(y_k)
update pi_s with loss; re-estimate P_k and coh_bar every 200 steps.
```

**Why this design.** We chose an explicit answer-space projection layer P over the unprojected privileged credit (delta) because the privileged teacher's added-evidence signal lives in the teacher's belief space and is not a valid gradient direction for the student's sampled tokens — a domain expert would recognize this as the same failure mode the OPD paper identifies (arxiv:2611.36826), and the projection is a distinct mechanism from reward rescaling, which the paper shows is insufficient. We chose a layer-wise gradient-coherence gate over a scalar reward-magnitude gate because coherence is a directional (sign) quantity that directly tests whether the credit points toward the held-out improvement, whereas magnitude only tests scale; the trade-off is that coherence estimation requires a held-out probe set and per-layer gradients, which adds compute cost (roughly 2x forward passes on D_c) and requires D_c to be representative. We chose a hard binary admission gate over soft reweighting because a soft weight still lets incompatible credit leak into the update, and the OPD paper's finding that answer-aware selection helps only when it targets the active bottleneck suggests that partial admission reintroduces the same failure; the cost is that a mis-set threshold tau can reject useful credit. We chose to refit P_k and coh_bar every 200 steps over a single fixed projection because the student distribution drifts during training; the cost is a periodic recalibration overhead.

**Why it measures what we claim.** The projected credit delta_proj measures privileged-credit compatibility because the token-conditional projection P_k assumes the teacher's added-evidence log-prob shift is locally linearly related to the student's own log-prob shift under the same evidence, conditioned on the sampled prefix; this assumption fails when the privileged evidence changes the teacher's answer distribution nonlinearly (e.g., when gold evidence contradicts the retrieved context), in which case delta_proj reflects the teacher's belief update rather than a student-usable credit direction. The layer-wise coherence coh_bar measures monotone-consistency under belief refinement because mean cosine similarity between the credit gradient and the held-out improvement gradient assumes that a credit signal that improves the held-out objective must share gradient direction with it; this assumption fails when the held-out target y* is itself noisy or when the probe set D_c is not drawn from the same retrieval distribution, in which case coh_bar reflects probe-set alignment rather than true supervision monotonicity. The binary gate mask measures the admission decision because thresholding coh_bar at tau assumes the coherence-to-improvement relationship is monotone above tau; this assumption fails near the threshold where small gradient perturbations flip the decision, in which case mask reflects threshold sensitivity rather than a stable compatibility verdict.

## Contribution

(1) A calibrated credit-assignment operator (MCC-OPD) that composes an answer-space projection layer with a layer-wise gradient-coherence gate, replacing the fixed privileged-OPD reward with a student-distribution-aware credit function that admits or rejects supervision per sample. (2) A design principle for privileged distillation in RAG: credit compatibility must be certified on a held-out probe before admission, because teacher-side information quality alone does not guarantee monotone supervision. (3) A reusable calibration procedure (ridge-fit projection plus periodic coherence re-estimation) that can be attached to existing privileged-OPD pipelines without changing the teacher or student architecture.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | HotpotQA multi-hop QA | Paper shows privileged OPD F1 drop here |
| Primary metric | Answer F1 | Directly captures supervision usefulness |
| Baseline | Privileged OPD (gold evidence, unprojected) | Tests whether projection fixes incompatible credit |
| Baseline | Reward-rescaled privileged OPD | Tests whether rescaling alone suffices |
| Baseline | Supervised fine-tuning | Gradient-coherence reference point |
| Baseline | Answer-space projection alone (no gate) | Head-to-head against the closest existing mechanism named in arxiv:2611.36826 |
| Baseline | Answer-aware selection alone (no projection) | Head-to-head against the second closest existing mechanism named in arxiv:2611.36826 |
| Ablation-of-ours | MCC-OPD without coherence gate | Isolates gate contribution from projection |
| Ablation-of-ours | MCC-OPD with linear projection (rank r=1, no prefix conditioning) | Tests whether token-conditional projection is load-bearing |
| Diagnostic | R² of ridge fit and residual analysis on evidence-conflict vs. consistent cases | Grounds the projection's validity empirically |
| Diagnostic | Probe-set-shift stress test: perturb D_c (e.g., swap 20% of probes with out-of-distribution queries) and report gate-decision stability | Tests the coherence-to-improvement equivalence |

### Why this setup validates the claim

The central claim is that privileged OPD's added-evidence signal is misaligned with the student's sampled-token gradient, and that projecting that credit into answer space plus a coherence-based admission gate recovers the benefit the raw signal loses. HotpotQA is the right testbed because the source paper reports its largest counterintuitive degradation there (gold evidence reducing F1), giving a concrete failure locus to reverse. The unprojected privileged OPD baseline tests sub-claim one: that raw delta is an invalid gradient direction. The reward-rescaled baseline tests sub-claim two: that the fix is directional, not scalar, so magnitude correction should leave the failure intact. Supervised fine-tuning anchors the gradient-coherence comparison, since the paper shows SFT and OPD coherence gaps contract when answer sequences are matched. The answer-space-projection-alone and answer-aware-selection-alone baselines provide head-to-head comparisons against the two closest existing mechanisms the paper names, testing whether MCC-OPD's gate produces a qualitatively different admission pattern (e.g., rejects credit on evidence-conflict cases where projection-only admits it). The no-gate ablation isolates whether projection alone suffices or the compatibility gate is load-bearing. The linear-projection ablation tests whether the token-conditional, prefix-conditioned projection is necessary. The R² and residual diagnostic grounds the projection's validity empirically rather than asserting linearity. The probe-set-shift stress test operationalizes the coherence-to-improvement equivalence by measuring gate-decision stability under distribution shift. Answer F1 is the right metric because the predicted effect is a supervision-quality reversal, not a calibration or latency effect; F1 moves directly with whether admitted credit improves student answers.

### Expected outcome and causal chain

**vs. Privileged OPD (gold evidence, unprojected)** — On a multi-hop case where gold evidence contradicts or reframes the retrieved context, the baseline scores the student's sampled tokens with a teacher whose answer distribution has shifted into belief space, producing incompatible credit that pulls the student toward tokens it did not sample and cannot reach. Our method projects the privileged difference onto the student's own log-prob shift, so the credit direction becomes reachable, and the coherence gate rejects credit that does not point at held-out improvement. We expect a noticeable F1 gain concentrated on multi-hop and evidence-conflict subsets, with near-parity on single-hop cases where raw and projected credit coincide.

**vs. Reward-rescaled privileged OPD** — On the same contradiction case, the rescaled baseline adjusts the magnitude of the incompatible credit but preserves its direction, so the student is pushed harder along a gradient that does not align with its answer space; the paper's matched interventions already show rescaling alone is insufficient. Our method changes direction via projection rather than scale, and gates on cosine coherence with the held-out improvement gradient. We expect the rescaled baseline to track unprojected OPD closely, while ours separates from both, with the gap largest where the raw coherence is most negative.

**vs. Supervised fine-tuning** — On cases where the student's sampled answer diverges from the gold answer, SFT supervises teacher-answer tokens the student never produced, giving high-coherence but off-policy credit; the paper notes this coherence gap contracts when answer sequences are matched. Our method keeps on-policy sampling but admits only projected, coherence-passing credit, so it should retain SFT's coherence while preserving on-policy reachability. We expect our method to match SFT on easy cases and exceed it where on-policy sampled answers are correct but SFT's teacher tokens differ, visible as an advantage on the sampled-correct-but-different subset.

**vs. Answer-space projection alone (no gate)** — The projection-only baseline applies delta_proj without the coherence gate, so it admits credit even when the projected direction is incompatible with held-out improvement. We expect projection-only to improve over unprojected OPD but to admit incompatible credit on evidence-conflict cases where coh_bar < tau, leading to a smaller F1 gain than MCC-OPD. The admission-pattern analysis should show MCC-OPD rejecting credit on a subset of cases where projection-only admits it, and those rejected cases should correlate with lower F1 under projection-only.

**vs. Answer-aware selection alone (no projection)** — The selection-only baseline filters tokens by answer-awareness but does not project the credit into the student's answer space, so it retains the belief-space misalignment. We expect selection-only to show limited gains, and MCC-OPD to outperform it by combining projection with gated admission, with the largest gap on evidence-conflict subsets where the raw credit direction is most misaligned.

**vs. MCC-OPD without coherence gate** — The no-gate ablation isolates the gate's contribution. If the no-gate ablation matches full MCC-OPD, the coherence gate is inert and the central monotone-consistency claim is wrong. We expect the no-gate ablation to underperform full MCC-OPD on evidence-conflict subsets, confirming the gate is load-bearing.

**vs. MCC-OPD with linear projection (rank r=1, no prefix conditioning)** — This ablation tests whether the token-conditional, prefix-conditioned projection is necessary. We expect the linear-projection variant to underperform full MCC-OPD, especially on cases where the teacher's added-evidence shift is nonlinear (evidence-conflict cases), supporting the need for the token-conditional projection.

### What would falsify this idea

If the gain over unprojected privileged OPD is uniform across single-hop, multi-hop, and evidence-conflict subsets rather than concentrated where the predicted incompatible-credit failure occurs, the projection-and-gate mechanism is not doing what we claim. Equally, if the no-gate ablation matches full MCC-OPD, the coherence gate is inert and the central monotone-consistency claim is wrong. Additionally, if the probe-set-shift stress test shows gate decisions are unstable under minor perturbations of D_c, the coherence-to-improvement equivalence is not robust and the gate is not a justified invariant.

## References

1. More Informed Teachers, Less Reliable Supervision: An Empirical Analysis of Privileged On-Policy Distillation for Retrieval-Augmented Generation
