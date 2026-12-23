# Mixture-Anchored Latent Decomposition for Twelve-Stem Music Source Separation

## Motivation

DeFormer expands music source separation to 12 instrument-group stems by extending cross-source interaction in a latent representation, but its training objective remains per-stem and never enforces that the separated stems reconstruct the observed mixture. Structurally, this allows the latent outputs to trade off errors across stems: a stem can absorb another stem's energy while improving its own cSDR, and the latent interaction has no observable anchor to the input mixture. The same identifiability gap appears across recent separation systems such as Banquet and query-based separators, where stem queries and decoders are flexible but mixture consistency is not an explicit invariant.

## Key Insight

Enforcing a dual-view mixture-reconstruction invariant on the sum of all latent-decoded stems, together with a permutation-invariant cross-source covariance penalty, ties every latent source estimate to the observed mixture and removes the null-space directions in which per-stem errors can cancel without changing the mixture.

## Method

**What it is.** Mixture-Anchored Latent Decomposition (MALD) is a training and inference wrapper for DeFormer-style latent separators that takes a stereo mixture and a set of 12 instrument-group targets and produces 12 stems whose sum is explicitly constrained to reconstruct the mixture in both complex-STFT and time-domain views. **Explicit load-bearing assumption (stated in plain language):** MALD assumes the 12 DeFormer instrument-group stems are an exhaustive, additive partition of the observed mixture — i.e., no source outside the 12 groups is present and no clipping or nonlinear processing has broken additivity — so that driving the sum of decoded stems to equal x is equivalent to reducing per-stem error rather than absorbing unmodeled residual energy. This assumption is stated as a precondition, not a claim; the residual-energy diagnostic in step 6 measures how far it holds on the evaluation data.

**How it works.**
```pseudocode
Input: mixture x (stereo, T samples), target stems y_1..y_12 (sparse/skewed supervision)
Encoder E(x) -> latent mixture z
Cross-source interaction block I(z) -> latent stem codes z_1..z_12
Decoder D(z_k) -> estimated stem s_k, k=1..12

1. Per-stem supervised loss:
   L_stem = sum_k BCE_mask_k + L1(STFT(s_k), STFT(y_k))
   (BCE_mask_k and L1 are computed only on stems with non-empty supervision;
    empty-target stems contribute 0 to L_stem, matching DeFormer's sparse supervision)

2. Mixture-consistency loss (dual view):
   s_sum = sum_k s_k
   L_mix_td = || s_sum - x ||_2^2 / ||x||_2^2
   L_mix_tf = || STFT(s_sum) - STFT(x) ||_2^2 / || STFT(x) ||_2^2
             (complex-STFT L2; the previous phase-L1 term is removed because
              phase of a sum is not an additive invariant)
   L_mix = lambda_td * L_mix_td + lambda_tf * L_mix_tf

3. Permutation-invariant cross-source penalty:
   For each pair (i,j), compute normalized latent covariance
   C_ij = <z_i, z_j> / (||z_i|| ||z_j||)
   L_pi = mean_{i<j} |C_ij|   (permutation-invariant over stem order)
   Calibration: before training, compute mean |C_ij| on ground-truth stems
   over a 512-example calibration subset of the training set; report this
   value as the co-occurrence floor and use it to set lambda_pi so that
   L_pi does not dominate L_stem (lambda_pi = 0.01 unless the calibration
   floor exceeds 0.1, in which case lambda_pi = 0.001).

4. Total objective:
   L = L_stem + lambda_mix * L_mix + lambda_pi * L_pi

5. Inference refinement:
   After decoding, project stems onto the mixture-consistent affine set:
   s_k <- s_k + (1/12) * (x - sum_j s_j)
   (one closed-form correction; no learned router)

6. Residual-energy diagnostic (evaluation only, not in the loss):
   r = x - sum_k s_k
   report ||r||_2^2 / ||x||_2^2 per track and per stem, and report the
   per-stem energy change induced by step 5, to separate unmodeled-source
   energy from stem error.
```

Hyperparameters: lambda_td = 1.0, lambda_tf = 0.5, lambda_mix = 1.0, lambda_pi = 0.01 (or 0.001 if the calibration floor exceeds 0.1); STFT with 2048-point window and 512 hop; latent dimension inherited from DeFormer; 12 instrument groups as in DeFormer; calibration subset = 512 training examples; training budget = 200k steps, batch size 8, Adam lr 1e-4, 3 random seeds (0, 1, 2); primary ablation run first on a fixed 20-track subset of the held-out set before full-set runs.

**Why this design.** We chose an explicit dual-view reconstruction loss over a learned consistency discriminator because the mixture sum is an exact algebraic invariant of additive source separation, so a discriminator would add parameters without adding information; the cost is that the time-domain and STFT terms must be balanced by fixed weights rather than learned. We chose a permutation-invariant absolute-covariance penalty over a learned disentanglement head because the 12 stems have no canonical ordering and a learned head would re-introduce the very coupling it is meant to remove; the cost is that the penalty is coarse and cannot capture higher-order interactions. We chose a closed-form affine projection at inference over a learned post-hoc refiner because projection is deterministic and cannot trade off per-stem accuracy for mixture fit; the cost is that it distributes residual error uniformly across stems rather than attributing it to the most likely source. This differs from DeFormer, which relies on cross-source interaction alone and has no mixture-consistency term, and from Banquet, whose query-based single decoder has no explicit sum-to-mixture invariant; a domain expert would not describe MALD as a variant of either because the load-bearing mechanism is the algebraic reconstruction constraint, not the interaction architecture or the query interface.

**Why it measures what we claim.** The dual-view reconstruction residual L_mix measures mixture consistency because additive source separation assumes that the observed mixture equals the sum of true stems, making a zero residual equivalent to exact reconstruction; this assumption fails when the mixture contains sources outside the 12 target groups or when clipping/nonlinear processing breaks additivity, in which case L_mix reflects unmodeled residual energy rather than stem error. The permutation-invariant covariance penalty L_pi measures cross-source disentanglement because independent latent source codes have zero pairwise covariance under a zero-mean latent assumption; this assumption fails when two instrument groups are genuinely correlated in the training data (e.g., guitar and piano playing in unison), in which case L_pi penalizes real musical co-occurrence rather than leakage — the 512-example calibration floor quantifies how large this failure mode is. The inference projection measures faithfulness to the observed mixture because it enforces the same additive invariant at test time; this assumption fails when the decoder's stems are already mixture-consistent, in which case the projection is a no-op and provides no additional correction. The residual-energy diagnostic r = x - sum_k s_k measures how much of L_mix is unmodeled-source energy rather than stem error, because it is computed on the observed mixture directly; this assumption fails when the 12 groups are not exhaustive, in which case r is large and the cSDR gain must be read alongside r rather than as pure stem improvement.

## Contribution

(1) A mixture-anchored latent decomposition framework that adds an explicit dual-view (complex-STFT and time-domain) reconstruction invariant and a permutation-invariant cross-source covariance penalty to DeFormer-style latent separators. (2) A design principle showing that additive mixture consistency can be enforced as an algebraic constraint on the sum of all decoded stems rather than as a per-stem objective, with a closed-form inference projection that requires no additional learned parameters. (3) An evaluation protocol for 12-stem separation that reports per-stem cSDR alongside mixture-reconstruction residual and cross-source leakage, exposing error trade-offs hidden by mean cSDR.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | DeFormer held-out 12-target set | Matches beyond-four-stem task and sparse supervision |
| Primary metric | Mean cSDR over 12 stems | Directly measures per-stem separation accuracy |
| Secondary metric | Residual energy ratio ||x - sum_k s_k||^2 / ||x||^2 | Separates unmodeled-source energy from stem error |
| Secondary metric | Per-stem cSDR change induced by inference projection | Isolates projection contribution from training loss |
| Baseline | DeFormer (12-target) | Tests benefit over latent cross-source interaction alone |
| Baseline | Banquet | Tests benefit over query-based single-decoder separation |
| Baseline | Hybrid Transformer Demucs (6-stem) | Tests against complex fixed-stem architecture |
| Baseline | Single-view mixture-consistency on DeFormer backbone | Isolates dual-view and covariance components |
| Ablation-of-ours | MALD without mixture-consistency loss | Isolates the algebraic reconstruction constraint |
| Ablation-of-ours | MALD without covariance penalty | Isolates the permutation-invariant disentanglement term |
| Ablation-of-ours | MALD without inference projection | Isolates training-time vs test-time consistency |
| Ablation-of-ours | MALD with phase-L1 replaced by complex-STFT L2 | Isolates the phase-term fix |

### Why this setup validates the claim

The central claim is that an explicit sum-to-mixture constraint, applied in both complex-STFT and time-domain views, improves 12-target music source separation beyond architectures that rely only on cross-source interaction or query conditioning. DeFormer tests whether MALD beats the same latent-separation backbone without any mixture-consistency term, isolating the contribution of the algebraic invariant. Banquet tests whether a query-based single decoder, which has no explicit sum-to-mixture constraint, is outperformed on the same beyond-four-stem task. Hybrid Transformer Demucs tests whether a much more complex fixed-stem model can be matched or exceeded by a wrapped latent separator. The single-view mixture-consistency baseline (time-domain only, same DeFormer backbone) tests whether the dual-view and covariance components add anything beyond standard mixture-consistent training, so the incremental contribution of each component is isolated rather than assumed. The ablation removing only the mixture-consistency loss while retaining the DeFormer-style backbone and cross-source penalty ensures any gain over it must come from the reconstruction constraint rather than from architecture. Mean cSDR over 12 stems is the right primary metric because the claim is about per-stem separation quality, and a mixture-consistency gain should appear as higher cSDR on stems whose errors are correlated with unmodeled residual energy; a metric that only measured mixture reconstruction would be circular. The residual energy ratio and the per-stem projection-change metric are reported alongside cSDR so that a gain in mixture fit can be distinguished from a gain in stem accuracy. The primary ablation (MALD vs. DeFormer vs. no-consistency) is run first on a fixed 20-track subset of the held-out set, with the full-set runs using 3 seeds (0, 1, 2) and a pre-registered budget of 200k training steps, batch size 8, Adam lr 1e-4.

### Expected outcome and causal chain

**vs. DeFormer (12-target)** — On a case where several instrument groups co-occur and the latent interaction block leaves correlated residual energy in the decoded stems, DeFormer produces stems whose sum deviates from the mixture because it has no explicit reconstruction term. Our method instead penalizes that deviation in both time and complex-STFT views, pushing the decoder toward additive decomposition, so we expect a noticeable cSDR gain over DeFormer concentrated on dense, multi-instrument passages and near parity on sparse passages where the sum is already close. The residual energy ratio is expected to drop more than cSDR rises; if cSDR rises while the residual ratio is unchanged, the gain is not from the reconstruction constraint.

**vs. Banquet** — On a case where a narrow instrument class such as clean acoustic guitar is queried alongside VDBO stems, Banquet produces a query-conditioned estimate that can absorb energy from adjacent sources because its single decoder has no sum-to-mixture invariant. Our method instead anchors all 12 decoded stems to the observed mixture through the dual-view consistency loss and the inference projection, so we expect higher cSDR on narrow-class and guitar/piano targets, with the largest gap where query ambiguity is highest.

**vs. Hybrid Transformer Demucs (6-stem)** — On a case where the mixture contains instruments outside the fixed six-stem set, Demucs produces a residual "other" stem that absorbs unmodeled sources and cannot isolate the 12 DeFormer groups. Our method instead distributes the residual across 12 targets under an explicit mixture constraint, so we expect MALD to approach or exceed Demucs on VDBO stems while clearly outperforming it on the additional instrument groups, with the gap widening as the number of non-VDBO sources increases.

**vs. Single-view mixture-consistency (DeFormer backbone)** — On a case where the time-domain residual is small but the complex-STFT residual is large (e.g., phase mismatch between decoded stems and mixture), the single-view baseline cannot see the discrepancy because it only penalizes the time-domain sum. Our method instead penalizes both views, so we expect a cSDR gain over the single-view baseline concentrated on tracks with high STFT residual, and near parity where the two views agree.

### What would falsify this idea

If the gain over DeFormer and the ablation is uniform across sparse and dense passages rather than concentrated where mixture-sum residuals are largest, or if removing the mixture-consistency loss changes cSDR by no more than noise while the inference projection alone accounts for all improvement, then the central claim that the algebraic reconstruction constraint drives separation quality is wrong. Additionally, if the residual energy ratio is large and the per-stem projection change is large on stems that were already correct, then the constraint is smearing unmodeled residual rather than reducing stem error, and the load-bearing additivity assumption is false on this data.

## References

1. DeFormer: Latent-Based Music Source Separation Beyond Four Stems
2. A Stem-Agnostic Single-Decoder System for Music Source Separation Beyond Four Stems
