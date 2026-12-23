# Condition-Invariant DeFormer via Acoustic-Environment Adversarial Training and Cross-Room Consistency

## Motivation

DeFormer's sparse/skewed-supervision recipe is validated on a held-out set drawn from the same target taxonomy and recording conditions, so its learned separation operator may partially encode recording-condition cues (room acoustics, microphone geometry, ensemble placement) rather than solely instrument-identity cues; the paper's 6.59 dB mean cSDR over 12 targets is measured within a single condition distribution. Similarly, Banquet's query-based single-decoder evaluation on MoisesDB (24.9 M parameters) does not test whether its query-conditioned separation transfers across rooms or ensembles. Across both, isolated-stem labels are treated as condition-specific ground truth, leaving the invariance of the supervised stem targets unestablished and never constrained—a structural gap that persists regardless of architecture depth or stem count.

## Key Insight

Recording-condition information and instrument-identity information are separable in the latent space of a latent-based separator because the same instrument stem appears under multiple acoustic conditions in multitrack data, so an adversarial condition classifier applied to the separator's latent representation forces that representation to retain only condition-invariant instrument cues while a consistency loss aligns stem estimates across simulated acoustic conditions.

## Method

## What it is
We introduce **CID-DeFormer** (Condition-Invariant DeFormer), a training objective and latent-regularization wrapper for DeFormer's latent-based 12-stem separator. It takes a stereo mixture plus its isolated stems and condition metadata (room impulse response, microphone geometry, ensemble layout) and outputs stem estimates whose latent representation is adversarially stripped of recording-condition information and whose predictions are consistent across simulated acoustic conditions.

**Load-bearing assumption (stated explicitly):** the method assumes that recording-condition information and instrument-identity information are *linearly separable* in DeFormer's 512-d latent space, so that a rank-256 linear projector `P` can isolate a condition-free subspace `P(z)` while the residual `z - P(z)` absorbs condition cues without absorbing instrument cues. This assumption is not established by DeFormer, Banquet, or The Spheres; it is therefore treated as a hypothesis that the diagnostics in the experiment section test directly (linear probes on `z` for condition and instrument labels, singular-value spectrum of `P`, and projector-rank sweep). If the assumption fails, the expected symptom is that `P(z)` loses instrument-identity variance along with condition variance, which the ablation and probe diagnostics are designed to detect.

## How it works

```pseudocode
# Inputs: mixture x, isolated stems s_1..s_12, condition metadata c (room RIR, mic geometry, ensemble layout)
# Model: DeFormer encoder E, latent source representation z = E(x), decoder D -> 12 stems
# Auxiliary modules: condition classifier C_cond (gradient-reversal), condition-invariance projector P

for each training batch:
  1. z = E(x)                                    # latent representation, dim 512
  2. s_hat = D(z)                                # 12-stem estimate
  3. L_sep = mean_cSDR_loss(s_hat, s)            # DeFormer's sparse/skewed-supervision loss (unchanged)

  4. Condition adversarial branch:
     c_hat = C_cond(GRL(z, lambda=1.0))          # GRL = gradient reversal layer
     L_cond = CE(c_hat, c)                       # cross-entropy on condition label
     # GRL forces E to produce z from which C_cond cannot recover c
     # C_cond = 2-layer MLP (512 -> 256 -> n_cond), GeLU, spectral norm on both layers,
     #   updated at 0.5x the learning rate of E

  5. Simulated-condition consistency branch:
     x' = A(x; c')                              # augment: convolve with a different RIR from the
                                                #   room pool, perturb mic geometry (gain/delay), resample
                                                #   ensemble layout; c' != c
     z' = E(x')
     s_hat' = D(z')
     L_cons = || P(z) - P(z') ||_2^2            # consistency on condition-invariant projection
     # P = linear projection 512 -> 256 (rank <= 256), trained to maximize condition prediction
     #     from z - P(z) (i.e., P removes the subspace C_cond can read)
     # C_res = 2-layer MLP (256 -> 128 -> n_cond), GeLU, predicts c from z - P(z)

  6. L_total = L_sep + alpha * L_cond + beta * L_cons    # alpha=0.1, beta=0.5 (tuned on dev)
     update E, D, C_cond, C_res, P via gradient descent; GRL flips sign on C_cond branch
```

**Condition augmentation `A(x; c')`**: convolve the mixture with a randomly drawn room impulse response from a pool of measured RIRs (The Spheres dataset's per-instrument-position RIRs, 23 microphone positions, plus simulated shoebox RIRs with RT60 sampled uniformly in [0.2, 1.5] s), apply random microphone gain/delay perturbations within a ±3 dB / ±5 ms range, and re-pan the ensemble layout via a 2×2 mixing matrix with entries drawn from a zero-mean Gaussian (std 0.3) and column-normalized. The isolated stems are augmented identically so `s'` remains a valid target. Augmentation is applied with probability 0.5 per training example; when applied, exactly one RIR is drawn and the same RIR/gain/delay/mixing parameters are applied to all 12 stems of that example.

**Condition-invariance projector `P`**: a learned linear map (latent dim 512 → 256, rank ≤ 256) trained jointly with a residual condition classifier `C_res` that predicts `c` from `z - P(z)`; `P` is trained to minimize `L_cond` on the residual, so the subspace `P(z)` is pushed to be condition-free while the residual absorbs condition information. `L_cons` then penalizes differences in `P(z)` across conditions. `P` is initialized as the top-256 right singular vectors of the initial latent covariance (computed once over 2,048 training mixtures before step 1) and is not re-orthogonalized during training; its singular-value spectrum is logged every 500 steps for the diagnostic in the experiment section.

**Condition-label construction**: `c` is a discrete label over the Cartesian product of (room id, microphone-position cluster, ensemble-layout id), with microphone positions clustered into 4 groups by k-means on the 23 measured positions' RIR features. `n_cond` is the number of observed combinations in the training split (reported per split).

## Why this design
We chose a gradient-reversal adversarial classifier over a simple condition-normalization layer because normalization can only remove additive/multiplicative condition effects and cannot remove condition information encoded nonlinearly in latent geometry; the cost is adversarial training instability, which we mitigate with a two-timescale update (C_cond updated at 0.5× the rate of E) and spectral normalization on C_cond. We chose the residual projector `P` over directly penalizing `||z - z'||` because direct latent consistency would also suppress legitimate instrument-identity variation that co-varies with condition (e.g., a cello's timbre under a close mic vs. a hall mic); the cost is an extra linear module whose capacity must be bounded (rank ≤ 256) to avoid absorbing instrument information. We chose simulated-condition augmentation over collecting paired multi-condition recordings because paired data for all 12 target groups is unavailable in DeFormer's sparse/skewed-supervision setting; the cost is a sim-to-real gap that we bound by including measured RIRs from The Spheres dataset alongside simulated ones. A domain expert would not describe this as a variant of standard domain-adversarial training (Ganin et al.) alone because the residual projector `P` decouples the condition-invariant subspace from the condition-carrying subspace, which standard GRL does not do—standard GRL makes the entire latent condition-invariant, destroying instrument-identity information that co-varies with recording condition.

## Why it measures what we claim
`L_cond` (the cross-entropy of `C_cond` on `z`) measures **condition leakage** in the learned separation representation because the assumption is that if `C_cond` can recover the room/microphone label from `z` above chance, then the separator's latent geometry contains condition-specific structure that can confound instrument-identity cues; this assumption fails when condition labels are correlated with instrument labels in the training set (e.g., one ensemble recorded only in one room), in which case `L_cond` reflects instrument-condition confounding rather than pure condition leakage. `L_cons` on `P(z)` measures **condition invariance of the separation operator** because the assumption is that `A(x; c')` produces a valid mixture whose true stem decomposition is the identically augmented `s'`, so a condition-invariant separator must yield the same projected latent; this assumption fails when the augmentation `A` introduces artifacts (clipping, phase discontinuity from RIR convolution) that the separator legitimately responds to, in which case `L_cons` reflects artifact sensitivity rather than condition sensitivity. The cross-room held-out cSDR gap (same instrument taxonomy, different room/ensemble) measures **generalization of instrument-identity separation** because the assumption is that the held-out condition distribution is disjoint from training in room/microphone but matched in instrument taxonomy; this assumption fails when the held-out set also shifts instrument class priors, in which case the gap reflects taxonomy shift rather than acoustic-condition shift. The linear-probe accuracies on `z` for condition and instrument labels measure **separability of the two factors in latent space** because the assumption is that a linear probe's accuracy tracks the linear accessibility of each factor; this assumption fails when the probe is under-regularized or the latent is non-Gaussian, in which case probe accuracy reflects probe capacity rather than latent structure. The singular-value spectrum of `P` measures **how much latent variance the projector claims** because the assumption is that condition-related directions are low-rank; this assumption fails when condition and identity variance are spread across the same directions, in which case the spectrum shows no clear separation and the rank-256 bound is arbitrary rather than justified.

## Contribution

(1) CID-DeFormer, a condition-invariance training framework for latent-based multi-stem music source separation that combines a gradient-reversal condition classifier with a residual condition-invariance projector and simulated-condition consistency, producing a latent representation that separates condition-carrying from instrument-carrying subspaces. (2) A design principle for sparse/skewed-supervision multi-stem separation: condition-invariance regularization must be applied to a projected subspace rather than the full latent, because instrument-identity and recording-condition cues co-vary in sparse supervision and full-latent invariance destroys identity information. (3) A cross-room, cross-ensemble evaluation protocol using orchestral multitrack data with controlled microphone geometry (The Spheres dataset) to measure the condition-transfer gap of 12-stem separators.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | The Spheres multitrack orchestral recordings | Provides measured RIRs and controlled multitrack mixtures |
| Primary metric | Mean cSDR on held-out rooms | Directly measures instrument-identity separation quality |
| Baseline | DeFormer (12-stem) | Tests whether condition invariance improves over original latent separator |
| Baseline | Banquet | Tests query-based stem-agnostic separation under condition shift |
| Baseline | Hybrid Transformer Demucs | Tests a strong fixed-stem separator under condition shift |
| Ablation-of-ours | CID-DeFormer without residual projector P | Isolates whether P preserves instrument identity while removing condition |

### Why this setup validates the claim

The central claim is that condition-invariant latent regularization improves 12-stem music source separation when recording conditions shift, without destroying instrument-identity cues. The Spheres dataset is the right testbed because it supplies measured per-instrument-position RIRs and controlled multitrack mixes, so we can construct a training condition distribution and a disjoint held-out room/microphone distribution while keeping the instrument taxonomy matched. Mean cSDR is the right primary metric because it directly measures separation fidelity of the predicted stems, and the predicted effect is specifically a reduction in the cross-room generalization gap rather than an improvement on matched conditions. DeFormer tests whether our wrapper improves the underlying latent separator it was designed for; Banquet tests whether a query-based stem-agnostic system already handles condition shift; Hybrid Transformer Demucs tests a strong fixed-stem baseline. The ablation without P is the key falsification control: if removing P does not hurt instrument-identity preservation, then the residual-projector mechanism is not doing the work we claim.

### Expected outcome and causal chain

**vs. DeFormer (12-stem)** — On a held-out room where the same instrument group is recorded with a different RIR and microphone geometry, DeFormer produces stem estimates whose latent geometry still encodes room-specific structure, so adjacent-source bleeding and timbral confusion increase because its encoder has no incentive to discard condition information. Our method instead applies the gradient-reversal classifier and residual projector so that P(z) is pushed to be condition-free while the residual absorbs condition cues, and L_cons aligns P(z) across simulated conditions. We expect a noticeable cSDR gap over DeFormer concentrated on the cross-room subset, with near-parity on matched-condition mixtures.

**vs. Banquet** — On a mixture containing narrow instrument classes such as clean acoustic guitar under a shifted room, Banquet's query-based single-decoder setup can separate the requested stem but its query representation is not explicitly regularized against recording-condition variation, so condition-specific cues can leak into the query-to-stem mapping and cause bleeding or missed onsets. Our method adds condition-invariance regularization on the shared latent representation, so the separation operator is encouraged to respond to instrument content rather than room acoustics. We expect CID-DeFormer to show a larger advantage on cross-room narrow-class subsets than on the standard VDBO stems, where Banquet is already strong.

**vs. Hybrid Transformer Demucs** — On a held-out ensemble layout with perturbed microphone gains and delays, Demucs's fixed-stem separator has no mechanism to distinguish condition-driven latent variation from instrument-driven variation, so its predictions drift when the same instrument appears under a new acoustic condition. Our method uses simulated-condition augmentation with identically augmented targets and penalizes projected-latent differences, so the separator is trained to produce consistent projected representations across conditions. We expect the largest gains on the cross-condition subset and on stems whose timbre is most room-sensitive, with smaller differences on matched-condition mixtures.

### What would falsify this idea

If CID-DeFormer's gain over DeFormer is uniform across matched-condition and cross-room subsets rather than concentrated on the cross-room subset, or if removing the residual projector P does not reduce instrument-identity preservation while still lowering condition leakage, then the central claim that condition-invariant latent regularization specifically improves cross-condition instrument separation would be wrong.

## References

1. DeFormer: Latent-Based Music Source Separation Beyond Four Stems
2. A Stem-Agnostic Single-Decoder System for Music Source Separation Beyond Four Stems
