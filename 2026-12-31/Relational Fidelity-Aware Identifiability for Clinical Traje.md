# Relational Fidelity-Aware Identifiability for Clinical Trajectory Pretraining

## Motivation

Across EHR modeling, unified trajectory pretraining such as LYNIC and mixed-type event-sequence models such as the transformer MTPP in E1 assume that observed event streams are faithful samples of an underlying physiological process, so the mapping from heterogeneous clinical events to latent trajectory states can remain non-unique. The structural root cause is that these objectives score next-event likelihood without any constraint tying latent trajectory variation to physiological state rather than to documentation artifacts such as copy-forwarded diagnoses and irregular sampling gaps (E3, E8), and without any penalty when linked medication, lab, procedure, and diagnosis streams disagree (E2, E4). Scaling LYNIC to 506.4 million events and 2.09 million stays supplies coverage but no identifiability, relational consistency, or fidelity-aware likelihood, and deviation-detection work such as E5/E7 scores data fidelity only as a separate downstream predictor rather than as a training-time constraint on the trajectory representation.

## Key Insight

A patient's latent trajectory state is identifiable and artifact-invariant exactly when it is the unique minimizer of a likelihood whose event weights are determined by cross-table relational agreement and whose variation along measured artifact-signature directions is penalized, so any alternative latent encoding that explains the same events must also satisfy the same inter-table and artifact constraints.

## Method

**What it is.** RFI-LYNIC (Relational Fidelity-aware Identifiable trajectory pretraining) takes as input a patient stay's multi-table event stream (medication, lab, procedure, diagnosis events with timestamps and values, in MEDS or ESGPT format as in E2) and outputs (a) the LYNIC-style unified trajectory representation, (b) a per-event fidelity weight, (c) a patient-level fidelity score, and (d) a latent trajectory space constrained to be invariant to measured artifact signatures. It modifies the LYNIC pretraining objective rather than adding a post-hoc head.

**Load-bearing assumption (stated explicitly).** The artifact-invariance term assumes that the measured artifact signatures (copy-forward flags, gap z-scores, duplicate-order flags, out-of-range flags) are linearly separable from genuine physiological variation in the latent trajectory space, so that penalizing latent covariance along the artifact subspace A removes documentation noise while preserving disease signal. This assumption is not asserted; it is verified before lambda_inv is committed, by the separability probe and the within-patient contrast construction described in step 7 and in the verification block below. If the probe shows that artifact signatures co-vary with disease progression (as E3/E8 report for copy-forwarded diagnoses and irregular gaps), the constraint is applied only to the within-patient artifact contrast and gated by the fidelity score s, so that stays where artifact signatures track physiology are down-weighted rather than projected out.

**How it works.**

```pseudocode
INPUT: stay events E = {e_1..e_T} with table type t_i in {med, lab, proc, dx},
       time tau_i, value v_i; linked-table join graph J (patient_id, encounter_id, order_id)
PRETRAIN LOOP (per stay):
  1. Encode: z_1..z_T = TransformerEncoder(E)            # LYNIC unified space, >53k concepts
  2. Trajectory state: h_i = GRU(z_1..z_i)               # latent physiological state
  3. Next-event heads: p(t_{i+1}, v_{i+1} | h_i)         # LYNIC discrete + continuous heads
  4. Inter-table relational consistency (RCC):
       for each join edge (i,j) in J across different tables:
         r_ij = || f_table(t_i)(h_i) - f_table(t_j)(h_j) ||^2
       L_RCC = mean_ij r_ij / (1 + r_ij)                # bounded, scale-free
  5. Fidelity score (patient-level):
       a_i = artifact_signature(e_i)                    # copy-forward flag, gap z-score,
                                                         # duplicate-order flag, out-of-range flag
       s = MLP_fid( mean_i h_i , mean_i a_i ) in (0,1)  # learned EHR data-fidelity score
       w_i = sigmoid( alpha * s + beta * (-a_i . theta_a) )   # per-event weight
  6. Fidelity-weighted likelihood:
       L_lik = - sum_i w_i * log p(e_{i+1} | h_i)
  7. Artifact-invariance / identifiability regularizer:
       # A is estimated ONLY from within-patient, within-encounter contrasts where
       # physiology is held fixed: paired duplicate-order and copy-forward events with
       # identical timestamps/values (contrast set C, |C| >= 200 pairs per dataset).
       A = [a_1..a_T]  (artifact design matrix, restricted to within-patient contrasts C)
       L_inv = g(s) * || Cov(h) - P_A Cov(h) P_A^T ||_F^2
       # g(s) = s (fidelity gate): stays where artifact signatures co-vary with disease
       # progression are down-weighted rather than projected out.
       # Separability probe (run once before committing lambda_inv):
       #   train a logistic probe on h to predict a_i; report AUC and the fraction of
       #   held-out clinical-outcome variance lost under the projection P_A; if the
       #   lost-variance fraction exceeds 0.10, restrict A to C and set lambda_inv <= 0.05.
  8. Fidelity supervision (bi-level, following E5/E7):
       L_fid = BCE(s, y_fid)   # y_fid from Shapley-oracle-derived fidelity labels
  9. Total: L = L_lik + lambda_RCC * L_RCC + lambda_inv * L_inv + lambda_fid * L_fid
     (lambda_RCC=0.1, lambda_inv=0.05, lambda_fid=0.2; AdamW, lr 1e-4, 2.09M stays)
OUTPUT: h_i trajectory states, s patient fidelity score, w_i event weights
```

**Why this design.** We chose a bounded, scale-free relational consistency term (L_RCC) over a hard equality constraint across linked tables because clinical streams legitimately disagree in timing and granularity, accepting the cost that residual cross-table disagreement is only softly penalized rather than eliminated. We chose to derive per-event weights w_i from a learned patient-level fidelity score plus explicit artifact signatures rather than from model log-probabilities, because log-probabilities are not calibrated for documentation fidelity (the failure mode named in the calibration literature), accepting the cost of requiring fidelity labels from a Shapley oracle. We chose an explicit artifact-subspace covariance penalty (L_inv) over a learned disentanglement head because the artifact signatures (copy-forward flags, gap z-scores) are measured, not latent, so the penalty operates on an observable subspace rather than asserting independence the data cannot support, accepting the cost that unmeasured artifacts remain unpenalized. Because E3/E8 show that copy-forwarded diagnoses and irregular gaps are themselves generated by the clinical process, we estimate A only from within-patient, within-encounter contrasts where physiology is held fixed and gate L_inv by the fidelity score s, so that stays where artifact signatures track disease progression are down-weighted rather than projected out; the separability probe in step 7 is the concrete check that this assumption holds before lambda_inv is committed. Relative to the LYNIC next-event objective and the mixed-type MTPP of E1, a domain expert would not describe this as a variant of either: neither has a relational consistency term, a fidelity-weighted likelihood, or an artifact-subspace invariance penalty, and the mechanism couples all three inside one training objective rather than composing separate modules.

**Why it measures what we claim.** L_RCC measures inter-table relational consistency because linked medication, lab, procedure, and diagnosis events generated by the same underlying clinical episode should map to compatible latent states under the named assumption that the join graph J correctly identifies events belonging to the same physiological episode; this assumption fails when join keys are missing or mis-linked, in which case L_RCC reflects linkage noise rather than physiological consistency. The per-event weight w_i measures event fidelity because it is a monotone function of a supervised patient-level fidelity score s and measured artifact signatures under the assumption that the Shapley-oracle fidelity labels capture documentation deviations; this assumption fails when the oracle is biased toward task-specific deviations, in which case w_i reflects task relevance rather than fidelity. L_inv measures artifact invariance because it penalizes latent covariance along the within-patient artifact contrast subspace A under the assumption that artifact signatures are linearly separable from physiological variation in the latent space; this assumption fails when copy-forward and irregular-gap signatures co-occur with genuine disease progression, in which case L_inv suppresses physiological signal rather than artifact signal — which is why the separability probe reports the fraction of held-out clinical-outcome variance lost under the projection before lambda_inv is committed. The identifiability claim is operationalized by the latent-recovery test in verification: on a synthetic benchmark with known ground-truth latent trajectory states, we measure recovery error (Procrustes-aligned MSE between recovered and true latents) against a non-identifiable baseline, and on real data we check that two encoders trained with different seeds produce latent spaces whose pairwise distances agree on held-out joins and missingness patterns; the assumption that closes this test is that the optimization landscape has a unique global minimum up to orthogonal transformation and that seed variance is dominated by non-identifiable directions, and the failure mode is that different seeds converge to different local minima that are equally predictive but not related by an orthogonal transform.

## Contribution

(1) RFI-LYNIC, a pretraining objective that couples a bounded inter-table relational consistency term, a Shapley-oracle-supervised patient-level fidelity score that reweights event likelihoods, and an artifact-subspace covariance penalty inside a single LYNIC-style trajectory objective. (2) A design principle that identifiability of latent clinical trajectory states should be enforced through observable artifact subspaces and cross-table join constraints rather than through learned disentanglement heads. (3) An evaluation protocol that tests latent-space uniqueness and artifact invariance under multi-table joins and missingness, operationalized as cross-seed latent distance agreement and artifact-stratified prediction robustness.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | MEDS/ESGPT multi-table stays, linked joins | Matches relational input and join graph assumption |
| Dataset (fallback) | MIMIC-IV in MEDS format | Public fallback if primary joins unavailable |
| Primary metric | Held-out next-event log-likelihood | Directly measures trajectory prediction and fidelity weighting |
| Secondary metric | Procrustes-aligned latent recovery MSE on synthetic ground-truth benchmark | Tests identifiability, not just stability |
| Secondary metric | Brier loss stratified by artifact prevalence (copy-forward, gap irregularity) | Tests whether gains concentrate where artifacts are present |
| Baseline | LYNIC next-event objective | Tests whether added mechanism improves unified trajectory pretraining |
| Baseline | Mixed-type MTPP (E1) | Tests heterogeneous event modeling without relational or fidelity terms |
| Baseline | Long-context EHR model (E3) | Tests whether longer context alone explains gains |
| Baseline | Non-identifiable synthetic baseline (same encoder, no RCC/L_inv) | Isolates identifiability contribution on known ground truth |
| Ablation-of-ours | RFI-LYNIC without L_inv | Isolates artifact-invariance contribution |
| Ablation-of-ours | RFI-LYNIC with L_inv on full marginal A (no within-patient contrast, no s-gate) | Tests the load-bearing separability assumption |
| Ablation-of-ours | RFI-LYNIC with w_i = 1 (no fidelity weighting) | Isolates fidelity-weighting contribution |
| Diagnostic | Logistic probe predicting a_i from h; report AUC and lost outcome-variance fraction under P_A | Directly tests artifact–physiology separability |
| Diagnostic | L_RCC on synthetic data with injected join-graph noise (0%, 5%, 10%, 20% mis-linked edges) | Quantifies linkage-error propagation |
| Diagnostic | Correlation between w_i and oracle fidelity labels across artifact-prevalence strata | Tests fidelity-weight validity |

### Why this setup validates the claim

The central claim is that fidelity-weighted likelihood, relational consistency, and artifact-subspace invariance jointly improve EHR trajectory modeling beyond strong sequential baselines. LYNIC tests whether the proposed objective adds value over the same unified trajectory representation; the mixed-type MTPP tests whether gains are merely from handling discrete and continuous events; and the long-context EHR model tests whether longer context alone explains the effect. The ablation isolates the artifact-invariance regularizer, so a gain over it attributes benefit specifically to the proposed invariance mechanism rather than to extra parameters or fidelity weighting. Held-out next-event log-likelihood is the right primary metric because the method modifies the pretraining likelihood itself: if the mechanism works, it should improve prediction on stays where artifact signatures and cross-table joins are informative, not merely change a downstream head. The synthetic ground-truth benchmark and the separability probe are the concrete checks that the load-bearing assumption — artifact signatures are linearly separable from physiological variation — holds before lambda_inv is committed; the join-noise and w_i-correlation diagnostics test the other two linking assumptions (join-graph correctness and oracle fidelity validity). The falsifiable pattern is a subset-concentrated improvement on artifact-heavy and high-relational-consistency stays, with parity where those triggers are absent.

### Expected outcome and causal chain

**vs. LYNIC next-event objective** — On a stay with copy-forwarded diagnoses and irregular gaps, LYNIC produces confident next-event predictions driven by repeated tokens and timing artifacts because its likelihood treats every event as equally trustworthy. Our method instead downweights artifact-heavy events through w_i and penalizes latent covariance along the within-patient artifact contrast subspace, so the trajectory state is driven more by physiological variation. We expect a noticeable log-likelihood gain on artifact-heavy stays and near-parity on clean stays.

**vs. Mixed-type MTPP (E1)** — On a stay where medication and lab events are linked by the same order but differ in timing and granularity, the MTPP produces inconsistent latent states across tables because it models mixed-type sequences without relational consistency. Our method instead applies L_RCC over linked-table pairs, softly aligning latent states for events from the same clinical episode. We expect a gain concentrated on stays with dense cross-table joins and little or no gain when joins are sparse or missing; the join-noise diagnostic should show L_RCC degrading monotonically as injected mis-link rate rises from 0% to 20%.

**vs. Long-context EHR model (E3)** — On a long stay with many repeated diagnoses and wide time gaps, the long-context model produces predictions that remain sensitive to artificial repetition and irregular spacing because longer context does not remove artifact-driven covariance. Our method instead uses fidelity weights and L_inv to suppress measured artifact signatures while preserving physiological trajectory information. We expect a larger gain on high-irregularity, high-copy-forward stays than on short, clean stays, with the gap growing as artifact prevalence increases.

**vs. Non-identifiable synthetic baseline** — On the synthetic benchmark with known ground-truth latent trajectory states, the baseline recovers latents only up to an arbitrary rotation because nothing ties latent variation to physiological state. Our method adds RCC and the within-patient artifact-contrast penalty, so the recovered latents should have lower Procrustes-aligned MSE and lower seed-to-seed distance disagreement than the baseline.

### What would falsify this idea

If the gain over LYNIC and the MTPP is uniform across clean and artifact-heavy stays rather than concentrated where copy-forward, irregular gaps, and linked-table joins are present, the mechanism is not measuring fidelity or relational consistency as claimed. If removing L_inv does not reduce performance specifically on artifact-heavy stays, or if the separability probe shows more than 10% of held-out outcome variance is lost under the projection P_A, the artifact-invariance claim is unsupported.

## References

1. Learning the dynamics of clinical trajectories during hospitalization
