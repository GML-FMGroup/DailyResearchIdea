# Iteration-Indexed Fidelity Certificates for Closed-Loop Agent Environment Post-Training

## Motivation

Closed-loop environment-generation pipelines such as EnvOpt (arxiv:2611.41901) improve a target agent by repeatedly turning observed behavior into executable training environments, but their consistency between behavioral-map intent, executable realization, and realized learning outcome is asserted only per round and is never certified across rounds; because the target model changes each iteration, a round that was faithful at iteration k can silently become unfaithful at k+1 with no signal that the loop has drifted. This is a structural gap, not a local bug: the loop has no carried state that makes fidelity a monotone invariant of the iteration index, so the diagnostic feedback that drives context refinement is never itself checked against realized outcomes and can compound rather than correct error.

## Key Insight

Fidelity of a closed-loop environment pipeline can be made an iteration-indexed, non-increasing divergence by treating each round's intent-to-outcome gap as a carried certificate and admitting a context-refinement update only when a paired, same-target comparison shows the gap does not grow — turning a per-round property into an invariant of the whole trajectory.

## Method

**What it is.** We introduce CIF (Certified Iteration Fidelity), a wrapper around a closed-loop environment post-training pipeline (EnvOpt-style) that emits, at every iteration k, a per-target-pattern fidelity certificate D_k between the behavioral-map intent and the realized learning outcome, and admits context-refinement updates only through an acceptance test that keeps D_k non-increasing within a reported confidence interval. Inputs: target agent M_k, a behavioral map B_k over its traces, a training-target specification T_k, and a candidate environment generator G. Outputs: an accepted environment set E_k, an updated agent M_{k+1}, and a certificate sequence {D_0, D_1, ...} with per-round acceptance decisions and per-pattern confidence intervals.

**How it works.**

```pseudocode
# iteration k, target model M_k, tolerance tau=0.01, margin delta=0.005, probe size n=1024 (sized to feature-cell count; see line 5)
1. B_k  <- build_behavioral_map(M_k, traces)          # recurring failure/behavior patterns
2. T_k  <- select_targets(B_k)                        # intent: which patterns to train on
3. E_k  <- G.realize(T_k)                             # executable environments
4. # --- fidelity measurement on a held-out probe set ---
5. P_k  <- disjoint_probe_set(M_k, n)                 # never used by G; n chosen so per-cell sampling SE < delta/2
6. for each e in E_k:  r_e <- rollout(M_k, e) on P_k   # realized outcome
7. for each target pattern p in T_k:
       D_k[p] <- d( intent_signature(T_k,e,p),
                    outcome_signature(r_e,p) )   # TV distance in [0,1] per pattern
       CI_k[p] <- bootstrap 95% CI over P_k (B=1000 resamples)
   D_k <- mean_p D_k[p]                               # scalar summary for reporting
8. # --- paired acceptance test for the refinement step ---
9. G'    <- context_refine(G, feedback={D_k[p], CI_k[p]}, history)   # candidate generator update
10. E'_k <- G'.realize(T_k)
11. D'_k[p], CI'_k[p] <- measure as in 6-7 using the SAME P_k and M_k
12. accept G <- G' iff for all p in T_k:  upper(CI'_k[p]) <= upper(CI_k[p]) + delta
13. else:                     reject; keep G; record D_k (no growth)
14. M_{k+1} <- train(M_k, E_k);  k <- k+1;  go to 1
```

Intent and outcome signatures are fixed-length vectors over the same feature basis extracted from the behavioral map (pattern id, trigger context bucket, expected action class); d is total-variation distance between normalized histograms, so each D_k[p] is bounded in [0,1] by construction. The probe size n is set from the number of occupied feature cells C in the signature basis as n = ceil(4C / delta^2) so that the per-cell binomial standard error sqrt(p(1-p)/n) is at most delta/2 = 0.0025; for a basis with C=64 occupied cells this gives n=1024, and the bootstrap CI on the TV distance is computed over the same P_k. Before the certificate is trusted for a new target family, we run a one-time sufficiency calibration: we construct a held-out set of 128 oracle-labeled intent-outcome pairs (human or scripted ground-truth realization) and check that D_k[p] ranks these pairs consistently with the oracle label (Spearman rho >= 0.7); if rho falls below 0.7, the signature basis is declared insufficient for that target family and the certificate is reported as uncalibrated rather than used for acceptance.

**Why this design.** We chose a paired same-target acceptance test (lines 9–13) over comparing D_k to D_{k-1} because the target model changes between rounds, so cross-round differences confound fidelity drift with legitimate model improvement; the cost is that each round needs a second environment realization and rollout pass, roughly doubling per-round compute. We chose a held-out probe set P_k disjoint from the generator's inputs over reusing training traces because reusing traces lets the generator fit the very distribution it is scored on, which would make D_k measure memorization rather than intent-outcome agreement; the cost is a larger probe (n=1024 rather than 64) and therefore more rollout compute, which is why the acceptance margin delta is set above the probe's per-cell sampling noise floor and the acceptance test uses the upper confidence bound rather than the point estimate. We chose total-variation distance over a learned discriminator because TV distance is bounded and interpretable per round and requires no auxiliary training that could itself drift; the cost is coarser resolution on fine-grained behavioral differences. A domain expert would not describe this as an EnvOpt variant: EnvOpt's context refinement consumes feedback unconditionally, whereas CIF makes the refinement step gated by a measured, bounded divergence on a probe the generator never sees — the certificate, not the feedback, is the object that carries across iterations.

**Why it measures what we claim.** The quantity D_k[p] measures intent-outcome fidelity for pattern p because the assumption A1 that the behavioral-map signature basis is a sufficient statistic for T_k makes histogram agreement equivalent to faithful realization; this assumption fails when a target pattern is expressible in the signature basis but its correct execution requires context features outside that basis, in which case D_k[p] reflects surface pattern matching rather than true training intent — which is why we add the one-time sufficiency calibration (Spearman rho >= 0.7 against 128 oracle-labeled pairs) and report the certificate as uncalibrated when it fails. The paired acceptance ratio upper(CI'_k[p]) − upper(CI_k[p]) measures iteration-robustness of refinement because the assumption A2 that P_k is exchangeable with the post-training evaluation distribution makes a non-increase on P_k transfer to the next round; this assumption fails when the agent's policy shift after training changes the probe's coverage, in which case the ratio reflects probe staleness rather than genuine robustness, and we detect this by re-drawing P_k each round from the current M_k's trace distribution and reporting the probe-coverage overlap with the previous round. The disjointness of P_k measures non-circularity of the certificate because the assumption A3 that G has no access to P_k makes D_k an out-of-sample quantity; this fails under data leakage between trace collection and probe construction, in which case D_k reflects in-sample fit, which is why the trace-reuse ablation is the direct test of A3.

## Contribution

(1) A certified closed-loop post-training framework (CIF) that carries an iteration-indexed, bounded fidelity divergence and admits context-refinement updates only through a paired same-target acceptance test, making non-increasing fidelity an invariant of the loop trajectory rather than a per-round claim. (2) A design principle — paired same-target comparison with a disjoint probe set — that separates genuine fidelity drift from legitimate model improvement, which unconditional feedback-driven refinement cannot distinguish. (3) A per-round certificate record that exposes exactly which refinement updates were rejected and why, providing an auditable trace of loop drift.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Tool-using agent tasks with executable environments | Matches EnvOpt setting where fidelity is testable |
| Primary metric | Non-increase rate of per-pattern D_k[p] across accepted rounds, with bootstrap 95% CI | Directly tests the certificate claim with noise control |
| Secondary metric | Spearman rho of D_k[p] vs. 128 oracle-labeled intent-outcome pairs (sufficiency calibration) | Tests assumption A1 directly |
| Baseline | EnvOpt (unconditional context refinement) | Tests whether gating beats ungated refinement |
| Baseline | No-refinement (fixed generator) | Tests whether refinement adds fidelity at all |
| Baseline | D_k vs D_{k-1} cross-round acceptance | Tests whether paired test is necessary |
| Baseline | Trust-region/CPI-style gating on D_k (accept if D'_k <= D_k * (1 - epsilon), epsilon=0.05) | Tests whether paired CI gating is more than standard acceptance testing |
| Ablation-of-ours | CIF with P_k drawn from training traces | Tests whether probe disjointness matters |
| Ablation-of-ours | CIF with n=64 (original probe size) | Tests whether probe sizing to feature-cell count matters |
| Ablation-of-ours | CIF with point-estimate acceptance (no CI) | Tests whether CI-based acceptance is necessary |

### Why this setup validates the claim

The central claim is that gating context refinement by a bounded, out-of-sample fidelity divergence keeps intent-outcome fidelity from degrading across iterations. The EnvOpt baseline tests the sub-claim that unconditional refinement is the failure source: if EnvOpt's fidelity drifts while CIF's does not, the gate is doing work. The no-refinement baseline tests the complementary sub-claim that refinement is still needed at all, so CIF is not simply winning by refusing to refine. The cross-round acceptance baseline tests the design choice of a paired same-target test, isolating whether the confound from model change is real. The trust-region/CPI-style gating baseline tests whether the paired CI acceptance is genuinely different from a standard trust-region acceptance rule, which is the closest existing mechanism. The trace-reuse ablation tests the disjointness claim: if reusing training traces for P_k produces the same certificate behavior, then non-circularity is not what carries the result. The n=64 ablation tests the adversarial concern that the original probe size cannot resolve delta; if n=64 produces noise-driven acceptance decisions while n=1024 does not, the probe sizing is load-bearing. The point-estimate ablation tests whether the CI-based acceptance is necessary to avoid noise-driven gates. The sufficiency calibration (Spearman rho against 128 oracle-labeled pairs) directly tests assumption A1: if rho is low on a target family, the certificate is reported as uncalibrated and the non-increase claim is not made for that family. The metric — the fraction of accepted rounds with non-increasing per-pattern D_k[p] within CI, plus the trajectory of D_k and the calibration rho — is the right one because it is exactly the quantity the method certifies; a method that improves downstream task reward without controlling this quantity would not validate the claim, and vice versa.

### Expected outcome and causal chain

**vs. EnvOpt (unconditional context refinement)** — On a case where the generator's context refinement overfits to the feedback signal and drifts toward environments that are easy to realize but weakly aligned with the training target, EnvOpt accepts every refinement because it has no gate, so D_k creeps upward across rounds even as training loss falls. Our method instead rejects refinements whose paired upper(CI'_k[p]) exceeds upper(CI_k[p]) + delta for any pattern p, holding the generator at the last certified point, so we expect EnvOpt to show a rising D_k trajectory over iterations while CIF stays flat or declines, with the gap widening in later rounds.

**vs. No-refinement (fixed generator)** — On a case where the initial generator systematically mis-realizes a target pattern (say, a tool-call trigger context it renders too broadly), the fixed generator produces the same mis-realization every round because it never receives corrective feedback. Our method instead uses the measured per-pattern D_k[p] as refinement feedback and accepts only improvements, so we expect CIF to reduce D_k[p] on exactly the target patterns the initial generator mishandles, while no-refinement shows a flat D_k and a persistent per-pattern fidelity gap concentrated on those patterns.

**vs. D_k vs D_{k-1} cross-round acceptance** — On a case where the agent improves substantially between rounds, the realized outcome signature shifts for legitimate reasons, so a cross-round comparison sees D_{k-1} and D_k as incomparable and either falsely accepts a degraded generator or falsely rejects a good one. Our method instead measures D_k and D'_k on the same P_k and M_k, so the difference isolates the refinement effect, and we expect the cross-round baseline to show higher variance in acceptance decisions and more accepted-but-degraded rounds than CIF, particularly in early high-improvement rounds.

**vs. Trust-region/CPI-style gating on D_k** — On a case where the refinement produces a small but real improvement (D'_k = D_k − 0.02) that is within the trust-region threshold but below the CI resolution, the trust-region baseline accepts it without checking whether the improvement exceeds probe noise, so it accumulates noise-driven acceptances. Our method instead requires the upper CI bound to not grow, so it accepts only improvements that are resolvable at n=1024, and we expect the trust-region baseline to show a higher rate of accepted-but-degraded rounds and a noisier D_k trajectory than CIF.

### What would falsify this idea

If CIF's fidelity advantage over EnvOpt is uniform across all target-pattern subsets rather than concentrated on the patterns where unconditional refinement is predicted to drift, or if the trace-reuse ablation matches CIF's certificate behavior, or if the sufficiency calibration yields Spearman rho below 0.7 on the target families while CIF still shows non-increase, then the gate, the disjoint probe, and the signature basis are not what produce the result and the central claim is wrong.

## References

1. EnvOpt: Closed-Loop Environment Optimization for Agent Post-Training
