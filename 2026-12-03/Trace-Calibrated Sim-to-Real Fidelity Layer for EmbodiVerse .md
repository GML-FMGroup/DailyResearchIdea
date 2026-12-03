# Trace-Calibrated Sim-to-Real Fidelity Layer for EmbodiVerse Manipulation Benchmarks

## Motivation

EmbodiVerse (E2) claims a 'comprehensive real-to-sim pipeline' and reports manipulation success rates across 143 embodiments, but its abstract never establishes that simulated contact and actuator dynamics are fitted to recorded real-world execution traces; benchmark success therefore measures performance on an uncalibrated simulator, not physical fidelity. The same structural gap recurs in SAM2Act (E5), which reports RLBench success and a '4.3% performance gap' on The Colosseum without any trace-level grounding of the simulated dynamics used for evaluation. The root cause is that both works treat simulation as a sufficient evaluation substrate and assert real-to-sim derivation rather than binding simulated task distributions to measured physical traces.

## Key Insight

A simulator is a faithful evaluation substrate only if its contact and actuator parameters are identifiable from recorded real traces; we enforce this by fitting a low-dimensional physical parameter vector per task to minimize trajectory/force divergence, and we report success only jointly with the residual divergence, so a benchmark score is uninterpretable without its calibration residual.

## Method

**What it is.** CALIBRA is a per-task sim-to-real calibration layer for EmbodiVerse manipulation tasks. Its inputs are (i) a set of recorded real-world execution traces for a task (end-effector pose, joint torques, contact wrench where available), and (ii) the EmbodiVerse simulated task. Its outputs are a fitted physical parameter vector θ* per task, a held-out fidelity metric F(θ*) = trajectory/force divergence between sim rollouts and real traces, a per-parameter identifiability diagnostic I(θ*) computed on the held-out traces, and a joint reporting protocol (success rate, F, I) for any policy evaluated on the benchmark.

**How it works.**

```pseudocode
Input: task t, real traces R_t = {(tau_r, f_r)}, sim task S_t, parameter bounds B
Output: theta*_t, fidelity F_t, identifiability I_t, joint report (success, F_t, I_t)

1. PARAMETERIZE: theta = (mu_c, e_c, k_c, b_act, tau_delay, m_payload)
   # contact friction mu_c, restitution e_c, contact stiffness k_c,
   # actuator damping b_act, control latency tau_delay, payload mass m_payload
2. SPLIT: R_t -> R_train (70%), R_holdout (30%) by episode, stratified by contact regime
3. FOR each theta in CMA-ES population (pop=32, sigma0=0.1, max_iter=200):
     L(theta) = mean over tau_r in R_train of
                w_p * DTW(pose_sim(theta), pose_real)
              + w_f * ||wrench_sim(theta) - wrench_real||_1
              + w_t * |torque_sim(theta) - torque_real|_2
     # w_p=1.0, w_f=0.5, w_t=0.5; DTW = dynamic time warping on end-effector pose
4. theta*_t = argmin_theta L(theta) subject to theta in B  (CMA-ES, 5 restarts)
5. F_t = (1/|R_holdout|) sum over R_holdout of DTW(pose_sim(theta*_t), pose_real)
6. IDENTIFIABILITY DIAGNOSTIC: compute the 6x6 Fisher information matrix
   J(theta*_t) = (1/|R_holdout|) sum_{r in R_holdout} [dL_r/dtheta] [dL_r/dtheta]^T
   evaluated at theta*_t by finite differences (step=1e-3 * range(theta_i)).
   Eigendecompose J = V diag(lambda) V^T. Define the identifiable subspace as
   eigenvectors with lambda_i > lambda_max * 1e-3 (relative threshold).
   Report I_t = (eigenvalues lambda, eigenvectors V, and the projection of
   the contact-relevant parameters (mu_c, k_c, e_c) onto the identifiable subspace).
   For non-identifiable directions, report the parameter posterior spread as
   the 95% profile-likelihood interval along that eigenvector.
7. GATING: IF F_t > F_max (F_max = 0.05 m normalized) OR the contact-relevant
   parameters (mu_c, k_c, e_c) are not in the identifiable subspace (i.e., their
   projection norm < 0.5), flag task as UNCALIBRATED, do not report success.
   For flagged tasks, report the parameter posterior spread (from step 6) instead
   of a point theta*.
8. For any policy pi: run pi in S_t(theta*_t), report (success_rate(pi), F_t, I_t)
   and report the calibration residual F_t and identifiability I_t alongside
   every success number.
```

**Why this design.** We chose a six-parameter physical vector over a high-dimensional neural residual because the trace-fitting problem must remain identifiable from tens of episodes per task, accepting the cost that unmodeled dynamics (e.g., soft-body deformation) are absorbed into the fidelity residual and flagged rather than corrected. We chose CMA-ES over gradient-based fitting because the simulator is non-differentiable and the loss is piecewise-smooth across contact transitions, accepting the cost of ~200 simulator rollouts per task. We chose a held-out trace split over fitting on all traces because in-sample divergence would be an optimistic proxy for fidelity, accepting the cost that F_t is noisier for tasks with few episodes. We chose to flag rather than silently report success for tasks with F_t > F_max or non-identifiable contact parameters because the benchmark's claim is fidelity, not coverage, accepting the cost that the calibrated benchmark covers fewer than 1,000 tasks. We added the Fisher-information diagnostic I_t because the 'unique minimum within B' assumption is not guaranteed for contact dynamics; I_t makes the identifiability of each parameter explicit and testable, and gating on it prevents reporting success for tasks where θ* is set by the CMA-ES prior rather than the data. A domain expert would not describe CALIBRA as a variant of system identification (Ljung) or of domain randomization (Tobin et al.) because those fit dynamics to maximize task reward or robustness, whereas CALIBRA fits dynamics to minimize held-out trace divergence and gates reporting on that residual and its identifiability — the objective is fidelity, not performance.

**Why it measures what we claim.** The held-out trajectory divergence F_t measures physical fidelity of the simulated task because we assume the real traces are representative of the task distribution and that the six parameters capture the dominant contact/actuator dynamics; this assumption fails when a task's real traces are collected under conditions absent from the simulator (e.g., deformable objects), in which case F_t reflects unmodeled-dynamics mismatch rather than calibration error. The parameter vector θ* measures the identifiable physical dynamics because we assume the CMA-ES loss landscape has a unique minimum within B for the given trace set; this assumption fails for tasks with sparse contact events, in which case θ* reflects the prior bounds rather than the data, and the Fisher-information diagnostic I_t is designed to detect exactly this failure by reporting the identifiable subspace and posterior spread. The joint (success, F_t, I_t) report measures benchmark trustworthiness because we assume a policy's success rate is meaningful only when F_t is below F_max and the contact-relevant parameters are identifiable; this assumption fails when a policy exploits simulator artifacts that happen to match the traces, in which case the joint report reflects trace-matching rather than physical validity.

## Contribution

['A per-task sim-to-real calibration layer (CALIBRA) for EmbodiVerse manipulation tasks that fits a six-parameter contact/actuator dynamics vector to recorded real execution traces via CMA-ES on a held-out trace split, producing a task-level fidelity residual.', 'A joint reporting protocol that pairs every benchmark success rate with its calibration residual and flags tasks whose residual exceeds a threshold, making benchmark scores uninterpretable without their fidelity number.', 'An open specification of the trace format and calibration procedure that can be applied to any real-to-sim benchmark, demonstrated on a subset of EmbodiVerse manipulation tasks.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | EmbodiVerse manipulation subset (5–10 tasks with confirmed real traces) | Target benchmark; tasks span contact regimes |
| Primary metric | Held-out fidelity F_t, identifiability I_t, and gated success rate | Fidelity and identifiability are the claim; gating enforces them |
| Baseline | Uncalibrated EmbodiVerse (nominal sim) | Tests whether calibration moves fidelity at all |
| Baseline | Domain randomization (Tobin-style) | Tests fidelity-vs-robustness objective distinction |
| Baseline | Reward-tuned system identification (Ljung-style) | Tests trace-divergence objective vs reward objective |
| Ablation-of-ours | CALIBRA without held-out split (fit on all traces) | Tests whether held-out F_t is honest |
| Ablation-of-ours | CALIBRA without identifiability diagnostic (gate on F_t only) | Tests whether I_t changes gating decisions |
| Synthetic recovery | Known-truth simulator with perturbed parameters | Grounds F_t in a controlled setting |

### Why this setup validates the claim

The central claim is that per-task trace-fitted calibration makes EmbodiVerse manipulation success numbers trustworthy, and that fidelity and identifiability must be reported jointly with success. The uncalibrated baseline tests the first sub-claim: if nominal simulator parameters already yield low held-out divergence, calibration adds nothing and the claim collapses. The domain-randomization baseline tests the objective distinction — it optimizes robustness across a parameter distribution, not agreement with a specific task's real traces, so it should reduce worst-case divergence but not match per-task traces; if it matches, our objective is redundant. The reward-tuned system-identification baseline tests whether fitting to trace divergence rather than to task reward is what produces the fidelity signal; if reward-tuned fitting yields equal held-out F_t, the objective choice is not doing work. The no-held-out-split ablation tests the honesty of F_t: fitting on all traces should make in-sample divergence look better than held-out divergence, so if the ablation's reported F_t is indistinguishable from the held-out version, the split is not protecting against optimistic fidelity. The no-identifiability ablation tests whether the Fisher-information diagnostic changes gating decisions: if the set of tasks gated by F_t alone equals the set gated by F_t and I_t, the diagnostic is not doing work. The synthetic recovery study grounds the fidelity metric: by perturbing known ground-truth parameters and generating 'real' traces, we can verify that CALIBRA recovers θ* within tolerance and that F_t monotonically tracks injected parameter error, which is impossible to check on real data alone. The primary metric is held-out trajectory/force divergence because it is the quantity the claim is about — success rate alone cannot detect a policy succeeding for the wrong physical reason, so gating success on F_t ≤ F_max and identifiable contact parameters is what makes the benchmark's trustworthiness measurable rather than asserted.

### Expected outcome and causal chain

**vs. Uncalibrated EmbodiVerse (nominal sim)** — On a case where a task involves sustained sliding contact with friction near the parameter bound, the uncalibrated simulator produces end-effector trajectories that drift progressively from the real traces because its nominal contact friction and actuator damping are not the task's values, so held-out divergence F_t sits well above F_max and success is not reportable. Our method instead fits the six-parameter vector to the training traces, absorbing the friction and damping mismatch, so held-out F_t drops below F_max on contact-heavy tasks. We expect a clear fidelity gap concentrated on high-contact tasks and near-parity on free-space tasks, where nominal parameters are already adequate. Additionally, the identifiability diagnostic I_t should show that contact-relevant parameters are identifiable on these high-contact tasks, confirming that the fitted θ* is data-driven.

**vs. Domain randomization (Tobin-style)** — On a case where a task's real traces exhibit a narrow, consistent contact stiffness, the randomization baseline produces policies robust across a wide stiffness range but its nominal simulated dynamics do not match the specific task, so held-out divergence stays moderate because the randomized distribution's center is not the task's true parameter. Our method instead fits θ* to that task's traces directly, moving the simulated dynamics onto the observed regime. We expect the randomization baseline to show lower variance across perturbed conditions but higher per-task held-out F_t than CALIBRA, i.e. a robustness-fidelity trade-off visible as a divergence gap that widens on tasks with distinctive contact parameters. The identifiability diagnostic should show that the randomization baseline's parameters are not identifiable from the task's traces, whereas CALIBRA's are.

**vs. Reward-tuned system identification (Ljung-style)** — On a case where a task has sparse contact events and several parameter settings yield similar task reward, the reward-tuned baseline produces a parameter vector that maximizes success in simulation while leaving trajectory divergence unaddressed, because its objective is task performance, not trace agreement. Our method instead minimizes held-out DTW and wrench divergence, so its θ* is pinned by the traces even where reward is flat. We expect the reward-tuned baseline to show comparable success rates but higher held-out F_t on sparse-contact tasks, and CALIBRA's advantage to concentrate exactly on the tasks where reward is insensitive to the parameters. On these sparse-contact tasks, the identifiability diagnostic I_t should flag that contact-relevant parameters are not identifiable, and CALIBRA will report posterior spread rather than a point θ*, while the reward-tuned baseline would report a point estimate without such a flag.

**vs. CALIBRA without held-out split** — On tasks with few episodes, fitting on all traces will yield in-sample divergence that is lower than held-out divergence, so the ablation's reported F_t will be optimistically biased. We expect the ablation to report F_t below F_max on some tasks where CALIBRA's held-out F_t exceeds F_max, demonstrating that the held-out split is necessary for honest fidelity reporting.

**vs. CALIBRA without identifiability diagnostic** — On tasks with sparse contact events, the F_t-only gate may pass tasks where contact parameters are not identifiable, because the residual can be low even when θ* is set by the prior. We expect the no-diagnostic ablation to report success on tasks where CALIBRA's I_t flags non-identifiability, showing that the diagnostic changes gating decisions.

**vs. Synthetic recovery** — On a controlled simulator with known ground-truth parameters, we perturb the six parameters by known amounts, generate synthetic 'real' traces, and run CALIBRA. We expect CALIBRA to recover θ* within the 95% profile-likelihood interval and F_t to increase monotonically with the injected parameter error, confirming that F_t tracks parameter error in a known-truth setting.

### What would falsify this idea

If CALIBRA's held-out fidelity gain over the uncalibrated baseline were uniform across all tasks rather than concentrated on high-contact and sparse-contact tasks where the predicted parameter mismatch lives, the causal story that trace-fitting corrects identifiable contact/actuator dynamics would be wrong. Equally, if the no-held-out-split ablation produced held-out F_t indistinguishable from CALIBRA's, the fidelity metric would not be measuring generalization and the gating claim would collapse. If the synthetic recovery study showed that F_t does not track injected parameter error, the fidelity metric would not be a valid measure of calibration quality.

## References

1. EmbodiVerse: Benchmarking General Physical Intelligence for Open-World Embodiments
