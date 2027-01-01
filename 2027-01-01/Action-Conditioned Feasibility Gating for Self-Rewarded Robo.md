# Action-Conditioned Feasibility Gating for Self-Rewarded Robot Video Dreaming

## Motivation

DreamOne uses a unified world-action model's own video-understanding head as the success oracle for selecting imagined rollouts, then absorbs those rollouts into test-time finetuning without any check that the judged-successful future is physically executable or that the judge is calibrated under distribution shift. The same structural gap recurs across the branch: DreMa (E1) and EnerVerse (E3) treat generated futures as faithful proxies for executable consequences, while DreamOne compounds it by letting the generator's understanding head judge its own imagination, so evaluator false positives are silently converted into action-prediction targets with no abstention path.

## Key Insight

Because a predicted action chunk is a counterfactual intervention on the imagined future, physical feasibility can be tested by re-rendering the rollout's observed prefix under that action chunk and measuring contact/dynamics consistency, a signal that is unavailable to the video judge and therefore provides an independent, calibration-anchored disagreement channel rather than a second opinion from the same representation.

## Method

**What it is.** We introduce FALCON-Gate (Feasibility-Anchored, Leave-one-out Calibrated Oracle Gating), a test-time selection mechanism that wraps DreamOne's self-rewarded video dreaming loop. Its inputs are a task instruction, the current observation prefix, a batch of N imagined rollouts from the unified world-action model, and each rollout's proposed action chunk; its outputs are a binary admission decision per rollout plus a calibrated success probability, and only admitted rollouts enter test-time finetuning.

**How it works.**

```pseudocode
# Inputs: instruction l, observation prefix o_0, DreamOne WAM (generator G + video judge J + policy head A)
# Hyperparameters: N=16 rollouts, alpha=0.1 conformal level, tau=0.55 admit threshold, beta=0.30 max disagreement
# Dynamics predictor P: 4-layer MLP (hidden=512, GeLU), trained on logged robot transitions (state, action) -> next state,
#   with a 5-member ensemble P_1..P_5 trained on disjoint 80% transition subsets (bootstrap), each 4-layer MLP hidden=512
# Probe set D_cal: 400 rollouts (bootstrap from existing DreamOne evaluation logs, human-verified success labels)

1. DREAM: for i in 1..N:
       v_i, a_i = WAM.rollout(l, o_0)          # imagined video + action chunk
       s_i = J(v_i, l)                          # DreamOne video-understanding success score in [0,1]

2. FEASIBILITY RE-RENDER (action-conditional counterfactual):
   for i in 1..N:
       # Re-render the SAME observed prefix o_0 conditioned on the proposed action chunk a_i
       # using a lightweight contact/dynamics predictor P (learned from logged robot transitions,
       # NOT the WAM's understanding head) and compare against v_i's predicted physical state.
       vhat_i = P.render(o_0, a_i)              # predicted state trajectory under a_i
       f_i = 1 - d_contact(vhat_i, v_i)         # normalized contact/penetration/kinematic consistency in [0,1]
       # d_contact penalizes interpenetration, unsupported objects, and velocity discontinuities
       # Ensemble disagreement term: u_i = std_{k=1..5}(P_k.render(o_0, a_i)) (normalized to [0,1])
       # f_i = (1 - d_contact(vhat_i, v_i)) * (1 - u_i)   # down-weights feasibility when P is uncertain

3. DISAGREEMENT:
   delta_i = |s_i - f_i|                        # judge vs. feasibility disagreement

4. CALIBRATED ADMISSION (conformal, split on held-out probe set D_cal of (rollout, human success) pairs):
   # q_hat is the (1-alpha) empirical quantile of nonconformity scores on D_cal
   # nonconformity = max(s_i, f_i) - y_true, computed once offline and frozen
   p_i = conformal_pvalue(s_i, f_i; q_hat)      # calibrated success probability, monotone in min(s_i, f_i)
   # Online/adaptive conformal update (ACI): after each admitted rollout is executed and its success y_i observed,
   #   update q_hat <- q_hat + gamma * (alpha - 1[p_i < tau]) with gamma=0.05, so q_hat tracks the incoming stream
   #   when exchangeability with D_cal fails (task-family shift).

5. GATE:
   admit_i = (p_i >= tau) AND (delta_i <= beta)
   # abstain (quarantine) otherwise; quarantined rollouts are logged, never finetuned on

6. TEST-TIME FINETUNE:
   WAM.finetune(videos={v_i : admit_i}, actions={a_i : admit_i}, l)
```

**Why this design.** We chose an action-conditional re-render against a separate lightweight contact/dynamics predictor over a second learned confidence head because a second head on the same WAM representation would inherit the same distribution-shift failure that makes DreamOne's judge unreliable, accepting the cost of maintaining a small dynamics model trained from logged transitions. We chose conformal calibration on a frozen held-out probe set over raw score thresholding because DreamOne's video-understanding score has no task-correctness calibration story (the known log-prob calibration failure mode), accepting the cost that the conformal quantile is only valid under exchangeability and must be recomputed when the task distribution shifts. We chose a hard disagreement cap (delta_i <= beta) over a soft weighted score because disagreement is the only signal that is structurally independent of the judge, accepting the cost that a conservative cap increases abstention and reduces the number of rollouts available for finetuning. A domain expert would not describe FALCON-Gate as a variant of DreamOne's self-rewarded loop or of standard conformal prediction: DreamOne uses one signal (its own understanding head) to select its own training data, whereas FALCON-Gate introduces a counterfactual re-rendering intervention that the generator cannot trivially satisfy and gates on the *disagreement* between two signals whose errors are structurally decoupled.

**Why it measures what we claim.** The feasibility score f_i measures physical executability because the contact/dynamics predictor P is trained on logged robot transitions and re-renders the observed prefix under the proposed action chunk, so a rollout that is physically infeasible must produce contact/penetration violations under a_i; this assumption fails when P itself is out of distribution (e.g., novel object geometries not in logged transitions), in which case f_i reflects P's extrapolation error rather than true infeasibility. The disagreement delta_i measures oracle unreliability because the video judge J and the dynamics predictor P are trained on different supervision (multimodal understanding vs. logged transitions) and therefore have decoupled error modes under distribution shift; this assumption fails when both are wrong in the same direction (e.g., a shared visual bias), in which case delta_i underestimates true judge error. The conformal p-value p_i measures calibrated success probability because the nonconformity quantile q_hat is computed on a held-out probe set with human-verified success labels and the score is monotone in min(s_i, f_i); this assumption fails when the test rollouts are not exchangeable with the probe set (e.g., a new task family), in which case p_i reflects the probe-set distribution rather than the rollout's true success probability. The admission decision admit_i measures whether a rollout is safe to absorb into finetuning because it requires both calibrated confidence and low judge-feasibility disagreement; this assumption fails when the gate is too conservative and admits only easy rollouts, in which case admit_i reflects rollout difficulty rather than rollout correctness. The ensemble disagreement term u_i measures P's off-distribution uncertainty because the 5 ensemble members are trained on disjoint transition subsets and therefore diverge when the action chunk or object geometry is outside logged transitions; this assumption fails when all members extrapolate in the same direction, in which case u_i underestimates P's error and f_i is not down-weighted. The adaptive conformal update measures calibration under task-family shift because q_hat is updated online from observed execution outcomes with step gamma=0.05; this assumption fails when outcomes are delayed or sparse, in which case q_hat lags the true nonconformity distribution.

## Contribution

(1) FALCON-Gate, a dual-signal, abstention-capable selection mechanism for self-rewarded robot video dreaming that combines a conformal-calibrated success probability with an action-conditional physical-feasibility re-render and gates on their disagreement. (2) A design principle: physical feasibility of an imagined future is testable via counterfactual re-rendering of the observed prefix under the proposed action chunk, providing a signal structurally decoupled from the video-understanding judge. (3) A quarantine-and-logging protocol that records rejected rollouts with their disagreement scores for post-hoc analysis of evaluator false positives under distribution shift.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | DreamOne unseen-task Franka manipulation suite | Matches target loop and generalization claim |
| Dataset (transfer) | EnerVerse-style video diffusion + policy head; DreMa-style digital-twin generator | Tests gate transfer across self-rewarded loops |
| Primary metric | Unseen-task success rate after test-time finetuning | Directly measures claimed generalization gain |
| Secondary metric | False-admission rate on judge-positive physically infeasible rollouts; policy degradation after finetuning on quarantined rollouts | Quantifies safety cost of gate errors |
| Diagnostic metric | Pearson correlation between J and P errors on judge-positive rollouts with human-verified feasibility labels; compare to J vs. second-confidence-head correlation | Grounds the decoupling claim empirically |
| Baseline | DreamOne self-rewarded video dreaming | Isolates value of feasibility gating |
| Baseline | Raw judge-score threshold | Tests conformal calibration contribution |
| Baseline | Second confidence head on WAM | Tests decoupled-signal rationale |
| Baseline | Ensemble of WAM judges (5 members) | Tests structural decoupling vs. mere multiplicity |
| Ablation-of-ours | FALCON-Gate without disagreement cap | Isolates hard disagreement gating |
| Ablation-of-ours | FALCON-Gate without ensemble disagreement term u_i | Isolates off-distribution uncertainty contribution |
| Ablation-of-ours | FALCON-Gate with frozen conformal quantile (no ACI update) | Isolates adaptive calibration contribution |
| Ablation-of-ours | Probe-set size learning curve (50, 100, 200, 400, 800 rollouts) | Reports minimum probe-set size for stable quantiles |

### Why this setup validates the claim
This design tests the central claim that a structurally independent feasibility signal, combined with calibrated admission and disagreement gating, yields safer test-time finetuning than DreamOne's single self-rewarded signal. DreamOne's self-rewarded loop is the direct baseline because it shares the same generator, judge, and finetuning procedure, so any gain isolates the gate. The raw judge-score threshold tests whether conformal calibration, rather than mere filtering, is responsible. The second-confidence-head baseline tests whether decoupling supervision matters, since a head on the same WAM representation should inherit the judge's distribution-shift failure. The ensemble-of-WAM-judges baseline tests whether structural decoupling, rather than mere multiplicity, drives the gain. The no-disagreement-cap ablation tests whether the hard cap adds value beyond calibrated confidence alone. The no-ensemble-u_i ablation tests whether the off-distribution uncertainty term is load-bearing. The frozen-quantile ablation tests whether the adaptive conformal update is needed under task-family shift. The probe-set learning curve reports the minimum calibration budget for stable quantiles. Unseen-task success rate is the right primary metric because the claim is about admitting rollouts that improve generalization, not about judge accuracy or video realism; a gate that admits only easy rollouts would show up as high admission but no unseen-task gain. The diagnostic correlation metric directly measures whether J and P errors are decoupled, which is the load-bearing assumption of the disagreement signal.

### Expected outcome and causal chain

**vs. DreamOne self-rewarded video dreaming** — On an unseen task where the video judge assigns high success to a plausible but physically impossible rollout, the baseline admits that rollout because its only signal is its own understanding head. Our method instead re-renders the observed prefix under the proposed action chunk with a contact/dynamics predictor trained on logged transitions, so the impossible rollout produces contact or penetration violations and is quarantined. We expect a noticeable unseen-task success gap concentrated on physically infeasible judge-positive rollouts, with near-parity on easy tasks where the judge is already reliable.

**vs. Raw judge-score threshold** — On a task family where the judge's score distribution shifts upward, the baseline's fixed threshold admits too many low-quality rollouts because raw scores are uncalibrated. Our method instead uses a frozen conformal quantile from human-verified probe rollouts, so admission tracks calibrated success probability rather than raw score scale. We expect the baseline to show elevated admission with degraded finetuning quality under shift, while our method maintains stable admission and higher unseen-task success.

**vs. Second confidence head on WAM** — On a visually novel object where the WAM representation is biased, the baseline's second head agrees with the judge because both share the same representation and supervision path. Our method instead uses a dynamics predictor trained on logged robot transitions, whose error modes are decoupled from multimodal understanding, so disagreement exposes the shared bias. We expect the baseline to admit correlated errors and show little gain over DreamOne, while our method quarantines those rollouts and improves success on the novel-object subset.

**vs. Ensemble of WAM judges (5 members)** — On a distribution-shifted task, the ensemble's members share the same WAM representation and supervision, so their errors are correlated and ensemble disagreement underestimates true judge error. Our method instead uses a dynamics predictor trained on logged transitions, whose error modes are structurally decoupled from the WAM judges, so disagreement exposes judge false positives that the ensemble misses. We expect the ensemble baseline to show modest gains over DreamOne but a smaller unseen-task success gap than FALCON-Gate, with the diagnostic correlation metric confirming higher J–ensemble error correlation than J–P error correlation.

### What would falsify this idea
If FALCON-Gate's gain over DreamOne is uniform across subsets rather than concentrated on physically infeasible judge-positive rollouts and distribution-shifted tasks, or if the no-disagreement-cap ablation matches full FALCON-Gate, or if the diagnostic correlation between J and P errors is not substantially lower than between J and a second confidence head, then the claimed decoupled-signal and disagreement-gating mechanism is not what produces the effect and the central claim is wrong.

## References

1. DreamOne: Video-Only Dreaming Enables Self-Improving Unified World-Action Models
