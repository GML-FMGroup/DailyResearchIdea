# Calibrated User-Conditioned Alerting for Streaming Video via Conformal Memory Probes

## Motivation

Existing streaming video assistants learn proactive timing implicitly: StreamBridge (E2/E7) trains a lightweight activation model on top of a round-decayed memory buffer, and LiveStar (E3/E9) uses response-silence decoding verified in a single forward pass, but neither exposes a calibrated probability that a user-specified trigger is currently satisfied. DriveStreamBench (E6) demonstrates the structural consequence: every evaluated VLM, including the supervised DriveStream-SFT baseline, falls short of user-conditioned watch-and-notify because the decision boundary is an uncalibrated implicit score with no held-out guarantee. The field's recurring bottleneck is therefore not memory capacity but the absence of a mapping from the memory state to a thresholded, distribution-free-calibrated alert decision under an arbitrary user trigger.

## Key Insight

A user-conditioned trigger can be made a persistent latent variable in the streaming memory representation, and because the alert decision is then a scalar score over that representation, split-conformal calibration on a held-out stream split yields a finite-sample marginal guarantee on alert precision that no implicit activation score can provide.

## Method

**A. What it is.** We introduce **CAPA** (Conformal Alert Probe Adapter), a small head attached to a frozen streaming memory (StreamChat hierarchical memory or StreamBridge round-decayed buffer) that outputs a scalar score $s_t = f_\theta(m_t, q)$, where $m_t$ is the memory state at stream time $t$ and $q$ is the user trigger embedding. A held-out calibration split is used to fit a conformal threshold $\hat{\lambda}$ such that the alert decision $a_t = \mathbb{1}[s_t \geq \hat{\lambda}]$ has a distribution-free marginal precision guarantee. CAPA is trained jointly with a condition-identification auxiliary loss that forces $m_t$ to linearly decode $q$.

**B. How it works.**
```pseudocode
# Inputs: frozen memory encoder M (StreamBridge buffer), trigger q, stream frames x_1..x_T
# Hyperparameters: probe dim d=256, aux weight beta=0.5, calibration size n_cal=2000,
#                 target miscoverage alpha=0.1, buffer decay gamma=0.9 (inherited)
#                 (n_cal is pre-registered; sensitivity over {500,1000,2000,4000} reported)

1. For t = 1..T:
     m_t = M.update(x_t)                       # inherited round-decayed buffer state
     h_t = Probe(m_t)                          # 2-layer MLP, d=256, GeLU activation
     s_t = <h_t, e_q>                          # e_q = frozen text encoder(q)
     q_hat = AuxDecode(h_t)                    # linear head -> trigger embedding space
     L_aux = ||q_hat - e_q||^2                 # condition-identification loss
     L_main = BCE(s_t, y_t)                    # y_t = 1 if trigger satisfied at t
     L = L_main + beta * L_aux

2. Calibration (held-out split, no gradient):
     Collect {(s_i, y_i)}_{i=1..n_cal} from held-out streams
     # Single consistent nonconformity score: r_i = 1 - s_i for positives, r_i = s_i for negatives
     # Split-conformal: choose lambda_hat as the (1-alpha) empirical quantile of
     #   {r_i : y_i = 1} union {r_i : y_i = 0} under the alert rule
     lambda_hat = Quantile_{1-alpha}({s_i : y_i=0} ∪ {1-s_i : y_i=1})

3. Inference:
     a_t = 1 if s_t >= lambda_hat else 0
     if a_t: emit alert with the trigger q and current memory context
```

**C. Why this design.** We chose a frozen memory plus a small probe over fine-tuning the full streaming model because DriveStreamBench (E6) shows that even a supervised baseline trained end-to-end on the benchmark's training split fails the alerting criterion, indicating the bottleneck is the decision surface, not the representation; the cost is that CAPA cannot repair memory states that never encoded the trigger, which is why the auxiliary loss is necessary. We chose split-conformal calibration over a learned temperature-scaling or Platt-scaling head because the former gives a distribution-free marginal guarantee under exchangeability, whereas post-hoc scaling on a single split gives no finite-sample coverage statement and is exactly the failure mode that makes StreamBridge's (E2/E7) activation score ungateable; the cost is that the guarantee is marginal over the trigger distribution, not conditional on each trigger, so per-trigger precision can vary. We chose the condition-identification auxiliary loss over a contrastive InfoNCE objective because a linear decoder directly tests whether $q$ is linearly recoverable from $m_t$, which is the structural property the conformal score requires (that the score is a function of the trigger and not of a spurious correlate), and because InfoNCE would require negative-trigger sampling that is ill-defined for continuous trigger text; the cost is that a linear probe may under-detect nonlinear trigger encodings. A domain expert would not describe CAPA as a variant of StreamBridge's activation model because StreamBridge learns a scalar activation score with no calibration set and no coverage target, whereas CAPA's decision rule is defined by a conformal quantile over a held-out split and its training signal explicitly enforces trigger recoverability from the memory state.

**D. Why it measures what we claim.** The quantity $s_t = \langle \text{Probe}(m_t), e_q \rangle$ measures *user-conditioned trigger satisfaction* because we assume the frozen memory encoder $M$ is a sufficient statistic for the stream history with respect to the trigger, so that any information about trigger satisfaction at time $t$ is contained in $m_t$ and the probe is a sufficient readout; this assumption fails when the memory buffer's round-decayed compression (inherited from StreamBridge, E7) discards the frame region that carried the trigger, in which case $s_t$ reflects the residual salience of the trigger embedding rather than actual satisfaction. The auxiliary loss $\|\text{AuxDecode}(h_t) - e_q\|^2$ measures *trigger persistence in the memory representation* because we assume that linear recoverability of $e_q$ from $h_t$ implies the trigger is encoded as a separable direction in the probe space; this assumption fails when the trigger text is out-of-distribution relative to the calibration split's triggers, in which case the loss measures reconstruction of an unseen embedding rather than persistent encoding. The conformal threshold $\hat{\lambda}$ measures *calibrated alert precision* because we assume exchangeability between the calibration streams and the deployment streams; this assumption fails under distribution shift in the video domain (e.g., night driving vs. day driving), in which case $\hat{\lambda}$ reflects the calibration split's base rate rather than the deployment precision. Additionally, the equivalence between linear decodability of $e_q$ from $h_t$ and trigger satisfaction assumes the trigger direction is separable and orthogonal to salience directions in probe space; this assumption fails when a salient distractor shares the trigger direction, in which case the inner product reflects distractor salience rather than trigger satisfaction. We operationalize this with a salience-orthogonality diagnostic: cosine similarity between the probe trigger direction (mean $h_t$ over positive calibration points) and a salience-probe direction (mean $h_t$ over high-activation, trigger-negative points), reported per trigger subset.

**E. Load-bearing assumption (explicit).** CAPA's guarantee is conditional on the frozen memory state $m_t$ being a sufficient statistic for user-conditioned trigger satisfaction. If the inherited query-agnostic compression (StreamBridge round-decayed buffer or StreamChat hierarchical memory) has already discarded the frame region carrying the trigger, then $s_t$ measures residual salience, not satisfaction, and split-conformal calibration will faithfully certify the precision of a detector for the wrong event. We do not repair this with a new retention mechanism; instead we make the assumption testable via an oracle linear probe (see experiment) that reports the ceiling precision achievable from $m_t$ with ground-truth labels, so the reader can see how much of CAPA's performance is bounded by the memory representation rather than the calibration step.

## Contribution

['CAPA, a conformal-calibrated user-conditioned alert head that maps a frozen streaming memory state and a trigger embedding to a thresholded alert decision with a finite-sample marginal precision guarantee.', 'A condition-identification auxiliary loss that enforces linear recoverability of the user trigger from the streaming memory representation, providing the structural precondition under which the conformal score is a function of the trigger rather than a spurious correlate.', 'An empirical design principle for streaming assistants: proactive alerting should be gated by a calibrated scalar with a held-out coverage target rather than by an implicit activation score, with the calibration split constructed to match the deployment trigger distribution.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | DriveStreamBench watch-and-notify levels | Only benchmark with user-conditioned streaming alerts. |
| Dataset | StreamBench (multi-turn streaming QA) with user-conditioned triggers | Tests cross-domain transfer of conformal threshold. |
| Dataset | OmniStar (15 real-world scenarios) with user-conditioned triggers | Broadens beyond driving to general streaming. |
| Primary metric | Precision-at-alert under target miscoverage (α=0.1) | Directly tests calibrated alert precision claim. |
| Secondary metric | Per-trigger-cluster coverage (Mondrian diagnostic) | Tests whether marginal guarantee holds within clusters. |
| Secondary metric | Salience-orthogonality cosine (probe trigger vs. salience direction) | Operationalizes linear-decodability-to-satisfaction equivalence. |
| Baseline | DriveStream-SFT | End-to-end supervised alert reference baseline. |
| Baseline | StreamBridge activation score | Uncalibrated scalar activation, no coverage target. |
| Baseline | Platt-scaled probe | Post-hoc scaling without finite-sample guarantee. |
| Baseline | Oracle linear probe on frozen $m_t$ (ground-truth labels) | Reports ceiling precision from memory representation. |
| Ablation-of-ours | CAPA without auxiliary loss | Isolates condition-identification contribution. |
| Ablation-of-ours | CAPA with n_cal ∈ {500, 1000, 2000, 4000} | Sensitivity to calibration-set size. |

### Why this setup validates the claim

The central claim is that a frozen streaming memory plus a conformal-calibrated probe yields alerts with a distribution-free marginal precision guarantee, and that the auxiliary trigger-identification loss is what makes the probe's score actually track trigger satisfaction rather than residual salience. DriveStreamBench is the right primary dataset because it is the only benchmark that frames streaming understanding as user-conditioned watch-and-notify over a causal stream (E6), so it directly instantiates the deployment condition CAPA targets; standard long-video QA benchmarks would let a method score well without ever committing to an alert decision. Adding StreamBench and OmniStar with user-conditioned triggers tests whether the conformal threshold transfers across domains, establishing the primitive as general rather than driving-specific. Precision-at-alert under a fixed target miscoverage is the right primary metric because it is exactly the quantity the conformal quantile is supposed to control: a method can have high recall or high AUC and still be ungateable if its threshold does not deliver the promised precision. The per-trigger-cluster coverage diagnostic tests whether the marginal guarantee holds within trigger-embedding clusters, exposing the known limitation of marginal conformal. The salience-orthogonality cosine operationalizes the equivalence between linear decodability and trigger satisfaction, flagging when a salient distractor shares the trigger direction. DriveStream-SFT tests the representation-bottleneck sub-claim — if end-to-end supervised training already fails the alerting criterion, then a frozen-memory probe is not obviously disadvantaged and the decision surface is the binding constraint. The oracle linear probe on frozen $m_t$ directly tests the sufficiency assumption: its ceiling precision bounds how much of CAPA's performance is attributable to the memory representation rather than the calibration step. StreamBridge's activation score tests the calibration sub-claim: it is the strongest uncalibrated proactive mechanism, so if CAPA's gain over it is concentrated precisely where its threshold is miscalibrated, the conformal step is doing the claimed work. The Platt-scaled probe tests whether the guarantee, not merely the scaling, matters — it shares CAPA's probe but drops the finite-sample quantile. The no-aux-loss ablation is the load-bearing control: it holds the memory, probe capacity, calibration procedure, and threshold rule fixed while removing only the trigger-recoverability pressure, so any gap between it and full CAPA is attributable to the auxiliary loss rather than to capacity or calibration. The n_cal sensitivity analysis confirms the finite-sample guarantee is not an artifact of an oversized calibration set. Together these form a falsifiable test: the claim predicts a specific ordering (CAPA > Platt > StreamBridge activation ≈ DriveStream-SFT) that is concentrated on the trigger-conditioned subsets and absent on easy, high-base-rate subsets.

### Expected outcome and causal chain

**vs. DriveStream-SFT** — On a case where a rare user-specified condition (e.g., a pedestrian entering a crosswalk at night) occurs briefly and then the buffer decays, DriveStream-SFT produces a missed or late alert because its end-to-end training optimizes average alert accuracy and its supervised signal is dominated by frequent easy events, leaving the rare-condition decision boundary under-determined (E6 reports all evaluated models fall short of the alerting criterion). Our method instead keeps the memory frozen and fits the alert threshold by a conformal quantile over a held-out split, so the decision surface is set to the target miscoverage rather than to the training base rate, and the auxiliary loss forces the trigger direction to remain linearly decodable. We expect a noticeable precision gap on the rare-condition and late-stream subsets but rough parity on the frequent, early-stream subsets.

**vs. StreamBridge activation score** — On a case where the stream is visually salient but the user's trigger is not satisfied (e.g., heavy traffic while the trigger is "child near the curb"), StreamBridge's learned activation score fires because it is trained to detect interaction-worthy moments with no coverage target and no calibration set, so its threshold reflects training-set salience rather than the user's condition (E2/E7 describe a scalar activation model with no calibration). Our method instead scores the inner product between the probe readout and the frozen trigger embedding and gates it at a conformal quantile, so salience alone does not clear the threshold unless it aligns with the trigger direction. We expect a marked reduction in false alerts on salient-but-unsatisfied segments, with the largest gap on high-distractor subsets.

**vs. Platt-scaled probe** — On a case where the deployment stream's base rate differs from the calibration split (e.g., night driving after day-driving calibration), the Platt-scaled probe produces a threshold whose realized precision drifts with the shift because post-hoc scaling on a single split gives no finite-sample coverage statement. Our method instead uses a split-conformal quantile, which controls marginal precision under exchangeability and degrades gracefully — its threshold is set by the empirical nonconformity distribution rather than a parametric fit. We expect the Platt variant to match CAPA on in-distribution subsets but to show a precision shortfall concentrated on the shifted-domain subset, which is the diagnostic signature of the guarantee mattering.

**vs. Oracle linear probe on frozen $m_t$** — On a case where the memory buffer has discarded the frame region carrying the trigger (e.g., a brief pedestrian appearance compressed away by round-decayed buffer), the oracle linear probe trained with ground-truth labels on $m_t$ will also fail to detect the trigger, because the information is absent from the memory state. This baseline directly tests the sufficiency assumption: if the oracle probe's ceiling precision is low, CAPA's performance is bounded by the memory representation, not the calibration step. We expect the oracle probe to reveal a ceiling that CAPA approaches but does not exceed, and to show that the auxiliary loss helps CAPA close the gap to the oracle on compositional triggers.

**vs. CAPA without auxiliary loss** — On a case where the trigger is a compositional phrase whose embedding is only weakly aligned with the memory state (e.g., "cyclist signaling left"), the no-aux-loss variant produces a score that reflects residual salience of the scene rather than recoverability of the trigger, because nothing in its training forces the memory readout to linearly decode the trigger embedding. Our method instead adds the condition-identification loss, which shapes the probe space so the trigger direction is separable and the inner product is informative. We expect the ablation to trail CAPA specifically on compositional and out-of-vocabulary trigger subsets while matching it on single-noun triggers.

**vs. CAPA with varying n_cal** — On calibration sets of size 500, 1000, 2000, and 4000, we expect the realized precision to approach the target α=0.1 as n_cal increases, with the finite-sample guarantee holding even at n_cal=500 but with wider variability. This sensitivity analysis confirms the guarantee is not an artifact of an oversized calibration set and informs practical deployment choices.

### What would falsify this idea

If CAPA's gain over the uncalibrated StreamBridge activation score and the Platt-scaled probe is uniform across subsets rather than concentrated on the salient-but-unsatisfied, shifted-domain, and compositional-trigger subsets, then the conformal calibration and auxiliary loss are not doing the claimed causal work and the central claim is wrong. Equally, if the no-aux-loss ablation matches full CAPA everywhere, the trigger-recoverability mechanism is not what makes the score measure satisfaction. Additionally, if the oracle linear probe on frozen $m_t$ achieves high precision while CAPA does not, the calibration step is the bottleneck; if the oracle probe also fails, the sufficiency assumption is false and the method's ceiling is set by the memory representation.

## References

1. DriveStreamBench: Evaluating User-Conditioned Watch-and-Notify in Streaming Driving Video
