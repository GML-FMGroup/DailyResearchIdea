# Trust-Region Arbitration for Dual-Teacher Streaming Video Distillation

## Motivation

StreamDuo harmonizes past recall and present perception by aligning a student to a caption-conditioned History teacher and a raw-frame Present teacher, but it treats the two teachers as orthogonal privileged views and never specifies when the semantic past signal is allowed to override the perceptual present signal. Across streaming video understanding, this structural gap recurs: modular memory and perception components are optimized separately (e.g., StreamChat's hierarchical memory [E8], StreamBridge's memory buffer and activation model [E7], LiveStar's peak-end compression [E10]), so no joint constraint governs their interaction under distribution shift or adversarial drift. The root cause is that alignment loss treats all teacher disagreement as equally informative, allowing a caption-derived historical signal to dominate raw-frame evidence precisely when the present view is most reliable.

## Key Insight

A per-token, raw-frame-anchored trust region that bounds the History teacher's logit divergence from the Present teacher makes the student's past-recall update conditional on present perceptual evidence rather than independent of it, so historical semantics can only enter where the present view is not contradicted beyond a calibrated tolerance.

## Method

**What it is.** TRAIL (Trust-Region Arbitration for Incremental Learning) is a constrained on-policy self-distillation objective for streaming video MLLMs. Inputs are a student distribution $p_s$ over the next response token, a Present teacher distribution $p_P$ conditioned on raw recent frames, a History teacher distribution $p_H$ conditioned on compact clip captions, a per-token present-view reliability score $r_i \in (0,1]$, and a per-token trust radius $\epsilon_t$. Outputs are the updated student parameters and a scalar arbitration residual used for monitoring.

**Load-bearing assumption (stated explicitly).** TRAIL assumes that the Present teacher's raw-frame-conditioned distribution $p_P$ is a faithful, low-noise proxy for real-time perceptual evidence, so that per-token $d_i = \mathrm{KL}(p_P \| p_H)$ measures genuine past-present conflict rather than present-view corruption, and the trust-region weight $w_i$ therefore suppresses History exactly when History is wrong. This assumption fails when raw recent frames are themselves corrupted or uninformative (occlusion, motion blur, camera cut, low light), in which case $d_i$ reflects present-view noise rather than genuine conflict and the gate may suppress valid historical recall. TRAIL therefore does not treat $p_P$ as unconditionally faithful: it estimates a per-token reliability $r_i$ from the Present view and scales the trust radius by $r_i$, so that an unreliable Present view widens the admissible History region rather than narrowing it.

**How it works.**

```pseudocode
# Per streaming step t, per response token i
1. Encode stream: recent raw frames F_t -> Present view; compact captions C_t -> History view
2. p_P = PresentTeacher(F_t)          # raw-frame-anchored reference
3. p_H = HistoryTeacher(C_t)          # caption-conditioned semantic view
4. p_s = Student(F_t, C_t, memory)    # on-policy student distribution
5. d_i   = KL(p_P[:, i] || p_H[:, i]) # teacher disagreement at token i
6. # Per-token present-view reliability r_i in (0,1]:
   #   r_i = sigmoid( a * (H_norm(p_P[:, i]) - 0.5) + b * (1 - blur_score(F_t)) + c * (1 - occlusion_score(F_t)) )
   #   where H_norm is normalized entropy of p_P at token i, blur_score and occlusion_score
   #   are frame-level scalar cues in [0,1] computed once per step t, and (a,b,c) are fixed
   #   scalars set to (1.0, 1.0, 1.0) at initialization (no learned parameters).
7. # Raw-frame-anchored perceptual dominance rule with reliability-scaled radius
   eps_i = epsilon_t * r_i
   if d_i <= eps_i:
       w_i = 1.0                       # History signal admitted
   else:
       w_i = clip(1 - (d_i - eps_i)/tau_t, 0, 1)  # soft trust-region decay
8. # Constrained distillation objective
   L = mean_i [ KL(p_s[:, i] || p_P[:, i])
              + w_i * KL(p_s[:, i] || p_H[:, i]) ]
9. # Arbitration gate update under drift augmentations
   # Augment stream with distribution-shift and adversarial-drift perturbations
   # Gate g_theta: 2-layer MLP, hidden=256, GeLU, input = [p_P entropy, p_H entropy, d_i, r_i, frame blur_score, occlusion_score]
   # Supervised on a held-out correctness signal y_i = 1[p_P matches ground-truth token] (not on I[d_i <= eps_i])
   g_theta <- SGD( BCE(g_theta(F_t, C_t, d_i, r_i), y_i), lr=1e-3, batch=64 )
10. Update student parameters with grad L; update memory buffer with compressed features
11. Set epsilon_t from held-out probe set: epsilon_t = quantile_0.9(d_i on calibration stream)
```

**Why this design.** We chose a per-token divergence threshold $\epsilon_t$ over a global sequence-level gate because token-level disagreement is where caption-derived semantics can silently overwrite raw-frame evidence, accepting the cost that per-token calibration requires a held-out probe stream. We chose a soft trust-region decay ($w_i$) over a hard binary cutoff because hard gating introduces gradient discontinuities at the boundary and destabilizes on-policy self-distillation, accepting the cost that a narrow band of disagreement receives partial History weight. We chose to anchor the trust region on the Present teacher's distribution rather than on the student's own confidence because Present-teacher logits are conditioned on raw frames and therefore provide a perceptual reference independent of the student's current (possibly drifted) state; this distinguishes TRAIL from StreamDuo's unconstrained dual-teacher alignment [E3], where no reference exists to bound the History signal, and from confidence-gated routing schemes that gate on the student's own log-probabilities. We chose to learn the arbitration gate under explicit distribution-shift and adversarial-drift augmentations rather than fixing a static rule because the appropriate tolerance depends on drift regime, accepting the cost of an additional lightweight gate network. We chose to scale the trust radius by a per-token present-view reliability $r_i$ rather than using a fixed $\epsilon_t$ because the load-bearing assumption (that $p_P$ is a faithful perceptual proxy) fails under occlusion, motion blur, and camera cuts, and a fixed radius would suppress valid historical recall precisely in those regimes; this accepts the cost of two frame-level scalar cues per step.

**Why it measures what we claim.** The per-token teacher divergence $d_i = KL(p_P || p_H)$ measures the presence of past-present conflict because the named assumption is that the Present teacher's raw-frame-conditioned distribution is a faithful proxy for real-time perceptual evidence; this assumption fails when raw recent frames are themselves corrupted or uninformative (e.g., occlusion or motion blur), in which case $d_i$ reflects present-view noise rather than genuine conflict and the gate may suppress valid historical recall. The trust-region indicator $I[d_i \le \epsilon_t \cdot r_i]$ measures whether historical semantics are admissible as a distillation signal because the named assumption is that the calibration-stream quantile $\epsilon_t$ transfers to the test stream's drift regime and that $r_i$ correctly down-weights corrupted Present views; this assumption fails under abrupt distribution shift beyond the calibration range or when the reliability cues mis-estimate corruption, in which case the indicator reflects stale tolerance or mis-estimated reliability rather than current perceptual dominance. The learned gate $g_\theta$ measures the reliability of the arbitration decision under drift because the named assumption is that the drift augmentations span the test-time perturbation manifold and that the held-out correctness signal $y_i$ is a valid supervision target; this assumption fails when adversarial drift is out-of-manifold or when $y_i$ is itself noisy, in which case $g_\theta$ reflects in-distribution gate behavior rather than true arbitration reliability.

## Contribution

["TRAIL, a constrained dual-teacher on-policy self-distillation objective with a per-token, raw-frame-anchored trust region that bounds when the History teacher's caption-conditioned signal can update the student relative to the Present teacher.", 'A learned arbitration gate trained under distribution-shift and adversarial-drift augmentations, yielding a design principle that past-recall signals should be admitted only within a calibrated perceptual-dominance tolerance rather than unconditionally aligned.', 'An empirical protocol for evaluating conflict resolution in streaming video understanding by measuring past-present override rates and real-time perceptual accuracy under drift.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | StreamBench | Multi-turn streaming queries with past-present conflict |
| Primary metric | Answer accuracy on conflict subsets | Directly detects semantic overwrite of perceptual evidence |
| Diagnostic metric | AUC of $d_i = KL(p_P \| p_H)$ vs. human-annotated conflict labels | Validates the proxy before trusting the gate |
| Diagnostic metric | Calibration curves of $\epsilon_t$ across drift regimes | Checks quantile transfer assumption |
| Baseline | Recent-frames-only | Tests whether history signal is ever admissible |
| Baseline | StreamDuo | Tests value of trust-region over unconstrained dual-teacher |
| Baseline | Static-gate distillation | Tests value of drift-adaptive soft gating |
| Baseline | Confidence-gated routing (gate on student log-prob) | Tests Present-anchored vs. student-anchored reference |
| Ablation-of-ours | TRAIL with hard binary gate | Isolates soft trust-region decay contribution |
| Ablation-of-ours | TRAIL with fixed $\epsilon_t$ (no $r_i$ scaling) | Isolates reliability-scaled radius contribution |
| Ablation-of-ours | TRAIL with gate supervised on $I[d_i \le \epsilon_t]$ | Isolates held-out correctness supervision |
| Stress test | Corrupted-frame stress test (occlusion, blur, camera cut) | Exposes the named failure mode of the load-bearing assumption |

### Why this setup validates the claim

The central claim is that an unconstrained History teacher silently overwrites raw-frame perceptual evidence, and that a Present-anchored trust region admits historical semantics only where they do not conflict with current perception. StreamBench supplies exactly the conflict regime: multi-turn queries over long streams where recent frames and past captions disagree. The recent-frames-only baseline brackets the lower end—if it matches TRAIL, the History signal adds nothing and the whole arbitration machinery is unmotivated. StreamDuo brackets the upper end of unconstrained dual-teacher alignment, testing whether bounding the History signal matters at all. The static-gate baseline tests whether the drift-adaptive gate earns its complexity, the confidence-gated baseline tests whether anchoring on the Present teacher rather than the student's own log-probabilities matters, and the hard-gate ablation tests whether the soft decay is doing real work rather than merely smoothing. The diagnostic AUC and calibration-curve metrics are included because the load-bearing assumption—that $d_i$ separates genuine conflict from present-view noise—must be verified before any accuracy gap can be attributed to the trust region. Accuracy on conflict subsets is the right primary metric because the predicted failure is precisely a correctness loss on tokens where present and past disagree; aggregate accuracy would dilute this signal with easy non-conflict tokens where all methods agree.

### Expected outcome and causal chain

**vs. Recent-frames-only** — On a case where a queried object left the frame several turns ago but its identity is still needed, the recent-frames-only baseline answers from current pixels and produces a confidently wrong or evasive response because it has no channel for past semantics. Our method admits the History teacher on exactly those tokens where the Present teacher is uninformative (low $r_i$, widened $\epsilon_t \cdot r_i$) or where the two distributions agree ($d_i \le \epsilon_t \cdot r_i$), so the caption-derived identity is distilled in. We expect a large gap on long-recall subsets and near-parity on purely present-frame queries, where the trust region suppresses History.

**vs. StreamDuo** — On a case where a caption misdescribes a currently visible object (e.g., a blurry caption asserting a color the raw frames contradict), StreamDuo's unconstrained dual-teacher alignment lets the caption view pull the student away from raw-frame evidence because nothing bounds the History signal. Our method computes the Present-History divergence, exceeds the reliability-scaled trust radius, and decays the History weight toward zero on that token, so the Present teacher dominates. We expect StreamDuo to show elevated error specifically on caption-contradicts-frame subsets, with TRAIL recovering most of that gap while matching StreamDuo elsewhere.

**vs. Static-gate distillation** — On a case where the stream's drift regime shifts abruptly mid-stream (lighting change, camera cut), a fixed tolerance calibrated on the earlier regime either over-admits History under the new noise or over-suppresses valid recall. Our method's learned gate, trained under drift augmentations, shifts the effective tolerance with the observed regime, and the reliability-scaled radius $\epsilon_t \cdot r_i$ widens admission when the Present view is degraded. We expect the static-gate baseline to degrade sharply after the shift point while TRAIL's degradation is markedly shallower, producing a gap concentrated in post-shift segments.

**vs. Confidence-gated routing** — On a case where the student has drifted and is confidently wrong while the Present teacher is correct, confidence-gated routing admits History because the student's own log-probabilities are high, whereas TRAIL anchors on $p_P$ and suppresses History. We expect confidence-gated routing to show elevated error on drifted-student subsets and TRAIL to recover that gap.

**vs. TRAIL with fixed $\epsilon_t$ (no $r_i$ scaling)** — On a corrupted-frame segment (occlusion or motion blur), the fixed-radius variant computes high $d_i$ from present-view noise and suppresses valid historical recall, while the reliability-scaled variant widens $\epsilon_t \cdot r_i$ and admits History. We expect the fixed-radius variant to degrade on corrupted segments and the reliability-scaled variant to recover, with the gap concentrated on corrupted-frame tokens.

**vs. TRAIL with gate supervised on $I[d_i \le \epsilon_t]$** — On a segment where $p_P$ is corrupted, the self-referential gate learns to reproduce the corrupted indicator, while the held-out-correctness gate learns to suppress History only when $p_P$ is actually wrong. We expect the self-referential variant to show higher error on corrupted segments and the held-out-correctness variant to recover.

**Corrupted-frame stress test** — We inject occlusion, motion blur, and camera cuts at controlled rates and report the degradation curve of conflict-subset accuracy for TRAIL and all baselines. Under the load-bearing assumption, TRAIL should degrade gracefully because $r_i$ widens the trust radius; if TRAIL degrades as fast as StreamDuo, the reliability scaling is not doing its job and the assumption is exposed.

### What would falsify this idea

If TRAIL's gain over StreamDuo is uniform across conflict and non-conflict subsets rather than concentrated on caption-contradicts-frame tokens, the trust region is not the causal mechanism. If the hard-gate ablation matches TRAIL everywhere, the soft decay and drift-adaptive gate are unnecessary complexity. If the diagnostic AUC of $d_i$ against human-annotated conflict is near chance, the proxy is invalid and no accuracy gap can be attributed to the trust region.

## References

1. Harmonizing Past and Present: Streaming Video Understanding via Complementary On-Policy Self-Distillation
