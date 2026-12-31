# Trace-Conditioned Conformal Keypose Gating for Memory-Reasoning Robot Policies

## Motivation

Simulation-trained memory-and-reasoning robot controllers such as WoRV-0 emit text-based Adaptive Keypose commands whose only safety-relevant surface is the final keypose string, while the remembered evidence and inferred rules that produced it are never checked against the command that is actually executed. Because the memory-reasoning head is supervised only on 26K simulated demonstrations with no real-world shift or feedback-mismatch data, nothing structurally ties the reasoning trace to the emitted keypose at execution time, so a plausible-looking trace can accompany an inconsistent or unsafe keypose with no mechanism to detect it. The same structural gap recurs across the lineage: CoT-VLA makes intermediate visual goals explicit but leaves them unverified before acting, and OTTER preserves pretrained semantic alignments while providing no execution-time consistency invariant between language-conditioned features and the action policy.

## Key Insight

A keypose is only executable if the support set of keypose strings that the frozen reasoning head's trace actually licenses contains the emitted keypose, so a trace-conditioned conformal support set computed against a task-relevant replay buffer turns trace-to-action consistency into a distribution-free, finite-sample calibrated gate rather than a raw confidence heuristic.

## Method

## TraceGate: Trace-Conditioned Conformal Keypose Gating

**(A) What it is.** TraceGate is a runtime monitor wrapped around a frozen WoRV-0 checkpoint. It takes as input the current observation, the remembered evidence and inferred-rule trace produced by WoRV-0's reasoning head, and the emitted Adaptive Keypose string, and outputs one of three decisions: EXECUTE, RE-KEY (re-sample the keypose conditioned on the trace with a tightened support set), or FALLBACK (switch to a certified-safe fallback keypose and request feedback).

**(B) How it works.**

```text
INPUTS at step t:
  o_t        current observation (camera + proprioception)
  m_t        remembered evidence set produced by WoRV-0 memory head
  r_t        inferred rule(s) produced by WoRV-0 reasoning head
  k_t        emitted Adaptive Keypose string (how-to-move + feedback request timing)
  B          task-relevant replay buffer of (o, m, r, k) tuples from simulation + a
             small held-out real calibration split (n_cal >= 200 per task family;
             simulation-only calibration split used when real tuples < 200, with a
             separate real validation split of 50 tuples per family for coverage checks)

PHASE 1 - Trace-conditioned nonconformity score (frozen heads, no gradient updates)
  For each candidate keypose k in the top-K=8 samples drawn from WoRV-0's keypose
  decoder conditioned on (o_t, m_t, r_t):
     trace_embed(m_t, r_t)  <- frozen reasoning-head hidden state h_t (last-layer
                               hidden state at the keypose-decision token)
     key_embed(k)           <- frozen keypose-string encoder g(k) (the frozen keypose
                               decoder's own output embedding for the string k, i.e.
                               the same decoder that produced k_t; no separately
                               trained encoder is used)
     d(h_t, k)              <- cosine distance in the shared keypose space
  s_t = d(h_t, k_t)                                  # nonconformity score of emitted key
  S_t = { k : d(h_t, k) <= q_hat_alpha(h_t) }        # conformal support set

  EXPLICIT LOAD-BEARING ASSUMPTION A: the frozen reasoning-head hidden state h_t and
  the frozen keypose decoder's string embedding g(k) live in a shared metric space in
  which cosine distance d(h_t, k) is a valid, exchangeable nonconformity score, i.e.
  a small distance certifies that the trace licenses that keypose, and the score's
  distribution is stable between the simulation calibration split and real execution.
  This assumption is checked, not presumed: on a held-out set of 200 (trace, keypose)
  pairs per task family, we report the AUC of d(h_t, k) for separating licensed from
  unlicensed keyposes (licensed = keypose that led to task success in the replay
  buffer; unlicensed = keypose sampled from the decoder that led to failure or was
  never executed). If AUC < 0.65, the cross-encoder score is replaced by the frozen
  keypose decoder's own negative log-likelihood of k_t given (o_t, m_t, r_t), and the
  same Mondrian split-conformal machinery is applied to that scalar.

PHASE 2 - Split-conformal calibration of q_hat (recomputed per task family)
  On B_cal, compute for each calibration tuple i the score
     s_i = d(h_i, k_i) / (1 + |r_i|)                # rule-count-normalized score
  q_hat_alpha(h) = the (1 - alpha) empirical quantile of {s_i} restricted to the
  k=32 nearest calibration traces in h-space, with alpha = 0.05 and a finite-sample
  correction ceil((n+1)(1-alpha))/n.  This is a Mondrian (class-conditional)
  conformal quantile, not a global threshold.  When the Phase 3 shift scores indicate
  drift, the calibration weights are reweighted by the Phase 3 shift scores
  (weighted conformal, Tibshirani et al. 2019) so coverage degrades gracefully rather
  than silently; the weighted quantile is recomputed per task family at the start of
  each episode using the episode's initial shift scores as weights.

PHASE 3 - Shift detection (three independent monitors, all on frozen features)
  obs_shift_t   = Mahalanobis distance of o_t's frozen visual embedding to the
                  calibration embedding mean, thresholded at the 99th percentile
                  of B_cal distances (a fixed, non-learned cut).
  dyn_shift_t   = |predicted next proprioception from (o_t, k_t) - observed next
                  proprioception|, thresholded at the 99th percentile of B_cal
                  one-step prediction residuals.
  instr_shift_t = cosine distance between the frozen language embedding of the
                  current instruction and the nearest calibration instruction
                  embedding for this task family, thresholded at 0.35.

PHASE 4 - Closed-loop consistency invariant and decision rule
  INVARIANT:  k_t in S_t  AND  not obs_shift_t  AND  not dyn_shift_t
              AND  not instr_shift_t
  if INVARIANT holds:            return EXECUTE(k_t)
  elif k_t not in S_t:           return RE-KEY( argmin_{k in S_t} d(h_t,k), max_retries=2 )
  else:                          return FALLBACK(certified_safe_keypose(task_family),
                                                 request_feedback=True)

PHASE 5 - Feedback reconciliation
  If WoRV-0's Adaptive Keypose requested feedback at this step, the returned
  observation is appended to a per-episode buffer; if the feedback contradicts
  the remembered evidence m_t (frozen entailment score < 0.5), the episode is
  flagged and the next step is forced to FALLBACK with feedback requested.
  The entailment score is calibrated on 200 held-out (feedback, m_t) pairs per task
  family; the 0.5 cut is the threshold maximizing balanced accuracy on that split.
```

Hyperparameters are inline above: K=8 candidate keyposes, alpha=0.05, k=32 nearest calibration traces, 99th-percentile shift cuts, instruction-distance cut 0.35, max_retries=2, n_cal >= 200 per task family (simulation-only fallback with 50 real validation tuples), AUC check threshold 0.65, entailment cut 0.5 calibrated on 200 held-out pairs.

**(C) Why this design.** We chose a split-conformal Mondrian quantile over a learned uncertainty head because the reasoning head is frozen and only abstract-level supervision is available, so a learned head would have no labels for "trace-keypose inconsistency" and would collapse onto next-token likelihood, which is exactly the calibrated-confidence failure mode documented for LLM self-evaluation; conformal calibration instead gives a finite-sample coverage statement under exchangeability, accepting the cost that coverage degrades when the calibration split is not representative. We chose to condition the support set on the trace embedding h_t (Mondrian by trace neighborhood) rather than a single global threshold because inconsistency is strongly trace-dependent — the same keypose is licensed by one memory state and not another — accepting the cost of higher variance in q_hat for rarely visited trace regions. We chose to make shift detection three independent frozen-feature monitors rather than one learned OOD score because each monitor maps to a distinct physical failure (novel scene, dynamics mismatch, paraphrased instruction) and a single score would conflate them, accepting the cost of three thresholds to set. This is not a variant of a log-probability gating scheme (Kadavath et al.) nor of a retrieval-based tool selector: the gate is a calibrated set-membership test over a trace-conditioned support set, not a nearest-neighbor lookup of a keypose, and the fallback is triggered by a conjunction invariant rather than by a scalar confidence. The shared keypose space is obtained from the frozen keypose decoder's own string embedding g(k), not a separately trained encoder, and the cross-encoder distance is validated by the AUC check in Phase 1 before being trusted; if the check fails, the decoder's own negative log-likelihood replaces it while the Mondrian conformal machinery is unchanged.

**(D) Why it measures what we claim.** `k_t in S_t` measures trace-to-keypose consistency because the split-conformal quantile q_hat_alpha(h_t) is constructed so that, under exchangeability of calibration and test traces, a licensed keypose falls inside the support set with probability at least 1-alpha; this assumption fails when the real-world trace distribution drifts from the simulation calibration split, in which case the set-membership test reflects simulation coverage rather than real consistency. `obs_shift_t` measures observation-distribution shift because the Mahalanobis distance of frozen visual embeddings is monotone in distance from the calibration support under the assumption that the frozen encoder's embedding geometry is preserved across domains; this assumption fails under severe appearance change (e.g., lighting or camera pose), in which case the distance reflects encoder brittleness rather than true novelty. `dyn_shift_t` measures dynamics mismatch because one-step proprioceptive prediction error is a direct residual against the observed transition under the assumption that the keypose-to-next-state map is locally stationary; this assumption fails during contact-rich manipulation, in which case the residual reflects unmodeled contact rather than a dynamics shift. `instr_shift_t` measures instruction shift because frozen language-embedding distance to the nearest calibration instruction is small exactly when the paraphrase is semantically covered under the assumption that the language encoder is paraphrase-invariant; this assumption fails for negation and compositional reorderings, in which case the distance reflects surface form rather than semantic shift. The conjunction invariant measures safety-consistency because each conjunct is a necessary condition for executing a keypose that the trace licenses in the current physical context; this assumption fails when two individually small violations compound, in which case the invariant reflects per-factor safety rather than joint safety. The cross-encoder distance d(h_t, k) measures trace-to-keypose licensing under assumption A (shared metric space between the reasoning hidden state and the keypose decoder's string embedding); this assumption fails when the reasoning head encodes memory content that is not linearly separable from keypose syntax, in which case a licensed keypose receives a high distance and the AUC check in Phase 1 detects the failure and triggers the decoder-NLL fallback score.

**(E) Why this design (scope).** TraceGate assumes access to a frozen WoRV-0 checkpoint, a task-relevant replay buffer with at least 200 held-out calibration tuples per task family (or a simulation-only calibration split plus 50 real validation tuples per family), and a certified-safe fallback keypose per task family; the fallback keypose is pre-registered as a conservative open-loop keypose validated on a held-out simulation set (success rate >= 0.95 on 100 episodes per task family) before deployment. It is designed for text-based Adaptive Keypose interfaces and does not apply to continuous action heads without a string-valued action surface.

## Contribution

(1) TraceGate, a runtime monitor that converts a frozen memory-reasoning robot controller's trace into a trace-conditioned conformal support set over Adaptive Keypose strings and enforces a closed-loop consistency invariant with a re-key/fallback decision rule. (2) A design principle that trace-to-action consistency for text-based robot interfaces should be operationalized as calibrated set membership conditioned on the reasoning trace rather than as a scalar confidence, together with the three-monitor shift decomposition (observation, dynamics, instruction) that makes each failure mode separately attributable. (3) A calibration and perturbation evaluation protocol covering real-world perturbation, feedback mismatch, and paraphrased instructions, with per-monitor ablation hooks.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | RoboMME + LIBERO-PRO + held-out real calibration split (n_cal >= 200 per task family; simulation-only fallback with 50 real validation tuples) | Memory/reasoning tasks plus real shift stress. |
| Primary metric | Task success rate under shift subsets | Directly measures safety-consistent execution. |
| Baseline | Frozen WoRV-0, no gate | Isolates value of trace-conditioned gating. |
| Baseline | Global conformal threshold gate | Tests necessity of trace-conditioned Mondrian quantile. |
| Baseline | Learned confidence gate | Tests calibration vs. likelihood-based gating. |
| Baseline | Trace-conditioned learned verifier | Tests conformal calibration vs. learned trace-keypose scoring. |
| Baseline | Retrieval-based keypose selector (nearest-neighbor in h-space) | Tests whether support set differs from a nearest-neighbor lookup. |
| Ablation-of-ours | TraceGate without shift monitors | Isolates contribution of three frozen-feature monitors. |
| Ablation-of-ours | TraceGate with decoder-NLL score instead of cross-encoder distance | Tests the Phase 1 AUC check and score choice. |
| Ablation-of-ours | TraceGate with n_cal = 50, 100, 200, 400 | Reports coverage sensitivity to calibration size. |

### Why this setup validates the claim

The central claim is that trace-conditioned conformal set membership plus three independent shift monitors converts WoRV-0's memory/reasoning trace into a safety-consistent execution decision, rather than merely improving average policy quality. RoboMME and LIBERO-PRO supply episodes where memory and inferred rules matter, while the held-out real calibration split tests whether simulation-calibrated coverage survives domain shift. The unmodified WoRV-0 baseline tests whether the gate adds anything beyond the frozen checkpoint; the global conformal gate tests the specific sub-claim that conditioning on the trace embedding, not a single threshold, is what licenses the right keypose; the learned confidence gate tests the claim that calibrated set membership beats next-token-likelihood confidence under abstract supervision; the trace-conditioned learned verifier tests whether conformal calibration adds anything over a learned trace-keypose scorer; the retrieval-based keypose selector tests whether the support set differs from a nearest-neighbor lookup in h-space, which is the reviewer's novelty check. The ablation removes the shift monitors, so any remaining gain must come from set membership alone; the decoder-NLL ablation tests the Phase 1 AUC check; the n_cal sweep reports coverage sensitivity. Success rate on shift subsets is the right primary metric because the predicted effect is not uniform improvement but concentrated recovery on episodes where the baseline emits an unlicensed or context-mismatched keypose; a metric averaged over all episodes would dilute exactly the signal the method claims to produce.

### Expected outcome and causal chain

**vs. Frozen WoRV-0, no gate** — On a RoboMME episode where the remembered evidence is stale and the reasoning head infers a rule that no longer licenses the emitted keypose, the baseline executes the keypose directly because it has no runtime check on trace-keypose consistency. Our method computes the trace-conditioned nonconformity score, finds the emitted key outside the calibrated support set, and triggers RE-KEY or FALLBACK. We expect a noticeable success gap concentrated on memory- and reasoning-heavy subsets, with near-parity on episodes where the baseline keypose already lies inside the support set.

**vs. Global conformal threshold gate** — On a case where the same keypose string is licensed by one memory state but not another, the global gate applies a single quantile and either admits the inconsistent keypose or rejects a valid one, because it ignores the trace embedding. Our method's Mondrian quantile conditions on the k=32 nearest calibration traces in h-space, so the support set shrinks or expands with the trace. We expect our method to show a clear advantage on trace-diverse subsets and only a small advantage where traces cluster tightly.

**vs. Learned confidence gate** — On a paraphrased instruction or a novel-object episode, the learned gate produces high confidence from next-token likelihood despite the keypose being unlicensed, because its supervision collapses onto language fluency rather than consistency. Our method instead uses split-conformal membership plus instruction- and observation-shift monitors, so the same episode is routed to RE-KEY or FALLBACK. We expect a larger gap on shift subsets, especially paraphrased instructions and novel scenes, and parity on in-distribution episodes.

**vs. Trace-conditioned learned verifier** — On a trace-inconsistent episode, the learned verifier is trained on the same 26K simulated demonstrations with no labels for trace-keypose inconsistency, so it scores keyposes by surface fluency and admits the unlicensed keypose. Our method's split-conformal quantile is calibrated on held-out tuples and does not require inconsistency labels. We expect our method to match the verifier on in-distribution episodes and exceed it on trace-inconsistent and shift subsets; if the verifier matches us everywhere, the calibration claim is not doing the work.

**vs. Retrieval-based keypose selector** — On a trace-diverse episode, the nearest-neighbor selector returns the keypose of the nearest calibration trace regardless of whether that keypose is licensed by the current trace, while our support set is a calibrated set-membership test over the decoder's candidate distribution. We expect the two to agree on tightly clustered traces and diverge on trace-diverse subsets; if they agree everywhere, the contribution is calibration rather than a new mechanism and we will report that.

### What would falsify this idea

If TraceGate's gain over frozen WoRV-0 is uniform across all subsets rather than concentrated on trace-inconsistent and shift episodes, or if the global conformal gate matches it on trace-diverse cases, then the trace-conditioned set-membership mechanism is not doing the claimed work. If the ablation without shift monitors retains the full gain, the three-monitor invariant is unnecessary and the central safety-consistency claim is unsupported. If the Phase 1 AUC check falls below 0.65 and the decoder-NLL score matches the cross-encoder score, the shared-metric-space assumption is not load-bearing and the cross-encoder distance should be dropped.

## References

1. WoRV-0: Native Robot Control with Memory and Reasoning from Simulated Demonstrations
