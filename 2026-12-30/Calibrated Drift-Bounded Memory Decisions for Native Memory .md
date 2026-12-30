# Calibrated Drift-Bounded Memory Decisions for Native Memory Tokens

## Motivation

Native memory architectures such as MemGist let dedicated memory tokens autonomously decide what to retain and when to recall, but those decisions are produced by an uncalibrated learned signal whose reliability is not tracked as the memory pool grows or latent states drift; M+'s co-trained retriever relevance signal has the same structural gap. The root cause is that retention and recall are trained as point predictions over a fixed pool distribution, so their confidence has no held-out correctness target and no mechanism that detects distribution shift when the pool expands. This makes it impossible to know when an autonomous memory decision should be trusted, deferred, or escalated to verbatim retrieval.

## Key Insight

A retention or recall decision is only trustworthy if its confidence is calibrated against held-out decision correctness under the current pool-size and latent-drift regime, so a per-decision reliability score must be conditioned on a drift statistic computed from the same memory-token geometry that defines the decision.

## Method

## Calibrated Drift-Bounded Memory Decisions (CDMD)

**(A) What it is.** CDMD augments a MemGist-style native memory architecture with a reliability head that outputs, for each retention or recall decision, a calibrated probability that the decision is correct, conditioned on a pool-size bucket and a latent-drift statistic. Inputs are the memory-token hidden states, the candidate memory pool, and the current decision context; outputs are a decision (retain / latent-recall / verbatim-retrieve) plus a calibrated reliability score and a drift flag that triggers verbatim fallback when reliability falls below a threshold. The load-bearing assumption is stated explicitly: held-out decision-correctness labels collected in a fixed calibration pool remain predictive of deployment-time decision correctness within each pool-size bucket, so a temperature-scaled reliability head conditioned on pool bucket and a rolling-window latent-drift statistic yields a calibrated p_correct that can be trusted to gate escalation. This assumption is tested directly in the experiment (assumption-validation plots) and is the reason the drift gate exists.

**(B) How it works.**

```pseudocode
# Inputs: memory tokens H_m (hidden states, dim d=4096 for a 7B-class backbone),
#         pool P, decision context x
# Hyperparameters: pool buckets B=[1k,4k,16k,64k,160k], drift window W=256,
#   calibration set size N_cal=4096 per bucket (hierarchical pooling fallback
#   to the nearest populated bucket when a bucket has <512 labeled examples),
#   reliability threshold tau=0.8, drift bound delta=0.15,
#   temperature T learned on calibration set (one scalar per bucket),
#   reliability head = 2-layer MLP, hidden=256, GeLU, dropout=0.1

1. decision_logits = MemGistDecisionHead(H_m, x)          # retain / latent / verbatim
2. decision = argmax(decision_logits)
3. pool_bucket = bucket(|P|, B)                          # discrete pool-size regime
4. drift_stat = latent_drift(H_m, W)                     # mean cosine distance
                                                         # between current and W-step-old
                                                         # memory-token states, averaged
                                                         # over the last W=256 steps
5. reliability_logit = ReliabilityHead([H_m, x, pool_bucket, drift_stat])
6. p_correct = sigmoid(reliability_logit / T)            # temperature-scaled
7. if p_correct < tau or drift_stat > delta:
       decision = verbatim_retrieve                   # escalate to paired text
       drift_flag = True
   else:
       drift_flag = False
8. return decision, p_correct, drift_flag

# Training (three stages, extending MemGist's SFT):
# Stage 1: MemGist SFT as in prior work (retention/recall/verbatim labels).
# Stage 2: Reliability head trained on held-out decision-correctness labels
#          (did the decision lead to correct downstream answer?) with BCE loss;
#          pool_bucket and drift_stat are inputs so calibration is regime-conditioned.
#          Correctness labels are produced automatically: exact-match against the
#          gold answer where available, otherwise an LLM-judge (same backbone,
#          temperature 0, binary correct/incorrect) with a 200-example human-audited
#          subset reporting inter-annotator agreement (Cohen's kappa).
# Stage 3: Temperature T fit on N_cal=4096 held-out examples per bucket by
#          minimizing NLL of p_correct against correctness labels, separately per
#          pool_bucket; buckets with <512 labeled examples share T with the nearest
#          populated bucket (hierarchical pooling).
```

**(C) Why this design.** We chose a separate reliability head over reusing the decision head's logits because the decision logits are optimized for action selection, not for correctness probability, and reusing them would repeat the uncalibrated-signal failure that motivates this work; the cost is an extra small head (2-layer MLP, hidden=256) and a held-out correctness labeling step. We chose pool-size bucketing over a continuous pool-size input because calibration error is known to vary by regime and discrete buckets allow per-bucket temperature fitting with limited calibration data, accepting coarse resolution at bucket boundaries. We chose a drift statistic computed from memory-token geometry over a rolling window rather than a generic input-distribution shift detector because the drift that matters is drift in the latent states that define the decision surface, accepting that the statistic is specific to the memory architecture. We chose verbatim-retrieval escalation over abstention because MemGist already pairs latent memory tokens with verbatim text, so escalation preserves information fidelity instead of discarding the query; the cost is additional retrieval latency when the reliability score is low. A domain expert would not describe this as a variant of MemGist because MemGist's decision tokens are action selectors, whereas CDMD adds a regime-conditioned correctness-calibration layer and a drift-triggered escalation rule that MemGist does not contain; nor is it a variant of standard confidence gating, because the reliability signal is trained against held-out decision correctness and conditioned on pool-size and drift regimes rather than read off log-probabilities.

**(D) Why it measures what we claim.** The reliability score `p_correct` measures decision trustworthiness because the temperature-scaled sigmoid is fit on held-out decision-correctness labels within each pool-size bucket, under the assumption that held-out correctness labels are drawn from the same decision distribution as deployment decisions in that bucket; this assumption fails when the deployment pool composition differs from the calibration pool, in which case `p_correct` reflects calibration-set correctness rather than current decision correctness. The drift statistic `latent_drift` measures latent-state distribution shift because it compares current memory-token hidden states to a rolling window of prior states, under the assumption that memory-token geometry is a sufficient statistic for the decision surface; this assumption fails when drift occurs in the paired verbatim text but not in the latent states, in which case the statistic reflects latent stability rather than retrieval fidelity. The drift flag measures whether the reliability score is operating in its calibrated regime because it triggers escalation when drift exceeds `delta`, under the assumption that calibration holds within the drift bound; this assumption fails when drift is gradual and stays below `delta` while accumulating bias, in which case the flag reflects instantaneous rather than cumulative drift. These three assumptions (A: memory-token geometry is a sufficient statistic for the decision head's correctness surface; B: drift below delta implies calibration holds; F: drift in paired verbatim text with stable latents, or gradual cumulative drift below delta) are the named equivalence and failure modes that the assumption-validation experiments below test directly.

## Contribution

['A calibrated reliability head for native memory-token retention and recall decisions that conditions correctness probability on pool-size regime and a memory-token latent-drift statistic, with per-bucket temperature fitting on held-out decision-correctness labels.', 'A drift-triggered escalation rule that routes low-reliability or high-drift decisions to verbatim retrieval, converting an uncalibrated autonomous memory decision into a reliability-gated decision with an explicit fallback path.', "A three-stage training recipe extending MemGist's supervised fine-tuning with a decision-correctness calibration stage and a per-regime temperature-fitting stage."]

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Long-horizon agentic memory benchmark with paired verbatim text (e.g., LOCOMO and Long-MT-Bench+ as used by SeCom, plus a long-horizon agentic task suite) | Tests latent–verbatim tradeoff under real drift |
| Primary metric | Decision-correctness accuracy under calibration (ECE, 15-bin) | Directly measures reliability claim, not just accuracy |
| Secondary metric | Retrieval rate (fraction of queries escalated to verbatim) and downstream task success | Quantifies latency–fidelity tradeoff and agentic impact |
| Baseline | MemGist | Tests whether calibration layer adds beyond native memory |
| Baseline | Uncalibrated confidence gating | Tests whether held-out correctness training matters |
| Baseline | Static verbatim-only retrieval | Tests whether drift-triggered escalation is necessary |
| Baseline | Conformal-prediction calibration baseline (split-conformal on decision logits, per bucket) | Tests whether regime-conditioned calibration is more than existing UQ |
| Ablation-of-ours | CDMD without drift statistic | Isolates drift-conditioned escalation contribution |
| Ablation-of-ours | CDMD with drift statistic computed on verbatim-retrieval agreement instead of latent geometry | Tests the sufficiency assumption of memory-token geometry |
| Diagnostic | Assumption-validation plots: (1) correlation between latent_drift and actual decision-correctness degradation across pool sizes; (2) calibration-set vs. deployment-pool correctness distributions per bucket | Directly tests the two named assumptions |

### Why this setup validates the claim

The central claim is that a regime-conditioned reliability head, trained on held-out decision-correctness labels and gated by a latent-drift statistic, yields trustworthier memory decisions than either native memory action selection or raw confidence gating. MemGist tests the sub-claim that calibration adds value beyond the base architecture; uncalibrated confidence gating tests whether the held-out correctness training and bucket conditioning are doing the work rather than any confidence signal; static verbatim-only retrieval tests whether drift-triggered escalation is needed at all versus always paying retrieval cost; the conformal-prediction baseline tests whether the regime-conditioned calibration is a repackaging of existing uncertainty quantification. The ablation removes the drift statistic while keeping the reliability head, isolating whether the drift gate—not just calibration—produces the predicted pattern; the verbatim-agreement drift ablation tests whether memory-token geometry is a sufficient statistic for retrieval fidelity. Calibration error (ECE) alongside decision accuracy is the right primary metric because the claim is about trustworthiness of the score, not raw accuracy; a method could be accurate yet miscalibrated, and ECE detects exactly that failure. The paired verbatim text in the dataset is essential because it lets the escalation path be exercised and its fidelity benefit measured. The assumption-validation plots are essential because the load-bearing assumption—that fixed-pool calibration labels remain predictive of deployment-time correctness within each bucket—is exactly what the drift mechanism is supposed to protect, so the plots either confirm the assumption or expose the failure mode the method concedes.

### Expected outcome and causal chain

**vs. MemGist** — On a case where the memory pool grows past the calibration-relevant regime and latent tokens compress away a detail needed for a later query, MemGist produces a latent recall that misses the detail because its decision tokens are action selectors optimized for selection, not correctness probability. Our method instead conditions the reliability head on the pool-size bucket and escalates to verbatim retrieval when the calibrated score drops, because correctness labels were fit per bucket. We expect a noticeable gap on large-pool subsets but near-parity on small-pool subsets, where calibration and action selection coincide.

**vs. Uncalibrated confidence gating** — On a case where the decision head is confidently wrong (high logit, incorrect action), raw confidence gating produces a high-confidence wrong decision because log-probabilities are not correctness probabilities. Our method instead uses a sigmoid fit against held-out correctness labels within each pool bucket, so the same confident-but-wrong case yields a low calibrated score and triggers verbatim fallback. We expect a clear ECE reduction concentrated in mid-to-large pool buckets, with accuracy gains following the same subset pattern.

**vs. Static verbatim-only retrieval** — On a case where latent recall would have been sufficient and cheap, static verbatim-only retrieval pays retrieval latency and context cost on every query because it never trusts latent memory. Our method instead keeps latent recall when the calibrated score exceeds threshold and drift is bounded, reserving verbatim retrieval for low-reliability or high-drift cases. We expect comparable accuracy with materially lower retrieval rate, and the ablation without the drift statistic should show the escalation rate rising under drift, confirming the drift gate is what preserves the latency–fidelity tradeoff.

**vs. Conformal-prediction calibration baseline** — On a case where the pool-size bucket changes and the conformal calibration set is drawn from a different bucket, split-conformal produces a coverage guarantee that is valid only under exchangeability and therefore mis-covers in the shifted bucket. Our method instead fits a per-bucket temperature on held-out correctness labels and conditions the reliability head on the drift statistic, so the calibrated score tracks the current regime rather than the calibration regime. We expect CDMD to match conformal coverage in the calibration bucket but to show lower ECE and better escalation decisions in shifted buckets, with the gap concentrated where drift_stat exceeds delta.

### What would falsify this idea

If the CDMD gain over MemGist is uniform across pool-size buckets and drift levels rather than concentrated in the large-pool and high-drift subsets where the predicted failure modes occur, the calibration-and-drift mechanism is not what produces the improvement. Likewise, if removing the drift statistic leaves ECE and escalation behavior unchanged, or if the assumption-validation plots show latent_drift is uncorrelated with decision-correctness degradation, the drift-bounded claim is unsupported.

## References

1. MemGist: Towards Autonomous Hybrid Memory for Large Language Models
