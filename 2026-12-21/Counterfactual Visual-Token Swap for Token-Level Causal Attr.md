# Counterfactual Visual-Token Swap for Token-Level Causal Attribution in Interleaved Multimodal Reasoning

## Motivation

Existing interleaved multimodal chain-of-thought methods—such as Attention-driven Selection (ADS) insertion in ICoT and region-conditioned reasoning in VLM-R³—report end-task accuracy gains from inserting visual regions into the reasoning trace, but they never disentangle whether the gain comes from the inserted visual content itself or from the grounding, cropping, and resolution-change event that produced it. Demystifying Thinking With Images narrows this gap with component-wise ablations showing that on general benchmarks models are at least as accurate without TWI and that on high-resolution images most gain comes from grounding alone without depending on focus content, yet its ablations remain at the component level and cannot identify which individual inserted tokens are causally necessary for a specific reasoning step. The structural root cause is that grounding action and visual content are co-generated in every existing pipeline, so no counterfactual contrast holding the grounding event fixed while varying only the inserted content has ever been measured, leaving the field unable to attribute reasoning credit at token granularity.

## Key Insight

Holding the grounding event (region coordinates, crop geometry, insertion position, and resolution budget) fixed while substituting the inserted visual content with matched decoys creates an identifiable counterfactual contrast in which the only varying quantity is the semantic content of the inserted tokens, so token-level attribution over the interleaved trace can separate causal contribution of visual content from the causal contribution of the grounding event that produced it.

## Method

**What it is.** Counterfactual Visual-Token Swap (CVTS) is a test-time causal identification protocol for interleaved multimodal chain-of-thought. Given a multimodal question, an MLLM's interleaved reasoning trace, and the set of grounding events that inserted visual tokens into that trace, CVTS outputs a per-inserted-token causal attribution score and a decomposition of each reasoning step's contribution into a content component and a grounding-event component.

**Load-bearing assumption (stated explicitly).** CVTS assumes *decoy exchangeability*: that a decoy crop inserted at the recorded region coordinates, crop geometry, insertion position, and resolution is exchangeable with the factual crop under the model's conditional distribution given those fixed quantities, so that the only quantity varying between factual and counterfactual traces is the semantic content of the inserted tokens. This assumption fails when the model detects the decoy as out-of-distribution or inconsistent with the surrounding textual rationale, in which case the log-odds shift reflects anomaly sensitivity rather than content necessity. CVTS therefore does not report a_j as an absolute log-odds shift; it reports a_j only as a rank statistic calibrated against a null distribution of swaps the grounding policy itself marks as irrelevant, and it bounds the distribution-shift artifact with a same-image negative control.

**How it works.**

```pseudocode
INPUT: question q, image I, MLLM M, trace T = [t_1, ..., t_L]
OUTPUT: token attribution rank r_j for each inserted visual token,
        grounding-event score g_k, null-calibrated a_j

PHASE 1 — Record grounding events
  Run M on (q, I) with the model's native TWI/ADS policy.
  For each grounding event k that fires, record:
    region_k = (x1, y1, x2, y2) in original-image coordinates
    crop_geometry_k = (w_k, h_k), insertion_position_k in T,
    resolution_k = pixel budget of the inserted crop
  T is the factual interleaved trace.
  Answer vocabulary V = the model's top-100 next-token candidates
  at the answer position, fixed across all factual and decoy runs;
  log P_M(answer | .) is the length-normalized log-likelihood of the
  gold answer string under V.

PHASE 2 — Construct matched decoys (content-only interventions)
  For each grounding event k, build three decoy traces that
  preserve region_k, crop_geometry_k, insertion_position_k, and
  resolution_k exactly, varying only content:
    D1 (same-geometry, different content): crop the SAME (w_k, h_k)
       rectangle from a donor image I' matched on scene category and
       global color statistics (validated: chi-square color-histogram
       distance < 0.05 and identical scene-category label), then
       resize to resolution_k.
    D2 (same content, reduced resolution): insert the true crop but
       downsample to 0.25 * resolution_k then upsample back, so
       pixel count and geometry are unchanged but fine detail is
       removed.
    D3 (content-shuffled): spatially permute the true crop's patches
       at the same patch grid and resolution.
  Re-run M on (q, I, decoy trace) for each decoy; the model is NOT
  re-prompted to re-ground — the decoy tokens occupy the exact
  positions the factual tokens occupied.

PHASE 3 — Token-level attribution readout
  For each inserted visual token j in event k, compute the
  counterfactual log-odds shift of the final answer:
    a_j = log P_M(answer | T) - log P_M(answer | T with token j
          replaced by its decoy counterpart, averaged over D1-D3)
  Aggregate a_k = sum_j a_j over event k.
  Compute the grounding-event score by swapping the region's
  coordinates (not its content) with a matched random region of the
  same geometry:
    g_k = log P_M(answer | T) - log P_M(answer | T with region_k
          replaced by random region of identical geometry)
  Report the content-versus-grounding decomposition
    delta_k = a_k - g_k.

PHASE 4 — Null calibration and distribution-shift control
  Build a null distribution of a_j by swapping tokens that the
  grounding policy itself marks as irrelevant (tokens outside the
  recorded region_k) at identical geometry and position; report a_j
  as a rank statistic relative to this null (percentile of a_j in
  the null distribution) rather than as an absolute log-odds shift.
  Run a same-image negative control: replace the true crop with a
  blank or Gaussian-noise patch at identical geometry and resolution,
  and report the resulting log-odds shift as an upper bound on the
  distribution-shift artifact. Report the two interventions' rank
  correlations separately rather than relying on delta_k alone.

PHASE 5 — Faithfulness audit
  Require that a_j computed on the factual trace predicts the
  answer-flip rate observed when token j is removed entirely;
  report Spearman correlation between a_j and the removal-flip rate
  across all inserted tokens.
```

**Why this design.** We chose to hold region coordinates, crop geometry, insertion position, and resolution budget strictly fixed across factual and decoy traces rather than re-running the grounding policy on the decoy image, because re-grounding would re-introduce the very coupling between grounding decision and content that the protocol is meant to break, accepting the cost that decoys may be semantically implausible at the recorded coordinates. We chose three complementary decoys (donor-content, resolution-reduced, patch-shuffled) over a single decoy because each targets a different confound—scene semantics, fine detail, and spatial layout—accepting the cost of tripling the forward passes per trace. We chose a log-odds counterfactual readout over attention-map attribution because attention weights are not a causal quantity and would collapse the protocol onto the same correlational evidence that Attention-driven Selection (ADS) in ICoT already uses, accepting the cost that log-odds requires a fixed answer vocabulary and a calibrated likelihood. We chose to report the content-versus-grounding decomposition delta_k explicitly rather than a single aggregate score because Demystifying Thinking With Images has already shown that grounding alone can carry most of the TWI gain on high-resolution images; a domain expert would not describe CVTS as a variant of that component-wise ablation, because CVTS intervenes on individual inserted tokens at fixed grounding rather than removing whole components, which is what makes token-level identification possible. We added the null calibration and same-image negative control because the decoy-exchangeability assumption is load-bearing and must be bounded empirically rather than asserted.

**Why it measures what we claim.** The counterfactual log-odds shift a_j measures the causal necessity of inserted visual token j for the final answer because holding region coordinates, crop geometry, insertion position, and resolution fixed makes the decoy the unique varying cause between factual and counterfactual traces; this assumption fails when the decoy introduces an out-of-distribution artifact that the model detects as anomalous, in which case a_j reflects distribution-shift sensitivity rather than content necessity. The grounding-event score g_k measures the causal contribution of the grounding action itself because the region swap preserves content statistics while changing only which image region is referenced; this assumption fails when the random region happens to contain task-relevant content, in which case g_k underestimates the grounding contribution. The content-versus-grounding decomposition delta_k measures whether the inserted tokens carry information beyond the act of grounding because the two interventions are matched on geometry and position; this assumption fails when the model's reasoning trace is insensitive to both content and grounding, in which case delta_k reflects noise rather than a meaningful decomposition. The faithfulness audit's rank correlation measures whether a_j is a faithful attribution rather than a correlational score because token removal is an independent intervention that does not share the decoy construction's assumptions; this assumption fails when removal changes trace length and thereby perturbs positional encodings, in which case the correlation is attenuated by a positional confound rather than by attribution error. The null-calibrated rank statistic measures whether a_j exceeds what the grounding policy's own irrelevance marking predicts because the null swaps are drawn from tokens the policy marks irrelevant at identical geometry; this assumption fails when the policy's irrelevance marking is itself correlated with content necessity, in which case the null is contaminated and the rank statistic is biased.

## Contribution

['Counterfactual Visual-Token Swap (CVTS), a test-time causal identification protocol that holds grounding geometry, insertion position, and resolution budget fixed while substituting inserted visual content with three matched decoy families (donor-content, resolution-reduced, patch-shuffled), enabling token-level attribution over interleaved multimodal reasoning traces.', 'A content-versus-grounding decomposition that separates the causal contribution of inserted visual tokens from the causal contribution of the grounding event that produced them, operationalizing the component-level finding of Demystifying Thinking With Images at token granularity.', 'A faithfulness audit linking counterfactual log-odds attribution to independent token-removal flip rates, providing a falsifiable check on whether attribution scores reflect content necessity rather than decoy artifacts.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | MathVista and ScienceQA | Fine-grained visual grounding and spatial reasoning stress cases |
| Primary metric | Spearman correlation between a_j and removal-flip rate | Directly tests attribution faithfulness against independent intervention |
| Baseline | Attention-driven Selection (ADS) attention maps | Correlational attribution without causal intervention |
| Baseline | Demystifying TWI component ablation | Whole-component removal, not token-level identification |
| Baseline | Raw removal-flip rate | Independent intervention but confounded by trace-length changes |
| Baseline | Same-image negative control (blank/noise patch) | Bounds distribution-shift artifact in decoy construction |
| Ablation-of-ours | CVTS with re-grounded decoys | Tests whether fixed-geometry decoys are necessary |
| Ablation-of-ours | CVTS without null calibration | Tests whether null-calibrated rank statistic is load-bearing |

### Why this setup validates the claim

The central claim is that CVTS yields token-level causal attributions of inserted visual tokens that are more faithful than correlational attention scores or whole-component ablations. MathVista and ScienceQA provide interleaved traces with multiple grounding events and fine-grained visual cues, so token-level attribution has enough events to rank. The ADS attention-map baseline tests whether causal intervention adds anything beyond the correlational signal already used by ICoT; if CVTS does not beat it on rank correlation with removal-flip rate, the causal framing is empty. The Demystifying TWI component ablation tests whether token-level identification matters beyond removing grounding wholesale; if whole-component ablation matches CVTS's diagnostic resolution, the finer protocol is unnecessary. Raw removal-flip rate is the independent intervention the audit correlates against, so it anchors the metric without sharing CVTS's decoy assumptions. The same-image negative control (blank or noise patch at identical geometry) bounds the distribution-shift artifact: if a_j computed with a blank patch is as large as a_j computed with a matched donor, then the log-odds shift reflects anomaly sensitivity rather than content necessity. The re-grounded-decoy ablation isolates the design choice that fixed geometry is what breaks the grounding-content coupling; if re-grounding performs equally, that choice is not load-bearing. The no-null-calibration ablation tests whether reporting a_j as a rank statistic relative to the grounding policy's own irrelevance marking is necessary for the attribution claim. Spearman correlation is the right metric because the claim is about ordering tokens by causal necessity, not about absolute log-odds scale, and rank agreement with an independent intervention is exactly what faithfulness means here.

### Expected outcome and causal chain

**vs. Attention-driven Selection (ADS) attention maps** — On a case where an inserted crop contains a salient but task-irrelevant object, ADS assigns high attention to those tokens because attention reflects salience rather than answer necessity. Our method instead swaps the token content at fixed geometry and position, so the log-odds shift isolates whether that content actually changes the answer, and the irrelevant-object tokens receive low a_j. We expect CVTS to show a clear rank-correlation advantage over ADS specifically on traces with distractor-heavy crops, with parity on clean single-object crops.

**vs. Demystifying TWI component ablation** — On a case where a trace has three grounding events and only one is answer-relevant, whole-component ablation removes all three and reports a large aggregate grounding effect, masking which event mattered. Our method instead scores each event and token separately at fixed grounding, so the relevant event receives high a_k while the other two receive near-zero scores. We expect CVTS to resolve event-level attribution where component ablation cannot, showing a noticeable gap on multi-event traces and parity on single-event traces.

**vs. Raw removal-flip rate** — On a case where removing a token shortens the trace and shifts positional encodings, the removal-flip rate fluctuates for reasons unrelated to content necessity, attenuating any correlation. Our method instead replaces content at fixed position and length, so a_j is not contaminated by positional perturbation. We expect CVTS to correlate more strongly with removal-flip rate on longer traces where positional confounds are largest, and to converge with it on short traces.

**vs. Same-image negative control (blank/noise patch)** — On a case where the model is sensitive to any visual anomaly at the inserted position, a blank or noise patch produces a large log-odds shift even though it carries no content. Our method reports this shift as an upper bound on the distribution-shift artifact and calibrates a_j against the null distribution of irrelevant-token swaps. We expect the negative-control shift to be substantially smaller than the matched-donor shift on content-relevant tokens, and comparable on content-irrelevant tokens, confirming that a_j is not dominated by anomaly sensitivity.

### What would falsify this idea

If CVTS's rank correlation with removal-flip rate is no better than ADS attention maps across all subsets, or if the re-grounded-decoy ablation matches CVTS exactly, or if the same-image negative control produces log-odds shifts as large as the matched-donor decoys, then the claimed causal token-level identification is not established and the fixed-geometry intervention is not doing the work.

## References

1. Demystifying Thinking With Images
