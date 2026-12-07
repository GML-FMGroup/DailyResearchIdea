# Cross-Decomposition Monotone Alignment Calibration for Text-to-Motion Generation

## Motivation

Across the field, text-motion alignment is optimized by structurally different proxies: MG-MotionLLM uses auxiliary granularity tasks, LaMP uses pretrained language-motion embeddings and LaMP-BertScore, AToM uses a GPT-4Vision reward, and GC-Motion uses token-level diffusion forcing with mixed-granularity captions. Each proxy is tuned at a single decomposition (token, event, clip, or embedding), and none is shown to preserve the ordering of motion-text pairs when the decomposition changes—so a generator that improves LaMP-BertScore at the embedding level can silently degrade event-level alignment, and AToM's reward can prefer motions that GC-Motion's token-level supervision would rank lower. The root cause is that alignment is treated as a per-decomposition scalar rather than a cross-decomposition invariant, so no training signal enforces that 'motion M1 is better described by text T than M2' remains true across token-, event-, clip-, and embedding-level views.

## Key Insight

If a monotone scoring function is learned on paired motion-text comparisons and constrained so that pairwise orderings are preserved across all four decompositions, then the shared latent alignment signal becomes identifiable up to monotone transformation, turning four conflicting proxy objectives into one consistent reward that no single-decomposition method can produce.

## Method

```pseudocode
# CD-MAC: Cross-Decomposition Monotone Alignment Calibration
# Inputs: motion-text pairs (M, T); four decomposition extractors D_token, D_event, D_clip, D_embed
# Output: calibrated alignment scorer f, and a calibrated reward r(M,T) used in T2M training

# Load-bearing assumption (stated explicitly):
#   A single shared monotone map g applied to four decomposition-specific scorers can make
#   pairwise motion-text orderings agree across token-, event-, clip-, and embedding-level views,
#   i.e., the four decomposition scores are related by a common monotone transformation rather
#   than being genuinely incommensurable or anti-correlated on the same pairs. This holds only
#   on pairs where every view is attribute-sensitive; we therefore certify attribute-sensitivity
#   per view (step 2b) and exclude blind-view pairs from L_order and OPR.

1. For each pair (M_i, T_i), compute four decomposition views:
     v_k^i = D_k(M_i, T_i)   for k in {token, event, clip, embed}
   (token: per-token motion-segment features; event: event-boundary pooled features;
    clip: whole-clip pooled features; embed: LaMP/CLIP-style joint embedding)

2. Build pairwise comparison sets: sample triples (M_i, M_j, T) where M_i and M_j
   are both paired with T or with semantically close texts; label preference y_ij in {0,1}
   from independent human event-level annotations (AToM MotionPrefer style, 3 annotators,
   majority vote; inter-annotator agreement reported). LaMP-BertScore is NOT used as a label
   source; it is retained only as a held-out diagnostic. Pairs where annotators disagree are
   held out from training and reported separately.

2b. Per-view attribute-sensitivity probe (certification): for each view k and each attribute
    a in {global speed, event order, motion frequency, body-part identity}, fit a 2-layer MLP
    probe (hidden=128, GeLU) from v_k to a, trained on 2,000 held-out pairs with attribute
    labels from the human annotation set. A view k is certified attribute-sensitive for a if
    probe accuracy exceeds the majority-class baseline by >= 10 percentage points. Pairs whose
    distinguishing attribute is not certified for all four views are marked blind-view pairs
    and excluded from L_order and from OPR; they are reported as a separate diagnostic
    (blind-view disagreement rate).

3. Learn a per-decomposition scorer f_k(v_k; theta_k) -> R with a shared monotone
   calibration head g: R -> R (isotonic, parameterized as a 2-layer MLP, hidden=256, GeLU,
   with positive weights via softplus on the first layer). Training loss:
     L_pair = sum_k sum_(i,j) BCE( g(f_k(v_k^i)), y_ij )
     L_order = sum_{k != l} sum_(i,j) max(0, margin - sign( g(f_k(v_k^i)) - g(f_k(v_k^j)) )
                                        * ( g(f_l(v_l^i)) - g(f_l(v_l^j)) ))
               restricted to certified pairs (step 2b)
     L_cal   = sum_k E[ ( g(f_k(v_k)) - y )^2 ]   # held-out calibration set of 512 examples
   Total: L = L_pair + lambda_order * L_order + lambda_cal * L_cal,
   with lambda_order = 0.5, lambda_cal = 0.1, margin = 0.1 (fixed by validation).

4. Freeze g and f_k. Define calibrated reward:
     r(M, T) = mean_k g(f_k(D_k(M, T)))
   Use r as (a) a regularizer in the T2M generator loss: L_gen = L_base - beta * r(M_hat, T),
   beta = 0.05, and (b) a reranker over N=8 sampled motions at inference.

5. Report cross-decomposition order-preservation rate (OPR): fraction of held-out certified
   pairs where sign(r_k(M_i,T) - r_k(M_j,T)) is identical for all k. Report OPR on certified
   pairs as primary; report blind-view disagreement rate separately as a diagnostic.
```

**Why this design.** We chose a shared monotone head g over four decomposition-specific scorers rather than four independent scorers because the monotone constraint is exactly the structural property that makes orderings comparable across decompositions, accepting the cost that g cannot represent decomposition-specific nonlinearities that violate monotonicity. We chose an isotonic-parameterized MLP (positive weights via softplus) over a free MLP because isotonicity is the minimal assumption that yields order preservation without requiring identical scales, accepting the cost that g is less expressive than a full MLP and may underfit strongly non-monotone proxy scores. We chose a pairwise ranking loss (L_pair + L_order) over direct regression to a single scalar label because pairwise comparisons are the only supervision that is well-defined across decompositions (absolute alignment scores are not comparable), accepting the cost that we need O(n^2) pairs and must filter by annotator agreement. We chose to use the calibrated reward as a soft regularizer with beta = 0.05 rather than as the sole training signal because the base T2M loss already encodes motion realism and we do not want calibration to override it, accepting the cost that the reward's influence is bounded and must be validated per base model. This differs from LaMP's LaMP-BertScore, which is a single embedding-level metric with no cross-decomposition constraint, and from AToM's GPT-4Vision reward, which is a single event-level scalar; a domain expert would not describe CD-MAC as a variant of either because neither learns a shared monotone map across decompositions—they each measure alignment at one level and assume transfer.

**Why it measures what we claim.** The cross-decomposition order-preservation rate (OPR) measures alignment consistency because we assume that if two motions are ordered by text T under one decomposition, a faithful alignment signal must order them identically under any other decomposition; this assumption fails when a decomposition is systematically blind to a motion attribute (e.g., token-level features miss global speed), in which case OPR reflects decomposition-specific bias rather than true inconsistency. We therefore certify attribute-sensitivity per view (step 2b) and compute OPR only on certified pairs, reporting blind-view disagreement separately. The calibrated reward r(M,T) measures text-motion alignment quality because we assume that the held-out calibration set (pairs with independent human event-level labels) is representative of the alignment concept, so that g(f_k(.)) is monotone in the agreed label; this assumption fails when the human labels are biased or unrepresentative, in which case r reflects that bias rather than human-perceived alignment. The order-preservation penalty L_order measures cross-decomposition invariance because we assume that sign agreement of pairwise differences is the correct operationalization of 'same ordering', which fails when score magnitudes are compressed near zero (ties), in which case L_order is dominated by noise; we mitigate by margin = 0.1 and by filtering near-tie pairs.

## Contribution

['A cross-decomposition monotone alignment calibration framework (CD-MAC) that learns a shared isotonic scoring head over token-, event-, clip-, and embedding-level motion-text views with an explicit order-preservation loss, producing a single calibrated alignment reward usable as a T2M training regularizer or reranker.', 'The cross-decomposition order-preservation rate (OPR) as a measurable property of alignment scorers, and the empirical finding that single-decomposition proxies (LaMP-BertScore, AToM reward) exhibit lower OPR than CD-MAC on held-out paired comparisons.', 'A calibration protocol that filters pairwise supervision by agreement between human event-level labels and embedding-level scores, yielding a held-out calibration set for monotone alignment scoring.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | HumanML3D + AToM MotionPrefer event-level subset (independent human labels, 3 annotators) | Pairs event-level text labels with motions for alignment supervision. |
| Primary metric | Cross-decomposition order-preservation rate (OPR) on certified pairs | Directly operationalizes the consistency claim being tested. |
| Baseline | LaMP (LaMP-BertScore reranking) | Single embedding-level alignment signal, no cross-decomposition constraint. |
| Baseline | AToM (GPT-4Vision reward fine-tuning) | Single event-level scalar reward, assumes transfer across levels. |
| Baseline | GC-Motion (streaming granularity-aware) | Multi-granularity conditioning without calibrated shared scorer. |
| Ablation-of-ours | CD-MAC w/o monotone head g (four free scorers) | Isolates whether monotonicity, not just ensembling, yields consistency. |
| Diagnostic | Blind-view disagreement rate (pairs excluded by step 2b) | Quantifies legitimate attribute-blindness vs. spurious disagreement. |

### Why this setup validates the claim

The central claim is that a shared monotone calibration across four decomposition views yields an alignment signal that is order-consistent across decompositions and therefore a better T2M reward. OPR on held-out certified pairs is the right primary metric because it directly measures the property the method asserts—sign agreement of pairwise orderings across token, event, clip, and embed views—rather than a downstream proxy that could improve for unrelated reasons. The per-view attribute-sensitivity probe (step 2b) ensures OPR is computed only on pairs where every view is certified attribute-sensitive, so OPR reflects true cross-decomposition consistency rather than decomposition-specific blindness; blind-view pairs are reported separately as a diagnostic. LaMP tests the sub-claim that a single embedding-level metric lacks cross-decomposition consistency: if LaMP's ordering disagrees across views while CD-MAC's agrees, the monotone-sharing mechanism is doing the work. AToM tests the sub-claim that a single event-level scalar does not transfer: on event-structured prompts where event-level and token-level orderings diverge, AToM should show OPR breakdown. GC-Motion tests whether granularity-aware conditioning alone, without a calibrated shared scorer, achieves consistency. The free-scorer ablation is decisive: if four independent scorers match CD-MAC's OPR, the monotone head is unnecessary and the claim collapses to ensembling. Together these form a falsifiable test because each baseline isolates one mechanism gap the method claims to close.

### Expected outcome and causal chain

**vs. LaMP (LaMP-BertScore)** — On a case where two motions differ mainly in event timing (same actions, different order) but share embedding-level semantics, LaMP-BertScore produces near-identical scores because its CLIP-derived joint embedding pools over the clip and is blind to event ordering. Our method instead scores the event view separately and constrains it to agree in sign with the token view via L_order, so timing-sensitive orderings surface. We expect a clear OPR gap on event-ordering pairs but rough parity on clip-level semantic pairs, exactly the subset pattern the mechanism predicts.

**vs. AToM (GPT-4Vision reward)** — On a case where a prompt specifies motion frequency (e.g., "wave twice") and the generated motion has correct content but wrong count, AToM's single event-level scalar collapses integrity, temporal, and frequency sub-scores into one reward, so a motion that is globally plausible but frequency-wrong receives a middling score indistinguishable from a timing-wrong motion. Our method keeps per-decomposition scores and a monotone head, so the token view's frequency signal and the event view's timing signal remain separately ordered and jointly calibrated. We expect CD-MAC's reranker to select the frequency-correct motion noticeably more often on frequency-defined prompts, with parity on simple whole-clip prompts.

**vs. GC-Motion (granularity-aware conditioning)** — On a case where mixed-annotation data introduces heading drift (GC-Motion's own reported failure), GC-Motion's granularity-aware conditioning reduces drift by supervising token-level diffusion forcing but has no mechanism to check that its clip-level and token-level judgments agree, so a motion can be locally well-conditioned yet globally misordered. Our method's L_order explicitly penalizes sign disagreement between clip and token scorers, so inconsistent motions are down-ranked before emission. We expect a larger OPR gain on the mixed-annotation subset than on the clean-annotation subset, and a corresponding reduction in reranked heading-drift cases.

### What would falsify this idea

If the free-scorer ablation matches CD-MAC's OPR and downstream reranking gains, the monotone shared head is doing no work and the central claim is wrong. Likewise, if OPR gains are uniform across event-ordering, frequency, and clip-semantic subsets rather than concentrated where the predicted decomposition disagreement occurs, the metric is not capturing the claimed consistency mechanism.

## References

1. GC-Motion: Streaming Text-to-Motion with Granularity-Aware Conditioning and Contact-Guided Decoding
