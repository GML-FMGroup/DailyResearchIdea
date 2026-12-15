# Refinement-Consistent Structure-Preserving Readouts for Compositional Video-Language Grounding

## Motivation

BiSeek repurposes a generative video-language backbone into structure-preserving readouts for temporal extent, box geometry, and mask sets, but its readouts are defined for a single query: the abstract specifies unit-boundary temporal readouts and query-boundary mask-set readouts without any invariant relating a parent query's prediction to those of its sub-queries. The same structural gap recurs in SF2T's fragment-level fine-grained targets and in Video Contrastive Decoding's temporal-consistency perturbation, where temporal granularity is either fixed by annotation fragments or distorted at decoding without a composition operator. Because these branches optimize granularity-specific outputs independently, refinement of a query can produce temporal extents and mask sets that are not consistent under union/intersection, so fine-grained perception is not guaranteed to compose across temporal granularity.

## Key Insight

A query's temporal extent and mask set are set-valued functions of the query, so refinement consistency is an algebraic invariant—parent readout equals union of sub-query readouts for disjunctive refinements and intersection for conjunctive refinements—that can be imposed on BiSeek's existing structure-preserving readouts as a test-time decoding constraint without retraining the backbone.

## Method

**What it is.** Refinement-Consistent Readouts (RCR) is a test-time mechanism that takes BiSeek's frozen backbone encoding of a video–query pair, a refinement tree of that query (parent plus sub-queries), and the existing unit-boundary temporal readout and query-boundary mask-set readout, and outputs parent and sub-query temporal extents and mask sets that satisfy union/intersection composition constraints. It adds no backbone parameters and no retraining.

**Load-bearing assumption (stated explicitly).** RCR assumes that a parent query's temporal extent and mask set are exactly the union (disjunctive refinement) or intersection (conjunctive refinement) of its sub-queries' extents and masks, so that set-algebraic consistency between parent and child readouts is a valid, label-free target that can be imposed on frozen BiSeek logits at test time. This assumption is a property of the refinement tree, not of the video or the model, and it fails when a parent action is not the temporal union of its sub-actions (sub-actions overlap, nest, or are interleaved), when conjunctive refinements are co-occurrence constraints rather than temporal intersections, or when a sub-query is ambiguous. RCR therefore does not treat the composition target as ground truth: it anchors every node to its own unmodified frozen readout via a trust-region term and weights each child's contribution by its readout confidence, so that a low-confidence or non-decomposable child cannot drag the parent, and it applies UNION/INTERSECT only on edges whose operator is verified (see step 3).

**How it works.**

```pseudocode
# Inputs: frozen BiSeek backbone B; video V; refinement tree T
#   root query q0, children {c1..ck} with operator op in {UNION, INTERSECT, OVERLAP}
#   (disjunctive refinement -> UNION; conjunctive refinement -> INTERSECT;
#    co-occurrence / non-decomposable refinement -> OVERLAP)
# Existing readouts (unchanged):
#   TemporalReadout(q): unit-boundary logits -> extent [s,e]
#   MaskReadout(q): query-boundary mask-set logits -> mask set M
# Constants: lambda_temp=1.0, lambda_mask=1.0, lambda_anchor=2.0, tau=0.5,
#            iters=20, lr=0.05, margin_scale=1.0, min_conf=0.1

1. Encode once:  H = B(V, [q0, c1..ck])   # bidirectional contextualization, single pass
2. For every node n in T:
     t_logits_0[n] = TemporalReadout(H, n)   # unit-boundary logits over K units
     m_logits_0[n] = MaskReadout(H, n)       # query-boundary logits per time-unit patch
     # per-node confidence from the unmodified readout margin (no labels):
     conf[n] = margin_scale * |max(t_logits_0[n]) - second_max(t_logits_0[n])|
     conf[n] = clip(conf[n], min_conf, 1.0)
3. Verify operator per edge (no labels used):
     for each parent p with children C:
        op[p] = UNION      if refinement is a disjunctive decomposition of p
              = INTERSECT  if refinement is a conjunctive decomposition of p
              = OVERLAP    if children co-occur over the same interval
                            (co-occurrence constraint: soft_extent(p) overlaps
                             each child extent; no union/intersection target)
     # edges whose operator cannot be verified are assigned OVERLAP, not UNION/INTERSECT
4. Build confidence-weighted composition targets from children (no labels used):
     for each parent p with children C and operator op:
        w[c] = conf[c] / sum_{c' in C} conf[c']
        T_star[p] = sum_{c in C} w[c] * soft_extent(t_logits[c])        if op==UNION
                  = prod_{c in C} soft_extent(t_logits[c]) ** w[c]     if op==INTERSECT
                  = soft_extent(t_logits[c_ref])  (c_ref = argmax conf) if op==OVERLAP
        M_star[p] = sum_{c in C} w[c] * sigmoid(m_logits[c])            if op==UNION
                  = prod_{c in C} sigmoid(m_logits[c]) ** w[c]         if op==INTERSECT
                  = sigmoid(m_logits[c_ref])                           if op==OVERLAP
5. Joint refinement-consistency objective over all nodes, anchored to frozen readouts:
     L_temp = sum_p || soft_extent(t_logits[p]) - T_star[p] ||_1
     L_mask = sum_p || sigmoid(m_logits[p]) - M_star[p] ||_1
     L_anchor = sum_n ( || t_logits[n] - t_logits_0[n] ||_2^2
                      + || m_logits[n] - m_logits_0[n] ||_2^2 )
     L = lambda_temp * L_temp + lambda_mask * L_mask + lambda_anchor * L_anchor
6. Constrained decoding (projected gradient on readout logits only, backbone frozen):
     for it in 1..iters:
        t_logits -= lr * grad_{t_logits} L
        m_logits -= lr * grad_{m_logits} L
        # project temporal logits to a valid contiguous extent via unit-boundary
        t_logits = project_contiguous_interval(t_logits)
7. Threshold at tau: extent[n] = argmax contiguous interval; mask[n] = sigmoid(m_logits[n]) > tau
8. Return {extent[n], mask[n]} for all n in T, with consistency residual
     R = L_temp + L_mask evaluated at convergence (reported as a diagnostic),
     and anchor drift D = L_anchor at convergence (reported alongside R).
```

**Why this design.** We chose to impose the composition constraint as a projected optimization on the existing readout logits rather than adding a refinement-consistency head or retraining the backbone, because BiSeek's readouts already expose unit-boundary and query-boundary logits that are the natural surface for a set-algebraic constraint, accepting the cost that the constraint can only correct what the frozen encoding already represents and cannot fix a backbone that never encoded the sub-query evidence. We chose a single joint objective over the whole refinement tree rather than pairwise parent–child penalties, because pairwise penalties admit a drift where each edge is satisfied while the root drifts from the leaf union, accepting the cost of a larger per-query optimization. We chose hard projection onto contiguous temporal intervals rather than soft extent penalties alone, because temporal extent is an interval and soft penalties can leave non-contiguous mass that no downstream grounding metric accepts, accepting the cost of a non-smooth projection step. We chose UNION for disjunctive and INTERSECT for conjunctive refinements as a fixed operator assignment from the refinement tree rather than a learned operator, because the set semantics of refinement are definitional; we added the OVERLAP fallback and the confidence-weighted targets and trust-region anchor because the definitional assignment is only valid on edges that are genuine decompositions, and without an anchor the consistency objective admits degenerate consistent-but-wrong extents. Unlike SF2T, which fixes granularity through self-supervised fragment targets, and unlike Video Contrastive Decoding, which distorts temporal consistency at decoding to contrast away time-insensitive responses, RCR does not change what the model sees or what it was trained on; it constrains the algebra relating readouts at different query granularities, so a domain expert would not describe it as a variant of either—it is a consistency constraint on BiSeek's existing structure-preserving readouts, not a new training signal or a decoding-time input perturbation.

**Why it measures what we claim.** The refinement-consistency residual L_temp measures compositional temporal granularity because the assumption that a parent query's temporal extent is exactly the union (or intersection) of its sub-query extents holds when the refinement is a genuine set-theoretic decomposition of the parent's referent; this assumption fails when a sub-query is ambiguous or when the parent query's extent is not decomposable into the children's extents (e.g., a parent action that is not the union of its sub-actions in time), in which case L_temp reflects annotation or refinement-tree mismatch rather than a readout inconsistency. The mask-set residual L_mask measures compositional mask-set consistency because the assumption that query-boundary mask logits are comparable set indicators across refinement levels holds when the independently encoded image features used by BiSeek's mask readout are shared across nodes; this assumption fails when the mask readout's independent image features differ between parent and child encodings, in which case L_mask reflects feature-encoding mismatch rather than set-algebraic inconsistency. The projected contiguous-interval constraint measures temporal extent validity because the assumption that a valid temporal extent is a single contiguous interval holds for the benchmarks BiSeek targets; this assumption fails for discontiguous events, in which case the projection reflects an interval prior rather than the model's temporal belief. The anchor drift D measures how far the constrained solution moved from the frozen readout because the assumption that the frozen encoding already contains the sub-query evidence holds when D is small; this assumption fails when D is large, in which case the constrained solution reflects the consistency prior rather than the model's evidence.

## Contribution

["A test-time refinement-compositionality mechanism (RCR) that imposes union/intersection consistency between a parent query's and its sub-queries' temporal extents and mask sets on BiSeek's existing unit-boundary and query-boundary readouts, without retraining the backbone.", 'A projected constrained-decoding procedure that jointly optimizes temporal-extent and mask-set readout logits over a refinement tree while enforcing contiguous-interval temporal validity.', 'A refinement-tree evaluation protocol and consistency-residual diagnostic for measuring whether fine-grained video-language readouts compose across temporal granularity.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | Charades-TimeLens | Temporal grounding with compositional action queries |
| Dataset | ReVOS | Mask-set grounding with compositional referring expressions |
| Dataset | GroundMoRe | Grounding with multi-object compositional queries |
| Primary metric | Temporal IoU | Directly measures extent accuracy |
| Secondary metric | Mask IoU (ReVOS, GroundMoRe) | Directly measures mask-set accuracy |
| Secondary metric | Consistency residual R and anchor drift D | Diagnostics of whether the constraint corrects or fabricates evidence |
| Baseline | BiSeek | Frozen-backbone reference |
| Baseline | BiSeek + query decomposition | Tests benefit of refinement structure alone |
| Baseline | BiSeek + post-hoc interval union | Tests benefit of joint readout optimization |
| Baseline | BiSeek + learned composition operator (2-layer MLP, hidden=256, GeLU, trained on 2,000 synthetic refinement trees) | Tests whether test-time projected optimization is a reparameterization of a learned composition operator |
| Baseline | BiSeek + differentiable set-algebraic loss applied during fine-tuning (same loss as RCR, backbone unfrozen) | Tests whether test-time constraint matches a fine-tuning-time consistency regularizer |
| Ablation-of-ours | RCR without interval projection | Isolates projection step contribution |
| Ablation-of-ours | RCR without anchor term (lambda_anchor=0) | Isolates trust-region anchor contribution |
| Ablation-of-ours | RCR without confidence weighting (w[c]=1/|C|) | Isolates confidence-weighting contribution |
| Ablation-of-ours | RCR with OVERLAP fallback disabled (all edges UNION/INTERSECT) | Isolates operator-verification contribution |
| Control | Atomic queries (no refinement tree) | Tests that L_temp is near zero and gains vanish when no refinement exists |

Refinement trees are constructed automatically from Charades-TimeLens queries by verb–noun decomposition (e.g., 'person cooking and eating' → children 'person cooking', 'person eating') and by an LLM-based query splitter for multi-clause queries; tree-construction accuracy is reported on a 200-query manually checked subset. Gains are stratified by refinement depth (1, 2, 3+) and by operator type (UNION, INTERSECT, OVERLAP).

### Why this setup validates the claim

This setup isolates the claim that refinement-consistency constraints on BiSeek's existing readouts improve compositional temporal grounding without retraining. BiSeek is the frozen-backbone reference: any gain over it must come from the constraint, not the encoding. BiSeek with query decomposition but no consistency optimization tests whether merely supplying sub-queries helps; if our method beats it, the gain is attributable to enforcing the algebra rather than to extra query information. BiSeek with post-hoc interval union tests whether a trivial set operation on independent readouts suffices; if our method beats it, joint optimization of parent and child logits is doing real work. The learned-composition-operator and fine-tuning-time set-algebraic baselines test whether the test-time projected optimization is merely a reparameterization of known consistency regularizers. The no-projection, no-anchor, no-confidence-weighting, and no-OVERLAP ablations isolate each component of the constraint. The atomic-query control tests that the consistency residual is near zero and gains vanish when no refinement exists, grounding the claim that the constraint corrects rather than fabricates evidence. Temporal IoU is the right primary metric because the central claim concerns extent composition, and IoU is sensitive to both boundary drift and non-contiguous mass that would otherwise be hidden by thresholded accuracy. Together these comparisons make the predicted effect falsifiable: gains should concentrate on compositional queries where parent and child extents are inconsistent under independent readouts.

### Expected outcome and causal chain

**vs. BiSeek** — On a case where a parent action query has a temporal extent that is the union of two sub-action extents but the frozen readout places the parent extent on only one sub-action, BiSeek produces a truncated parent extent because its readouts are decoded independently with no cross-granularity constraint. Our method instead propagates the child extents into the parent's temporal logits through the joint consistency objective, so the parent extent is pulled toward the union, and we expect a noticeable IoU gain on compositional queries with parity on atomic queries.

**vs. BiSeek + query decomposition** — On a case where sub-queries are supplied but the parent readout still drifts from the leaf union, the decomposition baseline produces inconsistent parent and child extents because it never enforces set algebra between levels. Our method instead optimizes all nodes jointly under the union/intersection objective, so the root cannot drift while each edge is satisfied, and we expect a smaller but clear gap over the decomposition baseline specifically on multi-level refinement trees.

**vs. BiSeek + post-hoc interval union** — On a case where independent child readouts are individually noisy or non-contiguous, post-hoc union produces an over-extended or fragmented parent extent because it combines raw thresholded outputs without correcting the underlying logits. Our method instead refines the logits before thresholding and projects to a contiguous interval, so we expect higher IoU on noisy child subsets and fewer non-contiguous outputs.

**vs. BiSeek + learned composition operator** — On a case where the learned MLP has been trained on synthetic refinement trees that do not match the test distribution, the learned operator produces parent extents that reflect the synthetic training distribution rather than the frozen readout evidence. Our method instead imposes the constraint at test time on the frozen logits with an anchor to the unmodified readout, so we expect comparable or higher IoU without any training data.

**vs. BiSeek + fine-tuning-time set-algebraic loss** — On a case where the fine-tuned backbone has drifted from the frozen encoding, the fine-tuning baseline may improve compositional queries but degrade atomic queries. Our method instead leaves the backbone frozen and constrains only the readout logits, so we expect parity on atomic queries and a smaller but positive gap on compositional queries.

**vs. RCR without anchor (lambda_anchor=0)** — On a case where the consistency objective admits a degenerate consistent-but-wrong extent (all extents shrunk toward the intersection or expanded toward the full video), the no-anchor ablation converges to a low-residual but low-IoU solution. Our method instead keeps each node's logits close to its frozen readout via the trust-region term, so we expect higher IoU and lower anchor drift D on compositional queries.

**vs. RCR without confidence weighting** — On a case where a low-confidence child readout is noisy, unweighted targets let the noisy child drag the parent extent. Our method instead weights each child by its readout margin, so we expect higher IoU on queries with low-confidence children.

**vs. RCR without OVERLAP fallback** — On a case where a conjunctive refinement is a co-occurrence constraint rather than a temporal intersection, forcing INTERSECT produces an empty or over-shrunk parent extent. Our method instead assigns OVERLAP on unverified edges, so we expect higher IoU on co-occurrence queries.

**vs. atomic-query control** — On atomic queries with no refinement tree, L_temp is near zero and no consistency constraint is active, so we expect RCR and BiSeek to match within noise, confirming that gains are attributable to the refinement structure rather than to the optimization itself.

### What would falsify this idea

If RCR's gain over BiSeek is uniform across atomic and compositional queries rather than concentrated on compositional queries where parent–child inconsistency is predicted, or if the no-projection ablation matches full RCR on all subsets, or if the no-anchor ablation matches full RCR (indicating the consistency objective is not degenerate), then the central claim that refinement-consistency constraints drive the improvement would be false. If the consistency residual R is high on cases where the frozen encoding cannot represent the required union/intersection, the constraint is fabricating rather than correcting evidence.

## References

1. BiSeek: Repurposing Generative Video--Language Models for Fine-Grained Perception
