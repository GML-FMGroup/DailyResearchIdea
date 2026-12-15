# Query-Set Temporal Calibration for Structure-Preserving Video-Language Readouts

## Motivation

Across the video-language understanding literature, fine-grained perception is treated as an isolated video-query prediction problem: BiSeek reuses a single backbone encoding for all output times but provides no invariant tying unit-boundary temporal extents, time-addressed spatial patches, and query-boundary mask sets together when queries change, while SF2T optimizes fragment-level supervision and Hour-LLaVA aggregates long-video memory per query, and Video Contrastive Decoding contrasts corrupted temporal consistency only within a single decoding pass. The structural root cause is that these readouts are trained and evaluated per query, so nothing penalizes a shared video representation from yielding mutually incompatible temporal, spatial, and mask predictions for semantically related queries; the inconsistency is invisible to any single-query loss.

## Key Insight

Because BiSeek's three structure-preserving readouts are deterministic functions of one shared backbone encoding, semantically related queries over the same video admit a query-set cycle-consistency invariant—temporal extent, spatial patch geometry, and mask sets must agree under query rephrasing and temporal re-indexing—that a lightweight calibration head can enforce without touching the encoder or readout heads.

## Method

**What it is.** Query-Set Temporal Calibration (QSTC) is a lightweight consistency module attached to a frozen BiSeek backbone and its three structure-preserving readout heads. Given one shared backbone encoding of a video and a set of Q related queries (a canonical query plus rephrasings and temporal-scope variants), QSTC produces calibrated temporal extents, box geometries, and mask sets plus a scalar calibration loss that enforces mutual agreement across the query set. The load-bearing assumption is stated explicitly: semantically related queries over the same video are expected to yield mutually consistent temporal extents, box geometries, and mask sets, so disagreement among BiSeek's three readout heads is treated as evidence of model inconsistency rather than legitimate query-dependent variation. This assumption is not query-invariant by construction: BiSeek's readouts are explicitly query-conditioned, and the method's own 'Why it measures what we claim' section concedes that L_ts fails when a query's temporal scope genuinely differs from another's and that L_con penalizes a legitimate semantic difference for pragmatically distinct rephrasings. To make the assumption testable rather than hidden, QSTC includes a scope-aware consistency term that first predicts, from the query pair, an expected temporal-scope relation (equal / sub-interval / disjoint) and only penalizes disagreement conditional on that predicted relation, and a per-query reliability gate (readout entropy or agreement with a held-out rephrasing) so that collapse onto a shared wrong prediction is detectable rather than rewarded.

**How it works.**

```pseudocode
# Inputs: video V, query set Q = {q_0, q_1, ..., q_{Q-1}} (Q=4: canonical, 2 rephrasings, 1 scope-shifted)
# Frozen: BiSeek bidirectional encoder E, readout heads H_t (unit-boundary temporal),
#         H_b (time-addressed spatial patches), H_m (query-boundary mask sets)
# Trainable: calibration head C (2-layer MLP, hidden=256, GeLU, ~0.3M params), projection P (linear, d->128),
#            scope-relation classifier S (2-layer MLP, hidden=128, 3 classes: equal / sub-interval / disjoint)

1. Shared encoding:  Z = E(V, Q)                # one backbone pass per video, reused for all queries
2. Raw readouts:     for each q_i in Q:
                        tau_i = H_t(Z, q_i)     # unit-boundary temporal extent
                        box_i = H_b(Z, q_i)     # time-addressed spatial patch geometry
                        m_i   = H_m(Z, q_i)     # query-boundary mask set
3. Calibration:      for each q_i:
                        h_i = P(C(concat[tau_i, box_i, m_i]))   # query-level calibration embedding
4. Scope-aware cycle-consistency loss L_cyc (weight lambda_c=1.0):
     for each pair (i, j) with i != j:
       r_ij = S(concat[h_i, h_j])              # predicted scope relation: equal / sub-interval / disjoint
       # temporal-spatial agreement, conditional on predicted scope relation:
       #   if r_ij == equal:        penalize disagreement as before
       #   if r_ij == sub-interval: penalize only if tau_i is not contained in tau_j (or vice versa)
       #   if r_ij == disjoint:     penalize only if tau_i and tau_j overlap
       L_ts(i,j) = scope_conditional_ts(tau_i, tau_j, box_i, box_j, r_ij)
       # mask-boundary agreement, conditional on predicted scope relation:
       L_mb(i,j) = scope_conditional_mb(m_i, m_j, box_i, box_j, r_ij)
     L_cyc = mean_{i<j} (L_ts + L_mb)
5. Contrastive calibration loss L_con (weight lambda_n=0.5, temperature=0.07):
     # h_i for semantically equivalent queries should cluster; scope-shifted query should separate
     L_con = InfoNCE(h_i, labels=query_equivalence_groups)
6. Reliability gate: for each q_i, compute g_i = sigmoid(-entropy(tau_i, box_i, m_i)) or agreement with a held-out rephrasing;
     weight L_cyc and L_con terms by g_i so low-reliability queries contribute less.
7. Total: L = L_cyc + lambda_n * L_con
8. Inference: tau_0, box_0, m_0 = argmax over calibrated query set of agreement score
```

**Why this design.** We chose to freeze the bidirectional encoder and all three readout heads rather than fine-tune them because BiSeek's structure-preserving readouts already encode unit-boundary temporal extent, time-addressed spatial patches, and query-boundary mask sets, and retraining them would destroy the very structure the calibration invariant is meant to test; the cost is that QSTC cannot repair readout heads that are individually miscalibrated, only their cross-query agreement. We chose cycle-consistency over a learned discriminator because the three readouts share a common temporal axis (unit boundaries and time-addressed patches are both indexed by the same backbone positions), so pairwise agreement is directly computable without a learned judge; the cost is that agreement can be satisfied by all queries collapsing to a shared wrong prediction, which is why we add the contrastive term and the reliability gate. We chose a small 2-layer MLP calibration head over a per-query re-encoder because the shared encoding Z is the object whose consistency we want to preserve, and a re-encoder would reintroduce per-query independence—exactly the property SF2T's fragment finetuning and Video Contrastive Decoding's single-pass contrast already have. A domain expert would not describe QSTC as a variant of Video Contrastive Decoding, because that method contrasts a corrupted single-query decoding against the clean one within one pass, whereas QSTC enforces a cross-query invariant among three readout heads over a shared encoding and never corrupts the input.

**Why it measures what we claim.** The pairwise temporal-spatial agreement term L_ts measures cross-readout consistency because it assumes that unit-boundary temporal extents and time-addressed spatial patch geometry are both grounded in the same backbone positional index; this assumption fails when a query's temporal scope genuinely differs from another's (e.g., a scope-shifted query), in which case L_ts reflects legitimate scope divergence rather than inconsistency. The mask-boundary alignment term L_mb measures geometric coherence between mask sets and box geometry because it assumes mask boundaries and spatial patches share a common time-addressed coordinate frame; this assumption fails under heavy occlusion where mask boundaries are ambiguous, in which case L_mb reflects annotation noise rather than model inconsistency. The contrastive term L_con measures semantic-equivalence preservation across queries because it assumes rephrased queries should yield clustered calibration embeddings; this assumption fails when a rephrasing is lexically similar but pragmatically distinct, in which case L_con penalizes a legitimate semantic difference rather than rewarding consistency. The scope-relation classifier S and reliability gate g_i operationalize the load-bearing assumption explicitly: they make the expected temporal-scope relation and per-query reliability observable, so that legitimate scope divergence and collapse onto a shared wrong prediction are modeled rather than silently treated as inconsistency.

## Contribution

(1) QSTC, a lightweight query-set calibration framework that adds a cross-query cycle-consistency and contrastive calibration loss over BiSeek's frozen structure-preserving readouts without modifying the bidirectional encoder or readout heads. (2) A design principle showing that cross-query agreement among temporal-extent, spatial-patch, and mask-set readouts can be operationalized as pairwise temporal-spatial IoU agreement and mask-boundary alignment over a shared backbone encoding. (3) A query-set construction protocol (canonical, rephrased, and scope-shifted queries) for evaluating cross-query calibration of fine-grained video-language perception.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Charades-TimeLens | Fine-grained temporal grounding with unit boundaries |
| Dataset | ReVOS | Second benchmark for mask-set readout generality |
| Dataset | GroundMoRe | Second benchmark for box/mask geometry generality |
| Primary metric | Temporal-grounding accuracy | Directly reflects calibrated extent predictions |
| Secondary metric | Pairwise agreement score | Tracks cross-query consistency jointly with accuracy |
| Secondary metric | Correlation between pairwise agreement and ground-truth temporal IoU | Grounds consistency proxy in correctness |
| Baseline | Frozen BiSeek | Tests whether calibration adds anything beyond backbone |
| Baseline | BiSeek + query rephrasing average | Tests whether ensembling alone matches calibration |
| Baseline | Video Contrastive Decoding | Tests training-free contrastive decoding alternative |
| Baseline | Generic multi-view ensemble with same consistency loss | Isolates structural claim from generic ensembling |
| Ablation-of-ours | QSTC without L_con | Isolates contrastive term against collapse |
| Ablation-of-ours | QSTC without scope-relation classifier S | Isolates scope-aware conditioning |
| Ablation-of-ours | QSTC without reliability gate g_i | Isolates collapse detection |

### Why this setup validates the claim

Charades-TimeLens is the right probe because it demands precise temporal extents tied to language, so any inconsistency among the three readout heads under query variation becomes directly visible in the primary metric rather than being masked by coarse captioning scores. ReVOS and GroundMoRe test whether the same invariant transfers to mask-set and box-geometry readouts beyond temporal grounding. Frozen BiSeek isolates the sub-claim that cross-query calibration, not backbone capacity, produces the gain; averaging rephrased queries isolates the sub-claim that structured pairwise consistency beats naive ensembling; Video Contrastive Decoding isolates the sub-claim that a cross-query readout invariant differs from single-pass corrupted-input contrast; the generic multi-view ensemble with the same consistency loss isolates the structural claim that the invariant is not reducible to pairwise IoU or standard TTA averaging. The ablation without L_con tests the mechanism-specific prediction that agreement alone collapses queries onto a shared wrong prediction, so the contrastive term should be what preserves semantic-equivalence structure. The ablation without the scope-relation classifier S tests whether legitimate scope divergence is being penalized as inconsistency, and the ablation without the reliability gate tests whether collapse is being rewarded. Temporal-grounding accuracy is the right metric because it is the exact quantity the calibration loss is designed to stabilize, and it degrades detectably when readouts disagree. Jointly tracking pairwise agreement and accuracy across training checkpoints, and reporting the correlation between pairwise agreement and ground-truth temporal IoU on a held-out set, distinguishes calibration (agreement rises with accuracy) from collapse (agreement rises without accuracy).

### Expected outcome and causal chain

**vs. Frozen BiSeek** — On a case where the canonical query and a rephrasing yield unit-boundary extents that disagree at the action's start, frozen BiSeek emits whichever single extent the readout head favors, because each query is decoded independently with no cross-query constraint. Our method instead aggregates calibrated readouts across the query set and selects the extent maximizing agreement, because L_cyc forces temporal extents and time-addressed boxes to cohere. We expect a moderate gain concentrated on ambiguous-boundary clips, with near-parity on clean single-action clips.

**vs. BiSeek + query rephrasing average** — On a case where a scope-shifted query legitimately targets a sub-interval, naive averaging pulls the predicted extent toward the canonical scope, because it treats all queries as exchangeable. Our method instead uses L_con and the scope-relation classifier S to separate scope-shifted embeddings from equivalence groups, so the shift is preserved rather than averaged away. We expect our gain to appear specifically on scope-variant subsets, while averaging may even hurt there, giving a diagnostic crossover pattern.

**vs. Video Contrastive Decoding** — On a case where temporal consistency is corrupted only in the input frames, VCD contrasts clean versus corrupted decoding within one query, so it cannot detect disagreement between three readout heads under rephrasing. Our method instead enforces pairwise agreement across queries over one shared encoding, so it surfaces head-level inconsistency without corrupting the video. We expect gains on rephrasing-heavy subsets and parity where VCD's frame-corruption prior already suffices.

**vs. Generic multi-view ensemble with same consistency loss** — On a case where the same consistency loss is applied to a generic multi-view ensemble, the ensemble has no shared backbone positional index tying temporal extents, spatial patches, and mask sets together, so pairwise IoU can be satisfied without structural agreement. Our method instead uses the shared encoding Z and the three structure-preserving readouts, so the invariant is grounded in the common temporal axis. We expect our method to outperform the generic ensemble on ambiguous-boundary and scope-variant subsets, isolating the structural claim.

### What would falsify this idea

If the gain over frozen BiSeek is uniform across clean and ambiguous-boundary subsets rather than concentrated where cross-query disagreement occurs, the calibration mechanism is not what produces the improvement. Likewise, if removing L_con leaves performance unchanged while agreement scores rise, the consistency term is collapsing queries onto shared wrong predictions rather than calibrating them; if removing the scope-relation classifier S or reliability gate g_i changes performance only on scope-variant or occluded subsets, the load-bearing assumption is not query-invariant and the scope-aware conditioning is doing the work.

## References

1. BiSeek: Repurposing Generative Video--Language Models for Fine-Grained Perception
