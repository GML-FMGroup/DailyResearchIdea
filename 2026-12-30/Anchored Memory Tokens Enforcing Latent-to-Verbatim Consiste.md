# Anchored Memory Tokens: Enforcing Latent-to-Verbatim Consistency in Native LLM Memory

## Motivation

Native memory architectures such as MemGist encode historical information into contextualized hidden states of memory tokens that double as indices for retrieving paired verbatim passages, but they treat fidelity as a relevance/selection problem: nothing enforces that the latent token still points to the passage it was written from after repeated writes, updates, and recalls. Because the same hidden state is both a working representation and a retrieval index, any drift in the latent state silently changes which verbatim detail is fetched, and the architecture has no mechanism to detect this before generation. The analogous gap appears in M+'s co-trained retriever, where long-term retention is improved but index-to-source correspondence under sequential updates remains unverified.

## Key Insight

A latent memory token and its verbatim source are two views of one stored fact, so a jointly trained contrastive verifier can enforce a per-write consistency invariant that makes index-to-passage alignment a checked property of the memory store rather than an assumption of retrieval.

## Method

### Anchored Memory Tokens (AMT)

**What it is.** AMT augments MemGist's native memory tokens with a lightweight consistency verifier and an anchor ledger: every write, update, or recall of a memory token is paired with a check that the token's contextualized hidden state still identifies its stored verbatim passage, and any detected drift triggers re-indexing or consolidation before the token is used.

**Load-bearing assumption (stated explicitly).** AMT assumes that the contrastive verifier score g_phi(h_i, a_i) is sensitive to *index-to-source identity* — that h_i still points to the specific passage p_i it was written from — and not merely to topical/semantic similarity between the latent state and the anchor embedding. This assumption holds only if (A1) the anchor a_i carries identity-bearing content that distinguishes p_i from its own earlier versions, and (A2) the verifier is trained and calibrated on the same perturbation distribution (update-chain lengths, near-duplicate passages) that deployment produces. It fails when (F1) successive writes to the same slot are topical near-duplicates (the common case in long-horizon memory, where a slot is repeatedly updated about the same entity), so a topical decision boundary scores a drifted h_i as consistent, and (F2) deployment update chains are longer than those seen in training, so drift_i reflects distribution shift rather than misalignment. The concrete specifications below (same-slot hard negatives, identity-bearing anchor, chain-length-stratified calibration) are the direct operationalization of A1 and A2.

**How it works.**

```pseudocode
# State per memory slot i:
#   h_i        : contextualized hidden state of memory token (MemGist latent index), dim d_h
#   p_i        : verbatim passage paired with slot i
#   a_i        : anchor embedding = f_anchor(p_i)   (frozen sentence encoder, dim d_a=768)
#   drift_i    : running consistency score
#   hist_i     : list of retired passages p_i^{old} for this slot (same-slot update history)

# Anchor (identity-bearing): a_i = [ f_anchor(p_i) ; e_kv(p_i) ; e_hash(p_i) ]
#   f_anchor : frozen sentence encoder (e.g., a frozen 768-d sentence encoder), L2-normalized
#   e_kv     : frozen encoder over a canonicalized key/value extraction of p_i
#              (dates, numbers, named entities, quoted spans), 256-d, L2-normalized
#   e_hash   : exact-match channel = 64-d binary hash of the canonicalized surface string
#              (SimHash over character 4-grams), compared by Hamming similarity
#   a_i is the concatenation, with per-channel weights (w_sent=0.5, w_kv=0.3, w_hash=0.2)

# Verifier: g_phi(h, a) -> scalar in [0,1], a 2-layer MLP (hidden=256, GeLU, dropout=0.1)
#   trained contrastively with InfoNCE, temperature tau=0.07
#   positives: (h_i, a_i) from the same write event
#   hard negatives (same-slot): (h_i, a_i^{old}) for p_i^{old} in hist_i  <-- SAME SLOT, not other slots
#   batch negatives: (h_i, a_j) for j != i in the same batch
#   perturbation negatives: (h_i, a_i) after simulated k-step write/update perturbation, k in {1,2,4}
#   loss = InfoNCE over {positives, hard negatives, batch negatives, perturbation negatives}

WRITE(h_i, p_i):
    a_i <- f_anchor(p_i)  # [sentence ; kv ; hash]
    h_i <- MemGist.write(h_i, p_i)
    drift_i <- 1 - g_phi(h_i, a_i)
    if drift_i > tau_write (tau_write = 0.35):
        h_i <- reindex(h_i, p_i)        # 5 gradient steps on h_i, lr=1e-3, maximize g_phi(h_i, a_i)
        drift_i <- 1 - g_phi(h_i, a_i)
    log(slot=i, event=write, drift=drift_i, chain_len=len(hist_i))

UPDATE(h_i, p_i_new):
    # MemGist in-place update; old anchor is retired, new anchor created
    hist_i.append(p_i)                  # keep same-slot history for hard negatives
    h_i <- MemGist.update(h_i, p_i_new)
    a_i <- f_anchor(p_i_new)
    drift_i <- 1 - g_phi(h_i, a_i)
    if drift_i > tau_update (tau_update = 0.30):
        h_i <- consolidate(h_i, p_i_new)  # 3 gradient steps on h_i, lr=1e-3
        drift_i <- 1 - g_phi(h_i, a_i)
    log(slot=i, event=update, drift=drift_i, chain_len=len(hist_i))

RECALL(query_state):
    i <- MemGist.select_slot(query_state)
    score <- g_phi(h_i, a_i)
    if 1 - score > tau_recall (tau_recall = 0.40):
        # drift detected at recall time: re-anchor before returning
        h_i <- reindex(h_i, p_i)
        score <- g_phi(h_i, a_i)
    return (h_i, p_i, score)

TRAIN (three MemGist SFT stages + verifier stage):
    Stage 1-3: MemGist supervised fine-tuning (unchanged)
    Stage 4: train g_phi with InfoNCE (tau=0.07) over (h_i, a_i) pairs collected
             from Stages 1-3 rollouts; freeze f_anchor; lr=2e-5, 1 epoch
             hard negatives drawn from each slot's own hist_i (same-slot), plus
             batch negatives and k-step perturbation negatives (k in {1,2,4})

CALIBRATION (thresholds are data-grounded, not constants):
    held-out calibration set of 512 write/update rollouts, stratified by
    update-chain length (bins: 1, 2-4, 5-8, 9+ updates per slot)
    tau_write, tau_update, tau_recall set to the drift_i value at the 95th
    percentile of true-pair scores within each chain-length bin
    report ROC/AUC of g_phi on: true pairs, semantic near-duplicate pairs,
    and perturbed pairs; report false-positive rate of the drift trigger
    per chain-length bin
```

**Why this design.** We chose a contrastive verifier over a generative reconstruction check because reconstruction of the passage from h_i would force the latent token to carry full verbatim content, defeating MemGist's compression goal, accepting the cost that the verifier can only certify identity, not completeness. We chose a frozen sentence encoder f_anchor over a jointly trained anchor encoder because a jointly trained anchor could co-drift with h_i and make the consistency check vacuous, accepting the cost that anchor quality is bounded by the frozen encoder's domain coverage; to keep the anchor identity-bearing we concatenate a canonicalized key/value channel and an exact-match hash channel, so surface detail (dates, numbers, entities) that distinguishes an updated passage from its predecessor is not discarded. We chose threshold-triggered re-indexing/consolidation over continuous regularization during generation because generation-time gradient steps would add latency to every recall, accepting the cost that drift between checks can still accumulate. We chose to attach the verifier at write, update, and recall rather than only at retrieval because MemGist's autonomous memory management means the failure mode is introduced by writes and updates, not just by the recall query; this differs from Memory Decoder's plug-and-play adaptation and from HippoRAG 2's graph-based non-parametric retrieval, neither of which enforces a per-slot latent-to-source invariant, so a domain expert would not describe AMT as a variant of either. We chose same-slot hard negatives (p_i vs. p_i^{old}) over cross-slot negatives because cross-slot negatives make the learned boundary a topical-cluster boundary, which is exactly the pathology that would let a drifted h_i score high on a same-topic update.

**Why it measures what we claim.** The verifier score g_phi(h_i, a_i) measures latent-to-verbatim consistency because the contrastive training assumption is that h_i and a_i are two encodings of the same stored fact and that any drift in h_i under repeated writes moves it away from a_i in the verifier's embedding space; this assumption fails when the frozen anchor encoder maps two distinct passages to nearly identical embeddings (semantic near-duplicates), in which case a high score reflects topical similarity rather than index-to-source identity. The drift_i quantity measures accumulated representation drift because it is computed as 1 - g_phi immediately after each write/update event, under the assumption that the verifier is calibrated on the same perturbation distribution used in training; this assumption fails when deployment updates follow a different distribution (e.g., much longer update chains), in which case drift_i reflects distribution shift rather than actual misalignment. The re-indexing trigger (drift_i > tau) measures the decision to re-anchor because the threshold is set on held-out write/update rollouts where misalignment was manually labeled; this assumption fails when the held-out rollouts underrepresent the deployment's update pattern, in which case the trigger reflects calibration-set bias instead of true misalignment risk. The same-slot hard negatives and the identity-bearing anchor channels are what make the score sensitive to identity rather than topic: without them, the score would measure topical-cluster membership, and the drift trigger would fire on topic changes rather than on index-to-source misalignment.

## Contribution

(1) Anchored Memory Tokens (AMT), a native memory architecture that pairs each MemGist memory token's contextualized hidden state with a contrastively trained consistency verifier and an anchor ledger, enforcing a latent-to-verbatim alignment invariant at every write, update, and recall. (2) A threshold-triggered re-indexing and consolidation procedure that re-anchors drifted memory tokens to their verbatim sources without modifying the base language model's parameters. (3) A drift-audit protocol that logs per-slot consistency scores across write/update/recall cycles, enabling detection of silent index-to-passage misalignment in native memory architectures.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Long-horizon multi-write memory benchmark constructed from long-context and knowledge-retention suites (e.g., LOCOMO, Long-MT-Bench+, and a synthetic multi-update slot suite with 1, 2-4, 5-8, and 9+ update chains per slot) | Exercises repeated writes and updates where drift accumulates |
| Primary metric | Recall accuracy of paired verbatim passage | Directly tests latent-to-source identity after repeated writes |
| Secondary metric | Silent misretrieval rate per 1k recalls (recall returns a passage that is not the slot's stored source) | Deployment-relevant reliability gap |
| Calibration metric | ROC/AUC of g_phi on true pairs, semantic near-duplicate pairs, and perturbed pairs; drift-trigger false-positive rate per chain-length bin | Grounds thresholds in data, not constants |
| Baseline | MemGist (unmodified) | Isolates value of verifier and anchor ledger |
| Baseline | Memory Decoder | Tests plug-and-play adaptation without per-slot invariant |
| Baseline | HippoRAG 2 | Tests graph retrieval without latent-token consistency checks |
| Ablation-of-ours | AMT without re-indexing/consolidation | Isolates trigger-and-repair mechanism from verifier scoring |
| Ablation-of-ours | AMT with cross-slot negatives only (no same-slot hard negatives) | Tests whether identity vs. topical boundary matters |
| Ablation-of-ours | AMT with sentence-only anchor (no kv/hash channels) | Tests whether identity-bearing anchor content matters |
| Stress test | Near-duplicate stress test (successive writes to a slot are topical near-duplicates) and long-chain update stress test (9+ updates per slot) | Directly probes the stated failure modes F1 and F2 |

### Why this setup validates the claim

The central claim is that pairing each native memory token with a frozen anchor and a contrastive verifier, then triggering re-indexing or consolidation on detected drift, preserves latent-to-verbatim identity across repeated writes and updates. A long-horizon multi-write benchmark is the right dataset because the predicted failure mode is accumulated drift, not single-shot retrieval; it gives the baseline mechanisms many opportunities to lose the pairing, and stratifying by update-chain length (1, 2-4, 5-8, 9+) makes the drift-accumulation prediction testable rather than aggregate. Recall accuracy of the paired verbatim passage is the right primary metric because it directly asks whether the token still identifies its stored source, which is exactly what the verifier is supposed to certify; the silent-misretrieval rate per 1k recalls reports the same failure in deployment-relevant units. The calibration metrics (ROC/AUC on true, near-duplicate, and perturbed pairs; trigger false-positive rate per chain-length bin) are included because the load-bearing assumption is that g_phi is sensitive to identity rather than topical similarity, and those numbers are what would show the assumption holds or breaks. MemGist unmodified tests whether the verifier-and-anchor layer adds anything over the native architecture; Memory Decoder tests whether a plug-and-play memory component can match per-slot invariant enforcement; HippoRAG 2 tests whether graph-based non-parametric retrieval achieves the same identity preservation. The ablation without re-indexing/consolidation is the key falsification control: if the verifier score alone, without repair, produces the same gain, then the mechanism is not the trigger-and-repair loop but mere scoring, and the claimed causal chain is wrong. The cross-slot-negatives-only and sentence-only-anchor ablations isolate the two specifications that make the verifier an identity check rather than a topical one.

### Expected outcome and causal chain

**vs. MemGist (unmodified)** — On a case where a memory slot is updated many times and then queried for its original passage, MemGist produces a latent token that has drifted toward later writes because its native memory management has no per-slot check against the stored source. Our method instead computes the anchor-verifier score at each write and update and re-indexes or consolidates when drift exceeds threshold, so we expect a noticeable recall-accuracy gap concentrated on slots with long update chains, with near-parity on slots written once. We also expect the gap to widen on the near-duplicate stress test, where a topical verifier would fail to detect drift.

**vs. Memory Decoder** — On a case where a domain-specific passage is written and later recalled after intervening updates, Memory Decoder produces fluent domain-adapted output but cannot certify that the recalled latent corresponds to that specific passage because its plug-and-play memory has no per-slot latent-to-source invariant. Our method instead pairs each slot with a frozen anchor and verifies identity before recall, so we expect higher paired-passage recall on multi-update slots while both methods remain comparable on single-write domain adaptation.

**vs. HippoRAG 2** — On a case where a passage is updated in place and the graph structure is refreshed, HippoRAG 2 produces a retrieved passage that may reflect stale or conflated graph edges because its non-parametric retrieval lacks a check on the latent token's identity to the source. Our method instead verifies the latent token against its anchor at recall and repairs before returning, so we expect a gap on update-heavy associative queries but parity on static factual queries.

### What would falsify this idea

If the ablation without re-indexing/consolidation matches full AMT on the multi-write subset, then the verifier score alone is doing the work and the trigger-and-repair mechanism is not the cause of any gain. Likewise, if AMT's advantage is uniform across single-write and multi-update subsets rather than concentrated where drift is predicted to accumulate, the claimed causal chain is wrong. Additionally, if g_phi's ROC/AUC on near-duplicate pairs is near chance or the cross-slot-negatives-only ablation matches full AMT, then the verifier is scoring topical similarity rather than index-to-source identity and the load-bearing assumption is false.

## References

1. MemGist: Towards Autonomous Hybrid Memory for Large Language Models
