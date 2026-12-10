# UniBind: Enforcing Referential Uniqueness in Phrase-to-Object Token Binding

## Motivation

Dense grounded tokenizers such as SAMTok-v2 bind phrases to two-token object codes by training on phrase-to-object associations that are assumed discriminative, but the binding objective never enforces that a referring expression selects exactly one object code. When a phrase matches multiple objects in DenseWorld-v2, the tokenizer can assign the same two-token code to competing candidates or spread probability mass across them, so downstream mask generation and dense grounded captioning inherit an ambiguous phrase-to-code mapping. The root cause is structural: the training signal is a per-pair likelihood with no competing-candidate contrast and no explicit ambiguity flag, so uniqueness is neither optimized nor detectable.

## Key Insight

Referential uniqueness is an identifiability property of the phrase-to-code map, not a property of any single phrase-object pair, so it can only be enforced by a contrastive objective over competing candidates plus an explicit ambiguity certificate that partitions phrases into uniquely-bindable and genuinely-ambiguous sets.

## Method

**What it is.** UniBind is a training-time and inference-time wrapper around the SAMTok-v2 flexible-prompt object tokenizer that takes a phrase and a candidate set of object codes (each a two-token code produced by the tokenizer from point/box/mask prompts) and outputs either a unique code assignment or an explicit `AMBIGUOUS` flag, together with a per-candidate disambiguation score.

**How it works.**

```pseudocode
# Inputs per training example: phrase p, gold object code c*, candidate set C = {c_1..c_K}
#   (K=8 hard negatives mined from the same image by token-code cosine similarity; plus c*)
#   Candidate deduplication: before computing logits, remove any candidate c_j (j != *) whose
#   mask IoU with c* exceeds 0.5 (nested-mask artifact threshold); if fewer than K negatives
#   remain, pad with random negatives from other images to maintain K=8.
# Tokenizer T maps (phrase, object prompt) -> (phrase_emb h_p, code_emb h_c) via shared two-token code

for each batch:
    h_p            = T.encode_phrase(p)                  # [d]
    H_C            = T.encode_codes(C)                   # [K+1, d]
    logits         = H_C @ h_p / tau                    # tau = 0.07, cosine logits
    L_unique       = -log softmax(logits)[index(c*)]     # contrastive disambiguation over C

    # Uniqueness certificate: margin between top-1 and top-2 candidate
    s1, s2         = top2(logits)
    margin         = s1 - s2
    # Ambiguity label a in {0,1}: 1 if gold phrase has >1 valid referent in DenseWorld-v2 annotations
    # Ambiguity probe: 2-layer MLP with input = [margin, s1, s2, mean pairwise cosine similarity
    #   among top-3 candidates], hidden=16, GeLU, output scalar; trained with BCE against a.
    #   (Replaces the original 2-parameter scalar probe; still only 2 layers, <200 params.)
    L_amb          = BCE( MLP_probe([margin, s1, s2, mean_cos_top3]), a )

    # Code-space repulsion: push competing candidate codes apart when phrase is unique
    L_repel        = (1 - a) * mean_{c in C\{c*}} relu( cos(h_c*, h_c) - delta )   # delta = 0.3

    L = L_task + lambda_1 * L_unique + lambda_2 * L_amb + lambda_3 * L_repel
    # lambda_1 = 1.0, lambda_2 = 0.5, lambda_3 = 0.2; L_task is the inherited SAMTok-v2 objective
```

At inference, given phrase `p` and candidate set `C`, UniBind returns `argmax_c logits[c]` if `margin > m*` and `AMBIGUOUS` otherwise, where `m*` is the margin threshold calibrated on a held-out split so that precision of unique assignments is 0.95. The calibration split is 512 examples drawn from DenseWorld-v2 training set, disjoint from the test set; the threshold is selected by scanning the margin distribution and choosing the smallest `m*` that achieves ≥0.95 precision on unique-referent phrases in the calibration split.

**Why this design.** We chose a contrastive disambiguation loss over competing candidates rather than a per-pair likelihood because a per-pair likelihood (the SAMTok-v2 default) cannot distinguish a phrase that matches one object from a phrase that matches several — the trade-off is that we must mine hard negatives (K=8) from the same image, which costs a token-code similarity pass per example but is far cheaper than human re-annotation. We chose an explicit ambiguity probe on the top-1/top-2 margin (augmented with the top-2 logits and a code-space similarity summary) rather than a separate classifier head because a full head would relearn the tokenizer's representation and reintroduce the coupling between region understanding and mask generation that SAMTok-v2 already reports as hard to balance; the cost is that the probe can only detect ambiguity that manifests in the margin and candidate geometry, not ambiguity caused by out-of-distribution phrases. We chose code-space repulsion only for uniquely-referring phrases (`1 - a`) rather than for all phrases because repelling codes for genuinely ambiguous phrases would force the tokenizer to fabricate distinctions the data does not contain, accepting that ambiguous phrases retain overlapping codes. A domain expert would not describe UniBind as a variant of SAMTok-v2 or of standard contrastive retrieval: it adds a certificate that partitions the phrase space, which neither the SAMTok-v2 training objective nor a nearest-neighbor retrieval baseline (e.g., CLIP-style phrase-code matching) produces — retrieval always returns a top-1, whereas UniBind can return `AMBIGUOUS` with a calibrated guarantee.

**Why it measures what we claim.** The contrastive logit margin `s1 - s2` measures referential uniqueness because it is equivalent to the log-odds that the gold code is preferred over the best competing code under the tokenizer's cosine geometry; this assumption fails when two competing codes are near-duplicates of the gold code (e.g., nested masks of the same object), in which case the margin reflects mask granularity rather than referential ambiguity — we mitigate this by deduplicating candidates with mask IoU > 0.5 before computing the margin. The ambiguity label `a` measures genuine multi-referent phrases because it is derived from DenseWorld-v2 annotations that list more than one valid object for the phrase; this assumption fails when the annotation pipeline under-labels valid referents, in which case `a=1` reflects annotation sparsity rather than true ambiguity. The repulsion term measures code-space separation of unique referents because it penalizes cosine similarity above `delta` only when `a=0`; this assumption fails when two distinct objects are visually near-identical (e.g., repeated windows), in which case repulsion pushes apart codes that should remain close, and the metric reflects visual repetition rather than referential distinctness.

## Contribution

['A referential-uniqueness objective for phrase-to-object token binding that combines contrastive disambiguation over mined competing candidates, a two-parameter margin-based ambiguity probe, and code-space repulsion restricted to uniquely-referring phrases.', 'A calibrated `AMBIGUOUS` certificate at inference that partitions phrases into uniquely-bindable and genuinely-ambiguous sets, which standard top-1 tokenizers such as SAMTok-v2 cannot produce.', 'An analysis of when margin-based uniqueness diverges from annotation-derived ambiguity (nested masks, annotation sparsity, visual repetition), yielding a diagnostic for DenseWorld-v2 phrase-to-object association quality.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | DenseWorld-v2 with Re-Refer repaired expressions | Dense multi-referent annotations enable ambiguity labels |
| Primary metric | Unique-assignment precision at 0.95 recall target | Directly tests calibrated certificate, not raw top-1 |
| Baseline | SAMTok-v2 per-pair likelihood | Tests whether contrastive disambiguation beats default objective |
| Baseline | CLIP-style phrase-code nearest-neighbor retrieval | Tests whether margin certificate beats always-return-top-1 |
| Baseline | SAMTok-v2 + post-hoc softmax threshold | Tests whether learned probe beats naive confidence cutoff |
| Ablation-of-ours | UniBind without L_amb and L_repel | Isolates contribution of ambiguity probe and repulsion |
| Diagnostic | Margin distribution conditioned on referent count (1 vs >1) | Tests margin-equals-uniqueness equivalence directly |
| Diagnostic | False-unique rate on nested-mask cases (mask IoU > 0.5) | Quantifies near-duplicate-code failure mode |

### Why this setup validates the claim

The central claim is that UniBind's margin certificate partitions phrase space into unique versus ambiguous referents, which neither the SAMTok-v2 objective nor retrieval can do. The DenseWorld-v2 annotations with repaired referring expressions are the only setup where multi-referent phrases are explicitly labeled, so the ambiguity label `a` is grounded rather than assumed. The primary metric — precision of unique assignments at a fixed 0.95 recall target over unique-referent phrases — is the right detector because it forces the method to abstain on ambiguous phrases rather than always emitting top-1; a raw accuracy metric would reward the retrieval baseline's forced top-1 and hide the certificate's value. The per-pair-likelihood baseline tests whether contrastive disambiguation over mined candidates is necessary; the retrieval baseline tests whether the margin certificate adds anything over cosine top-1; the post-hoc threshold baseline tests whether the learned probe is better than a naive confidence cutoff. The ablation removes the ambiguity and repulsion terms, so any gain concentrated on ambiguous phrases is attributable to the certificate rather than to the inherited tokenizer. The two diagnostics directly test the load-bearing assumption: if the margin distributions for referent count 1 and >1 overlap heavily, the margin is not a sufficient statistic for ambiguity; if the false-unique rate on nested-mask cases is high, candidate deduplication is insufficient.

### Expected outcome and causal chain

**vs. SAMTok-v2 per-pair likelihood** — On a case where a phrase like "the red car" matches two red cars in the same image, the per-pair likelihood baseline scores each pair independently and returns both as high-probability matches because it has no term that compares candidates against each other. Our method instead computes contrastive logits over the mined candidate set, so the two red cars compete in the same softmax and the top-1/top-2 margin shrinks, triggering the ambiguity probe. We expect a noticeable gap on the ambiguous-phrase subset (baseline near-zero abstention, ours high abstention) but parity on uniquely-referring phrases.

**vs. CLIP-style phrase-code nearest-neighbor retrieval** — On a case where the phrase is genuinely ambiguous, retrieval always returns argmax over candidate codes because its mechanism has no abstention channel; the top-1 is returned with high cosine similarity regardless. Our method instead reads the same cosine logits but gates the argmax on a calibrated margin threshold, so the ambiguous case returns `AMBIGUOUS`. We expect the retrieval baseline to show high top-1 accuracy on unique phrases but poor precision of unique assignments on ambiguous ones, while UniBind holds precision near the 0.95 target with a recall cost concentrated on the ambiguous subset.

**vs. SAMTok-v2 + post-hoc softmax threshold** — On a case where the tokenizer's logits are poorly calibrated because the phrase is out-of-distribution, a fixed softmax threshold either over-abstains on unique phrases or under-abstains on ambiguous ones because the threshold is not learned against the ambiguity label. Our method instead fits a two-layer MLP probe on the margin and candidate geometry using the DenseWorld-v2 multi-referent label, so the decision boundary tracks the actual margin distribution. We expect the post-hoc baseline to show a precision-recall trade-off curve dominated by UniBind, with the gap largest in the mid-recall regime where calibration matters most.

**Diagnostic: margin distribution vs. referent count** — We plot the top-1/top-2 margin for held-out phrases with known referent counts (1 vs >1). If the two distributions overlap substantially (e.g., AUC < 0.7), the margin is not a sufficient statistic for ambiguity, and the certificate must be dropped. We expect AUC ≥ 0.8 after candidate deduplication, with the overlap concentrated on visually similar referents.

**Diagnostic: false-unique rate on nested-mask cases** — For a held-out set of phrases whose gold object has a nested/overlapping mask candidate (IoU > 0.5), we report the fraction of cases where UniBind returns a unique assignment (false-unique rate). We expect this rate to be below 5% after deduplication, compared to >20% without deduplication.

### What would falsify this idea

If UniBind's gain over the retrieval baseline is uniform across unique and ambiguous phrase subsets rather than concentrated on ambiguous phrases, the certificate is not doing the work claimed and the margin is merely a re-parameterization of cosine similarity. Likewise, if the ablation without `L_amb` and `L_repel` matches full UniBind on the precision-at-recall metric, the ambiguity probe and repulsion terms are not causally responsible for the partitioning. If the margin distribution diagnostic shows AUC < 0.7, the load-bearing assumption fails and the certificate must be dropped.

## References

1. SAMTok-v2: A Flexible-Prompt Object Tokenizer with Dense Grounded Data at Scale
