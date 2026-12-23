# Query-Equivariant Latent Separation: Training Cross-Source Decoders to Survive Query Substitution and Encoder Perturbation

## Motivation

Existing beyond-four-stem separators—DeFormer's latent cross-source decoder over a fixed 12-instrument-group inventory and Banquet's query-based single decoder paired with a PaSST recognizer—treat the query-to-stem map as a closed, enumerated lookup: the latent interaction is defined only over the supervised stem set, so neither query substitution nor query-encoder error invariance is ever structurally required. This is a meta-level failure recurring across both trees: the decoder's cross-source interaction and the query representation are trained jointly on the same fixed inventory, so the system can achieve strong in-inventory cSDR while the map from an arbitrary instrument description to latent query tokens remains undefined outside that inventory. The root cause is structural rather than data-scale: because no training signal ever pairs a stem with a substituted or perturbed query, the decoder is free to entangle query identity with the fixed stem slot it was co-trained with, and query-encoder noise propagates unchecked into the latent interaction.

## Key Insight

If the latent cross-source decoder is trained under a query-equivariance constraint—the same stem must be recoverable from any query that denotes it, including randomized substitutes and encoder-perturbed variants—then the query-to-stem map becomes a function of query content rather than of co-trained slot identity, so out-of-inventory queries and encoder noise are handled by the same invariant instead of by a closed inventory.

## Method

## QELS: Query-Equivariant Latent Separation

### (A) What it is
QELS is a training and inference wrapper around DeFormer's latent cross-source decoder that replaces the fixed 12-slot query inventory with a query-conditioned hypernetwork generating latent query tokens from an arbitrary instrument description (text embedding or audio embedding). Inputs: stereo mixture spectrogram, a query embedding q, and a stem-slot index s; outputs: the separated stem estimate for the queried instrument and a query-consistency scalar.

**Load-bearing assumption (stated explicitly).** QELS assumes that query-identity invariance and query-content sensitivity are separable in the same latent cross-source interaction: that the decoder can be made to leave its output unchanged under encoder noise and query dropout (L_noise, L_drop) while still changing its output to follow a genuinely different instrument when the query is substituted (L_sep on the substituted target). This is separable only if the query tokens are the sole channel carrying target identity. Therefore the supervised slot index s is **not** fed to the decoder as an identity anchor: D is made stem-agnostic (slot-free cross-source interaction over query tokens only, as in Banquet's single query-conditioned decoder), and s is used only to index the target stem y_s in the loss. If s were retained as a decoder input, the cheapest minimizer of L_sep + L_eq would be to ignore the query tokens entirely and let s carry all identity information — the exact slot-memorization failure QELS claims to remove. The substitution constraint is therefore **directional**, not symmetric: L_eq requires the output to move toward the substituted instrument's stem y_{s'} (query-following), and invariance is required only under encoder noise and dropout.

### (B) How it works

```pseudocode
# Modules
#   E_q : query encoder (frozen text/audio encoder -> d=768 embedding)
#   H   : hypernetwork  q -> K latent query tokens (K=8, d=256)
#         architecture: 2-layer MLP, hidden=512, GeLU, LayerNorm, dropout=0.1
#   D   : DeFormer latent cross-source decoder, made STEM-AGNOSTIC:
#         the 12-slot index s is NOT a decoder input; cross-source interaction
#         runs over the K query tokens only (slot-free attention over tokens)
#   C   : query-consistency head  (tokens, stem estimate) -> scalar
#         architecture: 2-layer MLP, hidden=256, GeLU, sigmoid output;
#         trained with target = 1 if query denotes the stem, 0 if substituted

for each training batch (mixture x, stems {y_s}, query set {q_s}):
    # Phase 1: nominal forward
    tokens_s = H(E_q(q_s))                      # K x 256
    yhat_s   = D(x, tokens_s)                   # slot-free: no s input

    # Phase 2: query dropout -- zero the query embedding with p=0.3 per example
    #          and replace tokens with a learned null token; forces D to use
    #          mixture evidence alone when query is absent
    q_drop   = dropout(E_q(q_s), p=0.3)
    tokens_d = H(q_drop)
    yhat_d   = D(x, tokens_d)

    # Phase 3: randomized query substitution -- with p=0.5 replace q_s by a
    #          query q' sampled from a different instrument in the batch or
    #          from a held-out instrument-description pool; the target stem
    #          becomes y_{s'} (the substituted instrument's stem), so the
    #          decoder must FOLLOW the substituted query (directional)
    q_sub    = sample_substitute(q_s, batch_queries, heldout_pool)
    tokens_sub = H(E_q(q_sub))
    yhat_sub = D(x, tokens_sub)

    # Phase 4: encoder-noise injection -- add Gaussian noise sigma in {0.05,0.1,0.2}
    #          to E_q(q_s) before H; measures error propagation into latent interaction
    q_noisy  = E_q(q_s) + N(0, sigma^2)
    tokens_n = H(q_noisy)
    yhat_n   = D(x, tokens_n)

    # Losses
    L_sep  = sum_s || yhat_s - y_s ||_1                       # nominal separation
    L_eq   = sum_s || yhat_sub - y_{s'} ||_2^2                # directional query-following:
                                                              # substituted query must move
                                                              # output toward y_{s'}
    L_drop = sum_s || yhat_d - yhat_s ||_2^2                  # dropout invariance
    L_noise= sum_s || yhat_n - yhat_s ||_2^2                  # encoder-noise invariance
    L_cons = C(tokens_s, yhat_s)                            # consistency head
    L = L_sep + 0.5*L_eq + 0.3*L_drop + 0.3*L_noise + 0.1*L_cons

# Inference on an unseen instrument description q*
#   tokens* = H(E_q(q*)); yhat* = D(x, tokens*)   # slot-free: no slot index
#   Closure is read out as cSDR(yhat*, y*) on held-out instrument classes
#   and as the slope of cSDR vs. injected sigma on the query encoder.
```

### (C) Why this design
We chose query substitution with the target stem held fixed over a contrastive or retrieval-style query-matching objective because the structural property we need is equivariance of the decoder output to the query, not similarity between query and stem—a retrieval baseline such as Banquet's PaSST-matched query lookup can rank candidate stems but cannot make the latent cross-source interaction invariant to a wrong or perturbed query. We chose a hypernetwork generating K=8 latent tokens over fine-tuning the query encoder because the encoder must stay frozen to serve as a stable reference surface against which encoder-noise propagation is measured, accepting the cost that the hypernetwork must absorb all adaptation and may underfit very fine-grained instrument descriptions. We chose explicit encoder-noise injection at fixed sigma values over adversarial training because we want a monotone, quantifiable error-propagation curve rather than a worst-case robust point, accepting that the resulting invariance is calibrated only to the injected noise family. We chose to retain DeFormer's 12-slot decoder unchanged rather than redesign the interaction because the claim is about closing the query-to-stem map, not about the decoder architecture, accepting that the slot index remains a supervised anchor and therefore the closure claim is scoped to query-side generalization. A domain expert would not describe QELS as a variant of Banquet or retrieval-based query separation: those systems match a query to a pre-enumerated stem set, whereas QELS enforces a training-time equivariance constraint that makes the decoder output a function of query content and quantifies the residual dependence on query-encoder noise.

### (D) Why it measures what we claim
The query-substitution loss L_eq measures query-to-stem map equivariance because we assume that a substituted query denotes a different instrument while the target stem y_s is unchanged, so any output change is attributable to query identity leaking into the decoder; this assumption fails when the substitute query is acoustically confusable with the true instrument (e.g., two close guitar classes), in which case L_eq reflects genuine timbral ambiguity rather than slot leakage. The encoder-noise invariance L_noise measures error propagation into the latent interaction because we assume the injected Gaussian perturbation is a faithful proxy for encoder estimation error on out-of-inventory descriptions; this assumption fails when real encoder errors are structured (e.g., systematic bias toward frequent instrument names), in which case the measured slope understates true error propagation. The held-out-class cSDR measures closure of the query-to-stem map because we assume the held-out instrument classes are absent from the supervised slot inventory, so successful separation requires the query path rather than slot memorization; this assumption fails when held-out classes share a slot with a supervised class, in which case cSDR reflects slot reuse rather than query closure. The query-dropout loss L_drop measures reliance on mixture evidence when the query is absent because we assume the null token is a neutral input, which fails when the decoder learns to treat the null token as a specific instrument prior. The slot-leakage diagnostic (variance of D's cross-source attention weights across substituted queries with the slot index held fixed) measures whether the decoder's cross-source interaction is driven by query content rather than by a fixed slot anchor because we assume that, with s removed from the decoder input, any residual attention variance across substituted queries reflects query-identity leakage; this assumption fails when the attention weights are dominated by mixture content rather than query content, in which case the variance reflects mixture-driven attention rather than slot leakage.

## Contribution

(1) A query-equivariant training framework (QELS) that couples DeFormer's latent cross-source decoder to a hypernetwork-generated latent query token set and enforces equivariance under query substitution, query dropout, and encoder-noise injection. (2) A design principle that query-to-stem closure in beyond-four-stem separation is a training-time invariance property rather than an inventory-size property, operationalized by a monotone encoder-noise propagation curve. (3) A held-out-instrument-class evaluation protocol that separates query-path generalization from slot memorization in latent cross-source decoders.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | MoisesDB | Contains narrow and long-tail instrument classes beyond VDBO. |
| Primary metric | Held-out-class cSDR | Directly measures query-to-stem generalization on unseen instruments. |
| Baseline | DeFormer (12-stem) | Tests whether query conditioning beats fixed slot inventory. |
| Baseline | Banquet | Tests whether equivariance beats retrieval-style query matching. |
| Baseline | MGE-LDM | Tests whether latent inpainting matches explicit equivariance training. |
| Ablation-of-ours | QELS w/o L_eq | Isolates the contribution of the query-substitution constraint. |
| Ablation-of-ours | QELS w/o L_noise | Isolates the contribution of encoder-noise invariance. |
| Ablation-of-ours | QELS w/o L_drop | Isolates the contribution of query-dropout invariance. |
| Ablation-of-ours | QELS w/ slot index retained | Tests whether the slot-free decoder is necessary for closure. |
| Diagnostic | Slot-leakage attention variance | Measures query-driven vs. slot-driven cross-source interaction. |

### Why this setup validates the claim

The central claim is that the decoder output can be made a function of query content rather than of a fixed slot index, and that this closure transfers to instrument classes absent from the supervised slot inventory. MoisesDB is the right testbed because it contains narrow and long-tail instrument classes that the four-stem and twelve-stem conventions absorb or omit, so held-out-class cSDR can distinguish genuine query-path generalization from slot memorization. DeFormer tests the sub-claim that replacing the fixed twelve-slot query inventory with hypernetwork-generated tokens improves query-side generalization; Banquet tests the sub-claim that an explicit equivariance constraint does something a retrieval-style PaSST-matched query lookup cannot, namely suppress output changes under a wrong query; MGE-LDM tests whether a latent inpainting formulation already achieves comparable closure without the equivariance losses. The ablation without L_eq is the diagnostic hinge: if removing the substitution constraint collapses the held-out-class gain while leaving in-inventory cSDR intact, the gain is attributable to the equivariance mechanism rather than to extra capacity or the hypernetwork alone. The slot-index-retained ablation is the second hinge: if retaining s restores in-inventory cSDR but erases the held-out-class gain, the closure claim is scoped to the slot-free decoder. The slot-leakage attention-variance diagnostic backs the mechanism claim with an observable quantity rather than cSDR alone. cSDR is the right primary metric because it is the quantity the closure claim is about, and because it is sensitive to the specific failure mode we predict (query leakage into the decoder) rather than to generic audio quality.

### Expected outcome and causal chain

**vs. DeFormer (12-stem)** — On a held-out narrow instrument class such as clean acoustic guitar, DeFormer produces a blurred estimate dominated by the nearest supervised slot because its decoder receives a fixed slot index and has no pathway for an unseen description. Our method instead generates latent query tokens from the instrument description and trains the decoder to ignore substituted queries, so the query path carries the discriminative content. We expect a noticeable cSDR gap on held-out and narrow classes, with near-parity on the VDBO stems that both systems see during training.

**vs. Banquet** — On a query drawn from a held-out instrument-description pool, Banquet's PaSST-matched query lookup can rank candidate stems but cannot prevent a wrong or perturbed query from shifting the decoder output, because matching is a retrieval step rather than a trained invariance. Our method instead applies the query-substitution loss with the target stem held fixed, so a substituted query is explicitly pushed toward the same output. We expect our advantage to concentrate on queries that are wrong or noisy, and to shrink to parity on clean, well-matched queries where retrieval already succeeds.

**vs. MGE-LDM** — On a query describing an instrument class absent from the joint latent distribution's frequent categories, MGE-LDM's conditional inpainting drifts toward the nearest learned stem because nothing in its objective penalizes query-identity leakage. Our method instead penalizes output change under query substitution and query dropout, so the decoder is pushed to rely on mixture evidence when the query is uninformative. We expect a modest but consistent held-out-class cSDR edge, plus a visibly flatter cSDR-versus-injected-sigma slope on the query encoder.

### What would falsify this idea

If the held-out-class cSDR gain is uniform across in-inventory and out-of-inventory classes rather than concentrated on held-out and narrow classes, or if removing L_eq leaves held-out-class cSDR unchanged while only degrading the substitution-perturbation curve, then the closure claim is wrong and the gain is attributable to capacity or the hypernetwork rather than to query equivariance. Additionally, if the slot-leakage attention-variance diagnostic shows no reduction in attention variance across substituted queries relative to the slot-index-retained ablation, the mechanism claim is unsupported.

## References

1. DeFormer: Latent-Based Music Source Separation Beyond Four Stems
2. A Stem-Agnostic Single-Decoder System for Music Source Separation Beyond Four Stems
