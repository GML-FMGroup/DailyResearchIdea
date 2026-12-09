# Causal-Isolation Gating for Anchor–Producer Full-Duplex Speech Models

## Motivation

Across recent full-duplex speech LLMs, the field has converged on concurrent 'think-while-speaking' designs in which a reasoning stream and a speaking stream share model weights and a shared context. In the anchor–EP design of 'Speak Early, Commit Late' (Sophon-Realtime v2), the anchor reads the EP's partial reasoning before each clause, but nothing prevents the anchor's already-emitted tokens from re-entering the EP's context; the paper provides no identifiability guarantee that the EP's knowledge-transfer signal is separable from the anchor's spoken content. This is a structural leakage problem, not a tuning issue: because both streams draw on one context, the EP's 'private' reasoning can become a function of what the anchor has already said, so the commitment policy is gating on a signal whose causal source is contaminated.

## Key Insight

If the EP's context is causally masked to exclude every anchor-emitted token, then EP reasoning is, by construction, a function only of user audio and the EP's own prior tokens — making anchor-speech invariance an architectural invariant rather than a learned property, and reducing identifiability to a testable invariance of the EP read-out under anchor-speech perturbations.

## Method

**What it is.** We introduce CIG (Causal-Isolation Gating), a training-and-inference regime for the shared-weights anchor–EP full-duplex model that (i) enforces a causal mask separating the two streams' contexts, (ii) exposes EP partial state to the anchor through a read-only channel, and (iii) adds an identifiability probe that tests whether EP reasoning is invariant to anchor-speech perturbations before the commitment policy is allowed to fire. The load-bearing assumption is stated explicitly: a fixed structural attention mask `M_EP` that zeroes anchor-tagged positions is treated as a valid causal intervention that severs every path from anchor tokens to EP hidden states, so that the measured `invariance_gap` reflects true causal isolation rather than residual coupling through shared normalization statistics, shared KV-cache slots, or the read-only projection's feedback path. This assumption is verified, not presumed, by the counterfactual forward pass and leaky-control calibration described below.

**How it works.**

```pseudocode
# Shared backbone: 27B audio-language model (as in Sophon-Realtime v2); 2B speech decoder.
# Streams: EP (executive producer, private reasoning) and AN (anchor, spoken clauses).
# Per-stream state: separate LayerNorm/RMSNorm buffers and separate KV caches for EP and AN.

INPUT: user audio A_u, dialogue history H, weights theta (shared)
STATE:  EP_ctx  = [A_u ; EP_tokens_so_far]           # NO anchor tokens ever appended
        AN_ctx  = [A_u ; H ; read_only(EP_state) ; AN_tokens_so_far]

# --- Phase 1: causal-masked concurrent decoding ---
for t in decode_steps:
    # EP update: attention mask M_EP zeroes any position tagged AN; EP uses its own LayerNorm buffers and KV cache
    EP_hidden_t = Backbone(EP_ctx, mask=M_EP, norm_buffers=EP_norm, kv_cache=EP_kv)   # M_EP is a fixed structural mask, not learned
    EP_tokens_so_far.append(argmax(logits(EP_hidden_t)))

    # Anchor reads EP state through a read-only projection (stop-gradient, no writeback)
    ep_read = ReadOnlyProj(EP_hidden_t)                # 1-layer MLP, 256 dim, GeLU, stop-grad
    AN_ctx = update(AN_ctx, ep_read)
    AN_hidden_t = Backbone(AN_ctx, mask=M_AN, norm_buffers=AN_norm, kv_cache=AN_kv)   # M_AN may attend EP; EP never attends AN
    if queued_speech_about_to_run_out:                 # pacing, as in Sophon-Realtime v2
        AN_tokens_so_far.append(emit_clause(AN_hidden_t))

# --- Phase 2: identifiability probe (gates the commitment policy) ---
# Anchor proposes a verdict v (number or claim) from its current clause.
# Counterfactual forward pass: physically delete anchor tokens from the EP forward pass
# (separate normalization buffers and separate KV cache per stream, anchor positions removed, not merely masked).
EP_hidden_cf = Backbone(EP_ctx, mask=M_EP, norm_buffers=EP_norm, kv_cache=EP_kv, delete_positions=AN_positions)
r_0 = ReadOnlyProj(EP_hidden_cf)                       # counterfactual EP read-out
# Perturbation set: N=16 anchor-speech variants {a_1..a_16} = 4 paraphrases + 4 silences + 4 lexical swaps + 4 adversarial paraphrases selected to maximize EP read-out shift.
for a_i in {a_1..a_16}:
    EP_ctx_i = [A_u ; EP_tokens_so_far]                # identical by construction (mask invariant)
    r_i = ReadOnlyProj(Backbone(EP_ctx_i, mask=M_EP, norm_buffers=EP_norm, kv_cache=EP_kv, delete_positions=AN_positions))
invariance_gap = max_i || r_i - r_0 ||_2 / ||r_0||_2   # r_0 = counterfactual EP read-out
identifiable = (invariance_gap < tau)                  # tau = 1e-3, calibrated on held-out set where counterfactual gap is zero by construction

# --- Phase 3: commitment gate ---
if identifiable and EP_supports(v):
    commit(v)                                          # verdict/number released to speech
else:
    hedge_or_defer(v)                                  # anchor may keep talking, cannot commit
```

Hyperparameters: mask `M_EP` is a fixed 0/1 structural mask (no learned parameters); read-only projection is a 256-dim MLP with GeLU and stop-gradient; perturbation set size N=16 (4 paraphrases + 4 silences + 4 lexical swaps + 4 adversarial paraphrases selected to maximize EP read-out shift); invariance threshold tau=1e-3 chosen so that the 95th percentile of the gap on held-out clean examples sits at tau/2. Calibration set: 512 held-out examples where the counterfactual gap is known to be zero by construction (anchor tokens physically deleted). Leaky control: a deliberately leaky variant with shared LayerNorm buffers and shared KV cache, used to verify the probe reports a non-zero gap on known leakage.

**Why this design.** We chose a *fixed structural attention mask* over a learned disentanglement head because the coupling between EP and anchor in this architecture is operational (both read the same context buffer), and no learned module can manufacture independence that the data buffer does not contain — a domain expert would not describe this as a variant of learned-disentanglement work because the separation is enforced at the attention-mask level, not estimated. We chose a *read-only projection with stop-gradient* over naive concatenation of EP hidden states into the anchor context because the anchor must be able to condition on EP progress without creating a gradient path that lets EP optimize for anchor readability, accepting the cost that the anchor's view of EP state is compressed (256-dim) and may lose fine-grained reasoning detail. We chose an *invariance probe with a fixed threshold* over using EP log-probabilities as a confidence gate because log-prob calibration for task correctness is unreliable, accepting the cost that the probe adds N=16 forward passes on the EP stream per commitment decision (cheap relative to the 27B anchor decode because EP context is short). We chose to *gate the commitment policy* rather than to retrain the commitment policy because the prior work's commitment policy is a discrete rule whose failure mode (stating a verdict before EP support) is exactly what invariance detects. We chose *separate normalization buffers and separate KV caches per stream* over relying on attention masking alone because masking does not isolate streams in a shared-weights transformer: LayerNorm/RMSNorm statistics and shared KV-cache slots are computed over the union of active positions, so anchor tokens still influence EP activations through normalization even when their attention logits are masked. The counterfactual forward pass physically deletes anchor positions from the EP forward pass, and the probe is defined against that counterfactual rather than against masked-attention variants.

**Why it measures what we claim.** The quantity `invariance_gap` measures *causal isolation of EP reasoning from anchor speech* because the named assumption is that the counterfactual forward pass with anchor positions physically deleted (separate normalization buffers and separate KV caches per stream) severs every path from anchor tokens to EP hidden states; this assumption fails when the read-only projection `ep_read` is fed back into the EP context through any residual connection or shared KV cache slot, in which case `invariance_gap` reflects only the projection's Lipschitz sensitivity rather than true causal isolation. The quantity `identifiable` (a threshold on `invariance_gap`) measures *readiness of the EP signal to license a commitment* because the named assumption is that a small perturbation-induced gap implies the EP's support for `v` does not depend on what the anchor has said; this assumption fails when the EP has already committed internally to a verdict from user audio alone but the anchor's paraphrase accidentally aligns with a spurious EP feature, in which case `identifiable` reflects coincidental feature alignment rather than genuine independence. The stop-gradient on `ep_read` measures *one-directional information flow* because the named assumption is that gradient blocking is equivalent to causal blocking at inference; this assumption fails when the shared backbone's layer-norm statistics are computed across both streams, in which case the read-only channel still leaks anchor influence into EP normalization. The perturbation set {a_1..a_16} measures *spanning of every path by which anchor tokens can reach EP hidden states* because the named assumption is that the set covers residuals, shared KV, and layer-norm; this assumption fails when a leak path is not exercised by paraphrase/silence/lexical swaps, in which case `invariance_gap` can be near-zero while leakage is real. The leaky-control calibration measures *probe power* because the named assumption is that a deliberately leaky variant (shared LayerNorm buffers and shared KV cache) produces a non-zero gap; this assumption fails when the probe reports near-zero gap on the leaky control, in which case the probe is vacuous and the claimed gains cannot be attributed to causal isolation.

## Contribution

['A causal-isolation gating mechanism (CIG) for shared-weights anchor–EP full-duplex speech models that enforces a fixed structural attention mask separating EP context from anchor-emitted tokens and exposes EP state to the anchor only through a stop-gradient read-only projection.', 'An identifiability probe that operationalizes EP–anchor separability as invariance of the EP read-out under anchor-speech perturbations, and uses this invariance as a precondition on the commitment policy — converting an unverified assumption in prior work into a testable gate.', 'A design principle for concurrent-stream full-duplex LLMs: stream separation should be enforced at the attention-mask level rather than estimated by a learned module, because operational coupling in a shared context buffer cannot be removed post hoc.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Big Bench Audio + VoiceBench BBH/MMSU | Covers verdict-number and reasoning-heavy commitment triggers |
| Primary metric | Spoken accuracy with retraction rate | Measures what was actually said, not internal reasoning |
| Baseline | Direct-answer full-duplex (no anchor–EP) | Tests whether structure alone explains the gain |
| Baseline | Anchor–EP without commitment policy | Tests whether gating is the causal lever |
| Baseline | Anchor–EP with EP log-prob confidence gate | Tests whether invariance beats calibration |
| Baseline | Anchor–EP with shared LayerNorm/KV (leaky control) | Verifies probe reports non-zero gap on known leakage |
| Ablation-of-ours | CIG without identifiability probe (mask + read-only only) | Isolates the probe's contribution from the mask |
| Ablation-of-ours | CIG with N=4 perturbation set (paraphrase + silence + two lexical swaps) | Tests whether expanded perturbation set is necessary |

### Why this setup validates the claim

The central claim is that the commitment failure mode — the anchor stating a verdict before the EP has actually reached it — is caused by the anchor's speech leaking into EP reasoning, and that a causal-isolation mask plus an invariance probe removes that leak. This design makes the claim falsifiable by pitting four distinct mechanisms against each other on the same weights. The direct-answer baseline establishes the ceiling of structure-free behavior; the no-policy baseline reproduces the known high-retraction regime; the log-prob-gate baseline is the strongest competing explanation, since if calibration alone achieves the same retraction reduction, our probe is unnecessary. The leaky-control baseline (shared LayerNorm/KV) is the critical power check: if the probe reports a near-zero gap on this deliberately leaky variant, the probe is vacuous and any gains cannot be attributed to causal isolation. The ablation (mask and read-only channel without the probe) is the crucial discriminator: if CIG's gain comes from the probe gating commitments, the ablation should recover the mask's benefit on isolation but lose the retraction reduction. The N=4 perturbation ablation tests whether the expanded set (N=16) is necessary to detect leaks that manifest only under specific anchor content. Spoken accuracy is the right primary metric because the failure we predict is a *spoken* verdict that outruns EP support; internal reasoning accuracy could look fine while the spoken answer is wrong, so only the spoken channel plus retraction rate can detect the effect. A uniform gain across all subsets would be inconsistent with a commitment-timing mechanism, which predicts concentration on verdict/number questions.

### Expected outcome and causal chain

**vs. Direct-answer full-duplex (no anchor–EP)** — On a case where the user asks a numeric question requiring multi-step audio reasoning, the baseline produces a fast but wrong spoken figure because it has no private reasoning stream and commits at first-token time. Our method instead lets the EP reason from user audio while the anchor fills time with known framing and withholds the number until EP support and invariance both hold, so we expect a large gap on numeric/verdict subsets and near-parity on simple factual turns, roughly mirroring the 40–50 point structural gain reported for anchor–EP with a further retraction drop.

**vs. Anchor–EP without commitment policy** — On a case where the anchor's own paraphrase of the question primes a plausible-but-unsupported number, the baseline produces that number early and retracts it later because nothing blocks commitment before EP support. Our method instead runs the perturbation probe: if the anchor's paraphrase shifts the EP read-out beyond tau, `identifiable` is false and the anchor hedges rather than commits, so we expect retractions to fall sharply (toward single digits from the low-teens baseline) with spoken accuracy rising on exactly the cases the baseline retracted.

**vs. Anchor–EP with EP log-prob confidence gate** — On a case where the EP is confidently wrong because it locked onto a spurious acoustic feature, the baseline commits anyway because its log-prob is high, while our method's probe does not test EP confidence but EP invariance to anchor speech, so we expect the two to tie on easy turns but CIG to win on the confident-but-anchor-contaminated subset, where the log-prob gate cannot separate the two cases.

**vs. Anchor–EP with shared LayerNorm/KV (leaky control)** — On this deliberately leaky variant, the probe is expected to report a non-zero `invariance_gap` (above tau) on a substantial fraction of commitment decisions, demonstrating that the probe has power to detect leakage through shared normalization and KV-cache slots. If the probe instead reports near-zero gap on this control, the probe is vacuous and the central claim is unsupported.

### What would falsify this idea

If the identifiability probe's gain over the no-policy baseline is uniform across all subsets — including simple factual turns where the commitment-timing failure mode cannot occur — rather than concentrated on numeric/verdict questions and on the baseline's retracted cases, then the probe is acting as a generic accuracy booster rather than a causal-isolation gate and the central claim is wrong. A second falsifier: if the mask-plus-read-only ablation matches full CIG on retraction rate, the probe is not the causal lever; a third: if the probe reports a near-zero gap on the leaky control, the probe is vacuous.

## References

1. Speak Early, Commit Late: An Anchor-Producer Architecture for Thinking While Speaking in a Full-Duplex Voice Model
