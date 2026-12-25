# Seam-Counterfactual State Gating for Hybrid Linear Attention

## Motivation

Hybrid long-context models that interleave finite-state linear recurrence with softmax attention are forced to treat the recurrent state as a valid summary of the evicted prefix at every KV-cache seam, but ReSink shows this assumption is structurally false: carrying recurrent or short-convolution state across an eviction seam erases the boundary attention sink and induces repetition loops, and its fix only re-evaluates the boundary token from a zero state while still passing the unvalidated prefix state to all subsequent tokens. Kimi Linear's KDA compounds the issue because its finer-grained gating makes the finite-state memory more expressive and therefore more able to carry a stale, sink-corrupted summary forward, and no existing method tests whether that memory should be retained, reset, or re-derived beyond the boundary token. The root cause is that seam validity is a property of the counterfactual future, not of the boundary token's immediate likelihood, so neither a zero-state boundary probe nor a fixed eviction rule can identify it.

## Key Insight

Whether a recurrent state is a valid prefix summary at an eviction seam is identifiable only by a counterfactual contrast between the model's next-token distribution under the carried state and under a re-derived state, so a gate trained on that contrast can distinguish states that are genuinely informative from states that merely look fluent at the boundary.

## Method

**What it is.** SeamGate is a lightweight per-layer gate for KDA-style hybrid models that, at each KV eviction seam, outputs one of three actions for the recurrent state — `preserve`, `reset`, or `rederive` — plus, for `rederive`, a bounded re-derivation window. Its inputs are the carried recurrent state `S_t`, the boundary token `x_t`, a short lookahead window of `L=16` tokens, and a set of `K=3` seam-relative probes; its outputs are the action and the resulting state `S'_t` passed to subsequent tokens.

**Load-bearing assumption (stated explicitly).** SeamGate assumes that the KL divergence between the carried recurrent state's and the re-derived state's next-token distributions on a probe is a faithful, prefix-attributable measure of whether the carried state is a valid summary of the evicted prefix, rather than a measure of generic state drift, probe difficulty, or 64-token window truncation. This assumption is load-bearing because the gate's three-way decision is a function of these contrasts; if the contrasts reflect drift, ambiguity, or truncation instead of prefix validity, the gate's action is not calibrated to the quantity it is claimed to measure. The design below makes the assumption testable by (i) conditioning probes on the evicted prefix span the query depends on, (ii) constructing the re-derivation reference from the full evicted prefix rather than a 64-token window, and (iii) supervising the gate with per-action counterfactual outcomes rather than an unsupervised KL penalty.

**How it works.**

```pseudocode
# Per seam t, per KDA layer, given carried state S_t and boundary token x_t
# Phase 1: counterfactual state construction (no extra KV slots)
S_zero   = 0                                  # ReSink-style zero state
S_reder  = KDA_scan(evicted_prefix, S=0)      # full evicted prefix, not a 64-token window
#   (length-matched control: S_reder_ctrl = KDA_scan(evicted_prefix[-W:], S=0), W=64,
#    used only in the calibration experiment to separate truncation from staleness)
# Phase 2: three seam-relative probes (K=3), each a 16-token lookahead
#   probe k asks: does the state change the model's prediction on a
#   held-out continuation that is only resolvable from the evicted prefix?
#   Probes are query-conditioned and prefix-attributable: each probe is built by
#   contrasting the true evicted-prefix span that the current query depends on
#   against a counterfactual prefix with that span's key fact removed (masked or
#   replaced), so D_keep and D_red measure sensitivity to that span rather than
#   to generic state drift.
for k in 1..K:
    y_k = probe_tokens[k]                     # query-conditioned, prefix-attributable
    p_carry[k] = softmax(logits(S_t,     x_t, y_k))
    p_zero[k]  = softmax(logits(S_zero,  x_t, y_k))
    p_reder[k] = softmax(logits(S_reder, x_t, y_k))
# Phase 3: counterfactual contrast features (per probe, then pooled)
D_keep[k] = KL(p_carry[k] || p_zero[k])       # is carried state informative?
D_red[k]  = KL(p_carry[k] || p_reder[k])      # is carried state stale vs re-derived?
ent[k]    = H(p_carry[k])                     # is the carried state merely fluent?
# Phase 4: gate (one 2-layer MLP per layer, 64 hidden units, sigmoid outputs)
z = concat(mean_k D_keep, mean_k D_red, mean_k ent,
           ||S_t||_F / sqrt(d), t / context_len)
(p_keep, p_reder, p_reset) = GateMLP(z)       # softmax over 3 actions
# Phase 5: action and state handoff
a = argmax(p_keep, p_reder, p_reset)
if a == preserve:  S'_t = S_t
if a == rederive:  S'_t = S_reder
if a == reset:     S'_t = 0
# Phase 6: training signal (offline, on 2K synthetic seams from pretraining corpora)
#   loss = CE(next_token | S'_t) + lambda * KL(p_carry || p_reder) * 1[a==preserve]
#   lambda=0.1; gate trained with the backbone frozen; 3 epochs, lr 1e-4
#   Per-action counterfactual supervision: for each seam, the three candidate
#   states (S_t, S_reder, 0) are each scored on the query-conditioned probe, and
#   the action whose resulting state yields the lowest probe CE is used as the
#   label for the gate's action head (cross-entropy over the 3 actions), so the
#   three-way decision is calibrated against the quantity it is claimed to measure.
```

**Why this design.** We chose a counterfactual contrast between carried and re-derived states over a boundary-token likelihood probe because ReSink already showed that the boundary token is exactly where the stale state looks fine, so a probe at that position cannot separate valid from invalid memory; the cost is that each seam requires a full-prefix re-derivation scan, which we accept because it is bounded and runs only at eviction events. We chose a three-way action with an explicit `rederive` option over ReSink's binary zero-state rule because zeroing the state throws away genuinely informative prefix memory, and a binary gate would force the model to choose between sink preservation and memory retention; the cost is a slightly larger action space that the gate must learn to calibrate. We chose to train the gate with the backbone frozen on synthetic seams rather than end-to-end with the backbone because end-to-end training would let the backbone adapt to the gate and destroy the counterfactual contrast that makes the signal meaningful; the cost is that the gate cannot reshape the recurrent dynamics it is judging. Unlike ReSink, which is a training-free inference rule that always zeroes the boundary state and never inspects whether the prefix state should survive, SeamGate makes the retain/reset/re-derive decision itself the learned object and grounds it in a counterfactual rather than a fixed rule.

**Why this measures what we claim.** The quantity `D_keep = KL(p_carry || p_zero)` measures whether the carried recurrent state is an informative prefix summary because it assumes that a state which changes the model's predictions on a prefix-dependent probe is carrying prefix information; this assumption fails when the state changes predictions for reasons unrelated to the evicted prefix (e.g., generic state drift that shifts all logits), in which case `D_keep` reflects state magnitude rather than prefix validity. The quantity `D_red = KL(p_carry || p_reder)` measures whether the carried state is stale relative to a re-derived summary because it assumes the re-derivation reference is a sufficient proxy for the evicted prefix; this assumption fails when the evicted prefix is longer than the re-derivation window and contains information the window cannot recover, in which case `D_red` reflects window truncation rather than staleness. The quantity `ent = H(p_carry)` measures whether the carried state is merely fluent because it assumes high entropy on a prefix-dependent probe indicates the state is not resolving the dependency; this assumption fails when the probe itself is ambiguous, in which case `ent` reflects probe difficulty rather than state validity. The gate's action `a` therefore measures seam validity only to the extent that the probe bank is prefix-dependent and the re-derivation window is representative, and we report probe-bank sensitivity as an explicit ablation.

## Contribution

['SeamGate, a per-layer counterfactual state-validity gate for KDA-style hybrid linear attention that decides preserve/reset/re-derive at each KV eviction seam from a three-probe contrast between carried, zero, and re-derived recurrent states.', 'A counterfactual probe protocol that operationalizes seam validity as a distributional contrast on prefix-dependent lookahead probes rather than boundary-token likelihood, making the retain-vs-rederive decision identifiable without extra KV slots.', "An offline gate-training procedure on synthetic seams from pretraining corpora that keeps the backbone frozen, so the gate's signal remains a counterfactual rather than being absorbed into the recurrent dynamics."]

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Long-video QA seams under KV eviction | Exercises eviction seams with prefix-dependent answers |
| Primary metric | Probe-bank answer accuracy | Directly tests whether seam state preserves prefix information |
| Baseline | ReSink | Tests fixed zero-state rule against learned three-way gate |
| Baseline | Full-attention Kimi Linear | Upper bound without eviction seams |
| Baseline | Always-rederive seam policy | Tests whether gate adds value over unconditional re-derivation |
| Baseline | Learned binary gate without counterfactual features | Isolates novel counterfactual contribution from learned gating |
| Ablation-of-ours | SeamGate without D_red feature | Isolates counterfactual staleness signal from other features |
| Calibration metric | Pearson correlation of D_keep, D_red, ent with ground-truth seam validity; gate false-positive/false-negative rates per action | Validates the load-bearing equivalence assumptions |

### Why this setup validates the claim

The central claim is that a learned, counterfactual three-way gate at KV eviction seams preserves informative recurrent state while discarding stale state, outperforming a fixed zero-state rule and an unconditional re-derivation policy. The dataset must contain seams where the evicted prefix genuinely matters for later answers; long-video QA under eviction provides exactly that, with answers that are resolvable only from earlier context. ReSink tests the sub-claim that a fixed boundary zeroing rule is insufficient because it discards valid memory; always-rederive tests the sub-claim that re-derivation alone is insufficient because a full-prefix scan is costly and a fixed window cannot recover long prefixes; full-attention Kimi Linear provides the no-eviction ceiling so we can see whether SeamGate closes the gap rather than merely beating weak rules. The learned binary gate without counterfactual features tests whether the counterfactual contrasts add value over a learned gate that sees only state magnitude and position. Probe-bank answer accuracy is the right primary metric because it directly measures whether the state handed to subsequent tokens carries the prefix dependency the probe was designed to detect, rather than a fluency proxy like perplexity. The calibration experiment directly measures the correlation between each feature (D_keep, D_red, ent) and ground-truth seam validity (whether the evicted prefix actually contains information needed for the probe answer), and reports the false-positive/false-negative rates of the gate's action choices, so the load-bearing assumption that the contrasts are prefix-attributable is tested rather than assumed. The ablation removes the staleness contrast feature, so any gain attributable to that feature is isolated from the gate's other inputs.

### Expected outcome and causal chain

**vs. ReSink** — On a case where the evicted prefix contains a fact needed much later and the boundary token looks locally fluent, ReSink zeroes the recurrent state and the model loses that fact, producing a confident but wrong answer because its fixed rule never inspects whether the prefix state should survive. Our method evaluates the carried state against both zero and re-derived states on prefix-dependent probes, so it can choose `preserve` when the carried state is informative and only reset when it is not. We expect a noticeable accuracy gap on prefix-dependent seams, with parity on seams where the prefix is irrelevant.

**vs. Full-attention Kimi Linear** — On a long-video question whose answer depends on an early segment, full attention retains all KV entries and answers correctly, while any eviction-based method must summarize the evicted prefix in recurrent state. Our method should narrow the gap to full attention because it retains informative recurrent state instead of discarding it, but we do not expect parity, since a fixed-size recurrent state cannot match full KV access. The observable signal is a smaller gap to full attention than ReSink or always-rederive achieves, concentrated on seams where the prefix is informative.

**vs. Always-rederive seam policy** — On a case where the evicted prefix is longer than the re-derivation window and contains an early fact, always-rederive rebuilds state from only the recent window and loses that fact, producing wrong answers because its window is not a sufficient proxy for the evicted prefix. Our method's gate can choose `preserve` when the carried state is already informative and `rederive` only when staleness is detected, so it avoids both truncation loss and unnecessary re-derivation. We expect higher accuracy on long-prefix seams and lower re-derivation cost, with the gap growing as prefix length exceeds the window.

**vs. Learned binary gate without counterfactual features** — On a seam where the carried state is informative but has large magnitude, a binary gate that sees only state magnitude and position cannot distinguish informative memory from drift and will make the same action regardless of prefix content. Our method's counterfactual contrasts should separate these cases, so we expect higher accuracy on prefix-dependent seams and a measurable calibration gap (higher correlation between gate action and ground-truth seam validity) than the binary gate.

### What would falsify this idea

If SeamGate's gain over ReSink is uniform across all seams rather than concentrated on prefix-dependent seams where the carried state is informative, or if the ablation without D_red matches the full gate, or if the calibration experiment shows that D_keep, D_red, and ent do not correlate with ground-truth seam validity (e.g., D_keep tracks state magnitude rather than prefix informativeness), then the counterfactual staleness signal is not doing the claimed work and the central claim is wrong.

## References

1. ReSink: Why Retaining Recurrent State Breaks Attention Sinks in Hybrid LLM
2. StreamingVLM: Real-Time Understanding for Infinite Video Streams
3. Kimi Linear: An Expressive, Efficient Attention Architecture
