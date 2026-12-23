# Set-Valued Focus Identifiability with Calibrated Ambiguity Closure for Multi-Turn Dialogue

## Motivation

Multi-turn dialogue systems that front-load predicted user focus inherit a single-focus-per-reply assumption from the User Attention Prediction formulation in 'What Matters Right Now? Unpacking Attention Misalignment in Multi-Turn Human-AI Interaction' (40,375-turn benchmark), where the estimator outputs one point prediction and no closure rule for competing content spans; consequently all evaluated LLMs remain below 46% top-1 hit rate on mid-response turns. Structurally, the point-prediction estimator cannot represent response-internal temporal ambiguity—when the follow-up reply's explicit focus falls before the end of the reply and multiple spans compete—so it silently commits to one span, conflating genuine non-identifiability with estimation error and making calibrated abstention impossible. This is a meta-level bottleneck recurring across multi-turn modeling: any per-turn reception intervention that conditions downstream turns on a single predicted focus inherits the same unrepresentable ambiguity and cannot distinguish 'the model was wrong' from 'the reply does not identify a unique focus'.

## Key Insight

Response-internal focus ambiguity is a property of the reply's span-competition structure rather than of model uncertainty, so a span-level energy distribution over candidate focus spans—calibrated on held-out human focus annotations and closed by a margin/entropy rule—makes non-identifiable replies explicitly detectable instead of forcing a point estimate to absorb both ambiguity and error.

## Method

**What it is.** We introduce **SV-FIC** (Set-Valued Focus Identifiability with Closure), which takes a multi-turn dialogue context plus the current assistant reply and outputs a set of candidate focus spans with calibrated probabilities and a binary identifiability flag; when identifiable it emits the top span for front-loading, when non-identifiable it emits the candidate set and triggers an ambiguity-closure action (e.g., preserving the full reply or asking a clarification) rather than committing to one span.

**Load-bearing assumption (stated explicitly).** SV-FIC assumes that the *shape* of the calibrated span distribution — its entropy H and top-1/top-2 margin M — is a valid proxy for whether the reply itself uniquely identifies a focus, rather than for whether the energy head is merely uncertain. This holds only if (i) the calibration split's focus distribution matches the test distribution, and (ii) the energy head is not systematically under-confident on all spans. Because isotonic regression is a monotone marginal recalibration that reshapes the probability axis but never the ranking or relative spread among spans, condition (ii) is not repaired by calibration: an under-confident-but-correctly-ordered distribution stays high-entropy after calibration. We therefore treat H and M as *estimator-side* quantities and make the assumption testable (see step 3b and the diagnostic experiment) rather than asserting it.

**How it works.**

```pseudocode
# Inputs: dialogue history H (turns 1..t-1), current reply R (tokenized, with span boundaries)
# Outputs: candidate spans S = [(span_i, p_i)], identifiability flag z, closure action a

1. SPAN CANDIDATE GENERATION
   C = candidate_spans(R)            # all sentence/clause spans; overlap-deduplicated by IoU>0.5
   # (no learned retrieval; spans are contiguous reply segments, ~3-8 per reply;
   #  boundary tokenizer = spaCy en_core_web_sm sentence split + clause split on
   #  coordinating/subordinating conjunctions and commas; spans capped at 8, longest-first)

2. SPAN SCORING (distributional, not point)
   for each c in C:
       e_c = EnergyHead(Encoder(H, R), c)   # scalar energy from a shared encoder + span-pooling head
       # Encoder: frozen backbone (Llama-3-8B-it, last hidden layer, d=4096) + 2-layer MLP
       # span-pooling head (hidden=256, GeLU, mean-pool over span token positions)
       # EnergyHead output: 1 scalar per span; ~1.1M trainable params on top of frozen backbone
   p = softmax(-e_c / tau)  with tau=0.7   # Boltzmann distribution over spans
   # EnergyHead trained with a listwise cross-entropy loss against the human focus span
   # (the explicit focus in the follow-up reply), plus a pairwise margin term lambda=0.3
   # that pushes the true span's energy below all distractors by delta=0.5.
   # Training: AdamW lr=1e-4, batch=16 dialogues, 3 epochs, early stop on dev hit rate.

3. CALIBRATION (held-out probe, not raw log-prob)
   Fit temperature T and a monotone isotonic map g on a held-out calibration split
   (10% of the 40,375-turn benchmark = 4,037 turns, never used for training) so that
   p_cal(c) = g(p(c)) matches empirical hit frequency per probability bin.
   # This is the specific calibration mechanism: the signal is calibrated for
   # *span-hit correctness*, not next-token likelihood, via a held-out probe.
   # Isotonic map: 20 equal-frequency bins, PAV (pool-adjacent-violators), monotone non-decreasing;
   # T fit first by NLL minimization on the calibration split, then g fit on T-scaled p.

3b. ASSUMPTION CHECK (calibration-vs-ambiguity diagnostic, run before trusting z)
   # (a) Distribution-shift check: compare calibration-split vs test-split reply-length
   #     and span-count histograms (KS test); report p_cal reliability per length bin.
   # (b) Under-confidence check: on a held-out 500-turn probe, apply temperature scaling
   #     T' in {0.5, 1.0, 2.0} to the energy head and re-measure H, M, and z-F1.
   #     If z-F1 degrades monotonically with T' while the true focus span is unchanged,
   #     H/M are reflecting estimator uncertainty, not reply ambiguity; report the
   #     failure rate of the entropy-ambiguity equivalence explicitly.
   # (c) Annotation-convention check: recompute z-F1 against an inter-annotator-agreement
   #     label (identifiable iff all annotators agree on a unique focus span), not only
   #     the majority label; report both.

4. AMBIGUITY CLOSURE RULE (explicit, closed-form)
   H(p_cal) = -sum_c p_cal(c) log p_cal(c)        # entropy of calibrated span distribution
   M(p_cal) = p_cal(1) - p_cal(2)                 # top-1 minus top-2 margin
   z = 1 (identifiable)  iff  H(p_cal) <= H_thr AND M(p_cal) >= M_thr
   # H_thr and M_thr chosen on the calibration split to maximize F1 of z against
   # the human-annotated identifiability label (whether the follow-up reply's
   # explicit focus is unique among spans); grid search over H_thr in [0.0, 2.0] step 0.05,
   # M_thr in [0.0, 1.0] step 0.05.

5. OUTPUT
   if z == 1:  S = {(span_1, p_cal(1))};  a = FRONTLOAD(span_1)
   else:       S = {c : p_cal(c) >= p_cal(1) - margin_keep};  a = PRESERVE_FULL_REPLY
   # margin_keep = 0.10 (calibrated probability units), fixed on the calibration split
   return S, z, a
```

**Why this design.** We chose a listwise energy distribution over spans rather than a point-prediction regressor or classifier head because the motivation's failure is precisely the inability to represent competing spans; a distribution makes ambiguity a first-class output, accepting the cost that we must enumerate candidate spans (mitigated by the fact that reply spans are contiguous and few). We chose a held-out isotonic calibration probe over raw softmax log-probabilities because LLM log-probs are known to be miscalibrated for task correctness (Kadavath et al.; Tian et al.), and the probe directly calibrates for span-hit correctness, accepting the cost of requiring a labeled calibration split. We chose a closed-form entropy-plus-margin closure rule over a learned abstention classifier because the rule is transparent and its thresholds are set on the calibration split to maximize identifiability F1, accepting the cost that the rule is fixed rather than jointly optimized. We chose to keep the full reply on non-identifiable turns rather than guess the top span because the benchmark's own controlled experiment shows that front-loading a *wrong* focus can degrade collaboration, accepting the cost of not reducing turns on ambiguous replies. A domain expert would not describe SV-FIC as a variant of standard point-prediction or retrieval: it computes a calibrated span-competition distribution and a closed-form identifiability flag, which neither a point estimator nor a nearest-neighbor span matcher produces.

**Why it measures what we claim.** The calibrated span probability `p_cal(c)` measures the probability that span c is the human's explicit focus because the isotonic map is fit on a held-out split where empirical hit frequency is the target; this assumption fails when the calibration split's focus distribution differs from the test distribution (e.g., domain shift in reply length), in which case `p_cal` reflects the calibration-split base rate rather than per-reply identifiability. The entropy `H(p_cal)` measures response-internal focus ambiguity because it is high exactly when multiple spans receive comparable calibrated probability; this assumption fails when the energy head is systematically under-confident on all spans (uniform but low-probability), in which case high entropy reflects model uncertainty rather than genuine span competition — and, because isotonic calibration is monotone and cannot change the relative spread among spans, this failure mode is not removed by step 3 and is instead measured directly in step 3b(b). The margin `M(p_cal)` measures the separation of the leading focus from competitors because it is the calibrated top-1/top-2 difference; this assumption fails when two spans are near-duplicates from overlap-deduplication, in which case a small margin reflects span-boundary noise rather than true ambiguity. The identifiability flag `z` measures whether the reply uniquely identifies a focus because it is the conjunction of low entropy and high margin against human-annotated identifiability labels; this assumption fails when annotators disagree on identifiability, in which case `z` reflects the majority annotation convention rather than an objective property of the reply — which is why step 3b(c) reports z-F1 against an inter-annotator-agreement label alongside the majority label.

## Contribution

(1) SV-FIC, a set-valued focus-identifiability model that replaces point prediction with a calibrated span-competition distribution and a closed-form entropy/margin closure rule producing candidate focus sets and an explicit non-identifiability flag. (2) A calibration-and-closure design principle: calibrating span probabilities on a held-out probe against human focus annotations, then closing with a transparent rule, separates genuine response-internal ambiguity from estimation error—a distinction point-prediction estimators cannot make. (3) An evaluation protocol on the 40,375-turn benchmark reporting top-1 hit rate, ambiguity-detection accuracy (F1 of the identifiability flag), and downstream turn reduction under the per-turn reception intervention for identifiable vs. non-identifiable replies.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | 40,375-turn User Attention Prediction benchmark | Real multi-turn focus annotations with mid-response focus cases |
| Dataset (secondary) | ToolDial (11,111 dialogues, avg 8.95 turns) | Tests whether identifiability flag transfers beyond one benchmark |
| Primary metric | Mid-response top-1 focus hit rate | Directly targets the predicted failure subset |
| Secondary metrics | Identifiability F1, precision/recall on identifiable subset, calibration ECE | Measures the closure rule and calibration claim |
| Baseline | Evaluated LLMs (point-prediction) | Tests whether distributional output is necessary |
| Baseline | User profiling / long-term memory agents | Tests whether context enrichment substitutes for span competition |
| Baseline | Raw softmax span scorer | Tests whether calibration drives the gain |
| Baseline | Point estimator + learned abstention head | Tests closed-form rule vs. learned selective prediction |
| Ablation-of-ours | SV-FIC without isotonic calibration | Isolates the calibration mechanism |
| Ablation-of-ours | SV-FIC with temperature-scaled energy head (T'∈{0.5,2.0}) | Tests entropy-ambiguity equivalence under under-confidence |
| Ablation-of-ours | SV-FIC scored against inter-annotator-agreement label | Tests whether z reflects annotation convention |

### Why this setup validates the claim

The central claim is that focus ambiguity in multi-turn replies is best handled by a calibrated span-competition distribution plus an identifiability flag, not by point prediction or richer context. The benchmark is the right substrate because it contains the exact failure regime the method targets: turns where the human's explicit focus falls before the end of the assistant reply, and where all evaluated LLMs score below 46% top-1 hit rate. The point-prediction LLM baseline tests the sub-claim that representing competing spans matters; the profiling/memory baseline tests the sub-claim that the problem is not merely missing context; the raw-softmax baseline tests whether calibration, not just a distribution, produces the gain. The learned-abstention baseline tests whether the closed-form entropy-plus-margin rule is a structural contribution rather than a stand-in for a generic selective-prediction head. The ablation removes only the isotonic probe, so any drop isolates calibration as the causal ingredient. Mid-response top-1 hit rate is the right primary metric because it is precisely where the predicted mechanism should concentrate its effect, making a uniform gain across all turns a diagnostic warning rather than a success. The secondary ToolDial evaluation tests whether the identifiability flag is a property of reply span-competition structure rather than an artifact of the 40,375-turn benchmark's annotation convention. The temperature-scaling and inter-annotator-agreement ablations directly test the load-bearing assumption that H and M separate genuine ambiguity from estimator uncertainty and annotation convention.

### Expected outcome and causal chain

**vs. Evaluated LLMs (point-prediction)** — On a mid-response turn where two clauses each plausibly match the user's earlier intent, the point-prediction baseline commits to one span and produces a single guess because its head has no representation of competing spans. Our method instead outputs a calibrated distribution over spans and, when entropy is high and margin is low, flags the turn as non-identifiable and preserves the full reply. We expect a noticeable top-1 hit-rate gap concentrated on mid-response turns, with near-parity on turns whose focus sits at the reply's end.

**vs. User profiling / long-term memory agents** — On a turn where the user's focus depends on which clause of the current reply they will attend to, the profiling baseline retrieves rich history but still scores spans with a point estimator, so it produces the same wrong commitment because context enrichment does not create span competition. Our method instead treats ambiguity as a first-class output and abstains when the calibrated distribution is flat. We expect the profiling baseline to show limited gains over plain LLMs on mid-response turns, while our method shows a clear gap on exactly those turns.

**vs. Raw softmax span scorer** — On a turn where the energy head is systematically under-confident, the raw-softmax baseline produces a flat distribution that looks ambiguous even when one span is genuinely correct, because its probabilities are not calibrated to hit frequency. Our method instead applies the held-out isotonic map so probabilities match empirical hit rates, and the entropy-plus-margin rule then separates genuine competition from model uncertainty. We expect our method to improve identifiability F1 and precision on the identifiable subset, with the largest gain where raw confidence is miscalibrated — and we expect the temperature-scaling ablation to show where this expectation fails, since isotonic calibration cannot change the relative spread among spans.

**vs. Point estimator + learned abstention head** — On a turn where the point estimator's confidence is low, the learned abstention head must learn a decision boundary from the same identifiability labels that threshold our rule. Our method instead uses a closed-form entropy-plus-margin rule whose thresholds are set on the calibration split. We expect the closed-form rule to yield a comparable or better precision-recall trade-off on the identifiable subset, isolating the structural contribution of the span-competition distribution rather than the specific decision rule.

### What would falsify this idea

If SV-FIC's gain over the point-prediction and raw-softmax baselines is uniform across all turns rather than concentrated on mid-response, high-entropy turns, or if removing isotonic calibration leaves performance unchanged, then the claimed mechanism—calibrated span competition and identifiability gating—is not what produces the effect and the central claim is wrong. Additionally, if the temperature-scaling ablation shows z-F1 degrading monotonically with T' while the true focus span is unchanged, or if z-F1 against the inter-annotator-agreement label is near chance, then H and M are reflecting estimator uncertainty or annotation convention rather than reply-level ambiguity, and the load-bearing assumption is false.

## References

1. What Matters Right Now? Unpacking Attention Misalignment in Multi-Turn Human-AI Interaction
