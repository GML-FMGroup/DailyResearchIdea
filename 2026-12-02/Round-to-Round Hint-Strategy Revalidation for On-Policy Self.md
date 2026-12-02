# Round-to-Round Hint-Strategy Revalidation for On-Policy Self-Evolution

## Motivation

On-policy self-distillation methods such as OPSE (Zero-Data On-Policy Self-Evolution) synthesize problem-hint pairs and distill the student on them, but each new round reinitializes the student on a drifted policy without any check that earlier-round hint strategies still induce the intended teacher-student divergence. This makes the self-evolution reward non-compositional across rounds: a hint that once certified a productive strategy can silently become vacuous or misleading after the student improves, and the method has no mechanism to detect this because it relies on majority-answer preservation rather than an external correctness oracle. The field's broader trajectory toward multi-round, self-generated curricula inherits the same structural gap — reward validity is asserted once per pair rather than maintained across the trajectory that consumes it.

## Key Insight

Hint-strategy validity is a policy-relative property, so the only way to make the self-evolution reward compositional is to re-certify each surviving pair against the current student before it contributes to the next round, turning one-shot pair curation into a maintained invariant along the policy trajectory.

## Method

**What it is.** We introduce RIVET (Round-to-Round Invariant Validation for Evolving Teachers), a wrapper around OPSE's round loop. Inputs: the current student policy π_t, the accumulated bank H of certified problem-hint pairs from rounds 1..t, and a verifier oracle V (an exact-answer checker for competition math). Outputs: a revalidated pair bank H_t' and a flag per pair recording whether its hint strategy still induces divergence; pairs that fail are re-synthesized before the next distillation round.

**Load-bearing assumption (stated explicitly).** RIVET assumes that a pair certified against π_t remains informative for the π_{t+1} update produced by distilling on that pair. This assumption can fail when the distillation update shifts the policy enough to invalidate the pair within a single round. To make the assumption testable, RIVET adds a post-update stability check (Phase 4) that re-measures divergence on π_{t+1} and drops pairs whose divergence falls below τ, so the invariant is maintained on the consuming policy rather than asserted on the producing one.

**How it works.**

```pseudocode
# Round t of RIVET (wraps OPSE)
Input: student π_t, pair bank H = {(x_i, h_i)}_{i=1..N}, oracle V, divergence threshold τ, replay budget K

Phase 1 — Replay certification (on producing policy π_t):
  for each (x_i, h_i) in H:
      sample K=8 student rollouts y ~ π_t(· | x_i)            # on-policy replay
      majority = argmax_y freq(y)                              # OPSE majority answer
      if V(majority) != correct:                                # oracle check
          mark pair stale; continue
      d_i = D_KL( π_teacher(·|x_i,h_i) || π_t(·|x_i) )          # hint-induced divergence
      if d_i < τ: mark pair stale
      else: mark pair certified; keep (x_i, h_i)

Phase 2 — Re-synthesis of stale pairs:
  for each stale (x_i, h_i):
      synthesize (x_i', h_i') ~ Synthesizer_θ(·) with GRPO reward
          r = d_i' · 1[V(majority(π_t(·|x_i'))) = correct] · 1[share_completed ↑]
      accept (x_i', h_i') only if Phase-1 replay passes on π_t

Phase 3 — Distillation (OPSE step):
  select certified pairs with lowest early-response divergence d_i^early
  update π_{t+1} ← on-policy self-distillation of π_t on selected pairs

Phase 4 — Post-update stability check (on consuming policy π_{t+1}):
  for each pair (x_i, h_i) that was selected in Phase 3:
      sample K=8 student rollouts y ~ π_{t+1}(· | x_i)
      majority = argmax_y freq(y)
      if V(majority) != correct: mark pair unstable; drop from H
      d_i^{t+1} = D_KL( π_teacher(·|x_i,h_i) || π_{t+1}(·|x_i) )
      if d_i^{t+1} < τ: mark pair unstable; drop from H
      else: keep (x_i, h_i) in H
  set H ← (certified pairs not selected in Phase 3) ∪ (pairs passing Phase 4) ∪ (accepted re-synthesized pairs)
  return π_{t+1}, H
```

Hyperparameters: replay budget K=8; divergence threshold τ set to the 25th percentile of round-1 certified divergences; re-synthesis uses the same GRPO reward as OPSE but is gated by Phase-1 replay. Phase 4 uses the same K=8 and τ.

**Why this design.** We chose replay-against-current-student over one-shot certification at synthesis time because hint validity is a function of the policy that will consume it, not of the policy that produced it — accepting the cost of K extra student rollouts per pair per round. We chose the verifier oracle V over OPSE's majority-answer-preservation heuristic because majority preservation is only a proxy for correctness and drifts as the student improves; the oracle gives a ground-truth gate, accepting the cost that RIVET is restricted to domains with checkable answers (competition math). We chose to re-synthesize stale pairs rather than discard them because discarding shrinks the bank across rounds and biases toward strategies the student already mastered; re-synthesis keeps the bank size constant, accepting the cost of extra synthesizer rollouts. We added Phase 4 because the load-bearing assumption — that a pair certified on π_t remains informative for π_{t+1} — is not guaranteed by Phase 1 alone; Phase 4 directly tests the assumption on the consuming policy and drops pairs that fail, at the cost of K additional rollouts per selected pair per round. A domain expert would not describe RIVET as a variant of OPSE: OPSE's contribution is the synthesizer reward and divergence-based selection, whereas RIVET's contribution is a cross-round invariant that OPSE's mechanism structurally cannot express, since OPSE never re-touches a pair after it enters the bank.

**Why it measures what we claim.** The replay divergence d_i = D_KL(π_teacher(·|x_i,h_i) || π_t(·|x_i)) measures hint-strategy validity because it assumes the teacher's conditional distribution given the hint is a stable target and that a nonzero KL under the current student certifies the hint still carries strategy information; this assumption fails when the student has already absorbed the strategy and the KL drops to noise, in which case d_i reflects residual sampling variance rather than strategy information. The oracle check V(majority) measures correctness preservation because it assumes the majority answer of K=8 rollouts is the student's modal behavior and that modal behavior is what distillation will reinforce; this assumption fails under high-temperature sampling or bimodal answer distributions, in which case the majority reflects a sampling artifact rather than the student's actual tendency. The stale-pair re-synthesis acceptance gate measures compositional validity because it assumes a pair that passes Phase-1 replay on π_t will remain informative for the π_{t+1} update; this assumption fails when the distillation update itself shifts the policy enough to invalidate the pair within a single round, in which case the gate certifies a pair for a policy that no longer exists. Phase 4 directly tests this last assumption by re-measuring d_i on π_{t+1} and dropping pairs whose divergence falls below τ, so the invariant is maintained on the consuming policy rather than asserted on the producing one.

## Contribution

['RIVET, a round-to-round replay-and-reverify wrapper for on-policy self-evolution that re-certifies accumulated problem-hint pairs against the current student using an exact-answer oracle and a divergence threshold, replacing one-shot pair curation with a maintained invariant.', 'A design principle for compositional self-distillation curricula: hint-strategy validity must be re-evaluated on the policy that will consume it, not on the policy that synthesized it, and stale pairs should be re-synthesized rather than discarded to preserve bank coverage.', 'An oracle-gated re-synthesis acceptance rule that couples the synthesizer reward to the replay certification, so that newly generated pairs are admitted only if they pass the same invariant as inherited pairs.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | Competition math benchmarks (4 sets) | Matches OPSE setting; exact-answer oracle available |
| Primary metric | Average accuracy after 3 rounds | Directly measures round-to-round retention gain |
| Baseline | OPSE (static pair bank) | Tests whether cross-round revalidation adds value |
| Baseline | OPSD | Tests on-policy self-distillation without synthesis |
| Baseline | GRPO on curated data | Tests against standard RL on fixed data |
| Baseline | Compute-matched OPSE (spends RIVET's extra replay budget on additional distillation steps) | Isolates revalidation mechanism from raw compute |
| Ablation-of-ours | RIVET without Phase-2 re-synthesis | Isolates revalidation vs bank-refresh contribution |
| Ablation-of-ours | RIVET without Phase-4 post-update stability check | Tests whether the load-bearing assumption holds without the consuming-policy check |

### Why this setup validates the claim

The central claim is that OPSE's bank of problem-hint pairs silently decays across rounds as the student absorbs strategies, and that revalidating and re-synthesizing pairs against the *current* student recovers accuracy that OPSE leaves on the table. Competition math with an exact-answer oracle is the right testbed because it is the only setting where the ground-truth gate V is available, so a failure of our method cannot be blamed on a noisy verifier. The primary metric — average accuracy after three rounds — is the right detector because OPSE's own reported gains are precisely round-over-round accuracy deltas, so any deviation from that trajectory is directly interpretable. OPSE tests the core sub-claim (does cross-round revalidation beat a static bank?); OPSD tests whether the synthesis-plus-selection machinery is doing work at all beyond plain on-policy distillation; GRPO on curated data tests whether RIVET's gains are just RL-flavored noise. The compute-matched OPSE baseline spends RIVET's extra replay budget on additional distillation steps, so any advantage of RIVET over it isolates the revalidation mechanism from raw compute. The ablation dropping Phase-2 re-synthesis while keeping Phase-1 replay is the decisive control for the re-synthesis contribution: if accuracy gains survive without re-synthesis, then revalidation alone explains them and the re-synthesis mechanism is unmotivated. The ablation dropping Phase-4 post-update stability check tests the load-bearing assumption directly: if RIVET without Phase-4 matches full RIVET, then the within-round stability check is unnecessary and the invariant is maintained by Phase-1 alone. Together these form a falsifiable design: the predicted effect is a *diverging* accuracy trajectory between RIVET and OPSE that widens with round number, not a uniform offset.

### Expected outcome and causal chain

**vs. OPSE (static pair bank)** — On a case where the student has already internalized a hint strategy by round 2, OPSE keeps that pair in the bank and distills on it, so the KL divergence collapses toward sampling noise and the update reinforces nothing new. Our method marks the pair stale in Phase 1 (d_i below the round-1 25th-percentile threshold), re-synthesizes a hint around a strategy the student overlooks, and gates acceptance on replay, so the bank stays informative. We expect a small round-1 gap that widens by round 3, with the gap concentrated on the harder benchmarks where strategy absorption is fastest.

**vs. OPSD** — On a case where the synthesized problem-hint pair is well-formed but the hint's privileged information does not actually shift the student's modal answer, OPSD still distills on it because it has no ground-truth check, so training spends gradient on a pair that teaches nothing. Our method's oracle gate V(majority) rejects such a pair at Phase 1 and forces re-synthesis before it can enter the selected set. We expect RIVET to show a modest but consistent lead over OPSD across all four benchmarks, with the largest separation on the subset where OPSD's reported gain is smallest.

**vs. GRPO on curated data** — On a case where the curated dataset has saturated — the model already solves most items — GRPO's reward signal is near-constant and the policy barely moves, which is exactly why OPSE's paper reports only ~0.3-point gains for it. Our method sidesteps saturation by synthesizing problems around overlooked strategies and only accepting pairs whose divergence is nonzero under the current student, so the training signal stays live across rounds. We expect GRPO to plateau after round 1 while RIVET continues to climb through round 3, producing a visible trajectory divergence rather than a level difference.

**vs. Compute-matched OPSE** — On a case where OPSE is given the same total number of student rollouts as RIVET (by spending the extra budget on additional distillation steps on the static bank), the compute-matched OPSE still cannot detect or replace stale pairs because it lacks the revalidation mechanism. We expect RIVET to outperform compute-matched OPSE by a margin that grows with round number, confirming that the gain is due to revalidation rather than raw compute.

**vs. RIVET without Phase-2 re-synthesis (ablation)** — On a case where a hint strategy has been fully absorbed, Phase-1 replay correctly marks the pair stale, but without re-synthesis the bank simply shrinks, so later rounds distill on fewer pairs and the effective learning rate drops. This ablation isolates the re-synthesis contribution: if RIVET's advantage over OPSE survives with re-synthesis removed, the gain is attributable to revalidation alone; if it vanishes, re-synthesis is the load-bearing mechanism. We expect the ablation to land between OPSE and full RIVET, closer to OPSE by round 3 as bank shrinkage compounds.

**vs. RIVET without Phase-4 post-update stability check (ablation)** — On a case where the distillation update shifts the policy enough to invalidate a pair within a single round, the pair passes Phase-1 on π_t but its divergence collapses on π_{t+1}. Without Phase 4, the pair remains in the bank for round t+1 and is distilled on again, wasting gradient. This ablation tests the load-bearing assumption: if full RIVET outperforms the no-Phase-4 variant by a margin that grows with round number, then the within-round stability check is necessary and the invariant must be maintained on the consuming policy. We expect the no-Phase-4 variant to show a one-round lag artifact — a smaller and delayed divergence from OPSE — while full RIVET shows a sustained advantage.

### What would falsify this idea

If RIVET's accuracy advantage over OPSE is uniform across rounds and benchmarks — i.e., a constant offset present already at round 1 and not growing with round number — then the cross-round revalidation mechanism is not doing what we claim, and the gain is attributable to some round-1 artifact rather than to reversing bank decay. Equivalently, if the re-synthesis ablation matches full RIVET, the central claim that stale-pair re-synthesis is the load-bearing mechanism is wrong; and if the no-Phase-4 ablation matches full RIVET, the load-bearing assumption that pairs certified on π_t remain informative for π_{t+1} is not violated in practice and the post-update check is unnecessary.

## References

1. Zero-Data On-Policy Self-Evolution of Large Language Models
