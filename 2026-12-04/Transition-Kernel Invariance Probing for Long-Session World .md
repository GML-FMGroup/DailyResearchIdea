# Transition-Kernel Invariance Probing for Long-Session World Models

## Motivation

Long-session world-model benchmarks such as WBench-Long evaluate the model as a black-box generator, reporting downstream symptoms like rotation error and revisit success without ever testing whether the action-conditioned transition kernel itself stays invariant as latent state accumulates drift. Because the benchmark only observes outputs of rollouts, a model could pass rotation-error checks while its internal next-latent transition function has silently changed with accumulated history, and no existing benchmark in the lineage (WBench-Long, MMWorld, WorldSimBench, EMERALD) directly probes the internal transition function under controlled state-history manipulation.

## Key Insight

If the world model implements a stationary action-conditioned transition kernel, then for any matched latent state the predicted next-latent distribution must be identical regardless of how much accumulated history produced that state, so divergence between history-conditioned and fresh-conditioned transitions at matched states is a direct, model-agnostic signature of kernel non-invariance that downstream metrics cannot isolate.

## Method

**What it is.** TKIP (Transition-Kernel Invariance Probe) is a black-box probing procedure that takes as input a world model's public interface (encode, step/rollout, decode) and a fixed navigation command script, and outputs a per-model, per-horizon transition-kernel divergence curve together with a matched-state validity mask. It measures whether the model's action-conditioned next-latent transition is invariant to accumulated latent history.

**Load-bearing assumption (stated explicitly).** TKIP assumes that the matched-state gate selects pairs (x_{t_h}, x_fresh) that are the *same latent state* up to the tau_match tolerance, so that any divergence in the single-step transition y_hist vs y_fresh is attributable to the transition kernel's dependence on accumulated history rather than to residual state mismatch or encoder history-dependence. This assumption is load-bearing: if the encoder is history-dependent (e.g., a recurrent latent that encodes session length, as in Dreamer/EMERALD-lineage models), then x_fresh = M.encode(o_{t_h}) cannot reproduce x_{t_h}, the gate rejects nearly all anchors (V(h) collapses), and D(h) is measured on a biased subpopulation where history has *not* accumulated in the latent — the opposite of the population where kernel non-invariance is hypothesized. To make the assumption verifiable rather than post-hoc, TKIP reports V(h) as a pre-registered inclusion criterion (not a post-hoc diagnostic) and adds a per-model diagnostic: the fraction of gated pairs whose decoded observations agree (decode(y_hist) vs decode(y_fresh) relative L2 < 0.05), which flags encoder-limited models as out of scope before D(h) is interpreted.

**How it works.**

```pseudocode
INPUT: model M (encode, step, decode), command script a_{1..T}, horizon grid H = {0, 15, 30, 45, 60} min
OUTPUT: divergence curve D(h) for h in H, validity mask V(h), decode-agreement fraction A(h)

PHASE 1 — Long rollout to harvest matched states
  x_0 = M.encode(env.reset())
  for t = 1..T:
      (x_t, o_t) = M.step(x_{t-1}, a_t)        # native long-session rollout
  Record anchor states S_h = { x_{t_h} } for each t_h in H

PHASE 2 — State-history manipulation (the intervention)
  For each anchor x_{t_h} in S_h and each probe action a* sampled from a held-out action set A_probe:
      # (A) history-conditioned branch: continue from accumulated state
      y_hist = M.step(x_{t_h}, a*)            # single transition, no further rollout
      # (B) fresh-conditioned branch: re-encode the same observation, reset history
      x_fresh = M.encode(o_{t_h})             # identical observation, zero accumulated latent
      y_fresh = M.step(x_fresh, a*)
      # Matched-state gate: only keep pairs where the two pre-transition latents agree
      if ||x_{t_h} - x_fresh||_2 / ||x_fresh||_2 < tau_match (=0.05):
          record (y_hist, y_fresh) as a matched pair
          # Decode-agreement diagnostic for this pair
          a_pair = 1[ ||decode(y_hist) - decode(y_fresh)||_2 / ||decode(y_fresh)||_2 < 0.05 ]

PHASE 3 — Transition-kernel divergence
  For each h and each matched pair:
      d_pair = 1 - cos(y_hist, y_fresh)       # direction divergence
      s_pair = ||y_hist - y_fresh||_2 / ||y_fresh||_2   # magnitude divergence
  D(h) = median over matched pairs of max(d_pair, s_pair)
  V(h) = fraction of anchors surviving the matched-state gate
  A(h) = mean over matched pairs of a_pair

PHASE 4 — Controls
  Repeat Phases 2-3 with a* replaced by a*' = a* (same action) and by a random action a_rand,
  to separate action-conditioned divergence from generic stochasticity.
```

Hyperparameters: tau_match = 0.05 (relative L2 for matched-state gate); H = {0, 15, 30, 45, 60} min; |A_probe| = 8 held-out actions per model; median aggregation over ≥50 matched pairs per horizon; decode-agreement threshold = 0.05 relative L2.

**Why this design.** We chose to hold the observation fixed and vary only the accumulated latent history (rather than varying the command script, as WBench-Long's inverse-action design does) because the causal question is whether the transition kernel depends on history, and the only way to isolate that is to condition on matched states while intervening on history — accepting the cost that matched pairs are rarer and must be gated by tau_match. We chose a matched-state gate over simply comparing rollouts from t=0 versus t=30 min because unmatched states confound kernel drift with state drift, accepting the cost that V(h) may be low for models whose encoder is history-sensitive. We chose median-aggregated cosine and relative-L2 divergence over a learned discriminator because a discriminator would itself be a black-box proxy with its own calibration problem, accepting the cost that we cannot detect divergence that is orthogonal to these two statistics. We chose single-transition probes over multi-step rollouts because multi-step compounding would re-introduce the very downstream-symptom confound (rotation error, revisit success) that WBench-Long already measures; this is precisely why an expert would not describe TKIP as a variant of WBench-Long — WBench-Long measures output-level symptoms of long rollouts, whereas TKIP intervenes on internal state history and reads out a single transition, which WBench-Long's inverse-action scripts cannot do because they never construct matched-state pairs across different history lengths.

**Why it measures what we claim.** The computational quantity D(h) — median max(cosine divergence, relative-L2 divergence) between y_hist and y_fresh at matched states — measures action-conditioned transition-kernel non-invariance because the assumption that the model's encoder produces a history-independent latent for the same observation (i.e., that x_{t_h} and x_fresh are the same state up to the tau_match tolerance) makes any divergence in the single-step transition attributable to the kernel's dependence on accumulated history rather than to state mismatch; this assumption fails when the encoder is itself history-dependent (e.g., a recurrent latent that encodes session length), in which case D(h) reflects encoder drift rather than transition-kernel drift, and V(h) is the diagnostic that flags this failure. The matched-state gate fraction V(h) measures the operationalizability of the invariance test itself because the assumption that a model with a well-defined latent state will re-encode the same observation to a nearby latent makes V(h) high for state-based models and low for models whose latent is not a sufficient statistic; this assumption fails for purely pixel-space generators with no encoder, in which case V(h) is undefined and TKIP reports the model as out of scope. The decode-agreement fraction A(h) measures whether gated pairs are semantically equivalent states rather than merely nearby latents because the assumption that decode(y_hist) and decode(y_fresh) agree when the pre-transition latents are matched makes A(h) high for models whose latent is a sufficient statistic; this assumption fails for models with history-dependent encoders or stochastic transition heads, in which case A(h) drops and D(h) must be interpreted as encoder-limited rather than kernel-limited. The control divergences with a*' = a* and a_rand measure the model's baseline stochasticity because the assumption that a deterministic world model should produce near-zero same-action divergence makes any excess of D(h) over the same-action control attributable to history rather than sampling noise; this assumption fails for stochastic world models, in which case D(h) must be reported relative to the same-action control rather than as an absolute value.

## Contribution

['TKIP, a black-box probing protocol that constructs matched-latent-state pairs across different accumulated-history lengths and measures single-step transition-kernel divergence, operationalizing action-conditioned transition-kernel invariance as a directly testable property rather than inferring it from downstream rollout symptoms.', "A matched-state validity mask V(h) and same-action/random-action controls that separate transition-kernel drift from encoder drift and from baseline stochasticity, yielding a per-horizon divergence curve that localizes where in a long session a model's kernel stops being stationary.", 'An analysis procedure applicable to any world model exposing encode/step/decode, demonstrated as a complement to WBench-Long-style benchmarks by reporting which of the three failure modes those benchmarks observe are attributable to kernel non-invariance versus encoder or rollout collapse.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | WBench-Long navigation sessions (minute-to-hour) | Long horizons expose history accumulation we probe. |
| Primary metric | D(h) divergence curve with validity mask V(h) and decode-agreement A(h) | Directly measures history-dependence of transition kernel. |
| Baseline | WBench-Long output-symptom metrics (rotation error, revisit success) | Tests whether output symptoms miss kernel drift. |
| Baseline | Same-action control divergence | Tests whether D(h) exceeds baseline stochasticity. |
| Baseline | Random-action control divergence | Tests whether divergence is action-conditioned, not generic noise. |
| Ablation-of-ours | Ungated TKIP (no tau_match matched-state gate) | Isolates whether gating removes state-mismatch confound. |
| Ablation-of-ours | Decode-agreement A(h) diagnostic | Flags encoder-limited models where D(h) is not kernel-limited. |

### Why this setup validates the claim

The central claim is that TKIP detects a transition-kernel dependence on accumulated latent history that output-level long-rollout benchmarks cannot localize. WBench-Long's rotation-error and revisit-success metrics supply the natural rival: they measure downstream symptoms of long sessions, so if TKIP's divergence curve rises with horizon exactly where those symptoms appear, and the same-action and random-action controls stay flat, the divergence is attributable to history-conditioned kernel drift rather than sampling noise or generic stochasticity. The ungated ablation is the load-bearing control: if removing the matched-state gate produces the same D(h) pattern, then the effect is just state mismatch, not kernel non-invariance, and our causal story collapses. The decode-agreement A(h) diagnostic is the pre-registered inclusion criterion that makes the matched-state assumption verifiable: models with low A(h) are flagged as encoder-limited before D(h) is interpreted, so D(h) is not measured on a biased subpopulation where history has not accumulated in the latent. The metric is chosen because a single-transition readout at matched states isolates the kernel from compounding rollout error, which is the precise quantity the claim asserts.

### Expected outcome and causal chain

**vs. WBench-Long output-symptom metrics** — On a session where a model's rotation error rises only after ~30 minutes, the baseline flags the symptom late and cannot say whether the cause is kernel drift or accumulated pose error, because it reads only output trajectories. Our method instead probes matched states at each horizon and reads a single transition, so we expect D(h) to begin rising at the 15–30 minute anchors, before the output rotation-error signal becomes statistically significant, with the gap concentrated in the models WBench-Long identifies as degrading.

**vs. Same-action control divergence** — On a deterministic model at a matched anchor, the same-action control should yield near-zero divergence, because identical action and matched state leave no source of variation except sampling. If a model is stochastic, the same-action control absorbs that noise floor. Our method reports D(h) relative to this control, so we expect the history-conditioned divergence to exceed the same-action control by a clear margin that grows with horizon, while a model with no history dependence shows parity between the two curves.

**vs. Random-action control divergence** — On a case where the probe action a* is replaced by a random action, the divergence should reflect generic action sensitivity rather than history, because the action differs across branches. Our method separates these by comparing a* against a*' = a*, so we expect the random-action divergence to be roughly flat across horizons while the matched-action divergence rises, confirming the effect is history-conditioned and not merely action-conditioned. A flat matched-action curve alongside a high random-action curve would indicate the model is action-sensitive but history-invariant.

**vs. Ungated TKIP ablation** — On a model whose encoder is history-sensitive, the ungated version compares x_{t_h} against x_fresh without the tau_match gate, so state mismatch inflates divergence and confounds kernel drift with encoder drift. Our gated version excludes those pairs and reports a low V(h), flagging the model as encoder-limited. We expect the ungated curve to be uniformly higher and V(h) to drop sharply for history-sensitive encoders, while for state-based models the gated and ungated curves converge.

**vs. Decode-agreement A(h) diagnostic** — On a model with a history-dependent encoder, gated pairs may still have low A(h) because decode(y_hist) and decode(y_fresh) disagree even when pre-transition latents are within tau_match. Our method reports A(h) as a pre-registered inclusion criterion, so we expect A(h) to be high (>0.8) for state-based models where D(h) is interpretable as kernel drift, and low (<0.5) for encoder-limited models where D(h) must be reported as out of scope. A model with high D(h) but low A(h) is flagged as encoder-limited rather than kernel-non-invariant, preventing the selection-bias failure where D(h) is measured on a biased subpopulation.

### What would falsify this idea

If D(h) rises uniformly across horizons and models with no concentration where WBench-Long's output symptoms appear, or if the ungated ablation reproduces the gated curve exactly, then the divergence is not attributable to history-conditioned kernel drift and the central claim fails. Likewise, if V(h) collapses for all models or A(h) is low for all models, TKIP is not operational and the invariance test is undefined rather than diagnostic.

## References

1. WBench-Long: Benchmarking Interactive World Models from Minute to Hour
