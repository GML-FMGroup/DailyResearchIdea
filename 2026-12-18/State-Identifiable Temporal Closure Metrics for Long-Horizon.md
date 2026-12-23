# State-Identifiable Temporal Closure Metrics for Long-Horizon World Generation

## Motivation

WorldAtlas's long-horizon revisitation tests report memory scores and spatiotemporal-consistency metrics, but they never establish that the latent world state inferred before a loop and after the loop are mutually consistent or recoverable from the evaluated video alone, so a model that silently resamples a new world on revisit can score as well as one that preserves it. The root cause is structural: existing benchmark outputs are scalar similarity or preference scores over video segments, and no benchmark defines a state variable, an observation map, or an identifiability condition that would make pre/post-revisit agreement a property of the state rather than of the metric. Video-Bench's MLLM-scored human-alignment dimensions and Goku's VBench-style aggregate score inherit the same gap because neither constructs a state-inference model across a revisit boundary.

## Key Insight

Temporal closure under revisitation is a property of the equivalence class of latent states consistent with the observed video, so it can be measured without ground-truth world state only by reporting both the closure residual of the inferred state pair and the margin by which that pair is identifiable from the two observation sets, an invariant that scalar similarity metrics cannot express.

## Method

## TCT-ID (Temporal Closure and State-Identifiability Diagnostics)

**(A) What it is.** TCT-ID is a diagnostic layer applied to WorldAtlas long-horizon revisitation instances. Its inputs are a pre-revisit video segment $V_{\text{pre}}$, a post-revisit segment $V_{\text{post}}$, the specification's control trace, and an evaluator-side reference segment $V_{\text{ref}}$; its outputs are a closure error $e_{\text{close}}$, a state-identifiability margin $m_{\text{id}}$, and a joint closure-identifiability score $S_{\text{TCT}}$ reported alongside the existing WorldAtlas memory score.

**Load-bearing assumption (stated explicitly).** TCT-ID assumes that the learned transition model $T_\psi$, trained on WorldAtlas next-state pairs, is a sufficient and control-faithful summary of world evolution, so that a small bidirectional residual $\|T_\psi(z_{\text{post}}, c) - z_{\text{pre}}\|^2$ is evidence of state persistence rather than an artifact of $T_\psi$'s own dynamics. Because the residual is computed entirely inside the learned latent space of $g_\phi$/$T_\psi$, it is a self-consistency check of our own models unless $T_\psi$ is validated. TCT-ID therefore (i) reports $T_\psi$'s own residual on ground-truth-consistent pairs and rejects any instance where that residual exceeds the measured closure gap, and (ii) builds its null from held-out permuted/ablation control traces rather than from $V_{\text{ref}}$-vs-itself, so normalization does not depend on $T_\psi$'s fixed-point behavior.

**(B) How it works.**

```pseudocode
INPUT: V_pre, V_post, V_ref, control_trace, revisitation_prompt
HYPERPARAMS: K=8 (state samples), n_obs=16 (frames per segment),
             tau_close=0.15, tau_id=0.05, d_state=64, n_boot=50,
             n_perm=20 (permuted control traces), n_perturb=64 (synthetic state perturbations),
             eps=1e-6

1. STATE ENCODER  (frozen, pretrained video encoder + learned d_state head)
   # encoder: frozen video backbone (same backbone family as the WorldAtlas
   # evaluator), 16 uniformly-spaced frames per segment, mean-pooled tokens
   # -> 2-layer MLP head (hidden=256, GeLU) -> d_state=64 vector
   z_pre  = Encode(V_pre,  n_obs)      # d_state-vector
   z_post = Encode(V_post, n_obs)      # d_state-vector
   z_ref  = Encode(V_ref,  n_obs)      # d_state-vector (evaluator reference)

2. STATE-IDENTIFIABILITY PROBE  (shared observation model g_phi)
   # g_phi: state z, control c -> predicted observation embedding
   # g_phi: 2-layer MLP (hidden=256, GeLU), input [z ; c_embed], output obs_embed
   # Fit phi on WorldAtlas train split by minimizing ||g_phi(z, c) - obs||^2
   # over (z, c, obs) triples from 44-model outputs (Adam, lr=1e-4, 20 epochs,
   # batch=256, 1 GPU-day).
   # For each segment, compute the posterior over states consistent with
   # the segment's observations under g_phi:
   for s in 1..K:
       z_pre^(s)  ~ q(. | V_pre,  g_phi)   # amortized Gaussian posterior
       z_post^(s) ~ q(. | V_post, g_phi)
   # Identifiability margin: how sharply the observation set pins z.
   # m_id = min_s [ log p(V | z^(s)) ] - log p(V | z_hat)
   #   where z_hat = argmax_z log p(V | z)  (MAP under g_phi)
   m_id_pre  = gap between MAP and K-th posterior sample likelihood
   m_id_post = same on V_post
   m_id      = 0.5 * (m_id_pre + m_id_post)
   # Calibration check of q(z|V) against synthetic state perturbations:
   # draw n_perturb=64 perturbations z_hat + delta (||delta|| = 0.1, 0.5, 1.0),
   # render/retrieve the corresponding observation under g_phi, and report
   # the empirical coverage of the 90% posterior interval and the mean
   # posterior-variance-to-perturbation-variance ratio; instances whose
   # calibration error exceeds 0.2 are flagged and reported separately.

3. TEMPORAL CLOSURE RESIDUAL
   # Closure: the state inferred pre-revisit must be reachable from the
   # state inferred post-revisit under the control trace (and vice versa).
   # Use the learned transition model T_psi(z, c) -> z' (trained on
   # WorldAtlas next-state pairs, same protocol as the benchmark;
   # 2-layer MLP, hidden=256, GeLU, Adam lr=1e-4, 20 epochs).
   e_forward  = mean_s || T_psi(z_post^(s), control_trace) - z_pre^(s) ||^2
   e_backward = mean_s || T_psi(z_pre^(s),  control_trace) - z_post^(s) ||^2
   e_close    = 0.5 * (e_forward + e_backward)
   # Faithfulness gate: T_psi's residual on ground-truth-consistent pairs
   # (WorldAtlas train pairs with recorded controls) is computed once;
   # any instance where e_close < e_close_gt is marked as transition-model
   # artifact and excluded from ranking (reported in a separate row).

4. REFERENCE-CALIBRATED NORMALIZATION
   # Null built from held-out permuted/ablation control traces, not from
   # V_ref-vs-itself, so the null does not depend on T_psi's fixed point.
   for j in 1..n_perm:
       c_perm^(j) = permute(control_trace)   # shuffle control order / drop controls
       e_close_perm^(j) = ClosureResidual(V_pre, V_post, c_perm^(j))
   e_close_null = median_j e_close_perm^(j)
   e_close_norm = e_close / max(e_close_null, eps)
   # V_ref is retained only as a sanity anchor: e_close_ref = ClosureResidual(V_ref, V_ref, control_trace)
   # is reported for transparency but is NOT used as the denominator.

5. JOINT SCORE
   S_TCT = sigmoid( (tau_close - e_close_norm) / tau_close )
           * sigmoid( (m_id - tau_id) / tau_id )
   # Report e_close_norm, m_id, S_TCT separately; never collapse to one number
   # in the primary table.

6. BOOTSTRAP UNCERTAINTY
   repeat steps 2-3 over n_boot=50 frame resamples (stratified by segment);
   report 95% CI for e_close_norm and m_id.

OUTPUT: (e_close_norm, m_id, S_TCT, CIs, calibration_error, faithfulness_flag)
```

**(C) Why this design.** We chose an explicit generative observation model $g_\phi$ with an amortized posterior over a fixed $d_{\text{state}}$-dimensional state over a direct perceptual similarity between $V_{\text{pre}}$ and $V_{\text{post}}$ because pixel or embedding similarity cannot separate "the world changed" from "the observation changed while the world stayed the same," accepting the cost that $g_\phi$ must be trained on WorldAtlas's own model outputs and may inherit their biases. We chose a bidirectional transition residual (forward and backward through $T_\psi$) over a one-directional pre-to-post comparison because revisitation is a loop, not a sequence, and a one-directional residual rewards models that collapse to a fixed point, accepting the cost of doubling transition-model calls. We chose to report the identifiability margin $m_{\text{id}}$ as a separate quantity rather than folding it into a single score because a low closure error on an unidentifiable state is not evidence of persistence, accepting the cost that the benchmark now reports a vector rather than a scalar and is harder to rank. We chose a permuted-control null over a $V_{\text{ref}}$-vs-itself null because the latter is a function of $T_\psi$'s fixed-point behavior rather than of the reference world, accepting the cost of $n_{\text{perm}}=20$ extra transition-model calls per instance. A domain expert would not describe this as a variant of Video-Bench's MLLM scoring or Goku's VBench evaluation: those methods score the video surface against learned or human preferences, whereas TCT-ID constructs a state-inference model and measures a property of the state equivalence class that no surface metric computes.

**(D) Why it measures what we claim.** The closure residual $e_{\text{close}}$ measures temporal closure of world state because it assumes that the transition model $T_\psi$ trained under WorldAtlas's next-state protocol is a sufficient summary of how the world evolves under the recorded control trace; this assumption fails when the control trace is incomplete or when the model's native interface records unsupported controls as no-ops, in which case $e_{\text{close}}$ reflects control-recording gaps rather than state drift — which is why the faithfulness gate compares $e_{\text{close}}$ against $T_\psi$'s residual on ground-truth-consistent pairs and the null is built from permuted controls. The identifiability margin $m_{\text{id}}$ measures state identifiability from video alone because it assumes that the amortized posterior $q(z \mid V)$ under $g_\phi$ is calibrated to the true observation likelihood; this assumption fails when $g_\phi$ is under-trained on out-of-distribution model outputs, in which case $m_{\text{id}}$ reflects encoder sharpness rather than genuine state recoverability — which is why the calibration check against synthetic state perturbations reports empirical coverage and flags instances with calibration error above 0.2. The reference-calibrated normalization $e_{\text{close,norm}}$ measures closure relative to a control-permuted null because it assumes the permuted trace removes the world's actual dynamics while preserving the observation distribution; this assumption fails when the control trace is short or nearly constant, in which case the null is close to the true trace and normalization inflates apparent closure for all models equally, so the raw $e_{\text{close}}$ must be read alongside it. The joint score $S_{\text{TCT}}$ measures persistent-world quality because it assumes closure and identifiability are both necessary for persistence; this assumption fails when a model produces a trivially identifiable but static world, in which case $S_{\text{TCT}}$ reflects stagnation rather than persistence and the separate components expose it.

## Contribution

(1) TCT-ID, a state-identifiability and temporal-closure diagnostic layer for WorldAtlas long-horizon revisitation instances that outputs a bidirectional closure residual, an identifiability margin, and a joint score with bootstrap intervals, none of which existing video-generation benchmarks report. (2) A design principle: closure under revisitation must be reported jointly with an identifiability margin, because closure error alone is uninterpretable when the inferred state is not recoverable from the observed video. (3) An open diagnostic protocol and reference-calibration procedure that can be applied to any benchmark with pre/post-revisit segments without additional revisitation instances.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | WorldAtlas revisitation split (stratified subset: 960 duration-specific memory inputs, 200 instances) | Long-horizon memory instances with reference videos |
| Primary metric | S_TCT with e_close_norm and m_id | Separates closure from identifiability; catches stagnation |
| Baseline | WorldAtlas memory score | Existing scalar benchmark; no state model |
| Baseline | Direct embedding similarity | Surface comparison; conflates state and observation |
| Baseline | One-directional transition residual | Sequence not loop; rewards fixed-point collapse |
| Ablation-of-ours | TCT-ID without identifiability margin | Tests whether m_id is needed, not decorative |
| Ablation-of-ours | TCT-ID with V_ref-vs-itself null (original normalization) | Tests whether permuted-control null changes rankings |
| Calibration check | Posterior coverage on n_perturb=64 synthetic state perturbations | Grounds m_id empirically rather than assuming it |
| Faithfulness check | T_psi residual on ground-truth-consistent pairs | Flags transition-model artifacts before ranking |

### Why this setup validates the claim

The design is a falsifiable test because each baseline isolates one sub-claim. WorldAtlas's existing memory score tests whether the proposed diagnostics add anything beyond the benchmark's current scalar; direct embedding similarity tests whether an explicit state-inference model is needed at all, since it represents the "compare the video surface" alternative; the one-directional residual tests the loop-versus-sequence claim, since it should specifically reward models that return to a fixed point. The ablation removes the identifiability margin, so if scores and rankings barely change without it, the claim that low closure on an unidentifiable state is not evidence of persistence is unsupported. The second ablation swaps the permuted-control null for the original V_ref-vs-itself null, so if rankings are unchanged the normalization choice is not load-bearing and the simpler null suffices. The calibration check reports empirical coverage of the 90% posterior interval and the posterior-variance-to-perturbation-variance ratio on 64 synthetic perturbations per instance, so if coverage is far from nominal the m_id values are encoder sharpness rather than state recoverability and must be read with the calibration error. The faithfulness check reports T_psi's residual on ground-truth-consistent pairs and flags instances where e_close falls below it, so a contractive or near-constant T_psi is detected rather than silently driving residuals to zero. S_TCT is the right primary metric because it is the only quantity that jointly requires closure and identifiability, while e_close_norm and m_id remain separately readable; a scalar surface metric cannot distinguish a persistent world from a static, trivially identifiable one, which is exactly the failure the claim predicts.

### Expected outcome and causal chain

**vs. WorldAtlas memory score** — On a revisitation instance where a model returns to a visually similar but internally inconsistent world, the WorldAtlas memory score is dominated by surface similarity and rates the output as remembered because its mechanism never infers a latent state. Our method instead infers pre- and post-revisit states under the shared observation model and checks bidirectional reachability through the transition model, so the inconsistent world yields high e_close_norm and a low S_TCT. We expect a clear rank disagreement concentrated on revisitation instances with large viewpoint or action changes, with near-parity on short, static instances.

**vs. Direct embedding similarity** — On a case where the camera moves and lighting shifts but the world state is unchanged, embedding similarity between V_pre and V_post drops sharply and the baseline flags a memory failure because it compares observations rather than states. Our method instead marginalizes over states consistent with the observations under g_phi and measures closure in state space, so observation changes that leave the state intact produce low e_close_norm. We expect the baseline to show false alarms on camera- and lighting-shift subsets where TCT-ID stays near the reference-calibrated null, with agreement on genuinely drifted worlds.

**vs. One-directional transition residual** — On a case where a model collapses to a fixed point and replays the same state regardless of the control trace, the one-directional residual is small because pre-to-post reachability is trivially satisfied, so the baseline rewards stagnation. Our method instead computes the backward residual from pre to post as well, which exposes that the fixed point is not reachable under the recorded controls, and the separate m_id exposes the degenerate state. We expect the baseline to rank collapsed models highly while S_TCT demotes them, with the gap largest on long-horizon revisitation instances with substantial control traces.

**Calibration and faithfulness checks** — We expect the posterior coverage on synthetic perturbations to fall within 0.85–0.95 of the nominal 90% interval on in-distribution instances and to degrade on out-of-distribution model outputs, with the calibration error reported per instance; instances with calibration error above 0.2 are flagged. We expect T_psi's residual on ground-truth-consistent pairs to be small relative to e_close on genuinely drifted worlds, and we expect the faithfulness gate to flag a non-trivial fraction of instances where the transition model is contractive, in which case those instances are excluded from ranking and reported separately rather than silently scored.

### What would falsify this idea

If TCT-ID's advantage over the baselines is uniform across all revisitation subsets rather than concentrated on the predicted failure modes (large viewpoint/action changes, fixed-point collapse, observation-only shifts), or if removing m_id leaves rankings essentially unchanged, then the central claim that closure and identifiability are separately necessary for persistence is wrong. If the calibration check shows posterior coverage far from nominal or the faithfulness gate flags most instances, then m_id and e_close reflect encoder sharpness and transition-model artifacts rather than state recoverability and persistence.

## References

1. WorldAtlas: A Unified Large-Scale Benchmark for World Generation toward World Intelligence
