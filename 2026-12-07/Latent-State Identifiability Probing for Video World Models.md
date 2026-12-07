# Latent-State Identifiability Probing for Video World Models

## Motivation

Video world-model evaluations currently certify internal world modeling from output-level behavioral probes alone: PokéWorld's PokéLogic checks whether a model recalls the starting partner Pokémon and triggers history-consistent story events, and VideoPhy checks whether generated videos obey physical commonsense, but neither asks whether the model's generated frames carry a recoverable representation of the underlying world state (program state, object configuration) that could be read out by an external decoder. This omission is structural, not incidental: a model can pass behavioral probes by output-level mimicry — reproducing the surface statistics of history-conditioned frames — while its latent state is a shallow frame-continuation summary, so the probes cannot distinguish genuine world modeling from memorized surface correlation, and the field has no identifiability argument for its central claim.

## Key Insight

If a model's generated frames contain a recoverable, behaviorally sufficient representation of the world state, then a small probe trained on frames alone must both decode that state and predict the model's own history-dependent future behavior, and this two-condition test is what separates genuine world modeling from output-level mimicry.

## Method

**What it is.** We introduce **WISP** (World-state Identifiability via Sufficient Probes), an evaluation protocol that takes a video world model M and a benchmark with annotated ground-truth world state (e.g. PokéLogic's program-state annotations, or a physics-configuration annotation layer over VideoPhy prompts), and produces an identifiability verdict: whether M's generated frames carry a recoverable latent state that is also predictive of M's downstream history-dependent behavior.

**Load-bearing assumption (stated explicitly).** WISP's verdict is only as valid as its probe's ability to read state from frames. The protocol assumes that the annotated world state is *linearly decodable* from frozen CLIP-ViT-L/14 frame features, so that a low `score_R` is evidence of non-identifiability in M rather than of the probe's own representational mismatch. This assumption is known to be fragile: CLIP-style embeddings are documented to discard fine-grained compositional and attribute-binding information (Yuksekgonul et al., ICLR 2023; Thrush et al., CVPR 2022), and probe accuracy conflates representation content with probe capacity (Alain & Bengio 2016; Hewitt & Liang 2019). We therefore do not rely on a single frozen-linear probe; we use a **probe-capacity ladder** and define `score_R` as the maximum decodability across rungs, issuing a MIMICRY verdict only when even the highest-capacity probe fails. The gap between rungs is reported as a diagnostic of how much state is linearly surfaceable versus nonlinearly present.

**How it works.**

```pseudocode
# Phase 1: State-annotated rollout collection
for each episode e in benchmark:
    h0 = recorded history (frames + actions)
    for t in 1..T:                      # T = 64 frames, stride 4
        f_t = M.generate_frame(h_{<t}, a_t)
        s_t = ground_truth_state(e, t)  # program state / physical config
    store (f_t, s_t, a_t) triples per episode

# Phase 2: Identifiability probe (recoverability) — probe-capacity ladder
phi = frozen image encoder (CLIP-ViT-L/14, no finetuning)
D_train, D_test = episode-level split (80/20, no frame leakage)

# Rung 1: linear readout on frozen features
probe_R1 = linear readout trained on {(phi(f_t), s_t)} from D_train
            # ridge regression, lambda=1e-2, state dim d_s
score_R1 = held-out decode accuracy of probe_R1 on D_test
            # per-state-dimension R^2 / classification acc

# Rung 2: MLP readout on frozen features
probe_R2 = 2-layer MLP (hidden=256, GeLU) trained on {(phi(f_t), s_t)} from D_train
            # Adam, lr=1e-3, batch=256, 50 epochs, early stopping on D_test
score_R2 = held-out decode accuracy of probe_R2 on D_test

# Rung 3: small jointly-trained temporal encoder over frame stacks
probe_R3 = 2-layer temporal encoder (Conv1D over 4-frame stacks, hidden=256, GeLU)
            # trained end-to-end on {(f_{t-3:t}, s_t)} from D_train
            # Adam, lr=1e-4, batch=64, 30 epochs, early stopping on D_test
score_R3 = held-out decode accuracy of probe_R3 on D_test

score_R = max(score_R1, score_R2, score_R3)
probe_gap = score_R - score_R1   # diagnostic: nonlinearity / temporal-context cost

# Phase 3: Behavioral-sufficiency probe (predictiveness)
# For each history-dependent event in the benchmark, construct paired
# histories (h_A, h_B) that require different outcomes.
# Equivalence assumption A: h_A and h_B differ only in the event-determining
# state, not in incidental visual content. Confound audit:
#   compute mean per-pixel L2 distance between h_A and h_B frames;
#   exclude pairs with distance > 0.1 (normalized [0,1] pixel scale)
#   or with a CLIP embedding cosine similarity < 0.95.
probe_B = linear readout trained on {(phi(f_t), y_t)} where y_t is the
            model's OWN realized downstream outcome under h_A vs h_B
            (closed-loop, M's frames only; ridge, lambda=1e-2)
score_B = held-out accuracy of probe_B in predicting which branch M takes
            from frames alone, above a frame-only baseline

# Phase 4: Identifiability verdict
WISP_score = min(score_R_normalized, score_B_normalized)
            # conjunction: both must clear threshold tau=0.7
verdict = IDENTIFIABLE if WISP_score >= tau else MIMICRY
```

**Why this design.** We chose a *frozen* CLIP-ViT encoder with a *linear* readout over a jointly-trained probe, because a jointly-trained probe can co-adapt with the encoder and manufacture recoverability the frames do not contain — the linear-on-frozen formulation makes the probe a genuine test of what is linearly decodable from the frame surface, accepting the cost that a nonlinear state might be missed (a false MIMICRY verdict). To bound that cost we add a probe-capacity ladder (linear-on-frozen, MLP-on-frozen, small jointly-trained temporal encoder) and define `score_R` as the maximum across rungs, so a MIMICRY verdict is only issued when even the highest-capacity probe fails; the rung gap is reported as a diagnostic. We chose the *conjunctive* min(score_R, score_B) over an averaged score because the motivation's claim is specifically that behavioral probes without identifiability are insufficient and identifiability without behavioral sufficiency is vacuous; averaging would let a model that decodes state but does not use it pass, accepting the cost of lower sensitivity to partial world modeling. We chose *paired histories* (h_A, h_B differing only in the state that determines the event) over single-history probing because the paired design isolates the state-dependence of M's own behavior from frame-continuation statistics, accepting the cost that paired-history construction requires benchmark annotation effort and a confound audit to enforce the equivalence assumption. A domain expert would not describe this as a variant of PokéWorld's stateful training: PokéWorld *changes* the model's training to improve recall, whereas WISP is a *diagnostic* that tests whether any model's frames carry recoverable state — it is a measurement instrument, not a training recipe, and it can be applied to PokéWorld's own trained model as one of its subjects.

**Why it measures what we claim.** `score_R` (maximum held-out decode accuracy of ground-truth state across the probe-capacity ladder) measures *latent-state recoverability* because taking the maximum over linear, MLP, and temporal-encoder probes makes decode accuracy equivalent to the state being present in the frame representation under at least one reasonable readout capacity; this assumption fails when the state is encoded in a form no rung can access (e.g., deeply distributed across very long temporal context), in which case `score_R` under-reports genuine world modeling and the rung gap `probe_gap` flags the shortfall. `score_B` (held-out accuracy of predicting M's own branch choice from frames alone, above a frame-only baseline) measures *behavioral sufficiency of the recoverable state* because the paired-history construction assumes h_A and h_B differ only in the event-determining state, making any frame-only predictive advantage equivalent to the state being both present and behaviorally used; this assumption fails when the paired histories differ in incidental visual content correlated with the event, in which case `score_B` reflects surface correlation rather than state use — which is why we add a confound audit that excludes pairs whose frames differ above a pixel-distance threshold (0.1) or below a CLIP-cosine threshold (0.95). `WISP_score = min(score_R, score_B)` measures *genuine world modeling as a conjunction of recoverability and sufficiency* because the min assumes both conditions are individually necessary, so a model passing both is one whose frames carry recoverable state that drives its own behavior; this assumption fails when a model achieves both via a shallow frame-continuation summary that happens to correlate with state, in which case WISP reflects a strong but still-mimetic surface model — which is precisely why the protocol reports `score_R` and `score_B` separately alongside the min.

## Contribution

(1) WISP, an evaluation protocol that converts behavioral world-model benchmarks into tests of latent-state identifiability via a frozen-encoder linear probe for state recoverability conjoined with a paired-history probe for behavioral sufficiency. (2) The design principle that identifiability and behavioral sufficiency must be tested conjunctively, since either alone admits a distinct failure mode (decodable-but-unused state vs. used-but-unrecoverable state) that output-level probes cannot separate. (3) A reusable annotation-and-rollout pipeline that layers ground-truth state annotations onto existing video world-model benchmarks (PokéLogic, VideoPhy) and emits per-dimension identifiability scores.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | PokéLogic (program-state annotated playthroughs) | Ground-truth state and history-dependent events already labeled. |
| Dataset | VideoPhy + physics-config annotation layer | Supplies state dimension orthogonal to game logic. |
| Primary metric | WISP_score = min(score_R, score_B) | Conjunctive verdict; catches state-present-but-unused models. |
| Baseline | PokéWorld three-stage trained model | Tests whether training alone yields identifiability. |
| Baseline | Standard-trained video world model | Tests whether any state is recoverable without recipe. |
| Baseline | Averaged (score_R+score_B)/2 variant | Tests whether conjunction matters vs. averaging. |
| Ablation-of-ours | Jointly-trained nonlinear probe | Tests frozen-linear probe's false-MIMICRY cost. |
| Ablation-of-ours | Probe-capacity ladder (linear / MLP / temporal) | Quantifies nonlinearity cost; bounds false-MIMICRY rate. |
| Ablation-of-ours | Confound-audit threshold sweep (pixel 0.05/0.1/0.2; CLIP-cos 0.90/0.95/0.98) | Tests sensitivity of score_B to paired-history equivalence. |

### Why this setup validates the claim

The design is falsifiable because each baseline isolates one sub-claim. PokéWorld's trained model tests whether better recall training produces frames whose state is *recoverable and behaviorally used*; if it does, WISP should return IDENTIFIABLE, and if it does not, the training-recipe-vs-diagnostic distinction is empirically sharp. The standard-trained model supplies the low end: if it also passes, the probe is measuring frame-continuation statistics rather than world modeling. The averaged-score variant is the crucial control for the conjunction claim — it lets a model that decodes state but does not use it pass, so if the averaged variant and the min variant produce the same verdicts across subjects, the conjunction is doing no work and the central claim collapses. The probe-capacity ladder ablation directly addresses the load-bearing assumption: by reporting `score_R1`, `score_R2`, `score_R3` and `probe_gap`, it quantifies how much state is linearly surfaceable versus nonlinearly present, and a MIMICRY verdict is only issued when even the highest-capacity rung fails, so the verdict no longer rests on CLIP's linear accessibility of state. The confound-audit threshold sweep tests the paired-history equivalence assumption A: if verdicts are stable across pixel-distance and CLIP-cosine thresholds, `score_B` is not driven by incidental visual confounds. WISP_score is the right metric because a single scalar cannot distinguish a model that recovers state from one that merely behaves consistently with it; the conjunction forces both, and reporting score_R and score_B separately keeps the failure modes visible rather than hidden inside a min.

### Expected outcome and causal chain

**vs. PokéWorld three-stage trained model** — On a case where a story event depends on the partner chosen hours earlier, the PokéWorld-trained baseline may recall the partner in closed-loop rollouts but its frames need not expose that state linearly, since stateful training optimizes behavior, not decodability. Our method instead measures both recoverability and sufficiency across the probe-capacity ladder, so we expect PokéWorld to clear score_B but sit near the threshold on score_R1, with score_R2 or score_R3 lifting score_R above threshold — yielding a borderline verdict that the min exposes and an averaged score would mask, and a `probe_gap` concentrated on long-history events, parity on short-horizon ones.

**vs. Standard-trained video world model** — On a case where two histories diverge only in an early choice, the standard baseline produces plausible continuation that ignores the distant fact, so its frames carry no recoverable state at any rung and its branch choice is unpredictable from frames alone. Our method's paired-history probe detects this as near-chance score_B and low score_R across all rungs, returning MIMICRY. We expect a large, uniform WISP gap versus PokéWorld's model on history-dependent events, with both methods near parity on immediate-input events where no memory is required.

**vs. Averaged (score_R+score_B)/2 variant** — On a case where a model decodes state well but does not use it for branching, the averaged variant passes because score_R is high, producing a false IDENTIFIABLE verdict. Our conjunctive min instead fails the model on score_B. We expect verdict disagreement specifically on the subset where score_R and score_B diverge strongly, and agreement elsewhere — a signature that the conjunction, not the probes, drives the verdict.

**vs. Probe-capacity ladder ablation** — On a synthetic world with known latent state (small gridworld with object positions and a binary switch), we expect score_R1 to under-report state dimensionality and nonlinearity relative to score_R2 and score_R3, with `probe_gap` growing as state dimensionality increases and as state becomes more nonlinear; this quantifies the false-MIMICRY rate of the frozen-linear probe and justifies the max-over-rungs definition of score_R.

**vs. Confound-audit threshold sweep** — On paired histories where incidental visual content differs, we expect score_B to inflate when the audit is disabled and to stabilize as the pixel-distance and CLIP-cosine thresholds tighten; verdicts should be stable across the 0.05/0.1/0.2 and 0.90/0.95/0.98 sweeps, confirming that the equivalence assumption A is enforced rather than assumed.

### What would falsify this idea

If our gain over the averaged variant is uniform across subjects rather than concentrated on the score_R/score_B divergent subset, the conjunction is not doing the claimed work. If the standard-trained model clears both thresholds on history-dependent events, the probes measure surface continuation rather than world state. If the probe-capacity ladder shows no gap between rungs yet WISP still returns MIMICRY on a model known to have latent state, the frozen-linear assumption is the binding constraint and the verdict is not about the model under test.

## References

1. PokéWorld: Training Video World Models for an Hours-Long Role-Playing Game
