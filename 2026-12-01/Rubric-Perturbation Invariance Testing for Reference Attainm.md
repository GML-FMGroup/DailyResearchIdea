# Rubric-Perturbation Invariance Testing for Reference Attainment and the EEE Difficulty Ladder

## Motivation

Human-grounded generation benchmarks such as AAAWorld report a single Reference Attainment (RA) number against a fixed reference and a static Easy/Medium/Hard EEE ordering, yet neither is checked for order-preservation under rubric refinement or annotator-pool variation; the headline ranking of eight models and five harnesses therefore rests on an unverified assumption that the estimator is monotone and the ladder is per-game stable. This is a meta-level failure recurring across human-rated generation benchmarks (and echoed by MCU's fixed protocol), because the scoring instrument is treated as a constant rather than a measured quantity. Without a perturbation harness, a model that wins under one rubric wording may lose under a stricter one, and the EEE elimination engine may silently reorder tasks per game.

## Key Insight

Reference Attainment is only a valid order-preserving statistic if it is monotone under rubric strength and stable under annotator-pool resampling, and this can be tested directly by treating the rubric and annotator pool as intervention variables rather than fixed constants.

## Method

**What it is.** RPI (Rubric-Perturbation Invariance) is a harness that takes AAAWorld's play-before-judge protocol as input — synchronized gameplay recordings, inputs, human ratings, the RA rubric, and the EEE task ladder — and produces, per generated game and per model/harness pair, a monotonicity certificate, an EEE re-validation table, and an order-fragility score. It does not retrain any model; it intervenes on the evaluation instrument.

**Load-bearing assumption (stated explicitly).** RPI's interpretive claim — that a non-monotonicity in RA_s reflects *estimator fragility* rather than *annotator anchor interpretation* — rests on the assumption that the anchor-shift operator R_s is a formal strictness ordering: that every annotator's score under a shifted anchor is a monotone function of their score under R0. This assumption is not taken on faith; it is measured by a within-annotator paired design (Phase 1) and reported as a separate `anchor_drift_rate` diagnostic, and the estimator-fragility claim is evaluated only on the subset of (game, annotator) pairs that are empirically monotone.

**How it works.**

```pseudocode
INPUT: games G (979 playable versions), rubric R0 with criteria c_1..c_k,
       annotator pool A (certified), EEE ladder L = {Easy, Medium, Hard},
       ratings matrix M[g, a, c] from AAAWorld
HYPERPARAMS: strictness levels s in {-2,-1,0,+1,+2} (0 = R0),
             bootstrap draws B = 500 (stratified pilot; 2000 only if
             rank_stability variance across pilot draws is stable),
             resample fraction f = 0.7,
             monotonicity tolerance tau = 0.02,
             double-coding sample: 200 games x 3 annotators = 600
             (game, annotator) pairs, stratified by certification tier

PHASE 1 — Rubric refinement operator + within-annotator paired verification
  For each s != 0, build R_s by (i) shifting each criterion's ordinal anchor
  by s steps on its 5-point scale, (ii) adding/removing one criterion from a
  fixed pool of k+2 candidate criteria (strict adds a criterion, loose drops
  the weakest-weight one), (iii) renormalizing weights to sum to 1.
  Paired verification: the same annotators in the 600-pair double-coding
  sample rate the same games under R0 and under each R_s in randomized order
  (order counterbalanced across annotators). For each (game, annotator, s)
  pair, record the paired ratings (r0, rs). Define the pair as empirically
  monotone if s<0 => rs <= r0 and s>0 => rs >= r0 (within tau).
  Report anchor_drift_rate(s) = fraction of pairs that are non-monotone,
  and anchor_drift_rate(s, tier) broken out by certification tier.
  Define the verified-monotone subset V_s = {(g,a) : pair is empirically
  monotone at level s}. Phase 3 is computed on V_s; the complement is
  reported as the anchor-drift diagnostic, NOT folded into monotone_rate.

PHASE 2 — Re-scoring under perturbation
  For each (g, s): recompute RA_s(g) = mean_a sum_c w_c(s) * M[g,a,c]
  using the anchor-mapped ratings; where a criterion is added, collect
  fresh ratings from the same annotators (or impute via anchor mapping and
  flag as imputed). Output RA_s(g) for all g, s.

PHASE 3 — Monotonicity test (on verified-monotone subset)
  For each g: check RA_{-2} >= RA_{-1} >= RA_0 >= RA_{+1} >= RA_{+2}
  within tolerance tau, restricted to annotators in V_s for each adjacent
  pair. Define monotone(g) = 1 if all adjacent inequalities hold.
  Aggregate monotone_rate = mean_g monotone(g).
  For each model/harness pair (m,h): check the same chain on the
  aggregate RA_s(m,h). Flag pairs whose chain breaks.

PHASE 4 — Annotator-pool resampling
  For b in 1..B: draw A_b subset of A with |A_b| = f*|A| (stratified by
  annotator certification tier). Recompute RA_{0,b}(g) and the full
  model/harness ranking under R0. Record rank of each (m,h) per draw.
  Output rank_stability(m,h) = fraction of draws preserving the R0 rank.
  Pilot gate: run B=500 first; if the standard deviation of rank_stability
  across the 500 draws is <= 0.02 for every (m,h), stop; otherwise extend
  to B=2000.

PHASE 5 — Per-game EEE re-validation
  For each g: recompute the EEE Easy/Medium/Hard assignment using the
  perturbed RA_s(g) and the EEE elimination rule, rather than assuming
  the static ladder. Build a per-game ladder L_g. Compare L_g to L via
  Kendall tau; flag games where tau < 0.8 as ladder-unstable.
  Output ladder_stability = fraction of games with stable L_g.

OUTPUT: monotone_rate, per-pair monotonicity flags, rank_stability table,
        ladder_stability, anchor_drift_rate(s) and anchor_drift_rate(s, tier),
        and an order-fragility score
        OF(m,h) = 1 - min_s rank_stability_s(m,h).
```

**Why this design.** We chose a *formal* anchor-shift rubric operator over free-form LLM rubric rewriting because free-form rewriting confounds rubric strength with semantic drift, so a monotonicity failure could not be attributed to strictness; the cost is that anchor shifts may under-cover the space of realistic rubric refinements, which we accept by also including the add/drop-criterion axis. We chose stratified annotator resampling at f=0.7 over full leave-one-annotator-out because full LOO destroys the 11,794-evaluation budget per game and yields unstable per-game estimates; the cost is that pool variation at small f is not probed, which we accept because AAAWorld's certified pool is the operational unit. We chose per-game EEE re-validation over a single global ladder re-run because the EEE elimination engine's ordering is the object under test and a global re-run would re-introduce the very static assumption being challenged; the cost is 979 per-game ladder computations, which we accept as tractable at this scale. We chose a within-annotator paired design (200 games x 3 annotators = 600 pairs, randomized order) over a 10% spot-check because the spot-check cannot establish the formal strictness ordering for the remaining 90% of items or for added/dropped criteria, and because the paired design yields a direct per-pair monotonicity measurement that separates anchor drift from estimator fragility; the cost is 600 x 4 = 2,400 additional paired ratings (approximately 120 annotator-hours at 20 ratings/hour), which we accept as the price of making the load-bearing assumption measurable. A domain expert would not describe this as a variant of standard benchmark-robustness work (e.g., HELM-style perturbation or MCU's fixed protocol) because those perturb *inputs* while holding the *scoring instrument* fixed, whereas RPI perturbs the instrument itself and tests an order-preservation property of the estimator.

**Why it measures what we claim.** `monotone_rate` measures *rubric-refinement invariance* because the anchor-shift operator is assumed to be a formal strictness ordering, verified on the within-annotator paired sample (Phase 1) and restricted to the empirically monotone subset V_s, which makes RA non-increasing under strictness equivalent to the estimator being order-preserving; this assumption fails when annotators reinterpret shifted anchors non-monotonically (anchor drift), in which case the non-monotone pairs are reported separately as `anchor_drift_rate` and monotone_rate on V_s reflects estimator fragility conditional on verified anchor interpretation. `rank_stability` measures *annotator-pool robustness* because stratified resampling is assumed to preserve the certification-tier composition that drives rating variance; this assumption fails when a single high-variance annotator dominates a game's mean, in which case rank_stability reflects annotator idiosyncrasy rather than pool-level robustness. `ladder_stability` (per-game Kendall tau against the static ladder) measures *EEE difficulty-ordering validity* because the EEE elimination rule is assumed to be a deterministic function of RA, so re-deriving L_g under perturbed RA is equivalent to re-validating the ladder; this assumption fails when EEE uses tie-breaking outside RA, in which case ladder_stability reflects tie-break sensitivity rather than difficulty ordering. `OF(m,h)` measures *ranking fragility* because the minimum over strictness levels is assumed to capture the worst-case instrument shift; this assumption fails when the worst shift is outside the {-2..+2} grid, in which case OF underestimates fragility. `anchor_drift_rate(s, tier)` measures *the validity of the anchor-shift operator itself* because the paired design is assumed to isolate the effect of anchor wording from the effect of game content; this assumption fails when order counterbalancing is incomplete, in which case anchor_drift_rate reflects order effects rather than anchor interpretation.

## Contribution

["A rubric-perturbation invariance harness (RPI) that operationalizes rubric strength and annotator-pool composition as intervention variables over AAAWorld's play-before-judge protocol, producing monotonicity certificates and per-game EEE re-validation tables.", 'An order-fragility score OF(m,h) that quantifies how much a model/harness ranking depends on the scoring instrument, together with a per-game ladder-stability diagnostic that replaces the static Easy/Medium/Hard assumption.', 'An empirical characterization of whether RA and the EEE ladder are order-preserving under formal refinement, reported as monotone_rate, rank_stability, and ladder_stability across the 979 playable versions.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | AAAWorld 979 playable games, 11,794 ratings; plus 600-pair double-coding sample (200 games x 3 annotators, stratified by certification tier) | Human-grounded, EEE-laddered, exactly the instrument under test; the 600-pair sample makes the anchor-shift operator's monotonicity measurable at scale |
| Primary metric | monotone_rate across strictness grid, computed on the verified-monotone subset V_s | Directly detects order-preservation failure of the estimator, conditional on verified anchor interpretation |
| Secondary metric | anchor_drift_rate(s) and anchor_drift_rate(s, tier) | Separates annotator anchor interpretation from estimator fragility; reported as a diagnostic, not folded into monotone_rate |
| Baseline | Static-RA ranking (AAAWorld as-is) | Tests whether instrument perturbation changes conclusions |
| Baseline | Auto-checklist score ranking | Tests whether programmatic proxy tracks human RA |
| Baseline | HELM-style input perturbation | Tests input-perturbation vs instrument-perturbation distinction |
| Ablation-of-ours | RPI without Phase 1 paired verification (10% spot-check only) | Tests whether the within-annotator paired design is load-bearing for attributing non-monotonicity to estimator fragility |

### Why this setup validates the claim

The central claim is that AAAWorld's RA estimator is order-fragile: rankings of model/harness pairs and EEE difficulty assignments depend on an unexamined scoring instrument, and perturbing that instrument reveals fragility that input-level perturbation misses. The static-RA baseline establishes the reference ranking that RPI interrogates; if RPI's rank_stability is high for all pairs, the fragility claim dies. The Auto-checklist baseline tests a distinct sub-claim — that programmatic proxies diverge from human RA under instrument shift — and if it instead tracks RA monotonically, the "human-grounded instrument is special" premise weakens. The HELM-style input-perturbation baseline is the crucial discriminator: it holds the instrument fixed while perturbing inputs, so if it produces comparable fragility to RPI, the instrument-perturbation framing is not doing work. The ablation (replacing the 600-pair paired verification with the original 10% spot-check) isolates whether monotonicity failures are attributable to estimator fragility or to unverified anchor drift — the whole interpretive claim rests on that check, and the 600-pair design makes the check measurable rather than assumed. monotone_rate is the right primary metric because it is the direct operationalization of order-preservation on the verified-monotone subset; a metric like mean RA would be blind to the specific failure the idea predicts, and folding anchor-drift pairs into monotone_rate would confound estimator fragility with annotator interpretation.

### Expected outcome and causal chain

**vs. Static-RA ranking** — On a case where two model/harness pairs sit close in aggregate RA (e.g., GPT-6 Astra vs. Opus 5.5 on Medium), the static baseline produces a single fixed ordering with no indication of margin fragility because it never perturbs the rubric. Our method instead re-scores under the anchor-shift grid and resamples annotator pools, so we expect the close pair to show rank_stability noticeably below 1.0 while the Easy-tier gap pair stays at parity — fragility concentrated where RA margins are thin, not uniform.

**vs. Auto-checklist score ranking** — On a case where a harness scores high on Auto checklist but low on human RA (the pattern AAAWorld reports for Opus 5.5 vs. GPT-6 Astra), the baseline produces a ranking that inverts the human ordering because checklist criteria are not the RA criteria. Our method instead perturbs the human RA rubric directly, so we expect checklist-vs-RA disagreement to persist and widen under strictness shifts, with the largest divergence on the criteria where the checklist and rubric semantically differ.

**vs. HELM-style input perturbation** — On a case where gameplay recordings are resampled or inputs jittered, the baseline produces modest ranking changes because the scoring instrument is held fixed and only inputs vary. Our method instead shifts the instrument, so we expect RPI to surface fragility on pairs where input perturbation shows none — a dissociation pattern (input-robust but instrument-fragile) that is the signature prediction and the strongest evidence the framing is correct.

**vs. RPI without Phase 1 paired verification (ablation)** — On a case where annotators reinterpret shifted anchors non-monotonically, the ablation (10% spot-check only) produces monotonicity failures that cannot be attributed to estimator fragility because anchor drift is unverified for 90% of items and for added/dropped criteria. Our method instead measures anchor drift directly on the 600-pair within-annotator sample and restricts monotone_rate to the verified-monotone subset V_s, so we expect the ablation to show inflated monotone_rate failures on the anchor-shifted subset specifically, while the verified version shows failures only where genuine estimator fragility exists and reports the residual as anchor_drift_rate.

### What would falsify this idea

If monotone_rate is near 1.0 across all games on the verified-monotone subset and rank_stability is uniformly high for every model/harness pair, the estimator is order-preserving and the fragility claim is wrong. Equally fatal: if HELM-style input perturbation produces the same fragility pattern as RPI, then instrument perturbation is not a distinct axis and the idea collapses into standard benchmark robustness; and if anchor_drift_rate is high enough that V_s is too small to support per-game monotonicity tests, the estimator-fragility claim cannot be evaluated at this scale.

## References

1. AAAWorld: How Far Are We From Generating AAA Games With a Single Prompt?
