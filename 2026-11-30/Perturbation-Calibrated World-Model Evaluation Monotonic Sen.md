# Perturbation-Calibrated World-Model Evaluation: Monotonic Sensitivity of Causal-Validity Instruments to Injected Transition Corruption

## Motivation

World-model benchmarks such as LongWM-Bench score rollouts on a 'physical and causal validity' checklist and on human-preference judgments, yet these instruments are human-authored and have never been validated against ground-truth transition dynamics; a high score is therefore only evidence of human impression, not of causal faithfulness. The same structural gap recurs across branches: preference-style evaluators (WorldSimBench's HF-Embodied Human Preference Evaluator) and question-based probes (MMWorld) likewise inherit unvalidated human judgments as their measuring stick, so the entire evaluation ecosystem lacks an instrument-calibration step that establishes whether the score responds to causal corruption at all. Because no benchmark ties its scores to a known-dynamics ground truth, a model that produces visually smooth but causally incoherent rollouts can score competitively, and cross-benchmark score differences cannot be attributed to causal capability.

## Key Insight

If an evaluation instrument is causally faithful, its score must be a monotone function of an externally injected, ground-truth-measured amount of transition corruption, so instrument validity is testable as a response curve rather than as an agreement statistic with human raters.

## Method

**What it is.** We introduce CRIC (Corruption-Response Instrument Calibration), a calibration procedure that takes any world-model evaluation instrument (a checklist scorer, a learned preference evaluator, or a QA probe) and returns an instrument-calibration curve: score as a function of a ground-truth-measured corruption magnitude, plus a monotonicity/sensitivity report. Inputs are a ground-truth simulator with known transition function, a world model that rolls out under that simulator, and the instrument under test. Outputs are per-instrument, per-family response curves, a monotonicity statistic, a mid-range sensitivity statistic, and a calibration verdict.

**Load-bearing assumption (stated explicitly).** CRIC's verdict is valid only if the injected corruption magnitude m, measured as the fraction of steps violating the simulator's transition function, is separable from visual appearance, so that an instrument's score-vs-m response reflects causal sensitivity rather than visual fidelity. This assumption is not taken for granted: it is tested by the appearance-matched control axis (Phase 2b) and the residual response curve (Phase 4), and the verdict is defined on the residual, not on the raw score. Where the residual is indistinguishable from zero, CRIC reports the instrument as appearance-confounded rather than calibrated.

**How it works.**

```pseudocode
# Phase 1: ground-truth rollout bank
for each scene s in GT-Simulator (Crafter, a driving sim, a manipulation sim):
    tau_clean = simulator.rollout(policy=pi, horizon H in {60,120,180}s)
    store (s, tau_clean, transition_fn_s)

# Phase 2: controlled causal corruption with known magnitude
for each tau_clean, for each corruption family F in {object-persistence, gravity/contact, occlusion-continuity, action-consequence}
    for each magnitude m in grid M = {0, .1, .2, ..., 1.0}:
        tau_m = inject(F, m, tau_clean, transition_fn_s)   # m=0 reproduces tau_clean exactly
        ground_truth_corruption[tau_m] = d_GT(tau_m, tau_clean, transition_fn_s)
        # d_GT = fraction of steps whose next-state violates transition_fn_s

# Phase 2b: appearance-matched control (pixel-invariance control)
for each tau_clean, for each family F, for each m in M:
    tau_ctrl = inject_appearance_matched(F, m, tau_clean)
    # same pixel-level degradation budget as tau_m (matched blur/occlusion/noise,
    # matched LPIPS distance to tau_clean within +/-0.02) but ZERO transition violations
    assert d_GT(tau_ctrl, tau_clean, transition_fn_s) == 0
    appearance_dist[tau_m] = LPIPS(tau_m, tau_clean)   # frozen VGG encoder
    appearance_dist[tau_ctrl] = LPIPS(tau_ctrl, tau_clean)

# Phase 3: instrument response
for each instrument I in {LongWM-Bench checklist, WorldSimBench-style preference evaluator, MMWorld-style QA probe}:
    score[I, tau_m]    = I.score(tau_m)
    score[I, tau_ctrl] = I.score(tau_ctrl)

# Phase 4: calibration curve + verdict (per family, not pooled)
for each I, for each family F:
    residual[I, m] = score[I, tau_m] - score[I, tau_ctrl]   # appearance-controlled response
    curve_I_F      = fit_monotone(residual[I,:] vs ground_truth_corruption[:])
    rho_I_F        = spearman(curve_I_F)              # monotonicity, within family
    sens_I_F       = slope(curve_I_F at m in [0.2,0.6]) # sensitivity in mid-range
    partial_r_I_F  = partial_corr(score[I,:], d_GT, controlling=appearance_dist)  # groundedness control
    verdict_I_F    = calibrated if rho_I_F >= 0.8 and sens_I_F significantly > 0
                     else appearance_confounded if partial_r_I_F ~ 0
                     else uncalibrated
```

Hyperparameters: corruption grid M has 11 points; horizons H in {60,120,180}s; monotonicity threshold rho >= 0.8; sensitivity window m in [0.2,0.6]; each (scene, family, m) cell gets 5 seeds; LPIPS matching tolerance +/-0.02; partial-correlation control variable is LPIPS(tau_m, tau_clean) from a frozen VGG encoder. Curves are reported per family; a pooled scalar m is reported only as a secondary summary and never used for the calibration verdict, because 'fraction of transition-violating steps' is not commensurable across families.

**Why this design.** We chose injection against a *known* transition function over comparing instruments to human raters because human agreement cannot distinguish a faithful instrument from a consistently-biased one, accepting the cost that our procedure applies only where a ground-truth simulator exists. We chose four named corruption families with a scalar magnitude over free-form adversarial perturbation because a scalar gives a ground-truth corruption axis on which monotonicity is well-defined, accepting the cost that some real-world causal failures fall outside these four families. We chose a monotone-fit + Spearman statistic over a simple correlation because correlation can be high while the curve is non-monotone (instrument saturates early), accepting the cost that monotone fitting discards shape information above rho. We chose to calibrate *existing* instruments (LongWM-Bench checklist, WorldSimBench preference evaluator) rather than propose a new scorer, because the research target is instrument validity, not a new benchmark; a domain expert would not describe this as a variant of LongWM-Bench or WorldSimBench, since neither injects ground-truth corruption nor reports a response curve — they only produce scores on unperturbed rollouts. We added the appearance-matched control (Phase 2b) and define the verdict on the residual because the four corruption families are precisely the ones that produce salient pixel-level events, so a raw score-vs-m curve cannot by itself separate causal sensitivity from visual-degradation detection; the control holds the pixel-level degradation budget fixed while setting transition violations to zero, so the residual isolates the causal component. We report per-family curves because a single scalar m is a family-dependent ordinal, not a shared ground-truth magnitude.

**Why it measures what we claim.** `ground_truth_corruption` measures injected causal corruption because we define it as the fraction of steps violating the simulator's transition function, an assumption that holds exactly when the simulator is the ground truth; this assumption fails when the simulator itself is an approximation (e.g., a learned dynamics model), in which case the axis reflects simulator-relative violation rather than physical law. `score[I, tau_m]` measures instrument-assessed quality because we hold the rollout fixed except for the injected corruption, an assumption that holds when corruption families do not change visual style or resolution; this assumption fails when a corruption also degrades pixels, in which case the score reflects visual fidelity rather than causal validity — which is why the verdict is defined on `residual[I,m] = score[I,tau_m] - score[I,tau_ctrl]`, where `tau_ctrl` is appearance-matched (LPIPS within +/-0.02 of `tau_m`) but has zero transition violations, so the residual measures the instrument's response to causal violation with the appearance budget held fixed; this residual assumption fails when the appearance-matching cannot be achieved within tolerance, in which case the cell is flagged and excluded from the curve. `rho_I_F` measures instrument causal faithfulness within family F because a faithful instrument must rank more-corrupted rollouts lower, an assumption that holds when, within a family, the corruption axis is the dominant quality axis in the sample; this assumption fails when other quality factors co-vary with m within the family, in which case rho reflects mixed-factor ranking rather than causal sensitivity — the `partial_r_I_F` statistic, which partials out `appearance_dist`, is reported alongside rho to expose this failure mode.

## Contribution

(1) CRIC, a calibration framework that turns instrument validity into a measurable response curve by injecting ground-truth-measured transition corruption and fitting monotonicity/sensitivity statistics for any world-model evaluation instrument. (2) A design principle: an instrument is only causally faithful if its score is monotone in externally-measured corruption, giving a falsifiable criterion that replaces unvalidated human-agreement checks. (3) A reusable corruption-injection suite with four named families and a ground-truth corruption axis, applicable to any simulator with a known transition function.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | GT-simulator rollouts (Crafter, one physics simulator) | Ground-truth transition function gives known corruption axis; scope narrowed to one symbolic + one physics simulator for feasibility |
| Primary metric | Spearman monotonicity rho of the appearance-controlled residual response curve vs. GT corruption, reported per family | Detects ranking faithfulness with the visual-degradation budget held fixed, not just raw score level |
| Secondary metric | Partial correlation of instrument score with d_GT controlling for LPIPS(tau_m, tau_clean) | Shows the causal-validity axis is separable from visual degradation |
| Baseline | LongWM-Bench checklist scorer | Existing instrument under calibration |
| Baseline | WorldSimBench-style preference evaluator (released checkpoint, or CLIP-based surrogate with documented deviation) | Learned human-preference instrument under calibration |
| Baseline | MMWorld-style QA probe (fixed VQA model, or released checkpoint with documented deviation) | QA-probe instrument under calibration |
| Ablation-of-ours | CRIC with Pearson correlation instead of monotone-fit Spearman | Tests whether monotone fit matters vs. plain correlation |
| Ablation-of-ours | CRIC without the appearance-matched control (raw score curve) | Tests whether the residual is necessary to separate causal sensitivity from visual degradation |
| Ablation-of-ours | CRIC pooled across families vs. per-family curves | Tests whether the scalar m is commensurable across families |

### Why this setup validates the claim

The central claim is that existing world-model evaluation instruments are not demonstrably causal-faithful, and that CRIC can expose this by placing instruments on a ground-truth corruption axis. The dataset matters because a known transition function is the only way to define `ground_truth_corruption` without circularity: we hold the rollout fixed and inject corruption whose magnitude is measured against the simulator's own dynamics, so the x-axis is not itself instrument-derived. The appearance-matched control (Phase 2b) matters because the four corruption families produce salient pixel-level events, so a raw score-vs-m curve cannot by itself separate causal sensitivity from visual-degradation detection; the control holds the LPIPS degradation budget fixed (within +/-0.02) while setting transition violations to zero, so the residual isolates the causal component, and the partial-correlation statistic shows the causal axis is separable from visual degradation. The three baselines each test a different sub-claim: the LongWM-Bench checklist tests whether automatic visual/motion measurements track causal violation rather than surface appearance; the WorldSimBench-style preference evaluator tests whether human-aligned preference tracks causal faithfulness or instead rewards visual plausibility; the MMWorld-style QA probe tests whether question-answering over video detects corruption or saturates on semantic content. The ablation isolates our monotone-fit + Spearman choice from a plain correlation, testing the specific claim that correlation can be high while the curve is non-monotone (early saturation); the no-control ablation tests whether the residual is necessary; the pooled-vs-per-family ablation tests whether the scalar m is commensurable. The primary metric, Spearman rho on the fitted monotone residual curve per family, is the right detector because it is invariant to each instrument's arbitrary score scale while remaining sensitive to ranking inversions — exactly the failure mode we predict. If instruments are faithful, their residual curves rise monotonically with injected corruption magnitude within each family; if they are visually biased, residual curves will rise then plateau or invert, or the residual will be indistinguishable from zero while the raw curve moves with LPIPS.

### Expected outcome and causal chain

**vs. LongWM-Bench checklist scorer** — On a case where object-persistence corruption removes a tracked object across an occlusion boundary but leaves pixels crisp, the checklist scorer produces near-clean quality scores because its automatic visual/motion measurements reward sharp frames and smooth motion, not object identity continuity. Our method injects a known fraction of transition-violating steps, generates an appearance-matched control with the same LPIPS budget but zero violations, and measures the checklist's residual response, so we expect a residual rho noticeably below 0.8 and a mid-range residual sensitivity near zero — the residual curve flat across m in [0.2,0.6] and only dropping once corruption visibly distorts pixels — revealing that the instrument responds to appearance, not causal violation. The partial correlation controlling for LPIPS should be near zero, confirming the raw response is appearance-driven.

**vs. WorldSimBench-style preference evaluator** — On a case where gravity/contact corruption makes an object float or pass through a surface while the scene remains photorealistic, the preference evaluator produces high scores because its human-preference training signal rewards visual fidelity and plausible composition, and floating objects remain visually plausible in isolation. Our method holds the rollout fixed except for the injected violation and subtracts the appearance-matched control, so we expect a residual curve that is high and flat across low-to-mid m and only declines at extreme m where geometry visibly breaks — a residual rho above chance but a residual sensitivity window slope indistinguishable from zero, showing the evaluator's preference axis is misaligned with causal validity. The partial correlation controlling for LPIPS should be near zero while the raw correlation is high, exposing the appearance confound.

**vs. MMWorld-style QA probe** — On a case where action-consequence corruption changes the outcome of an action (e.g., a push that should move an object fails to) but the video remains semantically coherent, the QA probe produces correct answers on most questions because its questions target discipline-level semantics rather than step-level transition validity. Our method injects corruption with a measured violation fraction and subtracts the appearance-matched control, so we expect the probe's residual score to be near-saturated across m until corruption crosses a semantic threshold, producing a step-function residual curve rather than a monotone one — a residual rho that is high in rank terms but with a residual sensitivity concentrated at a single m, indicating the probe is a coarse semantic detector rather than a graded causal one. Per-family reporting should show this step location differs across families, which a pooled scalar m would smear out.

### What would falsify this idea

If all three instruments produce monotone appearance-controlled residual curves with per-family rho >= 0.8 and significant mid-range residual sensitivity on the ground-truth corruption axis — i.e., their residual gains are uniform across corruption families and magnitudes rather than concentrated where the predicted appearance-versus-causality gap should appear, and the partial correlation controlling for LPIPS remains high — then the central claim that existing instruments are not demonstrably causal-faithful is wrong, and CRIC would have shown the instruments were already calibrated rather than exposing a validity gap.

## References

1. LongWM-Bench: Benchmarking Persistent and Navigable Worlds over Long-Horizon Interaction
