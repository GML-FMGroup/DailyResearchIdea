# Counterfactual Program Intervention for Causal Attribution in Code-to-Video Evaluation

## Motivation

Existing code-to-video and text-to-video benchmarks treat the specification as an authoritative oracle, so they can observe that plan-induced violations propagate into generated videos but cannot attribute a violation to the coding agent's program versus the video generator's synthesis. CodeWorld-Bench edits one event in ten reference programs and reports violation detection, yet because it varies only the edited guide and never holds the generator fixed against a matched set of semantically perturbed programs, the resulting violation counts remain a joint property of program and synthesizer rather than an identifiable causal quantity. The same structural gap recurs in T2V-CompBench, whose compositional prompts are fixed ground truth and therefore cannot separate prompt-specification error from model error.

## Key Insight

Because the editable scene program is the only channel through which the coding agent's semantics enter the generator, a matched counterfactual family that varies only the program while holding the generator and sampling configuration fixed makes the program-attributable violation component identifiable as the difference between edited-guide and unedited-guide violation rates, leaving a generator-attributable residual that no oracle-based benchmark can isolate.

## Method

**What it is.** Counterfactual Program Intervention (CPI) is an evaluation protocol that augments CodeWorld-Bench with, for each reference scene program and its paired recording, a controlled family of semantically perturbed program variants, and computes a plan-attributable violation rate and a generator-attributable residual by re-rendering identical guide videos across the same generators under fixed sampling configurations.

**Load-bearing assumption (stated explicitly).** CPI assumes that a single-event edit to a scene program changes only the rendered guide's semantics for that one event, so that the difference in replay-detected violation rate between edited and reference guides is attributable to the program edit rather than to the generator's response to a changed visual guide. Because Phase 2 feeds the generator a re-rendered guide rather than the program, the intervention acts on pixels, not semantics; a camera-trajectory or object-count edit necessarily alters occlusion, framing, and token statistics, so a violation indicator can flip because the generator's fidelity to the guide degraded rather than because the event was mis-specified. CPI therefore does not treat the edited-minus-reference difference as plan-attributable on its own; it estimates the generator's baseline sensitivity to guide appearance with a semantically null guide-perturbation control and subtracts it out, as specified in Phase 1b and Phase 4.

**How it works.**

```pseudocode
INPUT: reference programs P_0 (one per shot), recordings R, generators G,
       coding-agent configurations A, sampling config S (fixed seed, steps, CFG)

PHASE 1 — Counterfactual program family construction
for each shot s with reference program P_0(s):
    for each perturbation type t in {attribute_change, action_swap,
                                    camera_trajectory_shift, object_count_change}:
        P_t(s) <- apply_single_event_edit(P_0(s), t)   # exactly one event changed
        assert semantic_diff(P_0(s), P_t(s)) == {t}    # single-event invariant (AST diff)
    Guide_t(s) <- render(P_t(s))                       # common guide for all generators

PHASE 1b — Mediator-controlled guide pair and null-guide control
for each shot s and perturbation type t:
    # matched pair: same camera, textures, object layout; only the edited event differs
    Guide_t^match(s) <- render_matched(P_0(s), P_t(s))  # composite only the changed event
    # semantically null control: same event, different rendering seed/texture
    Guide_t^null(s)  <- render(P_t(s), seed=seed_null, texture=texture_null)
    assert guide_pixel_diff(Guide_t^match(s), Guide_0(s)) is localized to event t

PHASE 2 — Fixed-generator re-rendering
for each generator g in G, each agent config a in A, each shot s, each t:
    V_{g,a,t}(s)       <- synthesize(g, Guide_t^match(s), S)   # S held fixed across t
    V_{g,a,t}^null(s)  <- synthesize(g, Guide_t^null(s),  S)   # null-guide control
    V_{g,a,0}(s)       <- synthesize(g, Guide_0(s),       S)   # reference guide

PHASE 3 — Replay-based violation detection
for each V_{g,a,t}(s), V_{g,a,t}^null(s), V_{g,a,0}(s):
    D_{g,a,t}(s)      <- replay_detector(V_{g,a,t}(s),      P_t(s), R(s))
    D_{g,a,t}^null(s) <- replay_detector(V_{g,a,t}^null(s), P_t(s), R(s))
    D_{g,a,0}(s)      <- replay_detector(V_{g,a,0}(s),      P_0(s), R(s))
    # D = 1 if the specified perturbation event is absent or contradicted in video

PHASE 4 — Causal attribution decomposition
for each (g,a,s):
    r_plan(g,a,s)   = mean_t [ D_{g,a,t}(s) - D_{g,a,t}^null(s) ]   # plan-attributable
    r_gen(g,a,s)    = D_{g,a,0}(s)                                  # generator-attributable residual
    report per (g,a): mean_s r_plan, mean_s r_gen, and per-type breakdown
```

**Why this design.** We chose matched single-event program edits over arbitrary multi-event perturbations because the single-event invariant is what makes the difference in violation rate attributable to one semantic change rather than to an interaction of several, accepting the cost that some real coding-agent errors involve coupled events that this protocol will not isolate. We chose to hold the generator and sampling configuration fixed across the counterfactual family rather than re-sampling per variant because any stochastic variation in synthesis would otherwise enter the violation difference and be misread as plan-attributable, accepting the cost that the protocol cannot characterize variance across seeds. We chose replay-based violation detection inherited from CodeWorld-Bench over human or MLLM judging because replay gives a deterministic, program-grounded signal that is cheap to run across the full counterfactual grid, accepting the cost that replay only checks sampled times and requested actions and will miss violations outside its replay window. We chose to subtract a semantically null guide-perturbation control rather than the reference guide alone because the intervention acts on rendered pixels, and the null control estimates the generator's baseline violation rate under guide appearance variation so that generator sensitivity to guide perturbation is subtracted out rather than absorbed into the plan-attributable term. This differs structurally from the oracle-guide evaluation in CodeWorld-Bench and the fixed-prompt compositional evaluation in T2V-CompBench: those protocols treat the specification as ground truth and therefore cannot separate specification error from synthesis error, whereas CPI makes the specification itself the intervention variable, so a domain expert would not describe it as a variant of either benchmark.

**Why it measures what we claim.** The plan-attributable violation rate r_plan measures the causal contribution of the coding agent's program semantics to observed violations because the single-event invariant plus fixed generator and sampling configuration makes the edited guide the only difference between the counterfactual and reference conditions, and the null-guide control subtracts the generator's baseline sensitivity to guide appearance; this assumption fails when the edited event interacts with another event in the same program (e.g., a camera shift that changes which object is visible during an action) or when the generator's fidelity to the guide degrades under the edit, in which case r_plan reflects the interaction or generator sensitivity rather than the isolated event. The generator-attributable residual r_gen measures synthesis-side error because it is computed on the unedited reference guide where the program is correct by construction; this assumption fails when the reference program itself is an imperfect rendering of the intended recording, in which case r_gen absorbs reference-program error rather than generator error. The replay violation indicator D measures whether a specified semantic event is realized in the generated video because replay deterministically checks requested actions and camera captures at sampled times; this assumption fails when a violation occurs between sampled times, in which case D reflects sampling coverage rather than event realization. The detector-sensitivity assumption A — that the replay detector's sensitivity is constant across reference and edited guides — fails when an edited guide makes the replay window miss the relevant event, in which case D reflects detector coverage rather than event realization; Phase 3b measures false-positive and false-negative rates on both reference and edited guides to check A.

PHASE 3b — Detector calibration
for each shot s and perturbation type t:
    measure false-positive rate and false-negative rate of replay_detector
    on reference guides Guide_0(s) and edited guides Guide_t^match(s)
    report per-type calibration; flag types where sensitivity differs by > 0.05

## Contribution

(1) A counterfactual program intervention protocol that augments CodeWorld-Bench with matched single-event program perturbation families and a fixed-generator re-rendering procedure, yielding a plan-attributable violation rate and a generator-attributable residual for each generator and coding-agent configuration. (2) A design principle for code-to-video and text-to-video evaluation: treating the specification as an intervention variable rather than an oracle is what makes agent-side and generator-side error components separable, and the single-event invariant plus fixed sampling configuration are the conditions under which that separation holds. (3) An extended CodeWorld-Bench evaluation grid covering counterfactual program variants across perturbation types, generators, and agent configurations, with per-type attribution breakdowns.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | CodeWorld-Bench reference programs, recordings, and agent-built guides; stratified subset of 50 shots covering all six task families | Provides paired programs, recordings, and existing pipeline failures |
| Primary metric | Plan-attributable violation rate r_plan (edited-minus-null-guide) with generator-attributable residual r_gen | Separates specification error from synthesis error |
| Baseline 1 | Untextured agent-built guides | Tests whether agent-built guides distort event realization |
| Baseline 2 | Reference-guide-only evaluation | Tests whether oracle guides hide plan-attributable error |
| Baseline 3 | Fixed-prompt compositional evaluation (T2V-CompBench) | Tests whether prompt-only evaluation misses program-level specification errors |
| Ablation-of-ours | Random multi-event program edits | Tests whether single-event isolation is necessary for attribution |
| Calibration control | Semantically null guide perturbation (same event, different seed/texture) | Estimates generator sensitivity to guide appearance |
| Synthetic validation | Injected known plan omission and known synthesis failure | Checks whether r_plan and r_gen recover injected magnitudes |

### Why this setup validates the claim

The design is falsifiable because it compares, on the same shots, generators, and sampling configuration, a reference guide, an agent-built guide, a controlled family of single-event program edits, and a semantically null guide-perturbation control. The untextured agent-built-guide baseline tests whether agent-constructed plans produce violations beyond those seen with the reference guide; the reference-guide-only baseline tests whether using the oracle guide as ground truth masks plan-attributable error; and the fixed-prompt compositional baseline tests whether prompt-level evaluation misses program-level specification errors. The ablation, random multi-event edits, tests whether the single-event invariant is actually doing the attribution work. The null-guide control estimates the generator's baseline violation rate under guide appearance variation, so r_plan is computed as edited-minus-null rather than edited-minus-reference and generator sensitivity to guide perturbation is subtracted out rather than absorbed into the plan-attributable term. The synthetic validation injects a known event omission into a program and a known synthesis failure into a generator, then measures whether r_plan and r_gen recover the injected error magnitudes, grounding the attribution claims empirically rather than relying on stated assumptions. The primary metric, r_plan, is the right detector because it subtracts the null-guide violation rate from the edited-condition rate under a fixed generator and sampling configuration, so a positive r_plan can only arise from the program edit rather than from synthesis stochasticity or guide appearance. The residual r_gen then anchors the synthesis-side error on the correct-by-construction reference guide, making the decomposition interpretable rather than a single undifferentiated error count.

### Expected outcome and causal chain

**vs. Untextured agent-built guides** — On a case where the coding agent omits or mis-specifies a requested event in the scene program, the untextured agent-built-guide baseline produces a guide that already lacks that event, so the generator faithfully renders the wrong plan and the violation is misattributed to synthesis. Our method instead applies a single-event edit to the reference program, re-renders a matched guide, holds the generator fixed, and subtracts the null-guide control, so the violation difference isolates the plan change. We expect a noticeable r_plan gap on action-swap and attribute-change subsets, with near-parity on camera-trajectory shifts where the agent rarely errs.

**vs. Reference-guide-only evaluation** — On a case where the reference program itself imperfectly renders the intended recording, the reference-guide-only baseline treats the guide as ground truth and therefore reports a low violation rate, absorbing the reference-program error into the generator-attributable residual. Our method instead computes r_gen on the unedited reference guide and r_plan from matched single-event edits minus the null-guide control, so reference-program error is separated from synthesis error. We expect r_gen to be non-trivial on shots with known reference-program imperfections while r_plan stays concentrated on the perturbed event types, revealing the misattribution the baseline hides.

**vs. Fixed-prompt compositional evaluation (T2V-CompBench)** — On a case where the prompt is compositional but the scene program encodes a different event ordering or object count, the fixed-prompt baseline produces a video that satisfies the prompt yet violates the program, and the baseline scores it as correct because it never inspects the program. Our method instead replays each generated video against the edited program and detects the specified violation, so program-level specification errors become visible. We expect a clear divergence on object-count-change and action-swap subsets, where prompt-only metrics stay high while r_plan rises, and parity on attribute changes that both prompt and program capture.

**vs. Random multi-event program edits (ablation)** — On a case where several events are edited at once, the multi-event ablation produces a violation difference that mixes the isolated event with interactions among the edited events, so r_plan no longer attributes to a single semantic change. Our method instead enforces the single-event invariant via AST diff and subtracts the null-guide control, so each perturbation type is isolated. We expect the multi-event ablation to show higher and less type-specific r_plan than the single-event protocol, confirming that single-event isolation is doing the attribution work.

**vs. Semantically null guide perturbation (calibration control)** — On a case where the generator's fidelity to the guide degrades under a camera-trajectory or object-count edit, the edited-minus-reference difference would flip because of guide appearance rather than event mis-specification. Our method instead subtracts the null-guide violation rate, so generator sensitivity to guide appearance is removed from r_plan. We expect the null-guide control to show non-zero violation rates on camera-trajectory and object-count subsets, and r_plan to shrink relative to the edited-minus-reference difference on those subsets.

**vs. Synthetic validation (injected known errors)** — On a case where a known event omission is injected into a program and a known synthesis failure is injected into a generator, the protocol should recover the injected magnitudes. Our method measures r_plan and r_gen on these synthetic cases and compares them to the injected error magnitudes. We expect r_plan to track the injected plan omission and r_gen to track the injected synthesis failure, with recovery error reported per perturbation type.

### What would falsify this idea

If r_plan is uniformly near zero across all perturbation types and generators, or if the single-event ablation produces the same r_plan pattern as random multi-event edits, then the claimed plan-attributable signal is not being isolated and the central attribution claim is wrong. A second falsifying pattern is r_plan rising equally on reference-guide and agent-built-guide conditions, or the null-guide control showing violation rates comparable to the edited-guide condition, which would indicate the metric is tracking generator noise or guide appearance rather than program semantics.

## References

1. CodeWorld-Bench: Evaluating Code-to-Video Pipelines from Scene Construction to Video Synthesis
