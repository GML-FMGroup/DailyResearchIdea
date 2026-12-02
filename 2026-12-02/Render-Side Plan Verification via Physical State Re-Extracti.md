# Render-Side Plan Verification via Physical State Re-Extraction for Physically Grounded Video Generation

## Motivation

Existing physically grounded video generation pipelines verify physical plans only at the symbolic layer: DominoPlanner's PhyHarness executes and checks each code-tool plan against event specifications before routing numerical, structural, and appearance controls into a frozen generator, but never audits whether the rendered pixels still obey the verified plan. Because the generator is treated as an opaque executor, plan-to-pixel drift (e.g., a collision that the plan specifies but the video omits, or an object that penetrates a surface) is structurally invisible to the only verifier in the loop, so physical fidelity is bounded by generator capability with no mechanism to detect or repair it.

## Key Insight

Re-extracting physical state from the frozen generator's own rendered output and comparing it to the already-verified symbolic event specification yields a residual that is a valid plan-repair signal precisely because both sides are expressed in the same event vocabulary, making plan-to-pixel consistency a closed, checkable loop rather than an unverifiable claim.

## Method

**What it is.** RenderAudit is a render-and-verify loop that wraps a frozen video generator: it takes a verified symbolic plan and its routed controls from PhyHarness, renders a video, re-extracts physical state from that video, and computes an event-level residual against the plan's event specification, feeding that residual back into plan repair and control re-routing until plan-to-pixel consistency is satisfied or a budget is exhausted.

**Load-bearing assumption (stated explicitly).** The loop's validity rests on the assumption that a per-event-type extractor X can eventize rendered pixels into the same event vocabulary as the symbolic plan (trajectory, contact, deformation) accurately enough that the residual R_total reflects generator fidelity rather than extractor error, so that a zero residual is equivalent to the video exhibiting the verified events. This assumption is not taken for granted: X is calibrated per event type on verified-consistent renders of the same frozen generator, and the residual is expressed as a calibrated likelihood ratio against a null model of extractor noise, not a raw distance. Repair is additionally gated on a generator-capability check so that extractor blind spots and generator ceilings are separated from plan errors before R.repair is invoked.

**How it works.**

```pseudocode
INPUT: prompt p, verified plan pi = (events e_1..e_n, tools, params),
       frozen generators {G_c} across conditioning modes c,
       per-event-type extractors X = {X_traj, X_contact, X_deform},
       plan-repair policy R, budgets K=3 repair rounds, tau=event tolerance

# Phase 0: per-event-type extractor calibration (offline, once per generator)
#   For each event type t in {trajectory, contact, deformation}:
#     - Render N_cal = 512 verified-consistent plans with G_{c*} (same frozen generator)
#     - Run X_t on each render; fit a null noise model N_t (mean mu_t, std sigma_t)
#       over the per-event residual d_t(observed, spec) on these consistent renders
#     - Set per-event tolerance tau_t = mu_t + 3*sigma_t (3-sigma noise floor)
#   Store {mu_t, sigma_t, tau_t} for use in Phase 4.

# Phase 1: route controls (inherited from PhyHarness)
controls = PhyHarness.route(pi)          # numerical, structural, appearance
c*       = PhyHarness.choose_mode(controls)

for k in 0..K:
    # Phase 2: render with frozen generator
    v = G_{c*}.generate(p, controls)     # video, generator never updated

    # Phase 3: re-extract physical state from rendered pixels (per event type)
    state = {X_t(v) for t in {trajectory, contact, deformation}}
    observed_events = eventize(state)   # map state to same event vocabulary as pi

    # Phase 4: calibrated event-level residual against verified specification
    residual = {}
    for each e_i in pi.events:
        t = e_i.type                    # trajectory | contact | deformation
        raw = d_t(observed_events[e_i], e_i.spec)
        # calibrated likelihood ratio: how many noise-sigmas above the null
        residual[e_i] = max(0, (raw - mu_t) / sigma_t)
    R_total = max_i residual[e_i]        # worst-event calibrated residual (bottleneck)

    if R_total <= 1.0: break            # within 1 sigma of extractor noise floor

    # Phase 5a: generator-capability gate (separates plan error from generator ceiling)
    #   Render the same plan with P=4 perturbed control settings (e.g., +/-20% force,
    #   +/-1 frame contact timing) and recompute R_total for each.
    #   If min over perturbations of R_total >= R_total(current), the generator cannot
    #   render this event regardless of controls -> flag as generator-ceiling, do NOT repair.
    capability_ok = (min_{perturb} R_total_perturb < R_total)
    if not capability_ok:
        flag = "generator_ceiling"; break

    # Phase 5b: solver-feedback repair, re-invoke plan repair + re-route
    pi      = R.repair(pi, residual)    # edit tool params / event ordering
    controls = PhyHarness.route(pi)
    c*       = PhyHarness.choose_mode(controls)

OUTPUT: video v*, plan pi*, residual trace {R_total^k}, consistency flag
```

**Why this design.** We chose to close the loop at the *event* level rather than at the pixel or latent level because the symbolic plan already carries verified event specifications, so comparing like-to-like avoids introducing a second unverifiable learned comparator; the cost is that eventization must be defined per event type, which we fix to three types (trajectory, contact, deformation). We chose the worst-event residual `max_i` over a mean residual because physical plausibility fails if any single event is violated (a ball floating through a table is not averaged away by correct freefall elsewhere), accepting the cost that a single noisy extractor on one event can over-trigger repair. We chose to re-invoke the existing plan-repair policy `R` rather than train a new render-conditioned planner, because the residual is already in the plan's event vocabulary and can be consumed by the same solver-feedback interface used for symbolic training, accepting the cost that repair is bounded by the planner's original tool vocabulary. We chose a fixed budget K=3 over open-ended iteration to bound inference cost, accepting the cost that some plans terminate in a flagged-inconsistent state rather than a repaired one. We chose to calibrate the residual against a per-event-type null noise model (Phase 0) and to gate repair on a generator-capability check (Phase 5a) because the raw distance d_t conflates plan error, extractor noise, and generator incapacity; the cost is an offline calibration pass of 512 renders per event type and P=4 extra renders per repair round, which we accept to make the residual a valid repair signal. This differs from the closest prior, DominoPlanner, which verifies only symbolic plan executability and treats the frozen generator as opaque; a domain expert would not describe RenderAudit as a variant of DominoPlanner because the verifier now consumes the generator's rendered pixels and the generator participates as an audited component, not a terminal executor.

**Why it measures what we claim.** The computational quantity `R_total = max_i (d_t(observed_events[e_i], e_i.spec) - mu_t) / sigma_t` measures plan-to-pixel physical consistency because of the assumption that the per-event-type extractor X's eventization maps rendered pixels into the same event vocabulary as the verified specification and that the calibrated null noise model N_t captures extractor noise on verified-consistent renders, making a residual within 1 sigma of the noise floor equivalent to the video exhibiting the verified events; this assumption fails when the extractor systematically misses an event type (e.g., fast contact occluded by motion blur), in which case `R_total` reflects extractor blind spots rather than generator fidelity. The repair step `R.repair(pi, residual)` measures the causal contribution of plan-level errors to physical infidelity because of the assumption that the residual is attributable to plan/control choices rather than generator capacity, and the Phase 5a capability gate tests this assumption by checking whether any perturbed control setting reduces the residual; this assumption fails when the frozen generator cannot render a physically valid event regardless of controls, in which case the residual reflects a generator capability ceiling and repair is correctly flagged rather than silently retried. The consistency flag `R_total <= 1.0` measures whether the pipeline has closed plan-to-pixel consistency because of the assumption that the per-event tolerance tau_t is set from extractor noise on verified-consistent renders of the same frozen generator; this assumption fails under distribution shift to unseen materials, in which case the flag reflects calibration drift.

## Contribution

(1) RenderAudit, a render-and-verify loop that generalizes PhyHarness verification from the symbolic layer to the rendered-video layer by re-extracting physical state and computing an event-level residual against the verified specification. (2) A design principle that frozen-generator physical fidelity is auditable and repairable when the residual is expressed in the same event vocabulary as the plan, enabling plan repair and control re-routing without generator finetuning. (3) A residual-trace diagnostic that distinguishes plan-attributable from generator-attributable physical infidelity, exposing where the frozen generator's capability ceiling binds.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | DominoPlanner-100K multi-event plans | Verified symbolic plans with event specs to audit against |
| Calibration set | 512 verified-consistent renders per event type (trajectory, contact, deformation) from the same frozen generator | Sets per-event noise floor mu_t, sigma_t, and tolerance tau_t = mu_t + 3*sigma_t |
| Primary metric | Worst-event calibrated residual (R_total) | Bottleneck captures any single violated physical event, normalized by extractor noise |
| Baseline | DominoPlanner (symbolic-only verification) | Tests claim that pixel-level audit catches what plan check misses |
| Baseline | PhyT2V (prompt self-refinement) | Tests claim that event residual beats prompt-level correction |
| Baseline | No-repair single-pass render | Tests claim that the repair loop itself drives consistency |
| Baseline | Learned video-reward / CLIP-style physical-plausibility scorer | Tests claim that event-vocabulary residual is the operative signal vs. a generic pixel/latent verifier |
| Ablation-of-ours | Mean-residual instead of max-event | Tests claim that worst-event bottleneck is necessary |
| Ablation-of-ours | Raw extractor state fed to repair (no eventization) | Tests claim that like-to-like event comparison is the operative mechanism |
| Ablation-of-ours | Oracle-control render (ground-truth simulator controls fed to frozen generator) | Establishes generator capability envelope and separates plan-attributable from generator-attributable residual |

### Why this setup validates the claim

The central claim is that plan-to-pixel consistency improves specifically because a calibrated pixel-derived event residual is fed back into plan repair, not because the generator or prompt is merely better. DominoPlanner isolates this: it shares our symbolic plan and PhyHarness routing but never inspects rendered pixels, so any gap between it and RenderAudit on R_total is attributable to the audit loop rather than to plan quality or control routing. PhyT2V isolates a different sub-claim: it corrects at the prompt level without an event-vocabulary residual, so if our event-level residual is the operative signal, RenderAudit should beat it precisely on multi-event plans where a single mis-ordered or mis-parameterized event dominates. The learned video-reward baseline tests whether a generic pixel/latent verifier suffices; if RenderAudit does not beat it, the event-vocabulary residual is not the operative signal. The no-repair single-pass baseline bounds the contribution of the loop itself. The mean-vs-max ablation tests whether the bottleneck formulation is doing real work: if mean residual performs equally, our stated rationale for max is wrong. The no-eventization ablation tests whether the like-to-like event comparison is necessary: if raw extractor state fed to repair performs equally, the eventization step is not the operative mechanism. The oracle-control ablation establishes the generator capability envelope: on plans where repair exhausts K=3 rounds, it reports whether the residual is attributable to plan/control error or generator incapacity. The calibration study grounds the eventization equivalence: on a held-out set of simulator-rendered videos with known ground-truth events, we measure extractor event-detection precision/recall and residual noise per event type, and report the resulting tau_t per event type. The worst-event calibrated residual is the right metric because the claim is about physical plausibility, which fails catastrophically on any single violated event and is not averaged away — so a metric that could hide a floating-through-table event would not detect the predicted effect.

### Expected outcome and causal chain

**vs. DominoPlanner (symbolic-only verification)** — On a case where the plan is symbolically executable but the frozen generator renders a contact event late (e.g., a ball passing through a table before the solver-verified contact frame), DominoPlanner produces a video with no flag because it treats the generator as opaque and never re-extracts state. Our method instead eventizes the rendered pixels, measures a calibrated contact-time residual against the verified spec, and triggers plan repair, so we expect a concentrated gap on plans whose symbolic executability does not guarantee render fidelity — with parity on plans where the generator already renders events faithfully.

**vs. PhyT2V (prompt self-refinement)** — On a multi-event plan where one event (say deformation of a plasticine object) is under-parameterized, PhyT2V produces a plausible-looking but physically wrong video because its refinement operates on prompt text with no per-event residual to localize the error. Our method instead computes a per-event calibrated residual in the same vocabulary as the specification, localizes the failing event, and repairs its tool parameters, so we expect a noticeable gap on multi-event plans with one dominant violated event but parity on single-event simple-drop cases where prompt-level correction suffices.

**vs. No-repair single-pass render** — On a case where the initial control routing is slightly off (e.g., force magnitude too low for the specified trajectory), the single-pass baseline produces a video that drifts from the verified trajectory with no correction, because it stops at one render. Our method instead iterates render-extract-repair, so we expect the calibrated residual trace to drop monotonically across repair rounds and the final R_total to be materially lower than the single-pass value, with the largest gains on plans whose initial residual is highest.

**vs. Learned video-reward / CLIP-style physical-plausibility scorer** — On a multi-event plan where one event is violated but the overall video looks plausible, a generic pixel/latent scorer produces a high plausibility score with no per-event localization, because it has no access to the verified event vocabulary. Our method instead computes a per-event calibrated residual against the verified spec, so we expect RenderAudit to outperform the generic scorer precisely on plans with one dominant violated event, with parity on plans where the violation is visually obvious.

**vs. Oracle-control render (capability envelope)** — On plans where repair exhausts K=3 rounds, the oracle-control render (ground-truth simulator controls fed to the frozen generator) establishes whether the residual is attributable to plan/control error or generator incapacity. We expect the oracle-control residual to be low on plans within the generator's capability envelope and high on plans outside it, so that the Phase 5a capability gate correctly flags generator-ceiling cases rather than misattributing them to plan error.

### What would falsify this idea

If RenderAudit's improvement over DominoPlanner is uniform across all plan subsets rather than concentrated on plans where symbolic executability diverges from render fidelity, the audit loop is not doing what we claim. Likewise, if the mean-residual ablation matches the max-event version on the same subsets, the bottleneck formulation is not the operative mechanism; if the no-eventization ablation matches the full method, the like-to-like event comparison is not the operative mechanism; and if the oracle-control residual is high on plans where repair succeeds, the capability gate is not separating plan-attributable from generator-attributable residual.

## References

1. DominoPlanner: Making Physical Dynamics Programmable in Video Generation
