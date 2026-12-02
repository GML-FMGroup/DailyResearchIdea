# Meter-Justified Compaction: Coupling Model-Owned Memory to the Resource Meter in a Freehand-Style Agent Harness

## Motivation

Freehand's design gives the model a shell, its own memory, and a meter, but treats the memory and the meter as independent model-managed components: nothing in the harness requires a memory-compaction decision to be justified against the meter's observed cost/latency trajectory, so the model can compact or retain context on grounds unrelated to the resource budget it is actually consuming. Because this gap is internal to the single Freehand branch and no sibling harness bridges it, the harness has no rule that rejects a compaction inconsistent with the current budget, leaving the 'own memory' and 'meter' primitives uncoupled at the mechanism level.

## Key Insight

A compaction decision is only resource-rational if it is admissible with respect to the meter's observed trajectory, so the harness can enforce an invariant that every accepted compaction must reduce projected cost-per-unit-remaining-progress below the pre-compaction projection, making memory policy auditable against the meter rather than delegated independently.

## Method

**What it is.** Meter-Justified Compaction (MJC) is a harness-level admission rule layered on Freehand's three primitives (shell, model-owned memory, meter). Its inputs are the model's proposed compaction action (which spans to evict, what summary to retain), the meter's recent trajectory of cost and latency per step, and a progress signal derived from the task's own success predicate; its output is either an ACCEPT of the compaction, a REJECT with the violated budget clause, or a RE-PLAN request that returns the model a counter-proposal constraint it must satisfy before retrying.

**Load-bearing assumption (stated explicitly).** The rule assumes that the model's self-stated remaining-steps interval `[remaining_min, remaining_max]`, recorded at compaction-proposal time, brackets the horizon the model will actually execute after acceptance, so that a projection built on it is a valid counterfactual against the no-op branch. This assumption can fail when the model revises its plan after acceptance (e.g., optimistic shortening after a phase shift), in which case the projection certifies a plan that is never executed. To make the assumption checkable rather than silent, the method (i) requires a two-sided interval instead of a point estimate and evaluates all admissibility clauses at the worst-case endpoint, and (ii) re-validates the accepted projection against the meter at the next step and revokes the compaction if realized cost exceeds the certified projection.

**How it works.**

```pseudocode
# state carried across steps
M        = meter trajectory [(cost_t, latency_t, step_t)]   # from Freehand meter
progress = task success predicate evaluated on current workspace  # 0/1 + partial
budget   = (C_max, L_max) supplied per episode

on model proposes compaction K (evict set E, retained summary S,
                               remaining_min, remaining_max):
    # 0. validate interval
    if remaining_min > remaining_max: return REJECT("invalid_interval")
    # 1. fit a local linear projection of marginal cost per unit progress
    c_hat, l_hat = slope_fit(M[-W:], progress[-W:])   # W = 8 steps, OLS
    # 2. project post-compaction resource use under K at worst-case horizon
    proj_cost_K    = c_hat * remaining_max
    proj_latency_K = l_hat * remaining_max
    # 3. compute pre-compaction projection under current context at same horizon
    proj_cost_0    = c_hat * remaining_max
    proj_latency_0 = l_hat * remaining_max
    # 4. admissibility clauses (worst-case over interval)
    if proj_cost_K > proj_cost_0:               return REJECT("cost_nondecreasing")
    if proj_latency_K > proj_latency_0:         return REJECT("latency_nondecreasing")
    if M.cum_cost + proj_cost_K > C_max:        return REJECT("budget_overrun")
    if M.cum_latency + proj_latency_K > L_max:  return REJECT("latency_overrun")
    # 5. audit trail
    log(K, c_hat, l_hat, remaining_min, remaining_max,
        proj_cost_K, proj_latency_K, clauses_passed)
    return ACCEPT(K)

on REJECT:
    return RE-PLAN(constraint = (proj_cost_K <= proj_cost_0) and
                                (proj_latency_K <= proj_latency_0))

on next step after ACCEPT(K):
    # re-validate certified projection against realized meter
    if M.cost_{t+1} - M.cost_t > proj_cost_K / remaining_max:
        revoke(K)  # restore evicted spans if available; log revocation
```

`remaining_min` and `remaining_max` are the model's own stated bounds on steps left after compaction, recorded at proposal time; they are not inferred by the harness. `slope_fit` is an ordinary least-squares fit over the last `W=8` meter points; no learned component is involved. The re-validation step compares the realized per-step cost increment against the certified per-step projection `proj_cost_K / remaining_max` and revokes on exceedance.

**Why this design.** We chose an admission rule over a learned memory controller because the motivation is a consistency invariant, not a prediction task, accepting that the rule can only reject or constrain, never invent a better compaction. We chose to require the model's own `remaining_min`/`remaining_max` interval in the projection rather than a harness-side estimator because the model already owns the memory decision and the interval is the natural place to expose its intent, accepting that a miscalibrated interval will be caught only by the cost/latency clauses and the next-step re-validation, not by the interval itself. We chose a local OLS slope over a window of 8 meter points rather than a global average because the meter trajectory is non-stationary across task phases, accepting higher variance in the projection when the window straddles a phase boundary. We chose REJECT-with-constraint over silent override because the Freehand design delegates decisions to the model, accepting an extra model turn per rejected compaction. This is not a variant of a router or controller over two sub-systems: the memory decision and the meter live on the same surface (the compaction action carries the projection that the meter must certify), and the rule is a closed-form admissibility check, not a learned scheduler.

**Why it measures what we claim.** `proj_cost_K - proj_cost_0` measures resource-consistency of a compaction because the assumption is that marginal cost per unit progress is locally linear over the window `W`, which makes the projection a valid counterfactual for the no-compaction branch; this assumption fails when the task phase changes inside the window, in which case the difference reflects phase drift rather than the compaction's effect. `remaining_min`/`remaining_max` measure the model's own intent about post-compaction horizon because the assumption is that the stated interval brackets the plan the model will follow; this fails when the model revises its plan after acceptance, in which case the projection certifies a plan that is no longer executed, and the next-step re-validation is the mechanism that detects this failure. The budget clauses `M.cum_cost + proj_cost_K <= C_max` measure budget adherence because the assumption is that the meter's cumulative reading is accurate up to the current step; this fails under meter under-reporting, in which case the clause certifies against a stale budget. The audit log measures auditable coupling because the assumption is that the logged clauses are the ones the harness actually enforced; this fails if any clause is bypassed, in which case the log reflects intended rather than actual policy.

## Contribution

['A harness-level admission invariant, Meter-Justified Compaction, that couples a Freehand-style model-owned memory to the resource meter by requiring every compaction to pass closed-form cost and latency admissibility clauses before acceptance.', 'A re-planning protocol in which a rejected compaction returns a projection constraint to the model, converting the meter from a passive readout into an active constraint on memory policy.', "An audit trail format that records, per compaction, the fitted marginal cost/latency slopes, the model's remaining-steps estimate, and the clauses passed, enabling post-hoc comparison of model-owned memory decisions against meter state."]

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | Freehand's five-domain suite, long-horizon tasks | Same surface as the harness we extend |
| Primary metric | Task success at equal or lower cumulative cost | Directly tests the consistency invariant claim |
| Baseline | Freehand (unmodified) | Isolates the admission rule's contribution |
| Baseline | Fixed-threshold compaction harness | Tests whether rule beats preset compaction triggers |
| Baseline | Freehand + harness-side remaining-steps estimator | Tests model-owned interval vs harness inference |
| Ablation-of-ours | MJC with silent override instead of REJECT-with-constraint | Tests whether delegation is load-bearing |
| Ablation-of-ours | MJC with point estimate instead of interval (no re-validation) | Tests whether the two-sided bound and next-step re-validation are load-bearing |
| Calibration study | Measure error between model-stated `remaining_min`/`remaining_max` and realized steps across the five domains | Grounds the load-bearing assumption empirically |
| Calibration study | Report distribution of OLS slope-fit residuals over the W=8 window | Grounds the linearity assumption empirically |

### Why this setup validates the claim

The central claim is that a closed-form admissibility rule over the meter trajectory, combined with the model's own stated horizon interval, produces compactions that are resource-consistent — i.e., never increase projected cost or latency per unit progress — without overriding the model's memory decisions. The design is falsifiable only if each baseline isolates one sub-claim. Unmodified Freehand tests whether the rule adds anything at all beyond the model's native compaction choices. The fixed-threshold harness tests the sub-claim that a preset compaction trigger is exactly the kind of "cage" Freehand warns about, so MJC should gain most where compaction timing matters most (long-horizon, phase-shifting tasks). The harness-side-estimator baseline tests the sub-claim that exposing the model's own `remaining_min`/`remaining_max` interval is the right place to anchor the projection rather than inferring horizon from meter history. The silent-override ablation tests whether the REJECT-with-constraint channel — preserving model ownership — matters versus a harness that just forces a compaction. The point-estimate ablation tests whether the two-sided bound and next-step re-validation are load-bearing for the invariant. The calibration studies ground the two assumptions (horizon bracketing and local linearity) that the projection relies on. Success-at-equal-or-lower-cost is the right primary metric because the claim is about resource consistency, not raw capability: if MJC improves success but raises cost, the invariant is not being enforced; if it lowers cost but also lowers success, the rule is over-rejecting. Only the conjunction is diagnostic.

### Expected outcome and causal chain

**vs. Freehand (unmodified)** — On a case where the model proposes a compaction mid-task after a phase shift (e.g., finishing exploration and starting implementation), unmodified Freehand accepts the compaction because its only gate is the model's own judgment, so it evicts spans that were cheap to keep and pays a re-reading cost in later steps. Our method instead projects post-compaction cost against the no-op branch using the local meter slope at the worst-case horizon endpoint, rejects when the projection is non-decreasing, and returns a constraint the model must satisfy before retrying. We expect a noticeable gap on long-horizon subsets with visible phase boundaries, and near-parity on short single-phase tasks where the projection window never straddles a shift.

**vs. Fixed-threshold compaction harness** — On a case where the task's cost-per-step is rising but still well under any preset threshold, the fixed-threshold harness defers compaction past the point where eviction would have helped, then compacts abruptly when the threshold trips, producing a latency spike. Our method instead accepts compaction earlier when the meter slope shows the no-op branch is more expensive, because the rule reads the trajectory rather than a static cutoff. We expect lower cumulative cost and shorter tail latency on rising-cost subsets, with parity on flat-cost subsets where the threshold happens to coincide with the slope-based decision.

**vs. Freehand + harness-side remaining-steps estimator** — On a case where the model has privately revised its plan to a shorter horizon but the harness's estimator extrapolates from past step counts, the harness-side estimator over-projects remaining work and rejects compactions the model actually needs, forcing extra turns. Our method instead uses the model's own stated `remaining_min`/`remaining_max` interval, so the projection matches the plan the model will execute, and the constraint returned on rejection is one the model can actually satisfy. We expect fewer rejection-retry turns and a smaller gap between projected and realized cost on plan-revision subsets, with parity when the model never revises.

**vs. MJC with point estimate (no re-validation)** — On a case where the model submits an optimistic point estimate that is shorter than the realized horizon, the point-estimate variant accepts a compaction whose projection is certified against a fictional horizon, and no next-step check catches the mismatch. Our method instead requires the interval and re-validates the certified per-step projection against the realized meter increment, revoking on exceedance. We expect the point-estimate variant to show higher realized cost on plan-revision subsets and a higher rate of accepted-but-revoked compactions, with parity on subsets where the model's estimate is accurate.

### What would falsify this idea

If MJC's gain over unmodified Freehand is uniform across subsets rather than concentrated on long-horizon phase-shifting tasks — and if the silent-override ablation matches MJC's success and cost — then the admission rule is not doing the consistency work the claim attributes to it, and the mechanism is wrong. A second falsifier: if the harness-side-estimator baseline matches MJC on plan-revision subsets, the model-owned interval is not load-bearing and the design rationale collapses; a third: if the calibration study shows the model's stated interval rarely brackets realized steps and the next-step re-validation rarely fires, the load-bearing assumption is empirically false and the projection is not a valid counterfactual.

## References

1. Freehand: The Bitter Lesson Comes to Agent Harnesses
