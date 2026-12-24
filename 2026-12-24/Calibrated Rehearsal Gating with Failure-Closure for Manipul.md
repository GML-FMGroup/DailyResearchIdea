# Calibrated Rehearsal Gating with Failure-Closure for Manipulation World Models

## Motivation

WorldRUA and ReViWo both treat world-model fidelity or plan sufficiency as the lever for safe manipulation, but WorldRUA's rehearsal gate certifies a step safe from a point estimate of model behavior and has no explicit closure rule when the model cannot certify, so unmodeled contact dynamics can pass the gate and certification failure has no bounded safe response. The root cause is structural: plan sufficiency defines how much to model, not how much model error the safety decision can tolerate, leaving the mapping from predictive uncertainty to a safe action subset undefined across both branches.

## Key Insight

Because manipulation safety is a per-step binary predicate over contact outcomes, splitting each rehearsed step's predictive error into an exchangeable conformal quantile on the contact-relevant residual and a closed-form fallback triggered whenever that quantile exceeds the task margin makes the executed action set sound under model error rather than under an assumed point-prediction accuracy.

## Method

**What it is.** CRG-World (Calibrated Rehearsal Gating with Failure-Closure) wraps WorldRUA's foveated world-model rehearsal: it takes a candidate manipulation program, the world model's predicted contact trajectories and a held-out calibration set of rehearsed steps with realized outcomes, and outputs either a certified action subset to execute on the robot or an explicit abstention routed to a bounded fallback (halt, conservative retreat, re-plan).

**How it works.**

```pseudocode
# Inputs: program P, world model W (foveated, persistent),
# calibration set C = {(s_i, a_i, y_i, r_i, c_i)} with realized contact outcome y_i
#   and contact-context descriptor c_i = (stiffness_proxy, contact_force_regime, gripper_state),
# task safety margin eps_task, fallback policy F_fb,
# target miscoverage alpha = 0.05, online step size gamma = 0.01,
# context-support radius tau = 0.5 (in standardized descriptor units)

Phase 1 - Contact-relevant residual extraction
for each rehearsed step (s, a) in P:
    y_hat, sigma_hat = W.predict_contact(s, a)        # foveated prediction + ensemble std
    r = |y - y_hat| / (sigma_hat + 1e-6)             # normalized residual on contact channel
    c = contact_context(s, a)                         # stiffness proxy, force regime, gripper state

Phase 2 - Online adaptive conformal calibration (per scene, updated every step)
# Initialize alpha_t = alpha; maintain running quantile q_hat over residuals in C
q_hat = quantile_{1-alpha_t}( {r_i : (s_i,a_i,y_i,r_i,c_i) in C} )
# After each realized deployment step (s_t, a_t, y_t):
#   compute r_t = |y_t - y_hat_t| / (sigma_hat_t + 1e-6)
#   update alpha_{t+1} = alpha_t + gamma * (alpha - 1{r_t > q_hat_t})
#   append (s_t, a_t, y_t, r_t, c_t) to C; recompute q_hat lazily every K=50 steps

Phase 3 - Per-step certification with context-support check
for each rehearsed step (s, a) in P:
    c = contact_context(s, a)
    # Context-support check: if c is outside the support of C, force abstention
    if min_{i in C} ||c - c_i|| > tau:
        abstain; record uncertainty witness (contact channel, sigma_hat, context_out_of_support)
        continue
    bound = y_hat + q_hat * (sigma_hat + 1e-6)       # calibrated upper envelope
    if bound <= eps_task and y_hat >= -eps_task:
        certify a into A_safe
    else:
        abstain; record uncertainty witness (contact channel, sigma_hat)

Phase 4 - Closure rule on abstention
if A_safe covers the next required step:
    execute A_safe on robot
else:
    invoke F_fb in priority order:
        (i)  re-plan P in W restricted to A_safe
        (ii) conservative retreat to last certified state
        (iii) halt and request active-camera query (WorldRUA's existing mechanism)

Phase 5 - Persistent model update
append (s, a, y_realized, r, c) to C; recompute q_hat lazily every K=50 steps
```

**Why this design.** We chose split conformal calibration over a learned uncertainty head because the safety predicate is a threshold on realized contact error, and conformal quantiles give a distribution-free coverage statement on that exact residual without assuming a parametric error model, accepting the cost that q_hat is only valid under exchangeability between calibration and deployment steps and must be refreshed when the scene distribution shifts. We chose a closed-form priority-ordered closure rule (re-plan, retreat, halt) over a learned fallback controller because the fallback must be bounded and auditable at the moment of abstention, accepting the cost that retreat may be conservative and reduce task throughput. We chose to gate on the contact channel only rather than the full foveated prediction because safety is determined by contact outcomes, accepting the cost that non-contact prediction errors are ungated. A domain expert would not describe this as a variant of WorldRUA: WorldRUA's plan-sufficiency criterion decides where to model precisely, whereas CRG-World adds an exchangeability-calibrated decision boundary and a closure map that WorldRUA's rehearsal gate does not contain; nor is it a variant of ReViWo, which changes representation invariance rather than the uncertainty-to-safe-action-set mapping.

**Why it measures what we claim.** The normalized contact residual r measures per-step model error on the safety-relevant channel because the assumption that calibration and deployment steps are exchangeable makes the empirical quantile q_hat a valid upper envelope on the realized contact error; this assumption fails when the deployment scene contains contact dynamics absent from C (e.g., a novel object stiffness), in which case q_hat reflects the calibration set's error distribution rather than the deployed step's true error and the gate can certify an unsafe step. The calibrated bound y_hat + q_hat*sigma_hat measures the safety margin condition because the assumption that the task margin eps_task is a sufficient threshold on contact deviation makes bound <= eps_task equivalent to the step being safe; this assumption fails when safety depends on multi-step compounding rather than per-step contact deviation, in which case the bound reflects single-step safety rather than trajectory safety. The abstention event measures certification failure because the assumption that the contact channel is the only uncertainty source makes a bound violation equivalent to an uncertifiable step; this assumption fails when a non-contact channel (e.g., gripper slip) drives failure, in which case abstention reflects contact-channel uncertainty only. The closure-rule invocation measures bounded safe response because the assumption that the priority order (re-plan, retreat, halt) always terminates in a certified state makes the fallback bounded; this assumption fails when no certified state is reachable, in which case the rule reflects a halt rather than a safe recovery. The context-support check measures out-of-distribution contact regimes because the assumption that the contact-context descriptor c is a sufficient statistic for the contact dynamics makes min_{i in C} ||c - c_i|| > tau equivalent to the step being outside the calibration support; this assumption fails when the descriptor omits a relevant contact variable (e.g., surface friction), in which case the check reflects descriptor-space distance rather than true dynamics shift. The online update alpha_{t+1} = alpha_t + gamma*(alpha - 1{r_t > q_hat_t}) measures adaptive coverage maintenance because the assumption that the step size gamma is small enough for the quantile to track slow distribution shift makes the running miscoverage rate converge to alpha; this assumption fails when the shift is abrupt (e.g., a sudden object-stiffness change), in which case the update reflects a lagged quantile rather than the current error distribution.

## Contribution

["CRG-World, a rehearsal-gating framework that couples a split-conformal calibrated contact-error bound to WorldRUA's foveated world-model rehearsal and defines an explicit priority-ordered closure rule mapping certification failure to bounded safe fallbacks.", 'A design principle: safety certification for world-model-based manipulation should be defined on an exchangeability-calibrated residual quantile over the contact channel rather than on point-prediction plan sufficiency, with abstention as a first-class outcome.', "A calibration protocol that reuses the persistent world model's rehearsal history as the conformal calibration set, refreshing the quantile lazily as the scene evolves."]

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | RoboTwin 2.0 manipulation tasks | Matches WorldRUA's reported evaluation environment |
| Dataset | Meta-world (viewpoint-disturbance subset) | Cross-benchmark check of unsafe-execution rate |
| Dataset | Real ALOHA robot (novel-object-stiffness subset) | Tests shift beyond simulator priors |
| Primary metric | Unsafe-execution rate at fixed task success | Directly measures the certification claim |
| Secondary metric | Empirical coverage of the calibrated bound per subset (standard vs. novel-contact) | Diagnoses where the conformal bound under-covers |
| Baseline | WorldRUA | Tests value of calibrated gating over rehearsal alone |
| Baseline | Raw ensemble-std threshold | Tests conformal calibration versus uncalibrated uncertainty |
| Baseline | No-abstention execution | Tests whether abstention itself drives safety gains |
| Baseline | Learned uncertainty head trained on the same calibration residuals | Tests whether distribution-free calibration is the source of gain |
| Ablation-of-ours | CRG-World without closure rule | Isolates the fallback-closure contribution |
| Ablation-of-ours | CRG-World with static q_hat (no online update, no context-support check) | Isolates the adaptive-calibration contribution |

Calibration-set construction protocol: the exchangeability unit is a (scene, task, contact-type) triple. For each scene we collect 512 rehearsed steps with realized contact outcomes from the world model plus 64 robot rollouts for validation; the calibration set is split 80/20 into calibration and held-out deployment steps. We report empirical coverage on held-out deployment steps separately for the standard subset and the novel-contact-dynamics subset, and include a diagnostic plot of the residual distribution shift (histogram of r on calibration vs. deployment steps) and the conditional coverage gap when coverage deviates from 1-alpha. Collection cost is estimated at ~2 GPU-hours per scene for rehearsal and ~1 robot-hour per scene for rollouts, within a 3-6 month budget; a pilot run on 5 RoboTwin 2.0 tasks validates feasibility before full evaluation.

### Why this setup validates the claim

The central claim is that a distribution-free calibrated bound on the contact channel, combined with a bounded closure rule, converts a rehearsal gate into a safety guarantee at the moment of execution. RoboTwin 2.0 is the right substrate because WorldRUA already reports 90.6% episode success there, so any safety gain cannot be attributed to a weaker task distribution; Meta-world and the real ALOHA setup extend the claim beyond a single simulator and expose the shift regimes where the exchangeability assumption is stressed. The four baselines isolate four distinct sub-claims. WorldRUA tests whether calibrated gating adds anything beyond the existing plan-sufficiency rehearsal gate; the raw ensemble-std threshold tests whether conformal calibration is doing work rather than merely thresholding uncertainty; no-abstention tests whether the safety gain comes from abstaining at all rather than from the specific calibrated decision boundary; the learned uncertainty head tests whether the distribution-free guarantee, rather than any uncertainty estimate, is the source of gain. The ablations remove the closure rule and the adaptive calibration respectively, so if unsafe executions rise without either, the corresponding component — not the gate alone — is responsible. Unsafe-execution rate at fixed task success is the correct primary metric because the method's claim is about the uncertainty-to-safe-action-set mapping, not about raw task competence; a method that abstains on everything would look safe but would fail the fixed-success constraint, so the metric cannot be gamed by over-abstention. The per-subset coverage diagnostic is the direct check on the load-bearing exchangeability assumption: if coverage on the novel-contact subset falls below 1-alpha, the bound is under-covering exactly where the causal story predicts.

### Expected outcome and causal chain

**vs. WorldRUA** — On a case where a rehearsed step's contact prediction is confidently wrong because the deployed object has stiffness absent from the scene's prior contacts, WorldRUA executes the step because its plan-sufficiency criterion decides only where to model precisely and has no calibrated residual envelope to compare against the task margin. Our method instead computes the normalized contact residual against a held-out calibration set and abstains when the calibrated upper bound exceeds eps_task, routing to the closure rule. We expect a noticeable gap in unsafe-execution rate concentrated on novel-contact-dynamics subsets, with near-parity on the standard RoboTwin 2.0 subsets where WorldRUA already succeeds.

**vs. Raw ensemble-std threshold** — On a case where the ensemble happens to agree on a wrong contact prediction, the raw threshold certifies the step because sigma_hat is small and the uncalibrated bound never reflects the calibration set's realized error tail. Our method instead uses the split-conformal quantile q_hat, which is set by the empirical residual distribution rather than by ensemble spread, so a confidently wrong prediction still produces a large normalized residual and a bound violation. We expect the raw-threshold baseline to show unsafe executions precisely on low-sigma, high-error steps, and our method to close that gap while abstaining at similar overall rates.

**vs. No-abstention execution** — On a case where a contact step is genuinely uncertifiable, the no-abstention baseline executes it and fails at the contact, because it has no mechanism to convert uncertainty into a bounded response. Our method instead abstains and invokes the priority-ordered closure rule, re-planning within the certified subset or retreating to the last certified state. We expect the no-abstention baseline to show the highest unsafe-execution rate on the hardest contact subsets, and our method to show a clear reduction there, with the cost appearing as a modest task-success dip that the fixed-success constraint keeps visible.

**vs. Learned uncertainty head** — On a case where the calibration residuals are heavy-tailed, a learned uncertainty head trained on the same residuals can fit the tail but has no distribution-free coverage statement and may overfit the calibration set. Our method instead uses the empirical quantile directly, so the bound is set by order statistics rather than by a parametric fit. We expect the learned head to match our method on the standard subset but to show higher unsafe-execution rate on the novel-contact subset where the tail shifts, and we report the coverage gap for both.

### What would falsify this idea

If the unsafe-execution reduction is uniform across all subsets rather than concentrated on the novel-contact-dynamics and low-sigma-high-error subsets where the predicted failure modes live, then the calibrated bound is not doing the work the causal story claims. Likewise, if removing the closure rule leaves unsafe-execution rate unchanged, the safety gain comes from abstention alone and the closure map is not the mechanism; and if empirical coverage on the novel-contact subset falls below 1-alpha without the context-support check firing, the exchangeability assumption is violated in a way the method does not detect.

## References

1. WorldRUA: Zero-Shot Robot-Use Agents with a Built-in World Model
