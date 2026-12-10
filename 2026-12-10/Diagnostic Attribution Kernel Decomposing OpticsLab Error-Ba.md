# Diagnostic Attribution Kernel: Decomposing OpticsLab Error-Bar Scores into Named Experimental Sub-Abilities

## Motivation

Benchmarks that report a single scalar per trial cannot say which experimental competence failed, so failure analysis becomes a separate post-hoc study rather than a scoring invariant; SciBench makes this structural gap explicit by treating its ten-way problem-solving-ability decomposition as an add-on user study layered on top of an aggregate 43.22% score, and OpticsLab inherits the same shape by reducing each trial to whether the reported error bars cover a hidden physical state. The root cause is that the simulator's hidden state is used only as an endpoint to compare against, discarding the per-step trajectory of which physical sub-operation (alignment, calibration, noise budgeting, damage avoidance, error propagation) the agent's action actually exercised — so the information needed for attribution is never emitted, and no scoring layer can recover it.

## Key Insight

Because OpticsLab's forward-physics engine deterministically maps each agent action to a known physical sub-operation and its hidden state, the residual between predicted and true state after each step is a locally identified signal for exactly one named sub-ability, making per-ability scores a scoring invariant rather than a post-hoc regression.

## Method

**What it is.** DAK (Diagnostic Attribution Kernel) is a scoring layer over OpticsLab that takes as input the per-trial action trace and the simulator's per-step hidden-state residuals, and outputs a vector of named experimental sub-ability scores plus the original scalar error-bar verdict, with the invariant that the vector's weighted aggregate reproduces the scalar. Inputs: action trace $a_{1:T}$, hidden states $s_{1:T}^{*}$, agent-reported result $\hat{y}\pm\sigma$. Outputs: sub-ability score vector $\mathbf{z}\in\mathbb{R}^K$ over a SciBench-style experimental taxonomy ($K=8$: alignment, calibration, noise budgeting, systematic-error control, damage avoidance, error propagation, unit/dimensional consistency, budget allocation), plus a per-ability exercised mask and a per-step identifiability flag.

**How it works.**

```pseudocode
# Phase 1: instrumented trace emission (simulator side)
for step t in 1..T:
    a_t = agent.action(t)
    (s_t, op_id_t) = simulator.step(a_t)      # op_id_t names the physical sub-operation exercised
    r_t = s_t* - s_t                            # hidden-state residual vector
    emit(t, op_id_t, r_t, budget_spent_t)

# Phase 2: per-step local sensitivity with identifiability check
for each emitted step:
    # Stack Jacobians for all op_ids active in this step (composite op_ids possible)
    J_t = simulator.jacobian(op_id_t)          # d(state)/d(action), analytic from the 4-layer engine
    # Identifiability diagnostic: condition number and rank of J_t
    cond_t = condition_number(J_t)
    rank_t = matrix_rank(J_t)
    # Project residual onto column space of J_t (identifiable subspace)
    r_parallel = J_t @ (J_t^+ @ r_t)           # component of r_t in col(J_t)
    r_perp = r_t - r_parallel                  # component outside col(J_t) (confounded)
    q_t = || J_t^+ r_t ||_2                     # locally identified action-error magnitude
    # Identifiability flag: emit named attribution only if residual is in identifiable subspace
    if rank_t == full_rank and cond_t < kappa_max and ||r_perp||_2 < eps_perp:
        ident_t = True
    else:
        ident_t = False

# Phase 3: attribution kernel (fixed, not learned)
for k in 1..K:
    S_k = { t : taxonomy_map(op_id_t) == k and ident_t == True }
    if S_k is empty:
        z_k = NULL                             # not exercised or not identifiable -> not scored, not imputed
    else:
        z_k = 1 - mean_{t in S_k} sigmoid( (q_t - tau_k) / beta_k )   # tau_k, beta_k per-ability calibration constants
# Confounded bucket: steps with ident_t == False are aggregated into a joint term z_confounded
# (not assigned to any named ability) and reported separately.

# Phase 4: consistency projection (scoring invariant)
w = pre_registered_weights                     # fixed before any evaluation
scalar_hat = sum_{k: z_k != NULL} w_k * z_k + w_confounded * z_confounded
report(scalar_hat, z, original_scalar_verdict, exercised_mask, identifiability_flags)
```

**Why this design.** We chose a closed-form Jacobian-based sensitivity $q_t$ over a learned attribution head because the forward engine is differentiable and analytic, so the local identification is exact rather than fitted, accepting the cost that DAK only applies to simulators exposing per-step state. We chose a fixed taxonomy mapping from physical sub-operation to named ability over letting an LLM label failures, because the mapping is a property of the simulator's op set and is auditable, accepting the cost that abilities not exercised in a trial receive NULL rather than an imputed score. We chose a pre-registered linear consistency projection over an unconstrained multi-head scorer, because it forces the vector to reproduce the scalar verdict and thereby prevents the attribution from drifting into a separate metric, accepting the cost that weights cannot be tuned post-hoc to improve apparent decomposition. We added an explicit per-step identifiability check (rank, condition number, and residual component outside the column space) because the forward engine's Jacobian is not guaranteed full-rank when multiple sub-operations are perturbed in one step; this check gates the named attribution so that only locally identifiable residuals contribute to $z_k$, and confounded residuals are reported in a separate joint term rather than arbitrarily split. This is not a variant of SciBench's post-hoc error categorization or of process-reward-model step scoring: SciBench's decomposition is a human user study applied after scoring, and PRM-style step rewards are learned per-step judgments with no invariant tying them back to the benchmark's own scalar; DAK's per-step quantity is an analytic residual projected through the simulator's Jacobian and constrained to sum back to the benchmark score.

**Why it measures what we claim.** The per-step residual norm $q_t$ measures the named sub-ability exercised by step $t$ because the assumption that the forward engine's Jacobian is full-rank on the exercised sub-operation and the residual lies in its column space makes the residual locally attributable to that operation alone; this assumption fails when two sub-operations are simultaneously perturbed in one step (e.g., a mount offset applied during a calibration sweep) or when $J_t$ is near-singular, in which case $q_t$ reflects their confounded sum rather than the single named ability, and the identifiability flag routes such steps to a joint confounded term instead of a named score. The consistency scalar $\hat{\text{scalar}}$ measures the benchmark's own scalar verdict because the assumption that the pre-registered weights equal the benchmark's aggregation rule makes the weighted sum identical to the original score; this assumption fails when the benchmark's verdict is a non-linear threshold on error-bar coverage, in which case $\hat{\text{scalar}}$ reflects a linear surrogate that agrees only up to the threshold boundary. The exercised mask measures which sub-abilities a trial actually tests because the assumption that each op_id maps to exactly one taxonomy entry makes the set $S_k$ the trial's true coverage; this assumption fails for composite op_ids, in which case the mask reflects the taxonomy's coarseness rather than the trial's coverage, and the confounded bucket records the unassigned portion.

## Contribution

(1) A diagnostic attribution kernel that converts OpticsLab's scalar hidden-state error-bar verdict into a vector of named experimental sub-ability scores, with a pre-registered linear consistency invariant tying the vector back to the original scalar. (2) A design principle: per-step simulator instrumentation with analytic Jacobian projection makes ability attribution a scoring invariant rather than a post-hoc analysis, demonstrated by the exercised-mask semantics that refuse to impute scores for unexercised abilities. (3) An instrumented trace format and public scoring layer that other hidden-state benchmarks can adopt to obtain decomposable failure profiles.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | OpticsLab tabletop-optics trials (20 topics, procedurally instantiated) | Hidden-state residuals and per-op Jacobians are exposed |
| Primary metric | Sub-ability attribution fidelity (z vs. injected-fault ground truth) | Directly tests whether named scores track the exercised ability |
| Secondary metric | Identifiability rate: fraction of steps with ident_t=True, and mean condition number per op_id | Quantifies when the Jacobian attribution is well-posed |
| Baseline | Scalar-only OpticsLab verdict | Represents the benchmark without any attribution layer |
| Baseline | SciBench-style post-hoc error categorization | Represents human/label-based decomposition applied after scoring |
| Baseline | Learned PRM step scorer on traces (2-layer MLP, hidden=256, trained on 5k step-level labels from a held-out split) | Represents fitted per-step attribution with no consistency invariant |
| Ablation-of-ours | DAK with uniform weights, no Jacobian projection (q_t = ||r_t||_2) | Isolates the contribution of sensitivity and consistency projection |
| Ablation-of-ours | DAK without identifiability gating (all steps assigned to named abilities regardless of rank/condition) | Isolates the effect of the confounded-bucket handling |

### Why this setup validates the claim

The central claim is that DAK's per-step analytic residual projected through the simulator Jacobian yields named sub-ability scores that (a) track which ability a trial actually exercises and (b) still reproduce the benchmark's own scalar verdict. OpticsLab is the right dataset because it is the only source here that emits per-step hidden states and a differentiable forward engine, which the method requires; without it the Jacobian step is undefined. The scalar-only baseline tests sub-claim (b) alone: it can be correct on the scalar while offering no decomposition, so if DAK's aggregate matches it while its vector is informative, the invariant holds without sacrificing the verdict. The SciBench-style post-hoc categorization tests sub-claim (a) against the closest existing decomposition, which assigns abilities after scoring by human study; if DAK's vector concentrates on the injected ability more sharply than post-hoc labels, the analytic attribution is doing work the human categorization cannot. The learned PRM baseline tests whether a fitted per-step scorer can match analytic attribution; if it drifts from the scalar verdict while DAK does not, the consistency projection is the differentiator. The ablation with uniform weights and no Jacobian projection isolates whether the sensitivity term and the pre-registered projection are each necessary: if the ablation's vector is flatter and its aggregate diverges from the scalar, both mechanisms are load-bearing. The ablation without identifiability gating isolates the effect of the confounded-bucket handling: if removing the gate degrades attribution fidelity on composite-op trials, the identifiability check is necessary. The primary metric, attribution fidelity against injected-fault ground truth, is the right one because it directly measures the property the method claims: that z_k rises for the ability whose sub-operation was perturbed and stays flat elsewhere. A metric like scalar accuracy would be blind to misattribution, since a method could reproduce the verdict with a scrambled vector. The secondary identifiability metrics report the condition number of J_t per op_id and the fraction of steps where the residual is confounded, providing a quantitative diagnostic of when the attribution is well-posed.

### Expected outcome and causal chain

**vs. Scalar-only OpticsLab verdict** — On a case where the agent mis-calibrates a detector during a noise-budgeting step, the baseline produces a single scalar error-bar verdict that flags the trial as failing but gives no indication which sub-operation caused it, because its mechanism collapses the whole trace into one number. Our method instead projects the per-step residual through the op's Jacobian and assigns the large q_t to the noise-budgeting ability, because the residual is locally identifiable to that sub-operation (ident_t=True, condition number below kappa_max), so we expect the scalar to agree with the baseline while the vector localizes the fault, giving parity on the scalar and a clear attribution signal on the failing subset.

**vs. SciBench-style post-hoc error categorization** — On a case where the agent applies a mount offset during a calibration sweep, the baseline produces a post-hoc label that assigns the failure to calibration because the human categorization keys on the last salient error, because its mechanism has no per-step residual to separate the two perturbed sub-operations. Our method instead reports a split between alignment and calibration with magnitudes reflecting the confounded residual, because the Jacobian exposes both op_ids and the taxonomy maps each to its own entry, and when the residual lies outside the identifiable subspace of either op the step is routed to the confounded bucket rather than arbitrarily split, so we expect the baseline to over-attribute to calibration while DAK shows a measurable alignment component or a confounded flag, with the gap concentrated on composite-op trials.

**vs. Learned PRM step scorer on traces** — On a case where a trial is short and the agent's steps are individually plausible but the accumulated error propagates past the error-bar threshold, the baseline produces step rewards that stay high because the learned scorer was fit on local step quality and never sees the benchmark's aggregation rule, because its mechanism has no invariant tying step scores to the scalar. Our method instead reproduces the scalar verdict by construction through the pre-registered weighted sum, because the consistency projection forces the aggregate to equal the benchmark score, so we expect the PRM baseline to disagree with the scalar on threshold-adjacent trials while DAK matches it, with the divergence concentrated near the error-bar boundary.

### What would falsify this idea

If DAK's attribution gain over post-hoc categorization is uniform across all sub-abilities rather than concentrated on trials where the predicted confound or threshold failure occurs, or if its weighted aggregate systematically diverges from the benchmark scalar on threshold-adjacent trials, or if the identifiability-gated version does not outperform the ungated ablation on composite-op trials, then the analytic attribution and consistency invariant are not doing what the claim requires and the idea is wrong.

## References

1. OpticsLab: Can LLM Agents Run Laboratory Experiments?
2. ScienceAgentBench: Toward Rigorous Assessment of Language Agents for Data-Driven Scientific Discovery
