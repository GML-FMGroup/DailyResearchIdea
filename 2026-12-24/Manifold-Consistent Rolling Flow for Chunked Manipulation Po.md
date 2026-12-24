# Manifold-Consistent Rolling Flow for Chunked Manipulation Policies

## Motivation

Parallel-denoised action-chunk pipelines such as OneFlow advance staggered chunks in one forward pass and patch them with the latest observation, but nothing in that pipeline guarantees that a chunk executed after streaming alignment and parallel reconstruction still lies on the pretrained flow policy's denoising manifold; replanning boundaries are therefore treated as independent denoising stages. This is a structural gap in the shared rolling-pipeline mechanism rather than a tuning issue: the executed chunk and the next parallel-denoised chunk can drift to different noise levels or score fields, so closed-loop temporal consistency is left unconstrained precisely where the observation update perturbs the chunk. The same failure recurs across any amortized or chunked flow policy (OneFlow being the concrete instance), where efficiency is gained by decoupling denoising stages that the pretrained policy implicitly couples.

## Key Insight

The pretrained flow policy defines a single denoising vector field over the joint (action, noise-level) space, so the executed chunk and the next staggered chunk are consistent exactly when their predicted velocity/score fields agree at the shared action horizon and matched noise level, making cross-boundary manifold consistency an enforceable field-agreement invariant rather than an emergent property of streaming alignment.

## Method

**What it is.** Manifold-Consistent Rolling Flow (MCRF) wraps a pretrained flow-based manipulation policy (e.g., the OneFlow rolling pipeline) and adds a cross-boundary manifold-consistency regularizer: given the rolling pipeline's staggered action chunks, their noise levels, and the latest observation, MCRF produces executed actions whose overlapping horizons agree with the pretrained policy's denoising trajectory, and it returns a per-step consistency residual used for both training-time fine-tuning and inference-time correction.

**Load-bearing assumption (stated explicitly).** MCRF assumes that the pretrained flow policy's velocity field v_theta(a, t, o) is a single-valued, noise-level-conditioned sufficient statistic for its denoising manifold, so that agreement of v_theta at a shared noise level between the executed chunk and the staggered next chunk is equivalent to both chunks lying on the same denoising trajectory. This assumption fails when the policy is multi-modal and the two chunks legitimately follow different modes, in which case the residual reflects mode disagreement rather than inconsistency. To make the assumption testable rather than assumed, the residual below is computed at a shared noise level t* (not at t=0 vs. t_next) and is gated by a mode-agreement check, and a diagnostic (on-manifold vs. off-manifold perturbations) is run before any task-success claim.

**How it works (pseudocode).**
```pseudocode
# Inputs: pretrained flow policy v_theta(a, t, o); rolling pipeline state
#   chunks C_1..C_K at staggered noise levels t_1..t_K; latest obs o_t;
#   horizon H; overlap W; regularizer weight lambda; correction steps M;
#   shared comparison noise level t* (default 0.5); mode-agreement tolerance tau
# Output: executed action a_exec; consistency residual r_t

for each replanning step t:
    # 1. OneFlow parallel advance (unchanged core)
    C_1..C_K = parallel_denoise(v_theta, C_1..C_K, t_1..t_K, o_t)

    # 2. Streaming alignment: slide chunks along horizon
    C_1..C_K = slide(C_1..C_K, shift=1)

    # 3. Parallel reconstruction with latest observation
    C_1..C_K = reconstruct(v_theta, C_1..C_K, o_t)

    # 4. Cross-boundary manifold consistency on the overlap window W
    #    executed chunk C_exec (fully denoised, noise level 0) vs next chunk
    #    C_next at its current staggered noise level t_next
    a_overlap  = C_exec[:W]                 # actions to be executed now
    a_next     = C_next[:W]                 # same horizon in next chunk
    # Same-noise-level comparison: evaluate both chunks' fields at shared t*
    v_exec = v_theta(a_overlap, t_star, o_t)
    v_next = v_theta(a_next,    t_star, o_t)
    r_raw  = mean( || v_exec - v_next ||^2 )
    # Mode-agreement gate: only penalize when the two chunks' predicted
    # endpoints are within tolerance tau; otherwise treat as legitimate
    # multimodal branching and set residual to zero.
    e_exec = ode_endpoint(v_theta, a_overlap, t_star, o_t)
    e_next = ode_endpoint(v_theta, a_next,    t_star, o_t)
    gate   = 1[ || e_exec - e_next || <= tau ]
    r_t    = gate * r_raw

    # 5. Inference-time correction: M gradient steps on C_next overlap
    #    to pull it onto the executed chunk's denoising trajectory
    for m in 1..M:
        C_next[:W] -= eta * grad_{C_next[:W]} r_t

    # 6. Execute first action of C_exec; carry state forward
    a_exec = C_exec[0]
    execute(a_exec)

# Training-time fine-tuning of the pipeline (optional, small LR)
loss = L_task(v_theta) + lambda * mean_t r_t
update v_theta with loss
```

**Why this design.** We chose to enforce consistency as a velocity/score-field agreement at a shared noise level over the overlap window rather than as a direct action-space L2 penalty between chunks, because the pretrained flow policy's manifold is defined by its denoising field, not by raw action values; a raw action penalty would collapse the next chunk toward the executed one and destroy the policy's ability to react to the new observation, accepting the cost that field agreement requires evaluating v_theta twice per step. We chose inference-time gradient correction of only the next chunk's overlap (M steps) over retraining the whole pipeline from scratch, because OneFlow is designed to be universal for any pretrained flow policy and retraining would forfeit that property, accepting the cost of extra test-time compute proportional to M and W. We chose to apply the regularizer only on the overlap window W rather than the full horizon because only the overlap is shared between the executed and next chunk, avoiding over-constraining unshared future actions, accepting the cost that consistency is enforced locally rather than globally. This is not a variant of OneFlow's streaming alignment or parallel reconstruction: those operations slide and re-condition chunks but never compare the denoising fields of adjacent chunks, whereas MCRF adds an explicit cross-boundary field-agreement invariant and a correction step that OneFlow lacks; nor is it a generic diffusion-policy RL fine-tune such as DPPO, which optimizes task reward rather than cross-boundary manifold consistency.

**Why it measures what we claim.** The quantity r_t = gate * mean ||v_theta(a_exec, t*, o_t) - v_theta(a_next, t*, o_t)||^2 operationalizes cross-boundary manifold consistency under the assumption that the pretrained flow policy's velocity field is a sufficient statistic for its denoising manifold and that evaluating both chunks at a shared noise level t* aligns their denoising stages, so field agreement at matched noise level is equivalent to both chunks lying on the same denoising trajectory; this assumption fails when the policy is multi-modal and the two chunks legitimately follow different modes, in which case r_t reflects mode disagreement rather than inconsistency (the gate suppresses this case). The overlap window W operationalizes temporal consistency at replanning boundaries under the assumption that shared horizon actions are the locus where boundary inconsistency manifests; this assumption fails when inconsistency appears only beyond W, in which case r_t reflects local rather than global consistency. The inference-time correction step operationalizes restoration of manifold consistency under the assumption that gradient descent on r_t moves C_next toward the executed chunk's trajectory without leaving the policy's action manifold; this assumption fails when the gradient step is too large and pushes C_next off-manifold, in which case the correction reflects a trade-off between consistency and policy fidelity rather than pure consistency.

## Contribution

(1) A cross-boundary manifold-consistency regularizer for rolling staggered-noise flow pipelines that enforces velocity/score-field agreement between the executed chunk and the next parallel-denoised chunk at a matched noise level over the overlap window. (2) A design principle that replanning boundaries in amortized flow policies must be treated as coupled denoising stages rather than independent ones, with an inference-time correction step that preserves OneFlow's one-pass efficiency. (3) An optional training-time fine-tuning objective combining task loss with the consistency residual, applicable to any pretrained flow-based robot policy.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Simulated manipulation tasks with pixel observations | Tests long-horizon, multi-stage manipulation |
| Primary metric | Closed-loop task success rate | Directly measures policy execution quality |
| Baseline | OneFlow rolling pipeline | Isolates cross-boundary consistency contribution |
| Baseline | DPPO diffusion policy fine-tune | Tests task-reward fine-tuning alternative |
| Baseline | Raw action-space L2 regularizer | Tests manifold-aware consistency necessity |
| Baseline | Generic temporal-consistency regularizer at all horizons | Isolates boundary-specific contribution |
| Ablation-of-ours | MCRF without inference-time correction | Isolates correction-step contribution |
| Ablation-of-ours | MCRF without mode-agreement gate | Isolates multimodal-branching protection |
| Diagnostic | On-manifold vs. off-manifold perturbation r_t | Validates field-agreement equivalence assumption |

### Why this setup validates the claim

The design forms a falsifiable test because each baseline targets a distinct sub-claim of MCRF. OneFlow isolates the contribution of cross-boundary field agreement: if MCRF improves over OneFlow, the gain must come from the consistency regularizer, not the rolling pipeline itself. DPPO tests whether task-reward fine-tuning can substitute for manifold consistency; if MCRF matches or exceeds DPPO on long-horizon tasks, field agreement is a viable alternative objective. The raw action-space L2 regularizer tests the central design choice—velocity/score-field agreement versus direct action penalty—by exposing whether manifold-aware consistency is necessary. The generic temporal-consistency regularizer applied at all horizons tests whether the gain is specific to the replanning boundary rather than to temporal smoothing in general. The ablation removing inference-time correction isolates whether the gradient step or the regularizer alone drives performance, and the ablation removing the mode-agreement gate isolates whether the gate prevents collapse of legitimate multimodal branching. The diagnostic measuring r_t on known on-manifold versus off-manifold perturbations validates the load-bearing assumption that field agreement at a shared noise level is equivalent to trajectory consistency. Closed-loop task success rate is the right primary metric because it detects boundary inconsistency only when it propagates into execution failures; proxy metrics like chunk disagreement could improve without improving task outcomes. Together, these comparisons create a diagnostic pattern: MCRF should outperform where boundary inconsistency causes execution errors, while showing parity where it does not.

### Expected outcome and causal chain

**vs. OneFlow rolling pipeline** — On a case where the rolling pipeline's staggered chunks drift at replanning boundaries, OneFlow produces executed actions that jump between inconsistent denoising trajectories because streaming alignment and parallel reconstruction never compare adjacent chunks' velocity fields. Our method instead evaluates both chunks' velocity fields at a shared noise level t* and corrects the next chunk's overlap via gradient steps, pulling it onto the executed chunk's trajectory. We expect a noticeable success-rate gap concentrated on long-horizon tasks with frequent replanning, while showing parity on short-horizon tasks where boundary inconsistency rarely accumulates.

**vs. DPPO diffusion policy fine-tune** — On a case where task reward is sparse and boundary inconsistency causes compounding execution errors, DPPO produces policies that optimize reward but leave cross-boundary manifold disagreement unaddressed because its policy gradient objective does not explicitly penalize field mismatch between adjacent chunks. Our method instead adds a cross-boundary consistency residual to the fine-tuning loss and corrects the next chunk at inference, directly targeting the inconsistency. We expect MCRF to show a moderate advantage on tasks where boundary errors dominate, with smaller differences where reward signals are dense enough for DPPO to implicitly resolve inconsistency.

**vs. Raw action-space L2 regularizer** — On a case where the next chunk must react to a new observation while remaining on the policy's manifold, the raw L2 baseline produces next-chunk actions that collapse toward the executed chunk because an action-space penalty ignores the denoising field and destroys observation-driven adaptation. Our method instead enforces agreement between velocity fields at a shared noise level, preserving the policy's ability to react while maintaining trajectory consistency. We expect MCRF to outperform the L2 baseline on tasks requiring reactive adaptation, with the gap largest when observations change substantially between replanning steps.

**vs. Generic temporal-consistency regularizer at all horizons** — On a case where inconsistency is localized at replanning boundaries, the all-horizon regularizer over-constrains unshared future actions and blurs observation-driven adaptation across the full horizon. Our method instead restricts the residual to the overlap window W, targeting only the shared locus. We expect MCRF to outperform the all-horizon regularizer on tasks with frequent replanning and substantial observation change, with parity where boundary inconsistency is negligible.

### What would falsify this idea

If MCRF's gain over OneFlow is uniform across all task subsets rather than concentrated on long-horizon tasks with frequent replanning, or if the raw action-space L2 regularizer matches MCRF's performance, then the central claim that manifold-aware field agreement is necessary for boundary consistency would be wrong. Additionally, if the diagnostic shows that r_t does not separate known on-manifold from off-manifold perturbations, the load-bearing assumption that field agreement at a shared noise level is equivalent to trajectory consistency would be unsupported.

## References

1. Parallelizing Flows for One-Pass Action Generation
