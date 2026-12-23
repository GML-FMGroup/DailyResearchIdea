# Drift-Conditioned KV Retrieval for Causal Video Diffusion Distillation

## Motivation

Causal Parallel Decoding Distillation (Causal PDD) controls long-horizon attention cost with a learned KV compressor and selector, but the selector receives gradients only through end-task distillation losses, so context relevance is never constrained under the causal student's own accumulated self-rollout distribution shift. Because the KV cache is the sole long-horizon consistency mechanism in Causal PDD and related causal distillation pipelines, retrieval errors and drift growth can reinforce each other silently and are invisible to teacher-referenced trajectory or distribution matching. This is a meta-level failure of teacher-referenced distillation: any long-horizon context mechanism optimized only by teacher-matching objectives is unverified precisely where the student diverges from the teacher.

## Key Insight

Retrieval relevance and closed-loop drift are jointly observable in the student's own rollout state, so a drift-conditioned bounded-error retrieval loss plus a drift-growth penalty makes the selector's relevance criterion and the student's stability a single coupled optimization target rather than two teacher-referenced surrogates.

## Method

**What it is.** Drift-Conditioned KV Retrieval (DCKR) augments single-stage Causal PDD [E2, E6] with two auxiliary objectives computed on the causal student's own long-horizon rollouts: a drift-conditioned bounded-error retrieval loss that trains the KV compressor/selector, and a closed-loop stability regularizer that penalizes growth of the student's accumulated drift as a function of retrieval error. Inputs are the causal student, its KV compressor/selector, and a buffer of the student's own rollout states; outputs are the same few-step autoregressive generator with a selector whose relevance criterion is tied to the student's error state.

**Load-bearing assumption (stated explicitly).** DCKR assumes that the student's accumulated drift `d_t` is a well-defined, retrieval-attributable scalar that can be estimated per chunk and used to scale the retrieval-error bound and to gate drift growth, so that penalizing `drift_growth` beyond `beta * err_t` actually credits or blames the KV selector. To make this assumption hold by construction, `d_t` is NOT a teacher-referenced distance; it is a student-internal, retrieval-attributable counterfactual discrepancy: the distance between the student's state produced with the retrieved (compressed/selected) KV context and the same student's state produced with full, uncompressed history, i.e. `d_t = ||s_t^{sel} - s_t^{full}||_2`. Because both branches are the same student at the same step, any difference is caused by the selector's context choice, not by 4-step truncation or causal-vs-bidirectional teacher mismatch. The stability term is likewise a counterfactual comparison (drift with selector vs. drift with full/oracle context), and the retrieval-error bound is a per-chunk adaptive bound calibrated on the student's own reconstruction-residual distribution rather than a fixed linear function of drift.

```pseudocode
# DCKR auxiliary objectives, added to the Causal PDD loss L_PDD
# L_total = L_PDD + lambda_ret * L_ret + lambda_stab * L_stab
# Hyperparameters: lambda_ret=0.1, lambda_stab=0.1, beta=1.0, kappa=2.0 (bound quantile)
# Rollout buffer: 4096 student rollouts, clip_len T=64 chunks, refreshed every 200 steps
# Calibration set: 512 student rollouts used to fit per-chunk residual quantiles

for each training iteration:
    # 1. Self-rollout buffer: causal student rolls out long clips with its own KV cache
    #    (no teacher states used for retrieval supervision)
    rollout = student.generate_long(clip_len=T, steps=4)
    states = rollout.latent_states          # s_1..s_T, student's accumulated state

    # 1b. Counterfactual drift: same student, retrieved KV vs. full uncompressed history
    #     d_t is retrieval-attributable by construction (both branches are the student)
    for t in sampled_positions:
        s_sel[t]  = student.step(states[:t], kv=selector(compressor(states[:t]), query=states[t]))
        s_full[t] = student.step(states[:t], kv=full_history(states[:t]))
        drift[t]  = ||s_sel[t] - s_full[t]||_2

    # 2. Drift-conditioned bounded-error retrieval loss (trains compressor/selector)
    for t in sampled_positions:
        history = states[:t]                # student's own past frames
        selected = selector(compressor(history), query=states[t])
        # reconstruct the student's current state from retrieved history only
        recon = history_decoder(selected)
        # bounded-error relevance: retrieval error must stay below an adaptive bound
        err_t = ||recon - states[t]||_2
        # per-chunk adaptive bound calibrated on the student's own residual distribution:
        # q_t = kappa-th quantile of err_t over the 512-rollout calibration set at chunk t
        bound_t = q_t + alpha * drift[t]    # alpha=0.5; q_t refit every 1000 steps
        L_ret += max(0, err_t - bound_t) ** 2

    # 3. Closed-loop stability regularizer (counterfactual drift-growth comparison)
    #    drift_growth_t = d_{t+1} - d_t ; retrieval_error_t = err_t
    #    penalize drift growth with selector beyond what retrieval error explains,
    #    measured against the full-context branch (oracle) drift growth
    for t in sampled_positions[:-1]:
        drift_growth_sel  = drift[t+1] - drift[t]
        drift_growth_full = ||s_full[t+1] - s_full[t]||_2   # oracle-context growth
        L_stab += relu(drift_growth_sel - drift_growth_full - beta * err_t) ** 2

    update student, compressor, selector with L_total
```

**Why this design.** We chose to supervise the selector with a reconstruction/consistency error computed on the student's own rollout states rather than on teacher rollouts, because teacher states are off the student's state distribution and would make the selector's relevance criterion blind to the drift the student actually accumulates, accepting the cost that self-rollout supervision is noisier and requires a rollout buffer. We chose a drift-scaled bounded-error hinge (`max(0, err_t - bound_t)^2`) over an unconstrained MSE because relevance should be bounded rather than minimized without limit, accepting the cost of two extra hyperparameters (`eps0`/`q_t`, `alpha`) that must be tuned per dataset. We chose to couple retrieval error to drift growth through a single ReLU hinge (`relu(drift_growth - beta * err_t)^2`) rather than a separate stability head, because the coupling is what makes the selector's relevance criterion and the student's stability one optimization target instead of two independent surrogates, accepting the cost that the regularizer can trade off retrieval quality against drift growth when `beta` is mis-set. We chose a counterfactual, student-internal drift estimate (`||s_t^{sel} - s_t^{full}||_2`) rather than a teacher-referenced distance, because only a same-student comparison isolates the selector's contribution from 4-step truncation and causal-vs-bidirectional teacher mismatch, accepting the cost of a second forward pass per sampled chunk. A domain expert would not describe this as a variant of Causal PDD [E2, E6] or of teacher-referenced self-rollout distillation, because the retrieval objective is conditioned on the student's own drift state and the stability term is an explicit closed-loop penalty on drift growth, neither of which exists in teacher-referenced distillation.

**Why it measures what we claim.** The retrieval error `err_t = ||history_decoder(selected) - states[t]||_2` measures bounded-error context relevance under the student's own state distribution because the assumption that reconstructing the current state from retrieved history is a sufficient statistic for what the selector should retrieve makes reconstruction error equivalent to relevance; this assumption fails when the current state contains information not recoverable from any past frame (e.g., a newly introduced object), in which case `err_t` reflects irreducible novelty rather than selector failure. The drift-scaled bound `bound_t = q_t + alpha * drift[t]` measures drift-conditioned tolerance because the assumption that tolerable retrieval error grows with accumulated retrieval-attributable drift makes the bound track the student's error state; this assumption fails when drift is non-monotone or resets (e.g., a scene cut), in which case the bound is mis-scaled. The stability term `relu(drift_growth_sel - drift_growth_full - beta * err_t)^2` measures closed-loop stability because the assumption that drift growth beyond the oracle-context branch is driven by retrieval error makes penalizing growth beyond `beta * err_t` equivalent to stabilizing the loop; this assumption fails when drift growth is caused by factors outside retrieval (e.g., quantization or few-step truncation), in which case the regularizer penalizes retrieval for drift it did not cause. The counterfactual drift `d_t = ||s_t^{sel} - s_t^{full}||_2` measures retrieval-attributable drift because the assumption that the two branches differ only through the KV context makes the discrepancy attributable to the selector; this assumption fails when the full-history branch itself is infeasible or when the selector's effect is masked by a dominant truncation error, in which case `d_t` under-estimates the selector's true contribution.

## Contribution

(1) A drift-conditioned bounded-error retrieval objective that trains the KV compressor/selector of a causal few-step video diffusion student on its own long-horizon rollout states, with a drift-scaled error bound rather than an unconstrained reconstruction loss. (2) A closed-loop stability regularizer that couples retrieval error to drift growth through a single hinge, making retrieval relevance and student stability one optimization target. (3) A self-rollout validation protocol that evaluates retrieval relevance under the student's accumulated state distribution rather than teacher rollouts.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | Causal PDD settings: text-to-video, camera-controlled I2V, depth-conditioned V2V | Matches the framework DCKR extends; stresses long-horizon drift. |
| Primary metric | Long-horizon consistency score at fixed 4-step NFE | Directly measures drift accumulation the regularizer targets. |
| Baseline | Causal PDD (single-stage, fixed KV compressor/selector) | Isolates the contribution of drift-conditioned retrieval supervision. |
| Baseline | Teacher-referenced self-rollout distillation | Tests whether student-state conditioning beats teacher-state conditioning. |
| Baseline | Causal PDD + unconstrained MSE retrieval loss | Isolates the bounded-error hinge from the drift scaling. |
| Ablation-of-ours | DCKR without the closed-loop stability regularizer | Isolates the drift-growth coupling term. |
| Diagnostic | Selector relevance precision/recall vs. ground-truth relevant frames on synthetic sequences with known drift | Validates the reconstruction-error-as-relevance proxy. |
| Diagnostic | Counterfactual drift `||s_t^{sel} - s_t^{full}||_2` vs. teacher-referenced drift | Validates retrieval-attributable drift attribution. |

### Why this setup validates the claim

The central claim is that conditioning the KV selector's relevance criterion on the student's own accumulated drift, and explicitly penalizing drift growth as a function of retrieval error, reduces long-horizon drift in few-step autoregressive video generation. Causal PDD is the right primary baseline because it is the exact framework DCKR augments; any gain over it must come from the two auxiliary objectives. The teacher-referenced baseline tests the specific sub-claim that student-state supervision is necessary, not merely extra supervision. The unconstrained-MSE baseline tests the bounded-error hinge, and the no-stability-regularizer ablation tests the closed-loop coupling. Long-horizon consistency at fixed 4-step NFE is the right metric because it is the quantity the regularizer is designed to move; if gains appear only on short clips or only in reconstruction loss, the mechanism is not doing what is claimed. The two diagnostics are load-bearing: the selector-relevance diagnostic directly measures whether `err_t` tracks true relevance under scene cuts and novel objects, and the counterfactual-drift diagnostic checks that `d_t` is retrieval-attributable rather than a teacher-mismatch artifact. Without these, a gain could be attributed to the wrong quantity.

### Expected outcome and causal chain

**vs. Causal PDD** — On a long camera-controlled I2V clip with viewpoint revisits, Causal PDD's selector retrieves history by a fixed criterion blind to the student's accumulating error, so stale or irrelevant frames enter the KV cache and visual drift compounds over chunks. DCKR instead trains the selector on the student's own rollout states with a drift-scaled bound, so retrieval tolerance adapts as drift grows and the stability term penalizes growth beyond what retrieval error explains. We expect a clear long-horizon consistency gap on revisits and extended clips, with near-parity on short clips where drift has not accumulated. Quantitative prediction: a 10–20% reduction in counterfactual drift growth on the high-drift subset (chunks t > 32) and <2% change on the low-drift subset (chunks t < 8).

**vs. Teacher-referenced self-rollout distillation** — On a clip where the student has drifted into a state the teacher never visits, a teacher-referenced selector is supervised on teacher states and therefore accepts history that is relevant to the teacher but not to the student, so the student's actual error state is never corrected. DCKR supervises the selector on the student's own states, so relevance is defined in the distribution the student occupies. We expect DCKR to show a larger advantage precisely on the drifted, long-horizon subset and little difference on early chunks. Quantitative prediction: the DCKR–teacher-referenced gap on the high-drift subset is at least 2× the gap on the low-drift subset.

**vs. Causal PDD + unconstrained MSE retrieval loss** — On a scene where the current state contains irreducible novelty not recoverable from any past frame, an unconstrained MSE pushes the selector to minimize reconstruction error without limit, over-fitting retrieval to noise and degrading the context it supplies. DCKR's bounded-error hinge stops penalizing once error falls below the drift-scaled bound, so novelty is not mistaken for selector failure. We expect DCKR to match the MSE variant on stable scenes but avoid its degradation on scene cuts and newly introduced objects. Quantitative prediction: on scene-cut clips, DCKR's long-horizon consistency exceeds the MSE variant by ≥5%, while on stable clips the two are within 1%.

**Diagnostic: selector relevance precision/recall** — On synthetic sequences with known ground-truth relevant frames and controlled drift, we measure selector precision/recall and compare to the reconstruction-error proxy. We expect the proxy to track relevance with high correlation (Spearman ρ > 0.7) on stable sequences and to degrade (ρ < 0.4) on scene-cut and novel-object sequences, quantifying the stated failure modes.

**Diagnostic: counterfactual vs. teacher-referenced drift** — We compare `||s_t^{sel} - s_t^{full}||_2` against teacher-referenced drift on the same rollouts. We expect the counterfactual drift to be lower-variance and to correlate more strongly with selector relevance than teacher-referenced drift, confirming retrieval attribution.

### What would falsify this idea

If DCKR's gain over Causal PDD is uniform across short and long clips rather than concentrated on the long-horizon, high-drift subset, or if removing the stability regularizer leaves long-horizon consistency unchanged, then the claimed drift-conditioned mechanism is not what produces the improvement and the idea is wrong. Additionally, if the selector-relevance diagnostic shows the reconstruction-error proxy does not track true relevance under scene cuts or novel objects, the bounded-error hinge is not measuring what it claims.

## References

1. Causal Parallel Decoding Distillation for Few-Step Autoregressive Video Generation
