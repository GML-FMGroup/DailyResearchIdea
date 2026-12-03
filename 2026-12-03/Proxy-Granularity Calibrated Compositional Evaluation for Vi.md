# Proxy-Granularity Calibrated Compositional Evaluation for Video Generation Pipelines

## Motivation

Video generation benchmarks evaluate a single artifact unit — final videos in Video-Bench, preference pairs in MJ-Video, proxy-conditioned videos in PrevisWorld — and never treat the generation pipeline as a compositional system whose stage scores must cohere with the end-to-end score. This structural omission means PrevisWorld's stage-level component diagnostics and MJ-Video/Video-Bench's end-to-end reward and MLLM scores live on incommensurable scales, so a scorer's output can shift with proxy granularity (L1 vs L3) without any change in the underlying creative goal, confounding attribution of credit to the code agent, harness, or generative backend.

## Key Insight

If stage scores are constrained to aggregate to the end-to-end score through an explicitly declared aggregation invariant, then the residual of that invariant under controlled proxy-granularity perturbation is a direct, identifiable signal of which pipeline component the end-to-end scorer is actually responding to.

## Method

**What it is.** We introduce COAX (Compositional Aggregation with Cross-granularity eXchange), a benchmark-side evaluation algebra and calibration protocol. Inputs: a set of tasks with fixed creative goals, per-task proxy renders at L1/L2/L3, end-to-end generated videos, and any end-to-end scorer S (reward model or MLLM judge). Outputs: per-task stage-score vectors, an aggregation residual, and a granularity-sensitivity profile that attributes score variation to named pipeline components.

**Load-bearing assumption (stated explicitly).** COAX assumes that the end-to-end scorer's output decomposes multiplicatively over the five named stage scores with weights that are constant across tasks and proxy levels, so that any within-task variation in end_score across L1/L2/L3 that is not predicted by the frozen log-linear stage model is attributable to scorer misattribution rather than to the stage scores themselves being non-identifiable or the generator changing regime. This assumption is load-bearing and is made explicit here; the calibration and verification story below is designed to test it.

**How it works.**

```pseudocode
# Phase 1: Stage decomposition under a fixed task
for task t in TASKS:                       # creative goal held constant
    for level L in {L1, L2, L3}:
        proxy = render_proxy(t, L)          # PrevisWorld-style Blender proxy
        video = generate(proxy, backend)    # omni-reference video model
        stage_scores[t, L] = {
            s_agent:  code_agent_evidence_score(t, L),   # from PrevisWorld protocol
            s_harness: harness_execution_fidelity(t, L),
            s_proxy:  proxy_geometry_fidelity(t, L),
            s_prompt: prompt_goal_alignment(t, L),
            s_backend: backend_render_quality(video),
        }
        end_score[t, L] = S(video, t)       # reward model or MLLM judge

# Phase 2: Declared aggregation invariant (multiplicative, log-linear)
# log end_score = b0 + sum_k w_k * log s_k ; weights w_k fit ONCE on a
# held-out calibration split, then FROZEN for all test tasks.
w = fit_loglinear(calibration_split, stage_scores, end_score)  # OLS on log scores, 40 tasks
residual[t, L] = log end_score[t, L] - (b0 + sum_k w_k * log stage_scores[t, L][k])

# Phase 3: Granularity-sensitivity calibration of S
# For each task, compare S's response across L1/L2/L3.
delta_S[t] = max_L end_score[t, L] - min_L end_score[t, L]
# Stage-side predicted variation:
delta_pred[t] = sum_k w_k * (max_L log s_k[t,L] - min_L log s_k[t,L])
# Calibration residual (the confound indicator):
confound[t] = delta_S[t] - delta_pred[t]

# Phase 4: Attribution under partial information
# Given a partial proxy (e.g., only L1 available), predict end_score and
# report the attribution interval implied by the frozen weights.
for partial in PARTIAL_CONFIGS:
    end_hat = b0 + sum_{k in observed(partial)} w_k * log s_k
    attribution_interval = [end_hat - tau, end_hat + tau]  # tau from calibration residual quantile
```

Hyperparameters: three proxy levels (L1/L2/L3) fixed by PrevisWorld; multiplicative aggregation chosen because scores are positive and scale-free; weights fit by ordinary least squares on log scores over a calibration split of 40 tasks; tau set to the 90th percentile of |confound| on calibration.

**Calibration and verification story (explicit).** To test the load-bearing assumption, we add two concrete controls inside the existing COAX structure:

1. **Regime-switch detector.** For each task t, compute a proxy-only probe: render the proxy at L1 and L3, and compute the backend's output-distribution divergence between the two generated videos using a held-out proxy-only probe (e.g., Fréchet distance in a fixed video feature space). If this divergence exceeds a threshold calibrated on the 40-task calibration split (90th percentile), flag task t as a regime-switch case. For flagged tasks, confound[t] is reported as a descriptive granularity-sensitivity profile only, not as a misattribution signal; for unflagged tasks, confound[t] retains its misattribution interpretation. This control is a conditioning variable in the confound computation, not a new mechanism.

2. **Disjoint-artifact stage scores.** To break the structural circularity that s_backend is computed on the same video S scores, we compute s_backend from a separate render of the same proxy at the same level (a second generation with a fixed seed offset), so that the backend score is computed on an artifact disjoint from the scored video. The other stage scores (s_agent, s_harness, s_proxy, s_prompt) are computed on the proxy, which is upstream of the scored video. This ensures that the stage model's inputs are not functions of the exact artifact S sees, making the residual identified even when the backend-proxy interaction is non-multiplicative.

3. **Per-task-family calibration.** Instead of a single global fit, we fit the log-linear weights separately for each task family (defined by input modality: text, image, video), using the same 40-task calibration split stratified by family. This addresses the calibration-transfer assumption by allowing family-specific elasticities while still freezing weights within each family for all test tasks.

**Why this design.** We chose a *declared multiplicative (log-linear) aggregation invariant* over a learned neural aggregator because a learned aggregator reintroduces exactly the opacity that MJ-Video's MoE reward model already exhibits — its 28 fine-grained criteria are combined by learned experts with no stated rule, so a reviewer cannot tell whether a score shift reflects a component or the aggregator; the multiplicative form is auditable and its weights are interpretable as elasticities, accepting the cost that genuinely non-multiplicative interactions will show up as residual rather than being absorbed. We chose to *freeze weights after calibration* rather than refit per task because per-task refitting would let the aggregator absorb granularity variation and destroy the confound signal, accepting the cost that cross-task heterogeneity inflates residuals. We chose a *paired granularity perturbation* (same task, L1 vs L2 vs L3) over comparing different tasks because only within-task pairing holds the creative goal fixed, which is precisely the control PrevisWorld establishes; the cost is that our calibration is only defined for tasks admitting all three proxy levels. A domain expert would not describe COAX as a variant of MJ-Video's reward modeling: MJ-Video learns a scorer to *produce* preference judgments, whereas COAX treats any scorer as a black-box instrument and *audits* whether its judgments decompose along the pipeline — the object of study is the scorer's calibration, not the scorer itself.

**Why it measures what we claim.** The aggregation residual `residual[t,L]` measures *unattributed pipeline contribution* because the assumption that stage scores are sufficient statistics for the end-to-end score under the multiplicative rule makes the residual equal to whatever the end-to-end scorer responds to that the named stages do not capture; this assumption fails when the backend's render quality interacts non-multiplicatively with proxy fidelity (e.g., a detailed L3 proxy that a weak backend degrades), in which case the residual reflects backend-proxy interaction rather than a missing component. The quantity `delta_S[t]` measures *scorer sensitivity to proxy granularity* because the assumption that the creative goal is held fixed across L1/L2/L3 makes any end-score change attributable to granularity alone; this assumption fails when the generator's behavior changes discontinuously between levels (e.g., L1 blockouts trigger a different generation mode), in which case delta_S reflects generator regime-switching rather than scorer sensitivity. The quantity `confound[t]` measures *scorer misattribution* because the assumption that stage-score variation predicts legitimate end-score variation under the frozen weights makes any excess variation evidence that the scorer is responding to something other than the declared stages; this assumption fails when the frozen weights were fit on a calibration split unrepresentative of the test task family, in which case confound reflects weight misspecification rather than scorer bias. The attribution interval under partial information measures *identifiability of component contribution* because the assumption that unobserved stage scores lie within the calibration residual quantile makes the interval a valid bound on the true end score; this assumption fails when partial-proxy tasks are systematically harder, in which case the interval under-covers and should be read as optimistic.

## Contribution

(1) COAX, a compositional evaluation algebra that constrains stage-level scores to aggregate to end-to-end video scores through a declared, auditable multiplicative invariant with frozen calibration weights. (2) A granularity-sensitivity calibration protocol that converts paired L1/L2/L3 proxy perturbations into a confound statistic, giving a concrete diagnostic for whether an end-to-end scorer (reward model or MLLM judge) attributes credit to the pipeline components it claims to evaluate. (3) An attribution-interval procedure that reports what component contribution remains identifiable when only partial previsualization information is available.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | PrevisWorld 205 tasks, L1/L2/L3 paired | Within-task pairing holds creative goal fixed |
| Primary metric | Granularity-sensitivity confound separation | Directly isolates scorer misattribution from legitimate variation |
| Baseline | MJ-VIDEO MoE reward model | Learned aggregator with no stated combination rule |
| Baseline | Video-Bench MLLM judge | Human-aligned but opaque cross-dimension scoring |
| Baseline | Naive additive stage-score aggregation | Tests whether multiplicative form matters at all |
| Ablation-of-ours | COAX with per-task refit weights | Removes frozen-weight confound signal |
| Ablation-of-ours | COAX without regime-switch detector | Tests whether conditioning on regime-switch is necessary |
| Ablation-of-ours | COAX with global vs. per-family calibration | Tests calibration-transfer assumption |

### Why this setup validates the claim

The central claim is that COAX can decompose an arbitrary black-box scorer's judgments along named pipeline stages and detect when the scorer responds to something other than those stages. PrevisWorld's within-task L1/L2/L3 pairing is the only setup that holds the creative goal fixed while perturbing granularity, which is exactly the control the confound statistic requires — without it, delta_S conflates granularity with task difficulty. The two learned-aggregator baselines test the opacity sub-claim: if MJ-VIDEO and Video-Bench produce large confound values, their scores are not decomposable along the declared stages, which is the audit COAX promises. The naive additive baseline tests whether the multiplicative form is load-bearing: if additive aggregation yields comparable residuals, the log-linear choice is unmotivated. The per-task-refit ablation is the sharpest test — freezing weights is what preserves the confound signal, so refitting should absorb granularity variation and shrink confound toward zero. If it does not, the frozen-weight design is not doing the work we claim. The regime-switch ablation tests whether conditioning on the proxy-only divergence probe is necessary to separate scorer misattribution from generator regime-switching; if removing it does not change confound values on flagged tasks, the control is redundant. The global-vs-per-family calibration ablation tests the calibration-transfer assumption: if per-family calibration does not reduce residuals on held-out tasks, the global fit is adequate.

### Expected outcome and causal chain

**vs. MJ-VIDEO MoE reward model** — On a task where an L1 blockout and an L3 detailed proxy yield visually similar final videos but the L3 proxy required far more code-agent effort, MJ-VIDEO's learned experts produce a preference shift that cannot be traced to any named stage, because its 28 criteria are combined by opaque gating with no stated rule. COAX instead fits frozen elasticities on a calibration split and reads the excess variation as confound, so we expect MJ-VIDEO to show a large positive confound concentrated on tasks where proxy detail diverges from render quality, while COAX's residual stays bounded on those same tasks. With the regime-switch detector, we expect MJ-VIDEO's confound to remain large on unflagged tasks, confirming it is not an artifact of generator regime-switching.

**vs. Video-Bench MLLM judge** — On a case where the MLLM judge's few-shot scoring rewards a polished L3 render over a faithful L1 blockout despite identical creative goals, the judge's score tracks surface realism rather than the declared pipeline stages, because its chain-of-query reasoning is not anchored to component-level evidence. COAX treats the judge as a black-box instrument and compares its granularity response to the stage-side prediction, so we expect Video-Bench to exhibit a systematic delta_S that exceeds delta_pred on the fidelity-sensitive subset, whereas COAX flags exactly that gap as misattribution rather than reporting it as a quality gain. The disjoint-artifact backend score ensures that this gap is not an artifact of circularity.

**vs. Naive additive stage-score aggregation** — On a task where a weak backend degrades a detailed L3 proxy multiplicatively, additive aggregation predicts an end score that ignores the interaction, because summing log-free stage scores cannot represent a product of positive quantities. COAX's log-linear form absorbs the interaction into the residual by construction, so we expect the additive baseline to show inflated residuals on backend-proxy interaction cases while COAX's residuals remain calibrated, with the two agreeing on tasks where stages act independently.

**vs. COAX with per-task refit weights** — We expect per-task refitting to absorb granularity variation and shrink confound toward zero, confirming that freezing weights is what preserves the confound signal. If refit and frozen COAX produce indistinguishable confound values, the frozen-weight design is not doing the work we claim.

**vs. COAX without regime-switch detector** — We expect that on tasks flagged by the proxy-only divergence probe, confound values without the detector will be inflated relative to with-detector values, because generator regime-switching masquerades as scorer misattribution. If the detector does not change confound on flagged tasks, the control is redundant.

**vs. COAX with global vs. per-family calibration** — We expect per-family calibration to reduce residuals on held-out tasks within each input modality (text, image, video) relative to a single global fit, supporting the calibration-transfer assumption. If per-family calibration does not reduce residuals, the global fit is adequate and the family-specific elasticities are unnecessary.

### What would falsify this idea

If the per-task-refit ablation produces confound values indistinguishable from frozen-weight COAX, then freezing weights is not what preserves the confound signal and the central mechanism is unsupported. Likewise, if COAX's confound is uniform across all task subsets rather than concentrated where granularity diverges from render quality, the diagnostic is not detecting scorer misattribution but merely noise.

## References

1. PrevisWorld: Benchmarking Agentic Video Creation through Multi-Level 3D Previsualization
