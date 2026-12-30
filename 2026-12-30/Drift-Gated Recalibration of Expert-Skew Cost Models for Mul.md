# Drift-Gated Recalibration of Expert-Skew Cost Models for Multi-Agent LLM Co-location

## Motivation

Cast's placement cost model predicts shared step time from reusable agent profiles that implicitly assume batch-level expert-activation skew and redundancy remain representative after agents are re-grouped and workloads shift; because the model is never re-validated against the post-placement distribution, stale skew statistics can silently corrupt co-location decisions on Mixture-of-Experts models. This is a structural gap in the field's trajectory: as serving decisions move from per-batch token remapping (as in Lynx's batch-local skew premise) to persistent agent co-location, the statistics that made the cost model predictive are no longer guaranteed to be invariant under the very placement changes the model recommends.

## Key Insight

Expert-activation skew and redundancy are placement-conditional statistics whose predictive validity for shared step time is an empirical invariant that must be re-established after every re-placement, so gating placement updates on a statistical stability test of those statistics—and recalibrating the cost model from fresh batch traces when the test fails—prevents the cost model from acting on distributions it no longer describes.

## Method

**What it is.** DriftGate-Cast is a placement-level stability monitor wrapped around Cast's cost model: it takes per-group expert-activation traces, computes skew and redundancy statistics over a sliding window, tests whether those statistics are statistically stable relative to the distribution the current cost model was calibrated on, and either admits the next Cast placement update or triggers recalibration of the cost model from fresh batch traces before any placement decision is made.

**Load-bearing assumption (stated explicitly).** The gate rests on one assumption: that the Gini-based expert-activation skew `skew[g,b]` and the distinct-to-total expert redundancy ratio `red[g,b]`, computed from per-batch activated-expert counts aggregated over a group, are a sufficient placement-conditional statistic for the expert-weight-sharing term of Cast's shared-step-time predictor — i.e. that a distributional shift in these two scalars implies the cost model's placement decisions are stale, and refitting on fresh traces restores them. This assumption is not taken on faith: it is audited before the gate is trusted (see the calibration audit below), and the two failure modes under which it breaks are named in 'Why it measures what we claim'.

**How it works.**

```pseudocode
Inputs:
  G            # current serving-level agent groups (Cast placement)
  P            # current Cast cost model, calibrated on trace set T_cal
  W            # sliding window of recent per-group batch traces (default 64 batches)
  theta_skew   # calibrated drift threshold for expert-activation skew (default 0.15)
  theta_red    # calibrated drift threshold for expert redundancy (default 0.10)
  alpha        # significance level for the stability test (default 0.01)
  n_perm       # permutations for the placement-conditional test (default 1000)
  n_boot       # bootstrap resamples for the drift CI (default 1000)
  n_cal_audit  # batches for the proxy-vs-cost-model audit (default 512)

# Phase 0: calibration audit of the load-bearing assumption (run once per model family,
# offline, on replayed traces; re-run whenever the MoE model or offload policy changes)
for each batch b in T_audit (n_cal_audit = 512 batches, collected under G):
    for each group g in G:
        A[g,b] = activated_expert_counts(b, g)
        skew[g,b] = Gini(A[g,b])
        red[g,b]  = 1 - |union(active experts)| / sum(A[g,b])
        step_time[g,b] = measured_shared_step_time(b, g)   # wall-clock, same batch
# report Spearman rho(skew[g,b], step_time[g,b]) and rho(red[g,b], step_time[g,b])
# over all (g,b); the gate is only enabled if both |rho| >= 0.5 on the audit set
# (otherwise the proxy is not tracking the cost-model term and the gate is disabled)

# Phase 1: per-batch statistic extraction (runs continuously, per group)
for each batch b in W:
    for each group g in G:
        A[g,b] = activated_expert_counts(b, g)          # vector over MoE experts
        skew[g,b]    = Gini(A[g,b])                     # expert-activation skew
        red[g,b]     = 1 - |union(active experts)| / sum(A[g,b])  # redundancy

# Phase 2: stability test against the calibration distribution
for each group g in G:
    S_skew[g] = two_sample_KS(skew[g, W], skew[g, T_cal], alpha)
    S_red[g]  = two_sample_KS(red[g, W],  red[g, T_cal],  alpha)
    drift[g]  = max( |mean(skew[g,W]) - mean(skew[g,T_cal])| / mean(skew[g,T_cal]),
                     |mean(red[g,W])  - mean(red[g,T_cal])|  / mean(red[g,T_cal]) )
    # bootstrap CI on drift[g] (n_boot = 1000 resamples of W and T_cal)
    drift_ci[g] = bootstrap_CI(drift[g], n_boot, alpha)

# Phase 3: gate the next Cast placement update
if any(S_skew[g] rejected or S_red[g] rejected) or max_g drift[g] > max(theta_skew, theta_red):
    T_cal = collect_fresh_batch_traces(G, n_batches=256)   # fresh traces under current placement
    P     = refit_cast_cost_model(T_cal)                    # recalibrate shared-step-time, prefix-retention, missed-prefill predictors
    emit event: RECALIBRATED(before_placement=True, drift_ci=drift_ci)
    # placement update is deferred until P is refit on the post-drift distribution
else:
    G_new = cast_placement_update(P, current_profiles)      # normal Cast update path
    preserve_reusable_KV(G, G_new)
    emit event: PLACEMENT_ADMITTED

# Phase 4: post-placement re-baseline
if placement occurred:
    T_cal = collect_fresh_batch_traces(G_new, n_batches=64)
    P     = refit_cast_cost_model(T_cal)
    # skew/redundancy statistics are now defined relative to the new placement
```

**Why this design.** We chose a two-sample Kolmogorov–Smirnov test on the full skew and redundancy distributions over a 64-batch sliding window rather than a point-estimate threshold on the mean, because a placement can shift the shape of the activation distribution (e.g., a heavy tail of rare experts) while leaving the mean unchanged, and the KS test detects that shape drift at the cost of requiring enough batches per window to have power—so we accept a 64-batch latency before drift is detectable. We chose to gate placement updates (deferring the Cast update) rather than to let Cast update and then recalibrate, because Cast's placement decision is only as good as the cost model it consults, and admitting a placement computed from a stale skew distribution is exactly the failure mode we are closing; the cost is that a detected drift delays placement by one recalibration cycle. We chose to recalibrate the entire Cast cost model from 256 fresh batch traces rather than to patch only the skew term, because shared step time, prefix retention, and missed-prefill demand are jointly fitted and a skew shift co-varies with prefix survival; patching one term would leave the other predictors inconsistent with the new trace distribution. We chose a fixed statistical test (KS at alpha=0.01) over a learned drift detector because a learned detector would need labeled drift events that production serving does not provide, and a fixed test gives an auditable, reproducible gate; the cost is reduced sensitivity to drift modes that do not manifest as distributional shift in these two statistics. We chose to run the Phase 0 audit (512 batches, Spearman rho of each proxy against measured shared step time, gate enabled only if |rho| >= 0.5) before trusting the gate, because the load-bearing assumption is an empirical equivalence between the two scalars and the cost-model term, and an unverified equivalence would make the gate a monitor of the wrong quantity. A domain expert would not describe this as a variant of Lynx, which performs per-batch token remapping inside a fixed placement and has no placement-level cost model to recalibrate, nor as a variant of Cast, which adapts placement from reusable agent profiles but never tests whether the skew statistics those profiles encode still hold after re-placement.

**Why it measures what we claim.** `skew[g,b] = Gini(A[g,b])` measures expert-activation skew because the Gini coefficient of the activated-expert count vector is monotone in concentration of expert use, under the assumption that per-batch activated-expert counts are a sufficient statistic for the expert-weight-sharing term in Cast's shared-step-time predictor; this assumption fails when a batch mixes multiple request types whose experts cancel in aggregate counts, in which case the Gini value reflects average concentration rather than the per-request skew that drives memory pressure. `red[g,b] = 1 - |union(active experts)| / sum(A[g,b])` measures expert redundancy because the ratio of distinct to total activated-expert invocations captures how much expert weight can be shared across the group, under the assumption that experts activated within one batch are co-resident in GPU memory for the duration of that batch; this assumption fails when expert offloading evicts weights mid-batch, in which case the ratio reflects nominal activation overlap rather than realized weight sharing. The KS rejection statistic `S_skew[g]` measures the motivation-level concept of skew stability across re-placement because a rejected null hypothesis of equal distributions between the current window and the calibration trace set indicates the placement-conditional skew distribution has changed, under the assumption that the calibration trace set was collected under the same placement and workload regime as the current window; this assumption fails when a workload shift occurs without a placement change, in which case the rejection reflects workload drift rather than placement-induced drift—both of which are conditions under which the cost model should be recalibrated, so the gate remains conservative. The relative drift `drift[g]` measures the magnitude of skew departure because it normalizes absolute mean shift by the calibration mean, under the assumption that the calibration mean is a meaningful scale for the statistic; this assumption fails when the calibration mean is near zero (no skew), in which case the ratio is unstable and the KS test, not the ratio, carries the decision. The Phase 0 audit statistic `rho(skew[g,b], step_time[g,b])` measures the load-bearing equivalence between the proxy and the cost-model term because it correlates the scalar against measured shared step time on the same batch, under the assumption that the audit trace set is representative of the serving regime; this assumption fails when the audit set is collected under a different offload policy or request mix than production, in which case the audit can pass while the proxy is uninformative in deployment, which is why the audit is re-run whenever the model or offload policy changes.

## Contribution

["DriftGate-Cast, a placement-level stability monitor and recalibration gate for Cast's cost model that continuously tracks expert-activation skew and redundancy across dynamically re-placed agent groups and defers placement updates until a two-sample distributional stability test passes or the cost model is refit from fresh batch traces.", 'A design principle for MoE multi-agent serving: expert-skew statistics used by a co-location cost model are placement-conditional and must be re-validated after every re-placement, with recalibration gated on a statistical stability test rather than applied reactively after placement.', 'An auditable drift-event trace (skew/redundancy distributions, KS statistics, recalibration events) that exposes when and why a Cast placement decision was admitted or deferred.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | Cast multi-agent workflows with injected drift (4 workflows; drift injected as a request-type-mix shift that changes which experts a subset of agents activates while holding mean activation count roughly fixed) | Provides re-placement triggers under controllable regime shift |
| Dataset (audit) | 512-batch replayed trace set collected under the initial Cast placement, with per-batch measured shared step time | Supports the Phase 0 proxy-vs-cost-model audit (Spearman rho) |
| Primary metric | Mean call latency under drift | Directly reflects stale-placement cost-model error |
| Secondary metrics | Gate sensitivity and specificity against labeled drift injection; fraction of placement updates deferred; Spearman rho(skew, step_time) and rho(red, step_time) on the audit set | Tests whether the gate fires on the predicted failure mode and whether the proxies track the cost-model term |
| Baseline | Cast (unmodified) | Tests whether ungated re-placement harms under drift |
| Baseline | Agentix | Tests against non-cost-modeled placement baseline |
| Baseline | Lynx | Tests per-batch remapping without placement recalibration |
| Ablation-of-ours | DriftGate-Cast without KS gate | Isolates distributional test from recalibration effect |
| Ablation-of-ours | DriftGate-Cast with gate disabled (Phase 0 audit fails) | Tests the load-bearing assumption: if the audit rho is below 0.5, the gate is disabled and the method reduces to periodic recalibration |

### Why this setup validates the claim

The central claim is that Cast's placement updates degrade when the skew and redundancy distributions encoded in its cost model have shifted, and that gating those updates behind a stability test plus recalibration recovers that loss. Unmodified Cast is the direct test of the sub-claim that stale cost-model statistics cause bad placements: if Cast's latency under injected drift is no worse than under stable workloads, the motivation for a gate collapses. Agentix tests the weaker claim that the whole Cast-plus-gate stack beats a placement baseline that never uses a cost model, ensuring gains are not merely from being Cast-shaped. Lynx tests the boundary claim that per-batch expert remapping inside a fixed placement cannot substitute for placement-level recalibration, since it never touches the shared-step-time or prefix-retention predictors. The ablation removes only the KS gate while keeping recalibration, so any gap between it and full DriftGate-Cast is attributable to the distributional test rather than to refitting alone. The Phase 0 audit and the gate sensitivity/specificity metrics test the load-bearing assumption directly: the audit reports whether the two scalars actually track measured shared step time on the same batches (Spearman rho, gate enabled only if |rho| >= 0.5), and the sensitivity/specificity metrics report whether the KS gate fires on labeled drift injections rather than on ordinary traffic variation. Mean call latency is the right primary metric because Cast's own evaluation uses it and because a stale cost model's predicted shared step time and missed-prefill demand feed directly into placement, so placement error surfaces as call latency rather than as a throughput or accuracy artifact.

### Expected outcome and causal chain

**vs. Cast (unmodified)** — On a case where the workload shifts so that a subset of agents begins activating a different, heavier-tailed set of experts while the mean activation count stays similar, unmodified Cast admits a placement update computed from cost-model statistics calibrated on the old distribution, so it co-locates agents whose prefix KV no longer survives and whose shared step time is mispredicted. Our method instead detects the shape shift via the two-sample KS test on the skew and redundancy distributions, defers the placement, and refits the cost model on 256 fresh traces before deciding. We expect a noticeable latency gap concentrated on the drifted subset, with near-parity on stable subsets where no rejection fires.

**vs. Agentix** — On a case where identifiable agents are repeatedly invoked over growing contexts, Agentix places agents without a reusable-profile cost model, so prefix KV reuse opportunities are left on the table and missed prefixes inject prefill that delays co-located decoding. Our method inherits Cast's cost-modeled grouping and additionally keeps that model consistent with the current trace distribution, so the placement it admits reflects both prefix survival and shared step time under the current regime. We expect DriftGate-Cast to show lower mean call latency than Agentix broadly, with the gap widening on workflows with high prefix reuse and narrowing where reuse is low.

**vs. Lynx** — On a case where the drift is in which experts a group activates rather than in per-batch token counts, Lynx's dynamic batch-aware expert selection remaps tokens within the existing placement, so it can reduce per-batch expert activation but cannot change which agents share an instance and therefore cannot restore prefix retention or shared step time. Our method instead treats the drift as evidence that the placement-level cost model is stale and recalibrates before re-placing. We expect Lynx to recover some per-batch efficiency but to plateau below DriftGate-Cast on latency, with the residual gap appearing specifically on the prefix-retention and missed-prefill components.

**vs. DriftGate-Cast without KS gate** — On a case where a small but systematic shift in the tail of the skew distribution leaves the mean unchanged, the ablated variant recalibrates on schedule but never triggers early, so it admits at least one placement computed from the stale distribution before its next refit. Our method's KS test rejects on the shape change and defers that placement. We expect the ablation to land between unmodified Cast and full DriftGate-Cast, with the difference concentrated in the window between drift onset and the next scheduled recalibration.

**vs. DriftGate-Cast with gate disabled (Phase 0 audit fails)** — On the audit trace set, if |rho(skew, step_time)| or |rho(red, step_time)| falls below 0.5, the gate is disabled and the method reduces to periodic recalibration; in that case we expect the gate-disabled variant to match the no-KS-gate ablation, which would show that the load-bearing equivalence does not hold on that model family and that the gate is monitoring the wrong quantity.

### What would falsify this idea

If DriftGate-Cast's latency advantage over unmodified Cast is uniform across drifted and stable subsets rather than concentrated where the KS test rejects, or if the KS gate fires at the same rate on stable workloads as on drifted ones, then the gate is not detecting the predicted failure mode and the central claim is wrong. Likewise, if the no-KS-gate ablation matches full DriftGate-Cast on drifted subsets, the distributional test is doing no work beyond periodic recalibration; and if the Phase 0 audit reports |rho| < 0.5 between the proxies and measured shared step time, the load-bearing assumption is false and the gate should be disabled.

## References

1. Cast: Locality-Aware Co-location for Efficient Multi-Agent LLM Serving
