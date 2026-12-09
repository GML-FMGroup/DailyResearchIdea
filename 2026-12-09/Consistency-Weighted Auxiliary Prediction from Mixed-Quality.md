# Consistency-Weighted Auxiliary Prediction from Mixed-Quality Rollouts

## Motivation

Auxiliary prediction methods for RL tie their targets to an external success or correctness oracle: OSCP (arXiv:2612.13675) extracts ordered state-change targets only from successful trajectories, and CRA (NeurIPS 2025) shapes rewards from an external reward signal. When the oracle is absent, noisy, or delayed — early training, tasks without reliable success detection, or sparse-reward settings — these methods either have no targets or inherit the oracle's errors, so auxiliary-signal validity is never established independently of the oracle. The structural root cause is that target validity is defined by a single external label rather than by agreement across the multiple rollout sources the policy already produces.

## Key Insight

Auxiliary targets that are independently reconstructible from successful, failed, and partial rollouts are the ones whose validity does not depend on any external success label, because cross-source agreement is an oracle-free invariant of the environment dynamics rather than a property of the reward signal.

## Method

**What it is.** CWA (Consistency-Weighted Auxiliary prediction) is an auxiliary-loss module for RL of foundation-model agents. Inputs: the current policy's rollout batch (successful, failed, and partial trajectories) and the interaction histories within them. Outputs: a per-target consistency weight and a weighted autoregressive cross-entropy auxiliary loss that is added to the RL objective; no external success oracle is consulted at weighting time.

**How it works.**

```pseudocode
# Phase 1: source tagging (no reward oracle used here)
for each trajectory tau in rollout_batch:
    tag tau as SUCCESS / FAIL / PARTIAL using the environment's terminal flag only
    # if terminal flag is unavailable, all trajectories enter as PARTIAL

# Phase 2: candidate target extraction (OSCP-style ordered state changes)
for each trajectory tau:
    changes[tau] = extract_task_relevant_state_changes(tau)   # ordered in time
    for each step t in tau:
        query[tau,t] = (interaction_history_up_to_t, prediction_instruction)
        target[tau,t] = ordered changes from t to end of tau

# Phase 3: cross-source consistency score (oracle-free)
for each (query, target) pair:
    # reconstruct the same state-change sequence from each source class
    pred_succ = model.predict(query) on SUCCESS-derived targets
    pred_fail = model.predict(query) on FAIL-derived targets
    pred_part = model.predict(query) on PARTIAL-derived targets
    # pairwise agreement via normalized edit distance on the ordered change sequence
    c = 1 - mean( edit_distance(pred_a, pred_b) / max_len )   # a,b in {succ,fail,part}
    # agreement is high only when the target is reconstructible across sources

# Phase 4: dynamic reweighting
w = softmax_over_batch( c / temperature )   # temperature = 0.5
aux_loss = sum_t w_t * CE( model.predict(query_t), target_t )

# Phase 5: joint optimization
loss = RL_loss + lambda * aux_loss               # lambda = 0.1
```

**Why this design.** We chose cross-source agreement over single-source success filtering (as in OSCP) because the failure mode we target is precisely the absence of a reliable success oracle; the trade-off is that agreement can be high for trivially predictable targets (e.g., no state change), which we mitigate by normalizing edit distance by sequence length and by requiring at least two non-empty source classes. We chose a softmax-weighted loss over hard thresholding of consistency scores because hard thresholds introduce a non-differentiable gate and a new hyperparameter that must be tuned per environment; the cost is that low-consistency targets still receive nonzero gradient, which we accept because the softmax temperature bounds their influence. We chose edit distance on ordered state-change sequences over embedding-space cosine similarity because the ordering is the OSCP contribution we inherit and embedding similarity discards order; the cost is sensitivity to tokenization noise, which we absorb by normalizing by max sequence length. A domain expert would not describe CWA as a variant of OSCP because OSCP's weighting is implicit (success-only filtering), whereas CWA's weighting is a computed cross-source agreement score that is defined even when no successful trajectory exists.

**Why it measures what we claim.** The cross-source consistency score `c` measures oracle-independent target validity because the assumption is that environment dynamics induce the same ordered state-change sequence regardless of whether the trajectory that produced it ultimately succeeded or failed; this assumption fails when the environment is stochastic in a way that makes failure trajectories diverge from success trajectories on the same query, in which case `c` reflects stochasticity rather than validity. The softmax weight `w` measures per-target reliability because the assumption is that agreement across source classes is monotone in the probability that the target is reconstructible from the policy's own representations; this assumption fails when the policy model is systematically biased on one source class (e.g., early training where FAIL trajectories dominate), in which case `w` reflects class frequency rather than target quality. The auxiliary loss with `w` measures the contribution of valid auxiliary supervision to action learning because the assumption is that targets with high cross-source agreement provide gradient that is aligned with the RL objective; this assumption fails when agreement is high on targets that are irrelevant to the task (e.g., constant observations), in which case the loss reflects reconstruction of trivialities rather than task-relevant supervision.

**Load-bearing assumption (explicit).** Cross-source agreement between predictions reconstructed from SUCCESS-, FAIL-, and PARTIAL-derived targets is monotone in target validity, i.e., high agreement implies the target is a valid, task-relevant, oracle-free invariant of environment dynamics rather than an artifact of shared model bias or shared stochasticity. This assumption is load-bearing because the entire weighting scheme depends on `c` ranking targets by validity; if `c` instead ranks by self-consistency of a biased predictor or by triviality, the softmax weight will concentrate on uninformative targets and the auxiliary loss will reinforce errors rather than correct them. The assumption is not verified by the method itself; it is tested empirically in the calibration experiment described in the Evaluation Setup (synthetic gridworld with known target validity, measuring correlation between `c` and true validity as a function of stochasticity level).

## Contribution

['A cross-source consistency scoring mechanism that computes per-target agreement across successful, failed, and partial rollouts via normalized edit distance on ordered state-change sequences, providing an oracle-free validity signal for auxiliary prediction targets.', 'A dynamic softmax reweighting scheme that turns the consistency score into a differentiable per-target weight on the auxiliary cross-entropy loss, enabling auxiliary supervision to be established without a single external success or reward oracle.', 'An integration of the above into the OSCP-style ordered state-change prediction framework, retaining multi-step state-evolution supervision while removing its dependence on successful-trajectory availability.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Long-horizon foundation-model agent tasks with sparse success | Matches OSCP's regime where auxiliary targets matter |
| Primary metric | Sample efficiency: return vs. environment interactions | Auxiliary supervision should accelerate action learning |
| Baseline | OSCP success-only auxiliary prediction | Tests whether cross-source weighting beats implicit success filtering |
| Baseline | No auxiliary loss (pure RL) | Tests whether any auxiliary supervision helps at all |
| Baseline | Uniform-weight auxiliary loss (no consistency weighting) | Tests whether the consistency score itself carries signal |
| Baseline | Self-consistency weighting via MC-dropout variance on OSCP targets | Tests whether cross-source agreement is reducible to predictive uncertainty |
| Ablation-of-ours | CWA with shuffled consistency weights | Isolates whether agreement structure, not weight magnitude, drives gain |
| Calibration experiment | Synthetic gridworld with injected stochastic transitions and known task-relevant state changes | Directly tests whether `c` correlates with true target validity |

### Why this setup validates the claim

The central claim is that oracle-free cross-source consistency weighting produces auxiliary targets that are more valid than success-only filtering when a reliable success oracle is scarce or absent. The OSCP baseline tests the sub-claim that implicit success-only weighting is insufficient: if CWA beats it, the computed agreement score adds value beyond filtering. The uniform-weight baseline tests whether the consistency score itself matters or whether any OSCP-style auxiliary loss suffices: parity here would mean the weighting is decorative. The no-auxiliary baseline anchors whether auxiliary supervision helps at all, preventing us from attributing generic RL gains to our mechanism. The MC-dropout variance baseline tests whether cross-source agreement is merely a proxy for predictive uncertainty: if CWA matches or beats it, the agreement structure carries signal beyond generic uncertainty weighting. The shuffled-weight ablation is the sharpest test: it preserves the loss magnitude distribution but destroys the correspondence between agreement and target, so any gain that survives shuffling cannot be attributed to consistency. The calibration experiment directly tests the load-bearing assumption by measuring the correlation between `c` and ground-truth target validity in a controlled setting where validity is known; this correlation, reported as a function of stochasticity level, grounds the invariance claim empirically. Sample efficiency is the right primary metric because auxiliary supervision is hypothesized to densify the learning signal per interaction, so its effect should appear as faster return growth at matched interaction budgets, not as a higher asymptote.

### Expected outcome and causal chain

**vs. OSCP success-only auxiliary prediction** — On a case where early rollouts contain few or zero successful trajectories, the baseline produces auxiliary targets drawn only from the sparse success set (or none at all), because its weighting is implicit success filtering and it has no targets when success is rare. Our method instead derives targets from success, fail, and partial trajectories and weights them by cross-source agreement, because the consistency score is defined even with zero successes. We expect a noticeable sample-efficiency gap concentrated in the early-interaction regime and on tasks with low success rates, with parity once successes become plentiful.

**vs. Uniform-weight auxiliary loss** — On a case where a subset of targets is trivially predictable (e.g., near-constant state-change sequences) alongside genuinely informative targets, the baseline produces gradient dominated by the trivial targets because every target receives equal weight. Our method instead down-weights low-agreement trivial targets via the softmax consistency weight, because agreement across source classes is low for targets that are only reconstructible from one source's idiosyncrasies. We expect the gap to concentrate on the trivial-target-heavy subset and to shrink where all targets are informative.

**vs. Self-consistency weighting via MC-dropout variance** — On a case where the policy model's predictive uncertainty is high for stochastic but valid targets and low for trivially constant targets, the baseline weights targets by variance and may down-weight valid stochastic targets while up-weighting trivial ones. Our method instead weights by cross-source agreement, which is designed to be high for targets reconstructible across source classes regardless of stochasticity. We expect CWA to outperform the variance baseline on tasks where stochasticity is high but target validity is also high, and to match it on deterministic tasks.

**vs. CWA with shuffled consistency weights** — On a case where high-agreement targets are genuinely task-relevant and low-agreement targets are stochastic noise, the shuffled ablation produces gradients that misallocate weight to noise targets because the correspondence between agreement and target is destroyed. Our method instead aligns weight with agreement, because the softmax is computed from the actual cross-source score. We expect the ablation to underperform by a margin that tracks the fraction of low-agreement targets in the batch, with parity on batches where all targets have similar agreement.

**Calibration experiment** — In a synthetic gridworld with known task-relevant state changes and injected stochastic transitions (stochasticity level varied from 0 to 1), we measure the Pearson correlation between the computed consistency score `c` and ground-truth target validity (defined as whether the target matches the true task-relevant state-change sequence). We expect correlation to be high (>0.7) at low stochasticity and to degrade as stochasticity increases, with the degradation rate quantifying the failure mode stated in the method. This directly tests the load-bearing assumption.

### What would falsify this idea

If CWA's gain over the uniform-weight baseline is uniform across subsets rather than concentrated where low-agreement trivial targets are frequent, then the consistency score is not doing the work we claim and the central mechanism is wrong. Symmetrically, if the shuffled-weight ablation matches CWA, the agreement structure carries no signal and the weighting is decorative. Additionally, if the calibration experiment shows that `c` is uncorrelated with true target validity even at low stochasticity, the load-bearing assumption is false and the method's weighting scheme is invalid.

## References

1. OSCP: Ordered State-Change Prediction for Reinforcement Learning of Agents
