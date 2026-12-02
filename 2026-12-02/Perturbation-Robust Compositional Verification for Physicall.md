# Perturbation-Robust Compositional Verification for Physically Grounded Video Plan Generation

## Motivation

Physically grounded video generation systems verify symbolic physics plans against event specifications, but they assume that a plan verified once will remain physically valid under novel compositions of interactions and material regimes outside the curated trajectory distribution. DominoPlanner (E1) trains its planner on DominoPlanner-100K verified tool trajectories and refines it with solver feedback, yet this supervision only covers the distribution of compositions seen during curation; the planner is never trained or evaluated on whether its verified plans remain valid when physical parameters are perturbed or when contact chains and material mixes fall outside that distribution. The root cause is structural: verification is treated as a one-shot filter on symbolic plans rather than as a differentiable training invariant, so compositional physical validity is assumed rather than enforced.

## Key Insight

Compositional physical validity is a perturbation-stability property of the verified plan under re-execution with perturbed physical parameters, and making this property an explicit reward signal forces the planner to learn plans whose event specifications are robust to compositions it has never seen, rather than merely fitting the curated trajectory distribution.

## Method

**What it is.** We introduce **RockPlan**, a planner-training framework for physically grounded video generation that augments DominoPlanner's supervised finetuning plus reinforcement learning pipeline with an adversarial compositional stress-test suite and a perturbation-robustness reward. Inputs: a text prompt and an initial image; outputs: a verified code-tool plan routed into a frozen video generator, together with a compositional-validity score used during training.

**Load-bearing assumption (stated explicitly).** RockPlan's reward assumes that a plan's perturbation-robustness validity rate — computed by re-executing the plan K times under perturbed physical parameters and checking the event spec each time — is monotone in the plan's true compositional generalization to novel compositions outside DominoPlanner-100K. This holds only if the event-spec validity boundary is smooth in parameter space. It fails for contact-rich, multi-material, and phase-change physics, where validity flips discontinuously at contact/regime boundaries. To make the assumption testable rather than assumed, the perturbation distribution is regime-aware (includes discrete structural jumps, not only isotropic noise), and the proxy is explicitly calibrated against held-out stress-suite validity before the reward is trusted (Phase 0 below). If calibration shows weak rank correlation, the reward is computed on the discrete composition operators directly rather than on continuous parameter noise.

**How it works.**

```pseudocode
# Phase 0: Proxy calibration (run once before RL; gates the reward definition)
# Goal: check that perturbation-robustness validity is monotone in held-out
# stress-suite validity across complexity buckets.
calib = []  # (plan, robustness_score, heldout_validity, complexity_bucket)
for each plan p in heldout_stress_suite (|heldout| = 512 plans, stratified by
        complexity_bucket in {low, mid, high}):
    robustness = mean over K=8 regime-aware perturbations of
                 PhyHarness.verify(PhyHarness.execute(p, params_k), event_spec)
    heldout_validity = PhyHarness.verify(PhyHarness.execute(p, nominal_params), event_spec)
    calib.append((p, robustness, heldout_validity, complexity_bucket(p)))
# Report Spearman rho between robustness and heldout_validity, overall and per bucket.
# Decision rule: if overall rho >= 0.5 AND per-bucket rho >= 0.3, use continuous
# regime-aware perturbation reward (Phase 2, branch A). Otherwise switch to
# discrete-operator reward (Phase 2, branch B).

# Phase 1: Adversarial stress-suite construction
S = []  # stress-test suite
for each seed plan p in DominoPlanner-100K:
    for each composition operator op in {contact-chain-extension, material-mixing, force-event-chaining}:
        q = op(p, material_regime ~ Uniform({elastic, rigid, plasticine, sand}),
                  contact_chain_length ~ Uniform(2, 6),
                  force_magnitude ~ LogUniform(0.1, 10.0))
        if PhyHarness.verify(q, event_spec) succeeds:
            S.append(q)
# S is disjoint from DominoPlanner-100K by construction (novel compositions)
# Held-out split: 512 plans from S, stratified by complexity_bucket, never used in RL.

# Phase 2: Planner training with compositional-validity reward
for iteration in 1..N:
    # Standard SFT bootstrap on DominoPlanner-100K (retained from DominoPlanner)
    SFT(planner, DominoPlanner-100K)
    # RL refinement with perturbation-robustness reward
    for rollout in 1..M:
        prompt, image ~ TaskDistribution
        plan = planner(prompt, image)
        if branch == A:  # continuous regime-aware perturbation (default)
            for k in 1..K:
                # Regime-aware perturbation: mixture of continuous noise and discrete jumps
                if Bernoulli(0.5):
                    # continuous: sigma-scaled nominal, sigma = 0.05
                    params_k = params + 0.05 * epsilon_k,  epsilon_k ~ N(0, I)
                else:
                    # discrete structural jump: substitute material regime and/or
                    # resample force magnitude from full LogUniform(0.1, 10.0)
                    params_k = params with material_regime ~ Uniform({elastic, rigid, plasticine, sand})
                                       and force_magnitude ~ LogUniform(0.1, 10.0)
                exec_result_k = PhyHarness.execute(plan, params_k)
                valid_k = PhyHarness.verify(exec_result_k, event_spec)
            robustness = (1/K) * sum_k valid_k
        else:  # branch B: discrete-operator reward (fallback if calibration fails)
            # Re-execute plan under each composition operator directly
            valid_ops = []
            for op in {contact-chain-extension, material-mixing, force-event-chaining}:
                q = op(plan, material_regime ~ Uniform({elastic, rigid, plasticine, sand}),
                            contact_chain_length ~ Uniform(2, 6),
                            force_magnitude ~ LogUniform(0.1, 10.0))
                valid_ops.append(PhyHarness.verify(PhyHarness.execute(q, nominal_params), event_spec))
            robustness = mean(valid_ops)
        # Compositional-validity reward: penalize plans whose verified event specs
        # fail under re-execution with perturbed parameters
        reward = robustness - lambda * (1 - robustness) * composition_complexity(plan)
        # composition_complexity = number of distinct material regimes x contact-chain length
        update(planner, reward)
```

Hyperparameters: K = 8 perturbation re-executions per plan; sigma = 0.05 relative parameter perturbation (calibrated to simulator noise floor); discrete-jump probability = 0.5 per perturbation draw in branch A; lambda = 0.5 complexity penalty weight; M = 64 rollouts per iteration; N = 20 RL iterations; calibration set size = 512 held-out stress-suite plans stratified across 3 complexity buckets; calibration decision thresholds rho >= 0.5 overall and rho >= 0.3 per bucket.

**Why this design.** We chose an adversarial compositional stress suite over a random held-out split because random splits remain inside the DominoPlanner-100K distribution and cannot expose the compositional-validity gap, accepting the cost that stress-suite plans may be unrealistically hard and could over-penalize otherwise reasonable plans. We chose a perturbation-robustness reward computed by re-executing the plan K times with perturbed physical parameters over a one-shot verification filter because one-shot verification only checks the plan under nominal parameters and cannot distinguish plans that are brittle to parameter drift from plans that are compositionally robust, accepting the cost that K re-executions multiply simulator calls by a factor of K. We chose a complexity penalty scaled by the number of distinct material regimes and contact-chain length over a uniform reward because without it the planner would learn to avoid complex compositions entirely rather than to make them robust, accepting the cost that the penalty introduces a hyperparameter lambda that must be tuned. We chose a regime-aware perturbation (mixture of continuous sigma-noise and discrete structural jumps) over isotropic local noise because the load-bearing assumption — that local perturbation robustness proxies compositional generalization — fails at contact/regime boundaries where validity flips discontinuously, so the perturbation must reach those boundaries; we gate the reward definition on an explicit calibration study (Phase 0) and fall back to a discrete-operator reward if the proxy's rank correlation with held-out stress-suite validity is weak. A domain expert would not describe RockPlan as a variant of VinePPO or Process Reward Models because those methods estimate step-level value from Monte-Carlo rollouts of the same policy, whereas RockPlan's reward is computed by an external physics simulator re-executing the plan under parameter perturbations, so the signal is grounded in physical re-execution rather than in policy-internal value estimation.

**Why it measures what we claim.** The perturbation-robustness score (1/K) sum_k valid_k measures compositional physical validity because it assumes that regime-aware perturbations (continuous sigma-noise plus discrete material-regime and force-magnitude jumps) are a sufficient proxy for the distribution shift between DominoPlanner-100K compositions and novel compositions; this assumption fails when a novel composition requires a qualitatively different physical regime (e.g., a material phase transition) that no perturbation in the mixture can reach, in which case the score reflects local stability rather than true compositional generalization — which is why Phase 0 calibrates the score against held-out stress-suite validity and switches to the discrete-operator reward if rank correlation is weak. The composition_complexity term measures the difficulty of the composition because it assumes that the number of distinct material regimes times contact-chain length is monotone in the number of independent physical constraints that must simultaneously hold; this assumption fails when a long contact chain is physically trivial (e.g., a stack of identical rigid blocks), in which case the penalty over-penalizes an easy composition. The adversarial stress-suite construction measures distributional novelty because it assumes that the composition operators produce plans outside the DominoPlanner-100K support; this assumption fails when an operator happens to reproduce a trajectory already in the curated set, in which case the suite under-represents the novelty it claims to test.

## Contribution

['RockPlan, a planner-training framework that augments supervised finetuning plus reinforcement learning with an adversarial compositional stress-test suite and a perturbation-robustness reward computed by re-executing plans under perturbed physical parameters.', 'A compositional-validity reward that penalizes plans whose verified event specifications fail under re-execution, making compositional physical validity an explicit training invariant rather than an assumed consequence of curated trajectory supervision.', 'A stress-suite construction procedure that systematically composes contact chains, material regimes, and force events to produce plans outside the DominoPlanner-100K distribution, together with a diagnostic protocol for measuring compositional-validity degradation.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | DominoPlanner-100K plus adversarial compositional stress suite (held-out split: 512 plans stratified across 3 complexity buckets) | Stress suite exposes compositional-validity gap random splits hide |
| Primary metric | Perturbation-robustness validity rate on held-out stress suite, reported per complexity bucket | Directly measures plan survival under parameter drift |
| Secondary metric | Spearman rho between perturbation-robustness score and held-out stress-suite validity (Phase 0 calibration) | Tests the load-bearing proxy assumption explicitly |
| Baseline | DominoPlanner (SFT + RL, one-shot verification) | Tests whether re-execution reward adds robustness |
| Baseline | PhyT2V (LLM prompt refinement) | Tests whether tool-planning beats prompt-level physics nudging |
| Baseline | PhysCtrl (generative physics trajectory conditioning) | Tests whether planner-level control beats trajectory conditioning |
| Baseline | Gaussian-noise augmentation during SFT (generic robustness baseline) | Tests whether stress-suite construction, not just noise, is the novel ingredient |
| Ablation-of-ours | RockPlan minus complexity penalty | Isolates whether penalty preserves complex-composition coverage |
| Ablation-of-ours | RockPlan with branch B (discrete-operator reward) | Tests fallback when calibration rho is weak |
| Ablation-of-ours | RockPlan with K=4, M=32 (reduced budget) | Shows graceful degradation under constrained compute |

### Why this setup validates the claim

The central claim is that one-shot verification under nominal parameters cannot distinguish brittle plans from compositionally robust ones, and that a perturbation-robustness reward trained on an adversarial compositional stress suite closes that gap. DominoPlanner is the right primary baseline because it shares our exact pipeline (SFT on DominoPlanner-100K, RL with solver feedback, PhyHarness routing into a frozen generator) and differs only in lacking the stress suite and re-execution reward; any gain over it is therefore attributable to our mechanism rather than to dataset or generator differences. The Gaussian-noise augmentation baseline is included specifically to test whether the stress-suite construction itself — not merely re-execution robustness — is the novel ingredient: if RockPlan matches it, the stress suite is doing no work. PhyT2V and PhysCtrl test whether the gain is specific to planner-level compositional control rather than to physics-aware prompting or trajectory conditioning more broadly. The Phase 0 calibration study directly tests the load-bearing assumption by reporting Spearman rho between perturbation-robustness validity and held-out stress-suite validity across complexity buckets, and the branch-B ablation tests the fallback when that correlation is weak. The complexity-penalty ablation isolates whether robustness gains are purchased by collapsing toward trivial compositions. The reduced-budget ablation (K=4, M=32) reports simulator-call counts and wall-clock to show graceful degradation. The stress suite is the only evaluation surface where the compositional-validity gap can appear at all, since random held-out splits remain inside the training support. The perturbation-robustness validity rate is the right metric because it is the same quantity the reward optimizes, so a falsifiable prediction is that training on it should transfer to held-out stress-suite compositions the planner never saw.

### Expected outcome and causal chain

**vs. DominoPlanner (SFT + RL, one-shot verification)** — On a case where a contact-chain-extension plan chains three material regimes and the routed generator must hold all three constraints simultaneously, the baseline produces a plan that verifies under nominal parameters but whose event spec fails when simulator parameters drift, because its reward only checks a single nominal execution. Our method instead re-executes each plan K times under regime-aware perturbations (continuous sigma-noise plus discrete material-regime and force-magnitude jumps) and penalizes plans whose validity collapses, so the planner learns to prefer plans with slack in their constraint satisfaction. We expect a noticeable robustness gap on high-complexity stress-suite compositions and near-parity on simple single-material plans.

**vs. PhyT2V (LLM prompt refinement)** — On a case where a force-event-chaining prompt requires coordinated sequential contacts (e.g., a ball knocking a flag into a sand pile), the baseline produces a plausible-looking but physically inconsistent video because its mechanism is chain-of-thought prompt rewriting with no executable plan or simulator verification, so it cannot enforce causal dependencies between events. Our method instead emits a verified code-tool plan whose event specs are checked by PhyHarness before routing, so the generator receives numerically grounded controls. We expect a large gap on chained-event subsets and a smaller but nonzero gap on single-event prompts, where prompt refinement is already competitive.

**vs. PhysCtrl (generative physics trajectory conditioning)** — On a case where a novel composition mixes plasticine and rigid materials with a long contact chain, the baseline produces trajectories that are locally smooth but drift from the event spec because its diffusion prior over trajectories is trained on the four-material simulator distribution and does not enforce multi-constraint satisfaction at inference. Our method instead selects plans whose re-executed validity survives perturbation, so it explicitly trades trajectory realism for constraint satisfaction. We expect our method to win on compositional-validity rate while PhysCtrl may edge us on perceptual smoothness for single-material cases.

**vs. Gaussian-noise augmentation during SFT (generic robustness baseline)** — On a case where a material-mixing plan requires a discrete regime substitution (e.g., elastic to plasticine) that no Gaussian noise on nominal parameters can reach, the baseline's SFT augmentation only smooths the nominal parameter neighborhood, so its plans remain brittle at regime boundaries. Our method instead includes discrete structural jumps in the perturbation mixture and is gated by the Phase 0 calibration study, so it targets the boundaries where validity flips. We expect RockPlan to outperform this baseline specifically on high-complexity, multi-material stress-suite buckets, and to be near-parity on low-complexity buckets — if the gap is uniform, the stress-suite construction is not the novel ingredient.

**vs. RockPlan minus complexity penalty (ablation)** — On a case where the reward-optimal plan is a trivial single-contact rigid composition, the ablation produces a planner that converges to low-complexity plans because the unpenalized robustness reward is maximized by avoiding hard compositions. Our method instead scales the penalty by material-regime count times contact-chain length, so the planner is pushed to make complex compositions robust rather than to abandon them. We expect the ablation to show higher robustness on trivial plans but a marked drop in coverage of multi-material, long-chain stress-suite plans.

**vs. RockPlan with branch B (discrete-operator reward)** — On a case where Phase 0 calibration yields weak rank correlation (rho < 0.5 overall or rho < 0.3 in a bucket), branch B computes the reward directly on the discrete composition operators rather than on continuous parameter noise. We expect branch B to recover most of the robustness gain on high-complexity buckets while possibly underperforming branch A on low-complexity buckets where continuous noise is a better proxy; the comparison quantifies the cost of the fallback.

**vs. RockPlan with K=4, M=32 (reduced budget)** — On the same held-out stress suite, the reduced-budget variant halves simulator calls per plan and rollouts per iteration. We expect a modest drop in robustness (a few percentage points) rather than a collapse, demonstrating graceful degradation; we report simulator-call counts and wall-clock for both budgets.

### What would falsify this idea

If the perturbation-robustness gain over DominoPlanner is uniform across stress-suite complexity buckets rather than concentrated on high-complexity, multi-material compositions, then the reward is acting as generic regularization rather than closing the compositional-validity gap, and the central claim is wrong. Likewise, if the Phase 0 calibration shows weak Spearman rho between perturbation-robustness validity and held-out stress-suite validity (below the stated thresholds) and branch B does not recover the gain, the load-bearing proxy assumption is false and the reward mechanism as specified does not measure what it claims.

## References

1. DominoPlanner: Making Physical Dynamics Programmable in Video Generation
