# Compositional Grounding Verification for Computer-Use Agents at Sub-Goal Boundaries

## Motivation

Existing computer-use agent training, exemplified by Grounded Policy Learning (GPL), rewards actions that match the current screen but evaluates grounding only as a per-step, per-pair property: each counterfactual pair keeps the instruction and previous actions fixed and swaps a screenshot or description, so the reward signal never checks whether a screen-grounded policy remains grounded when a task is decomposed into sequential sub-goals. This is structurally insufficient because a policy can satisfy every single-step grounding reward while drifting at sub-task transitions — the sub-goal boundary is exactly where the agent must re-read the screen to confirm the previous sub-goal actually succeeded before committing to the next, and GPL's pair construction never places an intervention there. OpenCUA similarly scales data and models without any mechanism that certifies grounding composes across sub-goals, so the field's shared residual gap is a missing composition rule, not a missing per-step signal.

## Key Insight

Grounding is closed under composition if and only if every sub-goal boundary is a counterfactually verified checkpoint: an action sequence is compositionally grounded exactly when replacing the screen at any sub-task boundary with a realistic variant changes the agent's subsequent sub-goal transition, making the boundary the minimal unit at which grounding can be tested for closure.

## Method

**What it is.** We introduce **CAGE** (Compositional-Action Grounding Evaluator), a reinforcement-learning objective that augments GPL's single-step counterfactual reward with a boundary-level compositional reward. CAGE takes as input a demonstration trajectory segmented into sub-goals, the agent's per-step written screen descriptions, and a set of realistic screen variants, and outputs a scalar reward that is high only when the agent's sub-goal transitions are causally sensitive to the actual screen state at each boundary.

**Load-bearing assumption (stated explicitly).** CAGE's boundary reward is valid only if, for a genuinely screen-grounded policy, a realistic screen variant V(s_b) at a sub-goal boundary produces a measurably larger forward-rollout divergence D_k than an instruction-driven policy would, so that sigmoid(alpha*D_k - beta) separates grounding from instruction-following. This assumption fails when (a) the variant is semantically equivalent to the original screen (cosmetic re-render), so D_k reflects rollout noise, or (b) the agent's sub-goal transition is dominated by the instruction rather than the screen, so D_k reflects instruction-following. We therefore calibrate D_k against a same-screen noise floor and validate V(s) with a semantic-equivalence classifier, reporting both as diagnostics (see step 1e and step 4 below).

**How it works.**

```pseudocode
Input: trajectory tau = (s_0, a_0, d_0, ..., s_T, a_T, d_T)
       sub-goal segmentation g: {0..T} -> {1..K}   # boundary steps b_1 < b_2 < ... < b_{K-1}
       variant generator V(s) -> realistic screen variant
       GPL step reward r_step(s_t, d_t, a_t)        # inherited from GPL
       boundary discount lambda = 0.5
       rollout horizon H = 3 steps (truncated boundary rollout)
       rollouts per condition N = 3
       noise-floor calibration set: 512 boundary screens

1. For each boundary b_k:
   a. Build counterfactual pair:
        original  = (s_{b_k}, d_{b_k})
        variant   = (V(s_{b_k}), d_{b_k})
      Validate V(s_{b_k}) with a semantic-equivalence classifier
      (CLIP ViT-L/14 image embedding, cosine similarity threshold 0.95);
      reject and resample if the variant is judged cosmetically equivalent.
      Record rejection rate per task as a diagnostic.
   b. Roll the agent forward H=3 steps from each condition:
        tau_orig  = rollout(agent, s_{b_k},  d_{b_k},  sub-goal k+1, H)
        tau_var   = rollout(agent, V(s_{b_k}), d_{b_k}, sub-goal k+1, H)
      Repeat N=3 times per condition with fixed seeds to estimate variance.
   c. Compute boundary divergence:
        D_k = || embed(tau_orig) - embed(tau_var) ||_2
        # embed = mean of agent's per-step action embeddings over the H steps
   d. Noise-floor normalization:
        D_noise_k = mean over N resamples of || embed(tau_orig^(i)) - embed(tau_orig^(j)) ||_2
        D_k_norm = D_k / (D_noise_k + eps),  eps = 1e-6
        # D_k_norm is a signal-to-noise ratio of variant-induced divergence
        # over same-screen resample divergence.
   e. Boundary grounding reward:
        r_bound_k = sigmoid(alpha * D_k_norm - beta)     # alpha=2.0, beta=1.0

2. Compositional reward:
   r_CAGE = (1/T) * sum_t r_step(s_t, d_t, a_t)
            + lambda * (1/(K-1)) * sum_k r_bound_k

3. Policy update: PPO with r_CAGE as the reward.
   # PPO chosen over DPO because the boundary reward is a per-trajectory
   # scalar requiring on-policy rollouts; DPO cannot consume it.

4. Noise-floor calibration experiment (run before training):
   On the 512-boundary calibration set, report D_k_norm for
   (i) same-screen resamples (expected ~1.0 by construction),
   (ii) cosmetic variants rejected by the classifier,
   (iii) accepted realistic variants.
   A valid reward requires (iii) > (ii) ≈ (i); otherwise the
   boundary term is noise-dominated and the run is flagged.
```

**Why this design.** We chose to intervene at sub-goal boundaries rather than at every step because GPL already covers per-step grounding, and re-testing every step would double rollout cost without adding compositional information — accepting the cost that boundary detection must come from an external segmentation, which we obtain from the demonstration's annotated sub-goal markers. We chose a forward rollout from each boundary rather than a single-step action comparison because composition is a property of the *sequence* of sub-goal transitions, not of any one action — accepting that rollouts are stochastic and we must average over N=3 samples per boundary to reduce variance, and that we truncate the rollout to H=3 steps to keep cost bounded. We chose a sigmoid-shaped divergence reward rather than a hard threshold because a hard threshold produces zero gradient once the agent's rollouts are already divergent, while the sigmoid keeps a usable gradient near the decision boundary — accepting that the reward saturates for very large divergences. We chose to normalize D_k by the same-screen noise floor D_noise_k because raw divergence conflates screen-conditioned action change with rollout stochasticity; the normalized D_k_norm is a signal-to-noise ratio that is ~1.0 under no screen effect and grows only when the variant moves the rollout more than resampling does. We validate V(s) with a semantic-equivalence classifier because a cosmetic re-render would otherwise inflate D_k without testing grounding; rejected variants are resampled and the rejection rate is reported. Critically, a domain expert would NOT describe CAGE as a variant of GPL: GPL's counterfactual pair is a *state-level* intervention scored by a per-step classifier, whereas CAGE's counterfactual is a *boundary-level* intervention scored by the noise-normalized divergence of two forward rollouts, and the compositional sum over boundaries is a quantity GPL's objective does not contain.

**Why this measures what we claim.** The boundary divergence `D_k_norm` measures *compositional grounding at sub-goal k* because the assumption is that a screen-grounded policy's next sub-goal transition depends on the screen state at the boundary — so replacing the screen with a realistic variant should change the rollout more than same-screen resampling does; this assumption fails when the variant is semantically equivalent to the original screen (e.g., a cosmetic re-render), in which case `D_k_norm` reflects rollout noise rather than grounding, which is why we filter variants with a semantic-equivalence classifier and report the rejection rate. The sigmoid `r_bound_k` measures *whether grounding composes* because the assumption is that a policy that grounds each sub-goal independently will produce divergent rollouts under boundary intervention; this assumption fails when the agent's sub-goal transitions are dominated by the instruction rather than the screen, in which case `r_bound_k` reflects instruction-following rather than grounding, which is why the noise-floor calibration reports `D_k_norm` on same-screen resamples as a reference point. The compositional sum `r_CAGE` measures *closed grounding over the whole task* because the assumption is that sub-goal boundaries are the minimal units at which grounding can fail to compose; this assumption fails when a grounding failure occurs mid-sub-goal and is corrected before the next boundary, in which case `r_CAGE` under-penalizes that failure.

## Contribution

["A compositional grounding objective (CAGE) that extends GPL's single-step counterfactual reward with boundary-level counterfactual rollouts, providing the first training signal that certifies grounding composes across sequential sub-goals in computer-use agents.", 'A concrete boundary-intervention scheme — realistic screen variants applied at sub-goal boundaries with forward-rollout divergence as the reward — that operationalizes compositional closure as a measurable, trainable quantity rather than a per-pair property.', 'An empirical design principle: grounding rewards that are only per-step can be satisfied by policies that drift at sub-goal transitions, and boundary-level counterfactual verification is necessary to close this gap.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | OSWorld-verified with annotated sub-goal markers | Real desktop tasks with natural composition boundaries |
| Primary metric | Sub-goal success rate at boundary transitions | Directly measures compositional grounding, not just task completion |
| Diagnostic metric | Boundary-transition success vs. per-step grounding accuracy gap | Detects predicted per-step-high/boundary-low failure mode |
| Diagnostic metric | Variant rejection rate (semantic-equivalence classifier) | Reports V(s) validity per task |
| Diagnostic metric | D_k_norm on same-screen resamples vs. accepted variants | Noise-floor calibration of boundary reward |
| Baseline | GPL (per-step counterfactual reward) | Isolates whether boundary-level signal adds over step-level |
| Baseline | OpenCUA-72B (SFT + reflective CoT) | Strong open imitation baseline without grounding reward |
| Baseline | Agent S (experience-augmented hierarchical planning) | Tests planning-based composition without causal grounding |
| Ablation-of-ours | CAGE with boundary reward removed (step reward only) | Confirms boundary term, not PPO, drives any gain |
| Ablation-of-ours | CAGE with raw D_k (no noise-floor normalization) | Tests whether normalization is necessary for signal |
| Ablation-of-ours | CAGE with full sub-goal rollouts (H = full sub-goal) | Cost-accuracy curve against H=3 truncated rollouts |

### Why this setup validates the claim

The central claim is that grounding must be enforced at sub-goal boundaries, not only per step, because composition can fail even when each step is locally grounded. GPL tests the per-step sub-claim: if CAGE beats GPL only on tasks requiring multi-sub-goal chaining, that isolates the compositional contribution. OpenCUA tests whether raw imitation plus reasoning already captures composition, which it should not if grounding is the bottleneck. Agent S tests whether hierarchical planning alone suffices, which it should not if plans are instruction-driven rather than screen-driven. The ablation removes the boundary term while keeping PPO, so any gain over it is attributable to the boundary reward rather than to the RL algorithm. The additional ablations test the two load-bearing specifications: removing noise-floor normalization tests whether D_k_norm is necessary to separate signal from rollout noise, and replacing H=3 with full sub-goal rollouts tests whether the truncated rollout preserves the reward's accuracy at lower cost. The diagnostic metrics measure the predicted failure mode directly: we report, for each released checkpoint (OpenCUA, Agent S, GPL), the gap between per-step grounding accuracy and boundary-transition success on OSWorld-verified, so significance is established by documenting a real gap rather than asserting one. Sub-goal success rate at boundaries is the right primary metric because it detects exactly the failure mode the claim predicts: an agent that grounds each step but loses the thread across boundaries will show high per-step accuracy but low boundary-transition success, which task-level success rate would average away.

### Expected outcome and causal chain

**vs. GPL** — On a case where a dialog box appears at a sub-goal boundary and changes which next sub-goal is valid, GPL produces a plausible action from the instruction history because its counterfactual is scored per step and cannot see that the boundary screen invalidates the planned transition. Our method instead rolls forward from the boundary under a screen variant, so an instruction-driven transition yields near-zero divergence and low boundary reward, forcing the policy to read the boundary screen. We expect a noticeable gap on multi-sub-goal tasks with mid-task state changes but near-parity on single-sub-goal tasks. The noise-floor calibration should show D_k_norm ≈ 1.0 on same-screen resamples and > 1.5 on accepted realistic variants; if not, the boundary term is noise-dominated and the run is flagged.

**vs. OpenCUA-72B** — On a case where the demonstration's reflective CoT memorizes a plausible sub-goal sequence, OpenCUA produces the memorized transition even when the boundary screen differs from training because imitation never rewards screen sensitivity. Our method instead penalizes low boundary divergence, so the policy must condition its transition on the actual screen. We expect a modest but consistent gap concentrated on tasks whose sub-goal order is screen-contingent, with parity on fixed-order tasks. The diagnostic gap between per-step grounding accuracy and boundary-transition success should be largest for OpenCUA-72B, documenting the predicted failure mode in a released checkpoint.

**vs. Agent S** — On a case where hierarchical planning commits to a high-level plan before observing a boundary screen, Agent S produces a plan-consistent but screen-inconsistent transition because its composition lives in the plan, not in a grounded reward. Our method instead scores the rollout divergence at each boundary, so plan-consistent-but-screen-blind transitions receive low reward. We expect the gap to grow with the number of sub-goal boundaries per task and to shrink when plans are short. The H=3 vs. full-rollout ablation should show that the truncated rollout preserves the gap at lower cost; if the gap collapses under truncation, the boundary signal requires longer rollouts.

### What would falsify this idea

If CAGE's gain over GPL is uniform across tasks with one versus many sub-goal boundaries, rather than concentrated on multi-boundary tasks where the compositional failure mode occurs, the boundary-level claim is wrong and the gain is just extra RL. Likewise, if the ablation matches CAGE on multi-boundary tasks, the boundary reward is not the causal driver; and if the noise-floor calibration shows D_k_norm on accepted variants is not larger than on same-screen resamples, the boundary reward is noise-dominated and the load-bearing assumption fails.

## References

1. Grounded Policy Learning for Computer Use Agents
