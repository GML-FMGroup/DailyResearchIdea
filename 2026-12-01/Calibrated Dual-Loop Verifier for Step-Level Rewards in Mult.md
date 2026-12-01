# Calibrated Dual-Loop Verifier for Step-Level Rewards in Multimodal Agent RL

## Motivation

Across the multimodal-agent RL literature, the step-level reward oracle is assumed to be sound and complete, yet this assumption is never tested against final task outcomes. Bowerbird's fixed functional/visual check suite provides dense step-level feedback, but the abstract itself concedes that even successful trajectories contain inadequate verification — meaning the checks can pass steps that are causally irrelevant to task success. SPORT's step verifier (E1) and CoRL's trajectory-level RL (E5) inherit the same unexamined oracle: SPORT constructs step-wise preference data from an AI verifier without ever re-anchoring that verifier to final outcomes, and CoRL optimizes trajectory rewards without diagnosing which step signals are trustworthy. The shared residual gap is structural: as new tools and subtasks are discovered under open-ended task synthesis, the reward kernel becomes unidentifiable because no mechanism exists to detect when a step-level check disagrees with the outcome-level signal it is supposed to predict.

## Key Insight

Step-level reward soundness is identifiable only through the disagreement between step-level check verdicts and held-out outcome-level success on tasks the verifier did not generate checks for, because that disagreement is the unique observable that separates a check's predictive validity from its mere correlation with successful trajectories.

## Method

**What it is.** We introduce CALV (Calibrated Dual-Loop Verifier), a meta-verifier that wraps Bowerbird's step-level check suite. CALV takes as input (i) a synthesized task distribution, (ii) the current step-level check suite, and (iii) a held-out set of outcome-labeled trajectories, and outputs a per-subtask-family calibration map that gates each step-level reward before it enters RL. The gate is a scalar in [0,1] that multiplies the raw step reward; when the gate is low, the step reward is suppressed and the outcome-level reward dominates.

**Load-bearing assumption (stated explicitly).** CALV assumes the held-out outcome scorer O provides a sufficiently noiseless and unbiased binary success label that the per-family, per-check positive predictive value estimated from it reflects the check's true causal validity rather than the scorer's own systematic errors. This assumption is load-bearing: if O has systematic false negatives concentrated in the low-gate families CALV is designed to detect, then the disagreement statistic measures scorer noise, not check invalidity, and Phase 4's meta-loop will downweight valid checks and request new checks targeting a phantom failure mode. To make this assumption testable rather than assumed, CALV uses a disagreement-aware anchor (Phase 1b) and propagates inter-anchor disagreement as an explicit variance term into the Beta-Binomial posterior (Phase 2), so that Phase 4's re-weighting trigger fires on check invalidity rather than scorer noise.

**How it works.**

```pseudocode
Input: task synthesizer S, check suite C = {c_1..c_K}, policy pi, outcome scorer O
Hyperparams: held-out fraction rho=0.2, calibration window W=500 tasks, gate floor g_min=0.1, temperature tau=0.5,
             anchor subsample size n_anchor=100 per family, inter-anchor disagreement threshold delta_anchor=0.2,
             meta-loop trigger delta=0.15

Phase 1 — Dual-loop disagreement collection (every W tasks):
  D_heldout = sample rho fraction of synthesized tasks, never used for check construction
  for each task t in D_heldout:
    rollout pi on t -> trajectory tau_t = (s_1..s_T)
    step_verdicts v_k(s_i) = c_k(s_i) for each check c_k and step s_i
    outcome_label y_t = O(tau_t)  # binary final success from primary scorer O

Phase 1b — Disagreement-aware anchor (stratified subsample):
  for each subtask family F_m (defined in Phase 2):
    D_anchor[m] = stratified sample of n_anchor=100 tasks from D_heldout ∩ F_m
    for each t in D_anchor[m]:
      y_t_primary   = O(tau_t)                      # Bowerbird functional/visual outcome scorer
      y_t_secondary = execution-grounded success label # held-out human- or execution-grounded label
      anchor_disagree[t] = 1[y_t_primary != y_t_secondary]
    rho_anchor[m] = mean(anchor_disagree)            # inter-anchor disagreement rate for family m
    # If rho_anchor[m] > delta_anchor=0.2, the primary scorer is unreliable for family m;
    # widen the posterior (Phase 2) and flag family m for manual audit before Phase 4 re-weighting.

Phase 2 — Per-family calibration:
  cluster D_heldout into subtask families F_1..F_M by tool-invocation signature
  for each family F_m:
    for each check c_k:
      # conditional outcome agreement: does c_k passing predict y=1?
      p_hat[k,m] = (sum over t in F_m, steps i where v_k(s_i)=1 of y_t) / count(v_k=1)
      n_eff[k,m] = effective sample size (Kish) of the above
      # prevalence-adjusted gate: Youden's J = sensitivity + specificity - 1, computed from the
      # same 2x2 table (check-pass x outcome) to disentangle validity from family base rate
      sens[k,m] = P(v_k=1 | y=1);  spec[k,m] = P(v_k=0 | y=0)
      J[k,m]    = sens[k,m] + spec[k,m] - 1          # prevalence-invariant validity statistic
      # Beta-Binomial posterior with Jeffreys prior, widened by inter-anchor disagreement
      alpha[k,m] = p_hat[k,m]*n_eff[k,m] + 0.5
      beta[k,m]  = (1-p_hat[k,m])*n_eff[k,m] + 0.5
      # variance inflation: scale n_eff down by (1 + rho_anchor[m]) so conflicting anchors widen the posterior
      n_eff_adj[k,m] = n_eff[k,m] / (1 + rho_anchor[m])
      alpha_adj[k,m] = p_hat[k,m]*n_eff_adj[k,m] + 0.5
      beta_adj[k,m]  = (1-p_hat[k,m])*n_eff_adj[k,m] + 0.5
      gate_ppv[k,m] = max(g_min, alpha_adj[k,m] / (alpha_adj[k,m]+beta_adj[k,m]))
      # final gate combines PPV (soundness) with prevalence-invariant J (validity), both floored
      gate[k,m] = max(g_min, 0.5*gate_ppv[k,m] + 0.5*max(0, J[k,m]))

Phase 3 — Gated reward for RL:
  for step s_i with check verdicts v(s_i):
    raw_r = sum_k w_k * v_k(s_i) - cost(s_i)   # Bowerbird-style raw step reward
    gated_r = raw_r * mean_{k: v_k=1} gate[k, family(s_i)]
    total_r = gated_r + lambda * y_t   # lambda=1.0 outcome term

Phase 4 — Verifier update (meta-loop):
  if disagreement rate |mean(gate) - 0.5| > delta=0.15 AND rho_anchor[m] <= delta_anchor for the affected family:
    re-weight check suite: downweight checks with gate < g_min*2, request synthesizer S
    to generate new checks targeting the lowest-gate family; add to C
  # If rho_anchor[m] > delta_anchor, the trigger is suppressed for family m and the family is
  # flagged for manual audit rather than re-weighted, so Phase 4 fires on check invalidity not scorer noise.
  return gated_r to RL; updated C to next iteration
```

**Why this design.** We chose a Beta-Binomial posterior over a learned neural calibration head because the calibration quantity must be auditable per check and per subtask family with small effective sample sizes (often n_eff < 30 in a family), and a conjugate posterior gives an explicit uncertainty that a neural head would obscure; the cost is that we assume exchangeability of tasks within a family, which fails if a family's tool-invocation signature is too coarse. We chose to cluster by tool-invocation signature rather than by embedding similarity because the check suite's validity is a function of which tools are exercised, not of semantic task similarity — this directly distinguishes CALV from retrieval-style gating (Anti-Pattern 2), which would match tasks by descriptor and inherit the same uncalibrated check suite. We chose outcome-labeled held-out tasks as the calibration anchor rather than the policy's own log-probabilities because LLM log-probs are known to be miscalibrated for task correctness (Kadavath et al.), and Bowerbird's own outcome scorer already exists as a label source; the cost is that we require a held-out outcome scorer that is itself imperfect, which we bound by using it only for calibration, never for reward, and by adding the Phase 1b disagreement-aware anchor so that inter-anchor conflict widens the posterior rather than silently corrupting the gate. We chose a multiplicative gate with floor g_min rather than a hard threshold because hard thresholding creates a non-stationary reward that destabilizes RL; the cost is that a persistently mis-calibrated check still contributes g_min of reward, which we accept as a shrinkage prior toward zero. A domain expert would not describe CALV as a variant of Bowerbird because Bowerbird's step-level evaluation is fixed and never re-anchored to outcomes; CALV's load-bearing operation is the periodic re-anchoring loop that produces a per-family gate, which Bowerbird's architecture does not contain. Nor is it a variant of Process Reward Models (Lightman 2023): PRMs train a step scorer on human step labels, whereas CALV calibrates an existing check suite against outcome labels without step-level human annotation.

**Why it measures what we claim.** The gated reward `gated_r` is claimed to measure the *soundness* of each step-level check for a subtask family. `gate[k,m]` measures soundness because it combines the Beta-Binomial posterior mean of outcome agreement conditional on check-passing (PPV) with the prevalence-invariant Youden's J, under the assumption that held-out tasks within family m are exchangeable and that the two anchors (primary scorer O and execution-grounded label) agree on the family's outcome labels; this assumption fails when the synthesizer produces a task whose tool-invocation signature matches family m but whose success criterion differs (e.g., a visual-coding task that passes the same functional checks but has a different target layout), or when rho_anchor[m] > delta_anchor so the primary scorer is unreliable for family m, in which case the gate reflects the check's average correlation with the family's dominant success mode or with scorer noise rather than its validity for the new task. The disagreement rate `|mean(gate) - 0.5|` measures *identifiability* of the reward kernel because a gate near 0.5 means the check is uninformative about outcome, which is equivalent to the check being non-identifying under the assumption that outcome labels are noiseless; this fails when the outcome scorer O has systematic false negatives, in which case the disagreement reflects scorer noise rather than check invalidity — the Phase 1b anchor disagreement term rho_anchor[m] is the explicit diagnostic for this failure, and when it exceeds delta_anchor the meta-loop is suppressed for that family. The family clustering by tool signature measures *subtask-family homogeneity* because tool invocation is a sufficient statistic for which checks are exercised under the assumption that checks are pure functions of tool outputs; this fails when two families share tools but differ in check-relevant state, in which case the gate averages over heterogeneous checks and under-rewards the harder family.

## Contribution

['A meta-verifier (CALV) that periodically re-anchors a fixed step-level check suite against held-out outcome labels and produces per-subtask-family Beta-Binomial calibration gates, converting an unidentifiable step reward into an outcome-anchored one.', 'A dual-loop training signal — disagreement between step-level check verdicts and outcome-level success — that drives verifier self-update (re-weighting and check synthesis requests) without human step annotations, operationalizing reward-kernel identifiability as a measurable quantity.', 'A gated reward composition for multimodal agent RL that multiplicatively suppresses uncalibrated step rewards while preserving outcome-level supervision, applicable to any agent whose step checks are pure functions of tool outputs.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Long-horizon visual coding tasks with step-level checks | Matches Bowerbird's dense-check setting where gating matters |
| Primary metric | Success rate on held-out task families | Directly tests whether calibrated gating improves outcomes |
| Baseline | Bowerbird (fixed step-level reward) | Tests sub-claim that static check rewards are miscalibrated |
| Baseline | Trajectory-level RL only | Tests sub-claim that dense gated steps beat outcome-only reward |
| Baseline | Ungated step reward + outcome term | Isolates the calibration gate from dense-reward scaffolding |
| Ablation-of-ours | CALV with embedding-based family clustering | Tests that tool-signature families are load-bearing |

### Why this setup validates the claim

The central claim is that a per-family, outcome-anchored calibration gate makes step-level rewards sounder, so RL should improve most where the fixed check suite is miscalibrated. Bowerbird is the right baseline because it holds the check suite and step-reward scaffolding fixed while removing only the re-anchoring loop; any gain over it is attributable to calibration rather than to denser feedback. Trajectory-level RL isolates whether gated dense steps add anything beyond sparse outcome reward, and the ungated dense-reward baseline separates the gate from the mere presence of step rewards. The embedding-clustering ablation is the decisive internal control: if tool-invocation signatures are what make families homogeneous, switching to semantic clustering should degrade gating specifically on families whose checks are tool-specific. Held-out success rate is the correct primary metric because the gate is calibrated against outcome labels, so a sound gate must translate into better final outcomes, not merely better reward correlation. Together these conditions form a falsifiable test: the method must beat each baseline for the reason its mechanism predicts, not uniformly.

### Expected outcome and causal chain

**vs. Bowerbird (fixed step-level reward)** — On a visual-coding task where a check passes on a layout regression that still satisfies the functional test, Bowerbird's fixed check keeps rewarding the regressing step because its step reward is never re-anchored to outcomes. Our method instead suppresses that check's reward for the relevant tool-signature family because its outcome agreement is low, so the outcome term dominates. We expect a noticeable success-rate gap concentrated on families with low-gate checks, with near parity on families whose checks are already well-calibrated.

**vs. Trajectory-level RL only** — On a long-horizon task where early tool calls are correct but a late verification step is skipped, trajectory-level RL assigns the same sparse reward to every step because it only sees final success. Our method instead credits the correct intermediate steps through gated dense reward because the calibrated checks identify which steps actually advanced the outcome. We expect trajectory-level RL to learn slower and plateau lower on tasks requiring many correct intermediate steps, while our method shows its advantage growing with horizon length.

**vs. Ungated step reward + outcome term** — On a family where one check is systematically uninformative about success, the ungated baseline keeps injecting noise from that check because every passing check contributes full weight. Our method instead shrinks that check toward the gate floor because its Beta-Binomial posterior mean sits near chance, leaving the outcome term to drive learning. We expect the ungated baseline to show higher reward variance and worse final success on low-calibration families, with the two methods converging on high-calibration families.

### What would falsify this idea

If our gain over Bowerbird is uniform across task families rather than concentrated where predicted low-gate checks occur, the claim that calibration is the causal mechanism is wrong. Likewise, if the embedding-clustering ablation matches tool-signature clustering on tool-specific families, the family-homogeneity argument fails.

## References

1. Bowerbird: Evolving and Internalizing Behavioral Strategies for Long-Horizon Visual Coding
