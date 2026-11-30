# Calibrated Mastery Allocation for Tri-Buffer Sampling in Mixed-Task Reinforcement Learning

## Motivation

Tri-Buffer Sampling in Maco-RL allocates rollout compute by a per-sample 'mastery' estimate, but the buffer-selection distribution is never constrained to be monotone in actual policy competence, so a misestimated mastery silently starves frontier samples — the exact failure mode Maco-RL's continual-expansion results cannot diagnose because its evaluation only reports aggregate scores. This is a meta-level problem recurring across allocation-based MTRL: ARS (venue:icml:2025:624484beba22) similarly rescales rewards from history without any identifiability check that the scaling tracks true task difficulty, and M3DT (venue:icml:2025:5a32a5cb4465) expands experts on fixed task counts without verifying that per-task competence is what drives the routing. The root cause is structural: mastery is treated as a reliable scalar observable, when it is actually a latent quantity inferred from the same policy that consumes it, creating a feedback loop with no external anchor.

## Key Insight

Anchoring the latent mastery score to an exogenous held-out competence probe and enforcing monotonicity of the selection distribution in the calibrated score turns the buffer from an open-loop heuristic into a closed-loop allocation rule whose ordering is identifiable independently of the policy's self-assessment.

## Method

**What it is.** We introduce CAM-TBS (Calibrated Mastery Tri-Buffer Sampling), a drop-in replacement for Maco-RL's Tri-Buffer Sampling that (i) re-estimates per-sample mastery against a held-out competence probe disjoint from the training rollouts and (ii) constrains the buffer-selection distribution to be monotone non-decreasing in the calibrated mastery estimate. Inputs: a stream of (task-domain, sample, current-mastery-estimate) tuples from the quota-based scheduler; a frozen held-out probe set per domain. Outputs: a calibrated mastery score per sample and a sampling probability vector over the three buffers.

**Load-bearing assumption (stated explicitly).** The probe-relative competence c(s) is treated as an unbiased, distribution-matched estimate of the policy's true success rate on training sample s, so that the isotonic map f fitted on (m_hat(s), c(s)) pairs recovers a genuine monotone ordering of true competence rather than an artifact of probe-set composition. This assumption is load-bearing: if it fails, m_cal carries no ordering information and the allocation rule is no better than the raw heuristic. The method below operationalizes this assumption via a probe-relative competence estimator that is re-scored every K=500 policy steps (not only at expansion rounds) and a Spearman rank-correlation gate that checks whether calibration is informative before it is allowed to drive allocation.

**How it works.**

```pseudocode
# Phase 1: probe construction (once per domain, refreshed every K=500 policy steps)
for each domain d:
    D_probe[d] <- uniform sample of N=256 trajectories from d, HELD OUT from training
    # never used for gradient updates; only for scoring
    # refresh: re-draw D_probe[d] every K=500 policy steps to track the current policy

# Phase 2: per-sample mastery re-estimation (every K=500 policy steps)
for each sample s in buffer with current estimate m_hat(s):
    # probe-relative competence: does the policy solve probe items of comparable difficulty?
    # difficulty of probe item p is externally labeled by its reference return bin (not by m_hat)
    c(s) <- mean success of current policy on D_probe[d(s)] restricted to probe items
            whose externally labeled difficulty is within +-delta=0.1 of m_hat(s)
    # calibration regression: fit isotonic map f: m_hat -> c on all scored samples
    f <- IsotonicRegression(fit on {(m_hat(s), c(s))})
    m_cal(s) <- f(m_hat(s))          # monotone, calibrated mastery

# Phase 2b: calibration informativeness gate (every K=500 policy steps)
rho <- Spearman(m_cal, held-out success on D_probe[d])
if rho < rho_min=0.2:
    # calibration is uninformative (degenerate or anti-correlated); fall back to raw m_hat
    m_cal(s) <- m_hat(s) for all s
    log flag 'calibration_uninformative'

# Phase 3: monotone-constrained buffer allocation
# buffers: mastered (H), frontier (M), weak (L) by m_cal quantiles q_lo=0.3, q_hi=0.7
p_raw <- softmax_beta( -alpha * m_cal(s) )   # alpha=1.0, beta per-buffer base rate
# enforce monotonicity: p must be non-increasing in m_cal within each buffer assignment
p <- project_onto_monotone_cone(p_raw, order=m_cal)   # PAVA projection, O(n log n)
# frontier floor: no frontier sample may receive p < p_min=1e-3
p <- max(p, p_min) restricted to M-buffer; renormalize
sample batch according to p

# Phase 4: starvation audit (diagnostic, every K steps)
starvation_rate <- fraction of M-buffer samples with p < 2*p_min for > T=5 consecutive K-windows
if starvation_rate > 0.05: raise flag, increase p_min by 2x and log
```

**Why this design.** We chose a held-out probe over the policy's own rollout success because the latter is the very quantity being estimated and would make the calibration circular, accepting the cost that probe items must be curated and refreshed (every K=500 policy steps) to avoid staleness as the policy improves. We chose isotonic regression over a parametric sigmoid calibration because monotonicity is the property we need and isotonic regression enforces it nonparametrically without assuming a functional form, accepting the cost of higher variance when scored samples are few (mitigated by the N=256 probe floor). We chose PAVA projection onto the monotone cone over simply sorting the probabilities because projection preserves the relative magnitudes of the raw softmax allocation while only repairing order violations, accepting the cost of an O(n log n) step per batch. We chose a hard floor p_min on frontier samples over a soft penalty because silent starvation is a discrete failure that soft penalties can still permit, accepting the cost of a small forced-exploration budget. A domain expert would not describe CAM-TBS as a variant of Maco-RL's Tri-Buffer Sampling: Maco-RL partitions samples by an unvalidated mastery scalar and allocates compute heuristically, whereas CAM-TBS replaces that scalar with a probe-anchored, isotonically calibrated quantity and makes the allocation rule's ordering a constrained optimization rather than a heuristic — the closest named prior is standard importance-sampling with a learned difficulty predictor, and CAM-TBS differs by making the predictor's output externally validated and the sampler's monotonicity a hard constraint.

**Why it measures what we claim.** The probe-relative competence c(s) measures true policy competence on sample s because the assumption that the held-out probe is drawn from the same task distribution as s and is disjoint from training makes c(s) an unbiased estimate of the policy's success rate on comparable-difficulty items; this assumption fails when the probe distribution drifts from the training distribution (e.g., after a domain expansion that changes the difficulty mix), in which case c(s) reflects probe-set staleness rather than current competence. The isotonic map f measures calibrated mastery because the assumption that true competence is monotone non-decreasing in the raw mastery estimate makes isotonic regression the minimum-variance monotone estimator; this assumption fails when the raw estimator is anti-correlated with competence (e.g., early in training when m_hat is initialized uniformly), in which case f collapses to a constant and m_cal carries no ordering information. The PAVA-projected probability p measures the claimed monotone allocation because the assumption that the monotone cone projection preserves the softmax's intended allocation magnitudes makes projection a minimal repair; this assumption fails when many samples are tied in m_cal, in which case projection redistributes mass arbitrarily within ties and p reflects tie-breaking rather than calibrated ordering. The starvation rate measures silent frontier starvation because the assumption that sustained p < 2*p_min over T windows implies the sample is not being learned makes the diagnostic a valid detector; this assumption fails when the frontier buffer is intentionally small, in which case the rate reflects buffer sizing rather than starvation.

## Contribution

['CAM-TBS, a calibrated mastery allocation rule for Tri-Buffer Sampling that couples a held-out competence probe, isotonic mastery calibration, and monotone-cone-constrained sampling probabilities into a single closed-loop buffer-selection mechanism.', 'A design principle: buffer allocation in mixed-task RL should be monotone in an externally validated competence estimate rather than in a policy-internal mastery scalar, with a hard frontier floor and an explicit starvation diagnostic as the operationalization of that principle.', "A starvation-audit diagnostic that converts silent frontier starvation from an undetectable aggregate-score artifact into a measurable per-sample quantity, enabling detection of the failure mode Maco-RL's aggregate evaluation cannot expose."]

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Two of the five mixed-task benchmarks from Maco-RL (e.g., the two with the largest domain-expansion shifts) for the main claim, plus a single-benchmark continual-expansion study | Scopes compute while preserving the expansion regime where the failure is predicted |
| Primary metric | Overall score vs. single-task specialists | Directly tests frontier expansion claim |
| Baseline | Maco-RL (unmodified TBS) | Isolates the sampling-rule contribution |
| Baseline | Single-task specialists | Tests whether unified policy beats specialization |
| Baseline | Maco-RL with uncalibrated mastery scalar | Tests calibration vs. raw mastery ordering |
| Baseline | Learned difficulty predictor with importance-sampling correction (closest named prior) | Tests whether probe-anchored isotonic calibration differs in ordering from a standard IS-corrected predictor |
| Ablation-of-ours | CAM-TBS without isotonic calibration | Tests whether calibration drives the gain |
| Ablation-of-ours | CAM-TBS without the Spearman informativeness gate | Tests whether the gate prevents degenerate calibration from harming allocation |

### Why this setup validates the claim

The central claim is that replacing Maco-RL's unvalidated mastery scalar and heuristic allocation with a probe-anchored, isotonically calibrated quantity plus a monotone-constrained sampler improves frontier exploration and preserves mastered capabilities. The unmodified Maco-RL baseline tests whether the sampling rule itself — not the surrounding pipeline — is responsible for any gain; if CAM-TBS beats Maco-RL while sharing its scheduler and model, the sampling change is implicated. The uncalibrated-mastery baseline isolates calibration from monotone projection: it keeps PAVA and the frontier floor but uses raw m_hat, so any gap between it and full CAM-TBS localizes the benefit to isotonic re-estimation. The single-task-specialist baseline tests the stronger claim that mixed-task learning with calibrated allocation reaches or exceeds per-task training, which is the frontier-expansion signal Maco-RL already reports. The learned-difficulty-predictor-with-IS-correction baseline tests whether the probe-anchored isotonic calibration produces a different ordering than a standard importance-sampling-corrected predictor; if no regime shows a difference, the contribution is better framed as a diagnostic/audit tool. The ablation removes calibration entirely, so if the ablation matches full CAM-TBS the calibration mechanism is inert and the idea fails. The informativeness-gate ablation tests whether the Spearman gate is necessary to prevent degenerate calibration from harming allocation. Overall score is the right metric because it aggregates across domains and is the quantity Maco-RL's own results are framed against, making the comparison interpretable rather than novel-metric-driven. Additionally, we report a quantitative grounding study: the Spearman correlation between probe-relative competence c(s) and actual held-out rollout success on the same samples across training, and the fraction of samples in the degenerate/anti-correlated and tied regimes, to convert the hand-waved 'unbiased estimate' and 'minimal repair' claims into measured quantities.

### Expected outcome and causal chain

**vs. Maco-RL (unmodified TBS)** — On a case where a domain expansion shifts the difficulty mix and the raw mastery scalar drifts from true competence, the baseline produces a buffer allocation that over-samples already-mastered samples because its mastery estimate is never externally validated and its allocation is heuristic. Our method instead re-estimates competence against a held-out probe and projects the allocation onto the monotone cone, so we expect a noticeable gap concentrated on the newly expanded domains and near-parity on the original two, with the starvation audit flagging fewer frontier samples under CAM-TBS.

**vs. Single-task specialists** — On a case where a single unified policy must serve many domains, the specialists produce strong per-task scores but no transfer and no continual expansion because each is trained from scratch without shared allocation. Our method instead allocates compute by calibrated frontier mastery, so we expect CAM-TBS to close most of the specialist gap on mature domains and exceed specialists on the frontier domains where continual expansion pushes outward, mirroring Maco-RL's reported direction but with a wider margin on the expansion rounds.

**vs. Maco-RL with uncalibrated mastery scalar** — On a case where the raw mastery estimator is initially uniform across samples, the uncalibrated baseline produces a near-flat allocation and cannot distinguish frontier from mastered samples because its ordering carries no competence information early in training. Our method instead fits the isotonic map on probe-scored samples, so even a degenerate raw estimator yields a calibrated ordering once enough samples are scored; we expect the gap to be largest in the first expansion rounds and to shrink toward parity late in training, which is the signature that calibration, not the sampler, is doing the work.

**vs. Learned difficulty predictor with importance-sampling correction** — On a case where the probe distribution drifts from the training distribution after a domain expansion, the IS-corrected predictor may produce an ordering that differs from the probe-anchored isotonic calibration because it reweights by likelihood ratios rather than using externally labeled probe difficulty. Our method instead fits the isotonic map on probe items with externally labeled difficulty and gates calibration by Spearman correlation, so we expect a regime where the two orderings diverge and CAM-TBS shows better frontier exploration; if no such regime exists, we will report that the contribution is a diagnostic/audit tool rather than a new sampler.

### What would falsify this idea

If CAM-TBS's gain over unmodified Maco-RL is uniform across all domains and expansion rounds rather than concentrated where the probe-vs-rollout divergence and early-training degeneracy are predicted to occur, then the calibration and monotone-projection mechanisms are not the cause of any improvement and the central claim is wrong. Equally falsifying: if the uncalibrated-mastery baseline matches full CAM-TBS on the expansion rounds, calibration is inert.

## References

1. Maco-RL: Scaling Agent Capabilities with Mixed-Task Reinforcement Learning
