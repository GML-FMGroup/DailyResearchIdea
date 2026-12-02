# Sparse-Depth Manifold Consistency for Policy-Gradient Fine-Tuning of World Action Models

## Motivation

World action models such as LeanWAM reduce training cost by updating future tokens only at boundary-anchored depths, but this asymmetric computation changes the gradient path through the future-prediction objective without any check that the resulting action distribution stays on the manifold that made diffusion policies stable. Prior work (DPPO) established that diffusion parameterization plus policy-gradient fine-tuning yields structured, on-manifold exploration; LeanWAM inherits the diffusion action head but not that stability property, because its sparse-depth future tokens produce a different conditioning signal than the full-depth tokens the policy was pretrained against. The field therefore has an unverified gap: efficiency-oriented sparsification of the imagination pathway silently perturbs the action distribution, and no existing method re-establishes the manifold constraint after sparsification.

## Key Insight

Sparse-depth and full-depth future tokens induce two conditionals over the same diffusion action head, and anchoring the sparse-depth action distribution to the full-depth one via an explicit divergence penalty during policy-gradient fine-tuning restores the on-manifold exploration property that sparsification breaks, because the full-depth conditional acts as a frozen reference chart of the policy manifold.

## Method

**What it is.** We introduce SM-PPO (Sparse-depth Manifold Policy Optimization), a fine-tuning stage for LeanWAM-style world action models. Inputs: a pretrained LeanWAM backbone (shared video backbone, boundary-anchored sparse depth routing for future tokens, diffusion action head), a small set of task demonstrations (N=200 episodes per task), and a task reward. Outputs: a fine-tuned diffusion action head whose action distribution conditioned on sparse-depth future tokens is regularized toward the distribution conditioned on full-depth future tokens.

**Load-bearing assumption (stated explicitly).** SM-PPO assumes the frozen full-depth conditional pi_full(a | o, z_full) of the pretrained LeanWAM is a faithful reference chart of the task-relevant policy manifold, so that KL(pi_sparse_theta || pi_full) measures distance to the true on-manifold action distribution rather than distance to a stale, task-mismatched prior. This assumption is load-bearing: if pi_full is off-support on the fine-tuning task, L_mc becomes a drag toward the wrong distribution and will suppress exactly the task-improving deviations L_pg produces. We therefore make the assumption operational and testable via a per-sample support gate (below), and we report the gate's activation rate as a diagnostic of when the anchor is valid.

**How it works.**

```pseudocode
# Phase 1: freeze reference chart
freeze full-depth path of pretrained LeanWAM -> pi_full(a | o, z_full)
# z_full = future tokens updated at ALL layers; z_sparse = boundary-anchored only

# Phase 1b: calibrate support gate on held-out pretraining data (512 examples)
# For each calibration example, compute log pi_full(a | o, z_full) and
# log pi_sparse_theta0(a | o, z_sparse) at initialization.
# Set gate threshold tau = 10th percentile of log pi_full(a | o, z_full)
# on the calibration set (so 90% of in-support pretraining actions pass).

# Phase 2: policy-gradient fine-tuning with manifold anchor
for each iteration:
    collect rollouts with pi_sparse_theta, storing (o_t, z_sparse_t, a_t, R_t)
    compute advantages A_t via GAE(gamma=0.99, lambda=0.95)

    # diffusion PG update (DPPO-style): reparameterized denoising loss weighted by A_t
    L_pg = - E[ sum_k A_t * log pi_sparse_theta(a_t^{k-1} | a_t^k, o_t, z_sparse_t) ]

    # per-sample support gate: g_t = 1[ log pi_full(a_t | o_t, z_full) >= tau ]
    # (computed with stop-gradient; tau from Phase 1b)

    # manifold-consistency regularizer: divergence between sparse and full conditionals
    # measured on the SAME diffusion noise schedule, K=10 denoising steps
    L_mc = E_{o_t, a_t} [ g_t * D_KL( pi_sparse_theta(.|o_t, z_sparse_t) || sg[pi_full(.|o_t, z_full)] ) ]
    # sg[.] = stop-gradient; pi_full is frozen, never updated

    # sparse-depth routing schedule: anneal boundary anchors from 2 -> full depth
    # over first 20% of iterations, then hold at the pretrained LeanWAM config
    L = L_pg + beta * L_mc        # beta = 0.1, cosine-decayed to 0.01
    update theta by Adam(lr=3e-4)

    # log gate activation rate (fraction of samples with g_t=1) per iteration
```

**Why this design.** We chose a frozen full-depth reference over a jointly-trained consistency target because a moving reference would let both conditionals drift together and the penalty would measure nothing but self-consistency, accepting the cost that the reference is only as good as the pretrained backbone. We chose KL divergence on the diffusion denoising chain over an L2 penalty on predicted noise because the manifold claim is about the action *distribution*, not about point predictions, accepting the cost of higher-variance gradient estimates that we mitigate with K=10 fixed noise samples. We chose to anneal the sparse-depth routing schedule over the first 20% of fine-tuning rather than holding it fixed, because a hard jump from full-depth pretraining to sparse-depth fine-tuning would put the policy off-manifold before the regularizer has signal, accepting the cost that early iterations are less efficient. We added the per-sample support gate g_t because the frozen reference is only a valid chart where the fine-tuning task's actions lie in the pretrained action support; the gate makes L_mc inactive on out-of-support samples rather than pulling the policy back toward a stale prior, accepting the cost that on tasks with low support overlap the regularizer contributes little and SM-PPO reduces toward DPPO. This is not DPPO applied to a new domain: DPPO fine-tunes a diffusion policy with no imagination pathway and no sparse/full conditional pair, so its on-manifold property comes from the parameterization alone; SM-PPO's regularizer is what re-establishes that property after LeanWAM's asymmetric computation, and a domain expert would describe it as a manifold-anchoring constraint, not as DPPO-in-a-WAM.

**Why it measures what we claim.** The KL term `L_mc` measures on-manifoldness of the sparse-depth action distribution because we assume the frozen full-depth conditional `pi_full` is a faithful chart of the pretrained policy manifold; this assumption fails when the pretrained backbone itself was trained on data whose action support does not cover the fine-tuning task, in which case `L_mc` reflects distance to a stale reference rather than distance to the true task manifold. The support gate `g_t` measures whether a given sample lies in the pretrained action support because we assume `log pi_full(a_t | o_t, z_full) >= tau` (with tau calibrated to the 10th percentile of pretraining log-likelihoods) indicates in-support actions; this assumption fails when the full-depth conditional assigns high likelihood to task actions that are nonetheless reward-relevant but absent from pretraining, in which case the gate admits samples that should be down-weighted. The advantage-weighted denoising loss `L_pg` measures task-improving gradient direction because we assume GAE advantages computed from sparse-depth rollouts are unbiased estimates of the return gap between the current and reference policies; this assumption fails under severe partial observability where the sparse tokens omit state information the full tokens carry, in which case `L_pg` reflects noise-driven exploration rather than reward-driven improvement. The routing anneal schedule measures the rate at which the policy is permitted to leave the full-depth chart because we assume the pretrained full-depth path is a valid starting point for the task; this assumption fails on tasks whose action distribution is disjoint from pretraining, in which case the anneal delays rather than enables adaptation.

## Contribution

(1) SM-PPO, a policy-gradient fine-tuning framework for world action models that adds a frozen full-depth manifold-consistency regularizer to the diffusion action head, with an annealed sparse-depth routing schedule. (2) The design principle that efficiency-oriented sparsification of an imagination pathway must be paired with an explicit distributional anchor to the un-sparsified conditional, rather than assumed to preserve the stability properties of the underlying diffusion parameterization. (3) A diagnostic protocol that measures the KL gap between sparse-depth and full-depth action conditionals across fine-tuning, exposing when sparsification silently perturbs the policy.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | ManiSkill-HAB contact-rich manipulation demos (N=200 episodes per task) with task reward | Reward enables PG; contact stresses manifold drift; ManiSkill-HAB provides GPU-accelerated low-level control and a standard benchmark |
| Primary metric | Success rate on partial-observability task subsets | Directly probes sparse-token manifold fidelity |
| Secondary metric | Gate activation rate (fraction of samples with g_t=1) per iteration | Diagnostic of whether pi_full is a faithful chart on the fine-tuning task |
| Baseline | DPPO on LeanWAM diffusion head | Tests whether manifold regularizer adds value |
| Baseline | LeanWAM sparse-depth, no fine-tuning | Tests whether PG fine-tuning itself is needed |
| Baseline | SM-PPO without routing anneal | Tests whether anneal prevents off-manifold collapse |
| Baseline | SM-PPO without support gate (g_t=1 always) | Tests whether the gate prevents stale-reference drag on out-of-support tasks |
| Ablation-of-ours | SM-PPO with L2 noise penalty instead of KL | Tests whether distributional regularizer matters |
| Diagnostic | Reference staleness: KL(pi_full || behavior policy) on fine-tuning task states, correlated with SM-PPO success-rate gain across tasks | Directly tests the load-bearing assumption that pi_full is a faithful chart |

### Why this setup validates the claim

The central claim is that SM-PPO's frozen full-depth KL anchor re-establishes on-manifold behavior after LeanWAM's asymmetric sparse-depth computation, and that this converts advantage-weighted denoising gradients into genuine task improvement rather than drift. Each baseline isolates one sub-claim. DPPO on the LeanWAM action head has policy-gradient fine-tuning and diffusion parameterization but no sparse/full conditional pair, so any gap between it and SM-PPO attributes the gain to the manifold anchor rather than to PG fine-tuning. Un-fine-tuned LeanWAM tests whether fine-tuning is needed at all. SM-PPO without the routing anneal tests whether the anneal, not the KL term, carries the effect. SM-PPO without the support gate tests whether the gate is necessary to prevent the stale-reference drag that the load-bearing assumption warns about. The L2-noise ablation tests whether the claim is specifically about the action distribution rather than point prediction. The reference-staleness diagnostic directly measures whether pi_full is a faithful chart: if KL(pi_full || behavior policy) on fine-tuning task states is low, pi_full is in-support and the anchor is valid; if high, the anchor is stale and SM-PPO's gain should shrink. Success rate on partial-observability subsets is the right metric because the predicted failure mode — sparse tokens omitting state information the full tokens carry — manifests precisely as degraded task success under partial observability, not as a generic loss gap. The gate activation rate is the right secondary metric because it operationalizes the load-bearing assumption: low activation on a task means the anchor is inactive there, and SM-PPO should reduce toward DPPO on that task.

### Expected outcome and causal chain

**vs. DPPO on LeanWAM diffusion head** — On a contact-rich task where sparse future tokens omit gripper-force-relevant state, the DPPO baseline produces off-manifold action drift because its on-manifold property comes only from the diffusion parameterization and nothing constrains the sparse conditional toward the full-depth chart. Our method instead pulls the sparse conditional toward the frozen full-depth reference via L_mc on the same denoising chain, so we expect a noticeable success-rate gap concentrated on partial-observability and contact-rich subsets, with near-parity on fully observed easy subsets. We expect the gap to be largest on tasks where the gate activation rate is high (in-support tasks) and to shrink toward zero on tasks where the gate activation rate is low (out-of-support tasks), which is the predicted signature of the load-bearing assumption.

**vs. LeanWAM sparse-depth, no fine-tuning** — On a task requiring reward-driven adaptation beyond pretraining, the un-fine-tuned baseline produces stale, non-task-directed behavior because it never receives task reward signal. Our method instead applies advantage-weighted denoising updates anchored by L_mc, so we expect SM-PPO to improve monotonically over fine-tuning iterations while the baseline stays flat, with the largest divergence appearing late in training on harder task instances.

**vs. SM-PPO without routing anneal** — On a task whose action distribution is close to pretraining, the no-anneal variant produces early off-manifold collapse because the hard jump from full-depth to sparse-depth routing puts the policy off-chart before the regularizer has signal. Our method instead anneals boundary anchors over the first 20% of iterations, so we expect the no-anneal variant to show higher early-iteration variance and a lower final success rate, with the gap largest in the first fifth of training and narrowing but not closing thereafter.

**vs. SM-PPO without support gate** — On a task whose optimal actions lie outside pretraining support, the no-gate variant applies L_mc to all samples, so the KL term penalizes exactly the task-improving deviations L_pg produces and drags the policy back toward the stale prior. Our method instead gates L_mc by g_t, so we expect the no-gate variant to show lower success rate on out-of-support tasks (where gate activation is low) and near-parity on in-support tasks (where gate activation is high), with the gap correlating with the reference-staleness diagnostic.

### What would falsify this idea

If SM-PPO's gain over DPPO is uniform across fully observed and partial-observability subsets rather than concentrated where sparse tokens omit state information, the manifold-anchoring claim is wrong and the gain is attributable to generic PG fine-tuning. Likewise, if the L2-noise ablation matches KL performance, the distributional-manifold argument fails. If the reference-staleness diagnostic shows no correlation with SM-PPO's success-rate gain across tasks, the load-bearing assumption that pi_full is a faithful chart is unsupported and the anchor's validity is not established.

## References

1. LeanWAM: Lean Imagination for Efficient World Action Model Training
