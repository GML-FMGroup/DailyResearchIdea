# Gradient-Contribution Feedback Control for Adaptive Rollout Quotas in Mixed-Task RL

## Motivation

Maco-RL's quota-based scheduler stabilizes mixed-task reinforcement learning by balancing per-domain gradient contributions, but its quota vector is fixed and manually specified under an implicit stationarity assumption — that each domain's relative gradient contribution stays put during training and continual domain expansion. In continual expansion the domain set grows and per-domain difficulty drifts, so a static quota vector silently over- or under-serves domains whose contribution has moved, and the scheduler's own balancing objective is never actually measured at runtime. This is the recurring meta-level failure across multi-task RL schedulers and reward/transfer frameworks (e.g., Maco-RL's manual quotas, CRA's task-agnostic reward distillation, ARS's global reward scaling): the allocation signal is specified offline rather than inferred from the statistics that the optimizer actually observes.

## Key Insight

Per-domain gradient contribution is a directly observable control signal, so rollout quotas can be driven by a closed-loop proportional-integral law on measured gradient norms and pairwise gradient conflict rather than by an offline stationary prior — the loop's integral term absorbs non-stationary drift that no fixed quota vector can represent.

## Method

**What it is.** GAC (Gradient-Adaptive Controller) replaces Maco-RL's fixed quota vector with an online controller. Inputs: per-domain gradient norm g_i(t), per-domain reward-progress rate r_i(t), and pairwise gradient cosine-conflict c_ij(t) measured on the shared policy. Output: a per-domain rollout quota q_i(t) fed to Maco-RL's asynchronous scheduler.

**Load-bearing assumption (stated explicitly).** GAC assumes that a domain's shared-policy gradient norm, discounted by pairwise gradient conflict, is a valid online proxy for that domain's marginal contribution to unified-policy learning — i.e., that high gradient energy with low conflict identifies under-served domains rather than merely redundant or noisy ones. This assumption is load-bearing: if it fails, the PI loop equalizes gradient energy rather than contribution. To make the assumption testable rather than asserted, GAC (i) normalizes g_i by a running estimate of that domain's own gradient norm so s_i measures relative change rather than absolute scale, (ii) gates the integral update on a sign-consistency test so scale artifacts and periodic curriculum noise are not integrated as drift, and (iii) reports the rank correlation between s_i and a held-out leave-one-domain-out marginal-contribution probe (see experiment) before the loop's gains are attributed to contribution balancing.

**How it works.**

```pseudocode
# every K=10 scheduler steps, on the shared policy theta
# running per-domain gradient-norm scale (EMA, beta_g=0.95), initialized to first observed g_i
gbar_i <- beta_g * gbar_i + (1 - beta_g) * g_i
for each active domain i:
    g_i   = || grad_theta L_i(batch_i) ||          # per-domain grad norm
    ghat_i = g_i / (gbar_i + eps)                  # scale-invariant relative gradient signal
    c_i   = mean_j  max(0, -cos(grad_i, grad_j))   # mean conflict vs other domains
    r_i   = EMA(reward_i, beta=0.9) delta over window # progress rate
    # contribution score: high relative norm, low conflict, slow progress => needs quota
    s_i   = log(ghat_i + eps) - lambda_c * c_i + lambda_r * (1 - r_i)   # lambda_c=0.5, lambda_r=0.3
    # PI update on log-quota (multiplicative, keeps q>0)
    e_i   = s_i - mean_k s_k                      # relative contribution error
    # stationarity gate: accumulate integral only when sign of e_i is consistent over last W=3 windows
    if sign(e_i) == sign(e_i at t-1) == sign(e_i at t-2):
        z_i  <- clip(z_i + eta_I * e_i, -1, 1)    # integral state, eta_I=0.05
    u_i   = eta_P * e_i + z_i                     # eta_P=0.2
    logq_i <- logq_i + u_i
    q_i   = softmax(logq_i / tau) * B             # tau=1.0, B = total rollout budget
# on new domain arrival: initialize z_new=0, gbar_new = mean(gbar over active domains), logq_new = mean(logq), renormalize
```

**Why this design.** We chose a proportional-integral law over a bandit or REINFORCE quota learner because the scheduler must react within tens of steps and the gradient statistics are dense, low-variance signals available every step — a bandit would waste the budget exploring quota arms, accepting the cost that PI gains (eta_P, eta_I) must be tuned per scale. We chose log-space (multiplicative) quota updates over additive updates because quotas are simplex-constrained and a small domain must not be zeroed out by an additive decrement, accepting that the softmax temperature tau adds one hyperparameter. We chose to include the conflict term c_i explicitly rather than rely on gradient norm alone because Maco-RL's stated purpose is balancing *contributions*, and a high-norm domain that conflicts with every other domain is a destabilizer, not a contributor; this costs an O(n^2) pairwise cosine computation per update, which is negligible for the tens-of-domains regime. We chose to reset the integral state on domain arrival rather than carry it over, because a new domain has no history and inheriting a stale integral would bias its first quotas. We chose to normalize g_i by its own running scale gbar_i because raw gradient norm is dominated by loss magnitude and batch composition, so an unnormalized score's ranking across domains can flip with reward scaling alone — the pathology ARS was built to fix — and the PI integral would then integrate a scale artifact as if it were difficulty drift. We chose to gate the integral on sign consistency over W=3 windows because the integral is meant to absorb sustained one-sided error (a level shift in contribution), not transient or periodic noise; the gate costs one extra buffer of past errors per domain. A domain expert would not describe this as a variant of Maco-RL: Maco-RL *presupposes* a quota vector and merely executes it asynchronously, whereas GAC makes the quota vector the output of a measured feedback loop, and the integral state is the object that represents non-stationarity — a quantity Maco-RL's formulation does not contain. Nor is it a generic PID-on-loss wrapper (e.g., loss-balancing schemes such as GradNorm): those act on task *loss weights* for a fixed task set, whereas GAC acts on *rollout allocation* under a growing, non-stationary domain set and must renormalize against a fixed budget B.

**Why it measures what we claim.** The computational quantity `s_i` measures *domain contribution to shared-policy learning* because the assumption is that the shared-policy gradient norm, normalized by the domain's own running gradient scale and weighted by cross-domain non-conflict, is the marginal information a domain supplies to the unified policy — the same quantity Maco-RL's manual quotas are meant to equalize; this assumption fails when a domain's gradient is large but redundant (aligned with an already-mastered domain), in which case `s_i` reflects raw relative gradient energy rather than marginal contribution, and the conflict term only partially corrects it. The integral state `z_i` measures *non-stationary drift in domain difficulty* because the assumption is that sustained one-sided PI error is caused by a level shift in the domain's contribution rather than transient noise; this assumption fails when the error is periodic (e.g., curriculum-like reward schedules), in which case the sign-consistency gate suppresses accumulation and the clip to [-1,1] prevents runaway but also caps tracking. The progress rate `r_i` measures *mastery* because the assumption is that EMA reward slope tracks learning progress; it fails on sparse-reward domains where reward is flat until a threshold, in which case `r_i` under-weights exactly the domains that most need quota — which is why `r_i` enters with weight lambda_r=0.3 rather than dominating. The conflict term `c_i` measures *optimization destabilization* because the assumption is that conflicting gradients dominate the shared update rather than being averaged out by the optimizer; this assumption fails when conflict is present but the conflicting component's magnitude is small relative to the aligned component, in which case `c_i` reflects benign directional disagreement rather than destabilization, and the update-variance diagnostic (see experiment) is reported alongside `c_i` to expose this failure.

## Contribution

(1) A closed-loop gradient-adaptive quota controller (GAC) that replaces Maco-RL's fixed manual quota vector with a proportional-integral law over measured per-domain gradient norms, pairwise gradient conflict, and reward-progress rate, including a domain-arrival renormalization rule for continual expansion. (2) A design principle: rollout allocation in mixed-task RL should be driven by the same gradient statistics the optimizer observes, with an integral state as the explicit representation of non-stationary domain difficulty, rather than by an offline stationary prior. (3) An ablation protocol isolating the contribution of the conflict term, the integral term, and the progress term under both fixed and continually expanding domain sets.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
| --- | --- | --- |
| Dataset | Five mixed-task benchmark suite from Maco-RL | Same regime where fixed quotas were validated |
| Primary metric | Overall aggregate score across domains | Directly reflects contribution-balanced learning, not per-task peaks |
| Baseline | Maco-RL fixed quota vector | Tests whether online quota control beats static allocation |
| Baseline | Maco-RL with reward-only quota signal | Tests whether gradient/conflict terms add value |
| Baseline | Single-task specialists | Tests whether unified policy actually competes |
| Baseline | GradNorm-style loss-weighting controller on same shared policy | Tests whether loss-weighting alone matches rollout reallocation |
| Baseline | PCGrad-style conflict-projection on same shared policy | Tests whether conflict handling alone matches GAC's allocation |
| Ablation-of-ours | GAC without conflict term (λ_c=0) | Isolates the destabilizer-detection sub-claim |
| Ablation-of-ours | GAC without scale normalization (ghat_i = g_i) | Isolates the scale-invariance sub-claim |
| Ablation-of-ours | GAC without stationarity gate (always accumulate z_i) | Isolates the drift-vs-noise sub-claim |
| Diagnostic | Rank correlation between s_i and leave-one-domain-out marginal-contribution probe | Validates the load-bearing proxy assumption |
| Diagnostic | Update-variance diagnostic: variance of shared-policy update norm across scheduler windows | Tests whether c_i tracks destabilization |

### Why this setup validates the claim

The central claim is that Maco-RL's fixed quota vector is the binding constraint on mixed-task scaling, and that a measured feedback loop over gradient statistics recovers contribution balance that manual quotas only approximate. Maco-RL fixed-quota is the right primary baseline because it isolates exactly this variable: same scheduler, same buffer, same budget, only the quota source differs, so any gain is attributable to the controller rather than to architecture. The reward-only-quota baseline decomposes the claim further — if GAC's advantage survives when the quota signal is restricted to reward progress, the gradient-norm and conflict terms are doing no work and the design collapses to a simpler idea; if it does not survive, the gradient statistics are the load-bearing part. The GradNorm-style and PCGrad-style baselines are the formal contrast experiments the reviewer requested: they apply loss-weighting and conflict-projection to the same shared policy, so if GAC's rollout-allocation signal produces gains that loss-weighting cannot, the claimed distinction from PID-on-loss is empirically established rather than asserted. The conflict-free ablation isolates the specific sub-claim that high-norm-but-conflicting domains are destabilizers, since removing λ_c should hurt precisely on domain sets containing such a domain. The scale-normalization and stationarity-gate ablations isolate the two repairs to the load-bearing assumption: if removing either matches full GAC, the proxy is not scale-sensitive or drift-sensitive as claimed. The two diagnostics directly measure the load-bearing assumption: the rank correlation between s_i and the leave-one-domain-out marginal-contribution probe tests whether s_i tracks contribution rather than gradient energy, and the update-variance diagnostic tests whether c_i tracks destabilization rather than benign directional disagreement. The single-task specialist baseline is a sanity anchor: a unified policy that fails to approach specialist parity means the quota controller is irrelevant because the shared-policy substrate is the bottleneck. Aggregate score is the correct primary metric because the predicted effect is a rebalancing of contribution across domains, which shows up as aggregate improvement even when individual easy domains trade small losses for large gains on starved domains; per-task maxima would hide exactly this trade.

### Expected outcome and causal chain

**vs. Maco-RL fixed quota vector** — On a case where a late-arriving domain has a small fixed quota but a steep, non-redundant gradient, the baseline under-samples it because its quota was set before the domain existed and never adapts, so the domain's contribution is starved and aggregate score plateaus. Our method instead raises that domain's quota within a few scheduler windows because its high relative gradient norm and low conflict produce a positive relative-contribution error that drives the integral state upward, so we expect a visible aggregate gap concentrated on the expanding-domain subsets, with near-parity on the static-domain subsets.

**vs. Maco-RL with reward-only quota signal** — On a case where a high-norm domain conflicts with every other domain, the reward-only baseline keeps feeding it quota because its reward slope looks healthy, and the shared policy oscillates as conflicting gradients dominate updates, producing unstable or regressing aggregate scores. Our method instead suppresses that domain's quota because the conflict term c_i directly penalizes it, so we expect the reward-only baseline to show higher variance across scheduler windows and our method to show a smoother aggregate trajectory with the gap largest on domain sets containing a known conflicting pair.

**vs. GradNorm-style loss-weighting controller** — On a case where a starved domain needs more rollout samples rather than a larger loss weight, the GradNorm-style baseline reweights its loss but cannot increase its share of the rollout budget, so the domain remains under-sampled and its gradient estimate stays high-variance, producing a smaller aggregate gain than GAC. Our method instead reallocates the rollout budget itself, so we expect GAC to outperform the loss-weighting baseline specifically on expanding-domain subsets where sample starvation is the binding constraint, with near-parity on static-domain subsets where loss-weighting suffices.

**vs. PCGrad-style conflict-projection** — On a case where a high-norm domain conflicts with every other domain, the PCGrad-style baseline projects away the conflicting component but keeps the domain's rollout quota fixed, so the shared policy avoids oscillation but the domain remains under-sampled and its contribution is not increased. Our method instead both penalizes the conflicting domain's quota and raises the quota of under-served non-conflicting domains, so we expect GAC to show a larger aggregate gap on domain sets containing a known conflicting pair, and the update-variance diagnostic to show that PCGrad reduces variance without recovering the starved domain's contribution.

**vs. Single-task specialists** — On a case where two domains require genuinely different coordination patterns, the specialists each solve their own domain but cannot share, so a unified policy trained without contribution balancing drifts toward one domain's pattern and lags on the other. Our method instead keeps both domains' gradients represented in the shared update because quota is continuously reallocated toward whichever domain is currently under-contributing, so we expect our unified policy to close most of the per-domain gap to specialists rather than matching one and trailing the other.

**Diagnostic: rank correlation between s_i and marginal-contribution probe** — We expect Spearman rank correlation between s_i and the leave-one-domain-out aggregate delta to be positive and significantly above zero across training windows; if it is near zero or negative, the load-bearing assumption fails and the PI loop is equalizing gradient energy rather than contribution.

**Diagnostic: update-variance vs. c_i** — We expect c_i to correlate positively with the variance of the shared-policy update norm across scheduler windows on domain sets containing a known conflicting pair; if c_i is high but update variance is low, conflict is present but benign, and the conflict term is not measuring destabilization.

### What would falsify this idea

If GAC's gain over fixed-quota Maco-RL is uniform across all domain subsets rather than concentrated on expanding-domain and conflicting-domain subsets, the causal story that quota misallocation is the binding constraint is wrong. Equally, if the conflict-free ablation matches full GAC on domain sets containing a known high-norm conflicting domain, the conflict term is not measuring destabilization and the central mechanism claim fails; and if the rank correlation between s_i and the marginal-contribution probe is not positive, the load-bearing proxy assumption fails and the PI loop's gains cannot be attributed to contribution balancing.

## References

1. Maco-RL: Scaling Agent Capabilities with Mixed-Task Reinforcement Learning
