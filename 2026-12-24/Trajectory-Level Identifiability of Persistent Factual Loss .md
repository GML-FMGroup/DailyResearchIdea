# Trajectory-Level Identifiability of Persistent Factual Loss in LLM Post-Training

## Motivation

Existing per-fact forgetting measurements treat each checkpoint's recall probability as a local sufficient statistic, so the same assumption that enables per-fact tracking structurally blocks persistence identification: an observed disappearance at one checkpoint cannot be distinguished from sampling-induced fluctuation without modeling cross-checkpoint dependence. The repeated-rollout estimator of 'Did Your LLM Really Forget?' demonstrates that sampling variability alone produces many disappearances and reappearances and that prior methods overestimate persistent knowledge loss, yet it still compares checkpoints through local recall estimates rather than a joint longitudinal model with an explicit persistence criterion. This is a meta-level bottleneck: across factual-recall studies, the field's trajectory-level conclusions inherit the identifiability limits of its checkpoint-local estimators.

## Key Insight

Persistent factual loss is identifiable exactly when per-fact recall is modeled as a latent Markov state with an absorbing-loss transition shared across checkpoints, because cross-checkpoint sampling correlation is then a nuisance parameter that can be profiled out while the absorbing state supplies the persistence criterion that local recall probabilities cannot express.

## Method

**What it is.** TRACE (Trajectory-level Recall with Absorbing-state Certified Estimation) takes as input repeated binary rollouts for each fact at each intermediate post-training checkpoint and outputs, per fact, a persistent-loss indicator, a posterior probability of persistent loss, and a certified lower bound on persistent recall derived from the joint longitudinal model.

**Load-bearing assumption (stated explicitly).** TRACE assumes that factual recall loss during post-training is *absorbing*: once a fact enters the latent `lost` state it can never return to `recallable`. This is a modeling assumption, not an empirical fact, and it is the single assumption on which the persistence criterion rests. Because the source evidence reports that individual facts' recall probabilities fluctuate and reappear across post-training checkpoints, the absorbing model is therefore treated as a *special case* of a reversible three-state HMM in which the `lost -> recallable` recovery probability is a free parameter `b_recover`; the absorbing model is the restriction `b_recover = 0`, and the data can reject it. All results are reported for both the absorbing model (`b_recover = 0`) and the reversible model (`b_recover` estimated), with a likelihood-ratio test of `H0: b_recover = 0`.

**How it works.**

```pseudocode
Input: facts f=1..F; checkpoints t=0..T; rollouts y_{f,t,r} in {0,1}, r=1..R_t
       (pre-registered schedule: T+1 checkpoints, R_t = 32 rollouts per fact per checkpoint)
Output: persistent-loss set L, per-fact P(persistent loss), certified lower bound LB_recall

1. Fit per-fact latent trajectory model (EM over checkpoints):
     latent state z_{f,t} in {recallable, at-risk, lost}
     transition matrix A (shared across facts, estimated by EM):
        recallable -> at-risk with prob a; at-risk -> lost with prob b;
        lost -> lost with prob 1 - b_recover; lost -> recallable with prob b_recover
        (ABSORBING MODEL = special case b_recover = 0; REVERSIBLE MODEL = b_recover free)
     emission: y_{f,t,r} ~ Bernoulli(p_{z_{f,t}}), p_lost = 0, p_recallable = p_hi, p_at-risk = p_mid
     sampling correlation across checkpoints handled by conditioning emissions
     on the shared latent trajectory z_{f,0:T} (not on independent per-checkpoint p_hat)
     EM initialization: A initialized to a=0.1, b=0.1, b_recover=0.05; p_hi=0.9, p_mid=0.5;
     run to convergence (relative log-likelihood change < 1e-6, max 200 iterations)
2. Profile out the cross-checkpoint sampling correlation:
     for each fact, compute posterior over trajectories gamma_f(z_{0:T})
     using forward-backward with transition A and emission likelihoods
3. Persistence criterion (defined for both models):
     absorbing model: persistent_loss(f) = 1 if P(z_{f,T} = lost | y_{f,0:T}) >= tau (tau=0.5)
     reversible model: persistent_loss(f) = 1 if P(z_{f,t} = lost for all t >= t0 | y_{f,0:T}) >= tau
       for the pre-registered dwell horizon t0 = T - 2 (i.e., lost at the last 3 checkpoints)
     persistent_recall(f) = 1 - P(persistent_loss(f)=1 | y_{f,0:T})
4. Certified lower bound on persistent recall:
     LB_recall = (1/F) * sum_f [ 1 - U_f ], where U_f is the upper
     confidence limit on P(persistent_loss(f)=1 | y_{f,0:T}) from a Hoeffding bound over the
     R_t rollouts at each checkpoint, propagated through the forward-backward
     recursion (valid under conditional independence of rollouts given z_{f,t});
     confidence level 1 - alpha = 0.95, Hoeffding range = 1 per rollout
5. Return L = {f : persistent_loss(f)=1}, P(persistent loss) per fact, LB_recall
   plus the likelihood-ratio statistic for H0: b_recover = 0
```

**Why this design.** We chose a shared-transition hidden Markov model with an absorbing lost state over independent per-checkpoint recall-probability estimates because the absorbing state is the minimal structure that makes 'persistent' a well-defined model quantity rather than a heuristic threshold on a sequence of noisy point estimates, accepting the cost that the transition matrix is assumed shared across facts and must be validated per post-training regime. We chose to condition emissions on the latent trajectory rather than model cross-checkpoint sampling correlation through an explicit covariance matrix because conditional independence given the latent state is the standard HMM factorization that keeps the forward-backward recursion tractable, accepting the cost that residual correlation not explained by the latent state is absorbed into emission noise. We chose a Hoeffding-based upper confidence limit on the lost-state posterior propagated through the recursion over a bootstrap interval because it yields a conservative certified lower bound without distributional assumptions on the rollouts, accepting the cost of a looser bound at small R_t. This is not a variant of the repeated-rollout estimator of 'Did Your LLM Really Forget?', which treats each checkpoint's recall probability as a local sufficient statistic and therefore cannot express an absorbing-loss persistence criterion; the latent-state coupling is the structural difference. Because the absorbing assumption is load-bearing and the source evidence reports reappearance of facts, we parameterize recovery explicitly (`b_recover`) and report the absorbing model as the `b_recover = 0` restriction rather than as an untested premise.

**Why it measures what we claim.** The posterior probability P(z_{f,T}=lost | y_{f,0:T}) measures persistent factual loss because the absorbing-state assumption makes 'lost' equivalent to 'not recallable at any later checkpoint', so a fact that merely fluctuates in recall probability cannot occupy the absorbing state; this assumption fails when a fact genuinely recovers after a long absence (non-absorbing loss), in which case the posterior reflects a transient low-recall episode rather than durable forgetting — which is why the reversible model with the dwell-time criterion is reported alongside it. The shared transition matrix A measures the post-training regime's forgetting dynamics because pooling across facts assumes transition rates are exchangeable within a regime; this assumption fails when facts have heterogeneous susceptibility (e.g., proximity-dependent forgetting reported in medical knowledge injection), in which case A reflects an average rate that misclassifies borderline facts. The certified lower bound LB_recall measures guaranteed persistent recall because the Hoeffding bound assumes rollouts are conditionally independent given the latent state; this assumption fails when decoding is correlated across rollouts (e.g., shared prompt artifacts), in which case the bound reflects an optimistic estimate rather than a certified floor.

## Contribution

(1) TRACE, a trajectory-level identifiability framework that models per-fact recall as a latent Markov state with an absorbing-loss transition across intermediate post-training checkpoints, replacing checkpoint-local recall-probability estimates with a joint longitudinal model that explicitly separates genuine probability drift from sampling-induced disappearance/reappearance. (2) A persistence criterion and a certified lower bound on persistent recall derived by propagating Hoeffding confidence limits through the forward-backward recursion, providing a reproducible procedure for distinguishing durable factual loss from transient fluctuation. (3) A diagnostic protocol for auditing whether reported persistent forgetting is an artifact of local per-checkpoint estimation, applicable to any post-training trajectory with repeated rollouts.

## Experiment

### Evaluation Setup

| Role | Choice | Rationale (≤12 words) |
|---|---|---|
| Dataset | Post-training fact-recall rollouts (per-fact, per-checkpoint), two regimes: instruction tuning and medical knowledge injection | Matches method's native input structure; tests regime generality |
| Primary metric | Persistent-recall lower bound vs. realized persistent recall (empirical coverage) | Tests certified claim, not point accuracy |
| Baseline | Aggregate recall accuracy | Tests whether masking individual facts matters |
| Baseline | Two-checkpoint comparison | Tests whether longitudinal coupling matters |
| Baseline | Per-checkpoint posterior thresholding | Tests whether absorbing-state model adds value |
| Baseline | Per-fact Bayesian change-point detector on the rollout sequence | Tests whether simpler longitudinal models reproduce the criterion |
| Baseline | Per-fact Cox survival model on time-to-first-low-recall | Tests whether survival analysis reproduces the criterion |
| Ablation-of-ours | Non-absorbing HMM (lost can recover, b_recover free) | Tests whether absorbing assumption drives gain |
| Ablation-of-ours | Per-fact transition matrices (no shared A) | Tests whether shared-transition pooling is necessary |
| Calibration | Synthetic simulation with known ground-truth latent trajectories | Validates EM recovery and bound coverage before real rollouts |

### Why this setup validates the claim

The design isolates three distinct sub-claims. Aggregate recall accuracy tests whether per-fact longitudinal modeling reveals persistent loss hidden by stable averages; two-checkpoint comparison tests whether coupling across the full trajectory beats local sufficient statistics; per-checkpoint posterior thresholding tests whether the absorbing state—not merely latent smoothing—produces the persistence criterion. The change-point and Cox survival baselines test whether the HMM's persistence criterion is reproducible by simpler longitudinal models, so any gain cannot be attributed to generic temporal modeling. The ablation replaces the absorbing lost state with a recoverable one, so any gain attributable to the absorbing assumption alone is separated from generic HMM smoothing; the per-fact-transition ablation tests the shared-A exchangeability assumption. The primary metric is the certified lower bound on persistent recall compared against realized persistent recall, because the central claim is about a guaranteed floor, not point-estimate accuracy; a method that inflates point accuracy while violating the bound would be correctly penalized. The synthetic simulation with known ground-truth trajectories validates EM recovery and bound calibration before real LLM rollouts, and the two post-training regimes test whether conclusions hold beyond a single regime. Together these form a falsifiable test: the method must beat all baselines specifically where their mechanisms fail, and the ablations must lose the advantage.

### Expected outcome and causal chain

**vs. Aggregate recall accuracy** — On a case where many facts fluctuate in recall probability while aggregate accuracy stays flat, the aggregate baseline reports stable knowledge because it averages over facts and checkpoints, masking individual persistent losses. Our method instead fits a per-fact absorbing-state trajectory and flags facts whose posterior lost-state probability crosses threshold, so we expect a noticeable gap on the persistently-lost subset while parity on stable facts.

**vs. Two-checkpoint comparison** — On a case where a fact dips below recall at an intermediate checkpoint and recovers by the final one, the two-checkpoint baseline labels it forgotten because it only observes endpoints and cannot distinguish transient dips from durable loss. Our method instead conditions on the full latent trajectory with an absorbing lost state, so transient dips remain in at-risk rather than lost; we expect fewer false persistent-loss calls on fluctuating facts and comparable calls on genuinely lost ones.

**vs. Per-checkpoint posterior thresholding** — On a case where sampling noise produces a single low-recall checkpoint for an otherwise stable fact, the per-checkpoint baseline declares persistent loss because it thresholds each checkpoint independently without temporal coupling. Our method instead propagates emissions through the forward-backward recursion, so isolated noise is absorbed into at-risk state; we expect the certified lower bound to stay close to realized recall where the baseline's bound is optimistic.

**vs. Per-fact Bayesian change-point detector** — On a case where a fact's recall probability drops and stays low, the change-point baseline detects the drop but cannot distinguish a durable loss from a long transient dip without a persistence criterion. Our method instead assigns the fact to an absorbing lost state whose posterior integrates over the full trajectory, so we expect fewer false persistent-loss calls on long dips that later recover.

**vs. Per-fact Cox survival model** — On a case where a fact is observed only at a subset of checkpoints, the Cox baseline treats the first low-recall checkpoint as the event time and cannot use later reappearances. Our method instead uses all rollouts at all checkpoints through the forward-backward recursion, so we expect better discrimination on facts with intermittent low recall.

**vs. Non-absorbing HMM ablation** — On a case where the data contain genuine reappearances, the non-absorbing ablation will fit a positive recovery rate and may match or beat the absorbing model; the likelihood-ratio test of b_recover = 0 will indicate whether the absorbing assumption is supported. We expect the absorbing model to win only where reappearances are attributable to sampling noise, and the reversible model to win where they are not.

**vs. Per-fact transition matrices ablation** — On a case where facts have heterogeneous susceptibility, the per-fact ablation will fit individual transition rates and may improve fit at the cost of variance; the shared-A model is expected to win when facts are exchangeable and lose when they are not, which the likelihood-ratio test will quantify.

### What would falsify this idea

If the method's gain over per-checkpoint thresholding is uniform across all facts rather than concentrated on fluctuating and borderline-susceptibility facts, or if the non-absorbing ablation matches the absorbing model's persistent-loss set, then the absorbing-state coupling is not the mechanism producing the improvement and the central claim is wrong. If the change-point or Cox baselines reproduce the persistent-loss set at equal or lower cost, the HMM coupling is not structurally necessary.

## References

1. Did Your LLM Really Forget? Measuring Factual Recall During LLM Post-Training
