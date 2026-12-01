# Latent Quality Estimation for Human-Grounded Game Generation Benchmarks

## Motivation

Human-grounded game generation benchmarks such as AAAWorld report Reference Attainment (RA) as a raw percentage over 11,794 annotator ratings, and MCU reports a 91.5% human-alignment figure, but neither separates annotator severity, game-version variance, and true latent game quality. This structural conflation means the headline comparison between GPT-6 Astra and Opus 5.5 in AAAWorld cannot be distinguished from annotator- or version-level noise, and identifiability of the quality construct under partial observation is never established. The root cause is that both benchmarks treat each play-before-judge rating as a direct readout of quality rather than as a noisy observation of a latent parameter.

## Key Insight

Because AAAWorld's design is already a crossed annotator-by-version matrix (11,794 ratings over 979 versions), a hierarchical item-response model with explicit variance components is identified up to a scale constraint, so RA can be reported as a posterior estimate with credible intervals that separate true quality from annotator and version noise.

## Method

**What it is.** LQ-Game (Latent Quality for Game benchmarks) is a Bayesian hierarchical item-response model that takes the AAAWorld/MCU play-before-judge rating matrix (ratings indexed by annotator, game version, task, and rating scale) and returns a posterior distribution over each version's latent quality, each annotator's severity, the annotator-by-version interaction, and the variance decomposition, from which RA is recomputed as a posterior quantity with credible intervals.

**Load-bearing assumption (stated explicitly).** Conditional on additive annotator severity, task difficulty, harness effects, and an explicit annotator-by-version interaction term, the play-before-judge ratings are exchangeable across annotators; i.e., there is no residual annotator-by-version or annotator-by-genre interaction beyond xi[i,v]. Under this assumption a single scalar theta[v] is the only version-level latent and sigma_quality can be interpreted as true game-quality spread. If this assumption fails (residual interaction remains), theta[v] absorbs annotator-genre affinity, the variance decomposition misattributes interaction variance to sigma_quality, and the RA credible intervals are too narrow. We therefore add xi[i,v] as a first-class variance component and report sigma_interaction alongside sigma_quality; the identifiability audit (Phase 3) must demonstrate that theta[v] is still recoverable when sigma_interaction > 0, otherwise the 'true quality' claim is weakened to 'quality net of measured rater-content interaction'.

**How it works.**

```pseudocode
INPUT: ratings r[i,v,t] in {1..K} for annotator i, version v, task t
       reference-game ratings r_ref[i, t]
       model/harness labels m(v), h(v)

# Phase 1: generative model specification
for each rating r[i,v,t]:
    eta[i,v,t] = theta[v] + beta[i] + gamma[t] + delta[m(v),h(v)] + xi[i,v]
    r[i,v,t] ~ OrderedLogistic(eta[i,v,t], cutpoints c[1..K-1])
theta[v] ~ Normal(mu_m(v), sigma_quality)        # latent quality, non-centered
beta[i]  ~ Normal(0, sigma_annotator)            # annotator severity
gamma[t] ~ Normal(0, sigma_task)                 # task difficulty
delta[m,h] ~ Normal(0, sigma_harness)            # model x harness effect
xi[i,v]  ~ Normal(0, sigma_interaction)          # annotator-by-version interaction
cutpoints c ~ induced Dirichlet prior (Monotone)
Priors: sigma_* ~ HalfNormal(1); mu_m ~ Normal(0,1)
Constraint: sum_i beta[i] = 0 (identifiability)

# Phase 2: inference
fit via No-U-Turn HMC, 4 chains, 2000 warmup + 2000 draws
check Rhat < 1.01, ESS > 400, divergent transitions = 0

# Phase 3: parameter recovery and identifiability test
for s in 1..S=50 simulations:
    draw true theta*, beta*, gamma*, delta*, xi* from priors
    simulate partial-observation masks: hold out 20% / 40% / 60% of ratings
    refit LQ-Game; record rank correlation and CI coverage of theta*
    also record recovery of theta* when sigma_interaction* is set to 0.5, 1.0, 2.0

# Phase 4: RA as posterior quantity
for each version v:
    RA[v] = mean_over_draws( sigmoid(theta[v] - theta_ref) )
    report posterior mean, 95% credible interval, and P(RA[v] > RA[v'])

# Phase 5: variance decomposition
compute proportion of posterior variance in r attributable to
    theta (true quality), beta (annotator), gamma (task), delta (harness), xi (interaction)
```

**Why this design.** We chose an ordered-logistic item-response likelihood over a Gaussian linear model because AAAWorld ratings are ordinal Likert-scale judgments and treating them as continuous inflates apparent precision; the cost is that cutpoints must be estimated and the model is slower to fit. We chose a non-centered parameterization with an explicit sum-to-zero constraint on annotator severity over a naive fixed-effects model because the crossed annotator-by-version design is sparse (979 versions, many annotators, partial coverage) and centered hierarchical priors produce funnel pathologies; the cost is that severity is identified only relative to the grand mean, which is acceptable because RA is a relative quantity. We chose full HMC posterior inference over a point-estimate EM fit because the deliverable is a credible interval on RA and a variance decomposition, neither of which a point estimate provides; the cost is compute, mitigated by the modest size of the rating matrix. We added the annotator-by-version interaction term xi[i,v] because the standard unidimensionality assumption of IRT is known to fail when raters have differential affinity for item content (Eckes 2015; Linacre 1994), and AAAWorld's own reported inter-annotator disagreement on subjective dimensions (E2) and MCU's 91.5% human-alignment ceiling (E5) indicate that a substantial share of rating variance is annotator-content interaction; the cost is that sigma_interaction must be estimated and the identifiability audit must show theta[v] remains recoverable when it is nonzero. A domain expert would not describe LQ-Game as a variant of standard psychometric IRT applied to games, because the load-bearing contribution is the identifiability audit under partial observation and the variance decomposition that attributes RA differences to annotator versus version versus interaction versus true quality — the IRT likelihood is the vehicle, not the claim.

**Why it measures what we claim.** The latent quality parameter theta[v] measures true game quality because the ordered-logistic link with additive annotator severity, task difficulty, harness effects, and an explicit annotator-by-version interaction xi[i,v] assumes that conditional on these components, ratings are exchangeable across annotators — i.e., no residual annotator-by-version or annotator-by-genre interaction beyond xi[i,v]; this assumption fails when a particular annotator systematically favors a particular genre beyond what xi[i,v] captures, in which case theta[v] absorbs that residual interaction and reflects annotator-genre affinity rather than quality. The variance component sigma_quality measures the spread of true quality across versions because the sum-to-zero constraint and non-centered prior make it the residual variance after annotator, task, harness, and interaction effects are removed; this assumption fails when the annotator sample is not representative of the target population, in which case sigma_quality reflects the sample's heterogeneity rather than the population's. The RA posterior interval measures uncertainty in quality relative to the reference game because RA is a monotone transform of the difference theta[v] - theta_ref under the same link function; this assumption fails when the reference game itself was rated by a non-overlapping annotator subset, in which case the interval understates reference-side uncertainty. The parameter-recovery audit measures identifiability because simulated ground truth is drawn from the same prior used at fit time; this assumption fails when the real data violate the prior, in which case recovery rates are optimistic.

**Hyperparameters.** K = rating scale (from AAAWorld protocol); S = 50 recovery simulations; holdout fractions {0.2, 0.4, 0.6}; HMC draws = 2000 warmup + 2000 sampling; chains = 4; HalfNormal(1) priors on all sigma_* including sigma_interaction.

## Contribution

['LQ-Game: a Bayesian hierarchical ordered-logistic item-response model with explicit annotator, task, version, and harness variance components that converts play-before-judge ratings into posterior RA estimates with credible intervals.', 'An identifiability audit protocol that simulates partial-observation masks at 20/40/60% holdout and reports rank recovery and interval coverage of latent quality, establishing the conditions under which RA is estimable from crossed annotator-by-version designs.', 'A variance decomposition that attributes observed RA gaps between models and harnesses (e.g., GPT-6 Astra vs. Opus 5.5) to true quality versus annotator severity versus version variance, replacing the single-number RA readout with an auditable posterior summary.']

## Experiment

### Evaluation Setup

| Role | Choice | Rationale |
| --- | --- | --- |
| Dataset | AAAWorld play-before-judge ratings (979 versions, 11,794 evals) | Ordinal, sparse, crossed annotator-by-version design matches model |
| Primary metric | Posterior rank correlation of theta vs. held-out ratings | Tests whether latent quality predicts unseen judgments |
| Baseline | AAAWorld Auto checklist scores | Tests claim that programmatic scores misrank quality |
| Baseline | LLM-as-judge aggregate scores | Tests claim that single-point judges lack calibrated uncertainty |
| Baseline | Point-estimate IRT (EM, no hierarchy) | Tests claim that full posterior + hierarchy is needed |
| Baseline | Point-estimate IRT with annotator-by-version interaction (EM) | Tests claim that the interaction term alone does not recover the hierarchy benefit |
| Ablation-of-ours | LQ-Game without variance decomposition (theta only) | Isolates contribution of the decomposition claim |
| Ablation-of-ours | LQ-Game without interaction term (sigma_interaction fixed at 0) | Tests whether the interaction term is load-bearing for the variance decomposition |

### Why this setup validates the claim

The central claim is that RA is better treated as a posterior quantity over a sparse, crossed ordinal rating matrix, and that differences in RA are partly attributable to annotator, task, harness, and annotator-by-version interaction effects rather than to true game quality. The AAAWorld matrix is the right dataset because it is exactly the regime the model targets: ordinal ratings, partial annotator coverage, and multiple models/harnesses. The two score-based baselines (Auto checklist, LLM-as-judge) test the sub-claim that single-point quality proxies misrank versions relative to human judgments; if our posterior rank correlation on held-out ratings does not exceed theirs, the claim that latent quality is a better target fails. The point-estimate IRT baseline tests the sub-claim that hierarchy plus posterior inference is load-bearing rather than incidental: if a flat EM fit matches our held-out predictive performance, the Bayesian machinery earns nothing. The point-estimate IRT with interaction baseline tests whether the interaction term alone (without hierarchy) recovers the benefit, isolating the hierarchy contribution. The ablation without variance decomposition isolates the decomposition claim: without it, LQ-Game reduces to a plain IRT fit, so any advantage attributable to the decomposition (e.g., correctly flagging versions whose apparent RA is annotator-driven) disappears. The ablation without interaction term tests whether sigma_interaction is load-bearing for the variance decomposition: if removing it does not change the decomposition or RA intervals, the interaction term is not doing the work we claim. The primary metric — rank correlation between the posterior mean of theta and held-out ratings — is chosen because it directly measures whether the latent quality construct generalizes to judgments the model never saw, which is the operational meaning of "true quality."

### Expected outcome and causal chain

**vs. AAAWorld Auto checklist scores** — On a case where a version passes programmatic checks (compiles, runs, objectives present) but is judged poorly by annotators for feel or coherence, the Auto score ranks it high because it measures runnability, not experience. Our method instead shrinks that version's theta toward the annotator-consensus mean because the ordered-logistic likelihood is fit to human ratings and the task/harness effects absorb mechanical difficulty, so we expect a visible rank inversion on the high-Auto/low-human subset and parity on the unambiguous subset.

**vs. LLM-as-judge aggregate scores** — On a case where a single judge gives an extreme score to a version that most annotators rated middling, the LLM aggregate places it near the top because it has no annotator-severity term and no uncertainty to shrink against. Our method instead estimates that version's theta from the full crossed design, letting annotator severity, task difficulty, and annotator-by-version interaction explain part of the spread, so we expect the largest rank-correlation gains on versions with high inter-annotator disagreement and near-parity on versions where annotators already agree.

**vs. Point-estimate IRT (EM, no hierarchy)** — On a case where a version is rated by only a handful of unusually lenient annotators, the point-estimate fit assigns it high quality because severity is a fixed effect with no shrinkage. Our method instead applies non-centered hierarchical priors that pull sparse-coverage versions toward the group mean, so we expect the gap to concentrate on low-coverage versions (the 40% and 60% holdout masks) and to shrink toward zero on densely rated versions.

**vs. Point-estimate IRT with annotator-by-version interaction (EM)** — On a case where a version has a strong annotator-by-version interaction (e.g., a genre-specific affinity), the point-estimate fit with interaction may absorb that variance into the interaction term but lacks shrinkage for sparse cells. Our method applies hierarchical shrinkage to both theta and xi, so we expect our held-out rank correlation to exceed the interaction-only baseline primarily on versions with sparse annotator coverage, and to be comparable on densely rated versions.

### What would falsify this idea

If our held-out rank correlation exceeds the point-estimate IRT baseline uniformly across coverage strata rather than concentrating on the sparse-coverage versions where shrinkage should matter, the hierarchy is not doing the work we claim and the central mechanism is wrong. Likewise, if the variance decomposition assigns negligible posterior mass to annotator, harness, and interaction components, then RA differences are essentially true-quality differences and the reframing buys nothing over existing scores.

## References

1. AAAWorld: How Far Are We From Generating AAA Games With a Single Prompt?
